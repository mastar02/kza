//! HF31-C. Conditional acoustic replay after a forced first wake. No text,
//! permission or action is inferred from the second turn's publication.
use super::*;
use crate::{
    AudioError, Observation, RawWake,
    inference_cache::{ADDRESSED, ADDRESSED_CACHE},
};
use futures_util::stream::FuturesOrdered;
use tokio_stream::StreamExt;

const END: usize = 47;
const WAV: usize = END + 8;
pub(crate) const PACED: std::ops::Range<usize> = END..WAV + 20;

fn level(frame: usize, cut: bool) -> f32 {
    let raw = match frame {
        8..17 if cut => 3072,
        17..32 => 2048,
        32 => 6144,
        33..39 => 1536,
        _ => 32,
    };
    raw as f32 / 32768.
}

#[derive(Default)]
struct Position {
    frame: usize,
    close: Option<Instant>,
    elapsed_ms: [u64; 3],
}

#[derive(Clone)]
pub(crate) struct Input {
    pub(crate) cache: Cursor,
    cut: bool,
    position: Arc<Mutex<Position>>,
}

impl Input {
    pub(crate) fn vad(&self, samples: &[f32]) -> Result<f32, AudioError> {
        let i = self.position.lock().unwrap().frame;
        if i < WAV {
            assert!(samples.iter().all(|&x| x == level(i, self.cut)));
            return Ok(if samples[0] > 0.01 { 1. } else { 0. });
        }
        self.cache.vad(samples, || panic!("missing BA15 VAD"))
    }

    pub(crate) fn wake(&self, samples: &[f32]) -> Result<RawWake, AudioError> {
        let mut p = self.position.lock().unwrap();
        let i = p.frame;
        p.frame += 1;
        if i + 1 == END {
            p.close = Some(Instant::now());
        }
        if i < WAV {
            return Ok(RawWake {
                primary: if i == 32 { 0.55 } else { 0. },
                bank: Some(0.),
                probe: None,
                native_ms: 0.,
            });
        }
        let ms = p.close.unwrap().elapsed().as_millis() as u64;
        if i == WAV {
            p.elapsed_ms[0] = ms;
        }
        if i + 1 == PACED.end {
            p.elapsed_ms[1] = ms;
        }
        p.elapsed_ms[2] = ms;
        self.cache.wake(samples, || panic!("missing BA15 wake"))
    }
}

// Six categories x four voices. Rotate profile and script within category.
fn pilot(i: usize) -> bool {
    let (voice, category) = (i / 288, i / 48 % 6);
    i % 4 == (voice + category) % 4 && i / 4 % 12 == (3 * voice + category) % 12
}

// As in Lab::replay, endpoint requests cover the initial command and
// subsequent wakes only. Ambient and FollowUp do not consume a tail.
fn bind_tails(clips: &mut [Value], results: &Value) {
    let mut tails = results.as_array().unwrap().iter();
    for clip in clips {
        let kind = UtteranceKind::try_from(clip["kind"].as_i64().unwrap() as i32).unwrap();
        match kind {
            UtteranceKind::Ambient | UtteranceKind::FollowUp => {
                assert!(clip.get("shadow").is_none() && clip.get("rms").is_none());
            }
            UtteranceKind::Command | UtteranceKind::MultiRateWake => {
                assert_eq!(clip["after_snapshot"], false);
                assert!(
                    clip["rms"]
                        .as_f64()
                        .is_some_and(|x| (0.0..=1.0).contains(&x))
                );
                let shadow = clip["shadow"].as_str().unwrap();
                assert_eq!(clip["shadow_nonempty"], !shadow.trim().is_empty());
                let tail = &tails.next().unwrap()["command_tail"];
                assert!(matches!(
                    tail.as_str(),
                    Some("quiet" | "continued" | "unknown")
                ));
                clip["command_tail"] = tail.clone();
            }
            _ => panic!("unsupported synthetic publication"),
        }
    }
    assert!(tails.next().is_none(), "unbound synthetic tail");
}

fn observation(mut log: Capture, result: &Value, row: &Value, cut: bool) -> Value {
    assert_eq!(log.published, Some(log.clips.len()));
    if log.synthetic_proof {
        bind_tails(&mut log.clips, &result["clips"]);
    }
    let mut first = log.clips.remove(0);
    assert_eq!(first["kind"], UtteranceKind::Command as i32);
    assert_eq!(first["leading_speech_cut"], cut);
    assert_eq!(first["wake_score"], json!(0.55_f32));
    assert_eq!(first["start"], 17 * FRAME_SAMPLES);
    assert_eq!(first["end"], END * FRAME_SAMPLES);
    assert_eq!(first["uncontested_wake"], true);
    assert_eq!(first["ambiguous_source"], false);
    assert_eq!(first["has_parent"], false);
    assert_eq!(first["after_snapshot"], false);
    first["kind"] = json!("Command");
    let offset = (WAV * FRAME_SAMPLES) as u64;
    let onset = row["onset"].as_u64().unwrap();
    let end = row["end"].as_u64().unwrap();
    assert!(onset < end && end <= row["samples"].as_u64().unwrap());
    for clip in &mut log.clips {
        // Capture::observe already required one exact f32le match in the
        // joined stream. Never expose a cross-boundary clip as a WAV slice.
        let from = clip["start"].as_u64().unwrap();
        let to = clip["end"].as_u64().unwrap();
        assert!(to > offset);
        let covered = to
            .min(offset + end)
            .saturating_sub(from.max(offset + onset));
        clip["covered_samples"] = json!(covered);
        clip["full_span"] = json!(covered == end - onset);
        clip["start"] = json!(from.checked_sub(offset));
        clip["end"] = json!((from >= offset).then_some(to - offset));
        assert_eq!(clip["has_parent"], !clip["parent"].is_null());
        let kind = UtteranceKind::try_from(clip["kind"].as_i64().unwrap() as i32).unwrap();
        clip["kind"] = json!(format!("{kind:?}"));
        if kind == UtteranceKind::MultiRateWake {
            assert_eq!(clip["shadow_nonempty"], true);
        }
    }
    let trace = &result["trace"].as_array().unwrap()[WAV..];
    let peak = |j: usize| {
        trace
            .iter()
            .map(|r| r[j].as_f64().unwrap())
            .fold(0., f64::max)
    };
    let mut out = json!({"first":first, "clips":log.clips, "primary":peak(0), "bank":peak(1)});
    for key in [
        "detected",
        "selected",
        "dropped",
        "no_speech",
        "incomplete",
        "guard",
    ] {
        out[key] = result[key].clone();
    }
    out
}

async fn run(
    lab: &Lab,
    row: Value,
    pcm: Arc<[f32]>,
    cache: Cursor,
    index: usize,
    mode: &str,
) -> (Cursor, Value) {
    let frames = pcm.len() / FRAME_SAMPLES;
    let cut = mode.starts_with("cut");
    let synthetic_proof = matches!(mode, "cut-proof" | "cut-proof-pilot");
    let schema = if synthetic_proof {
        "nexa-hf32c-v1"
    } else {
        "nexa-hf31c-v1"
    };
    let mut record = json!({
        "schema":schema,"id":row["id"],"sha256":row["sha256"],"frames":frames,
        "index":index,"mode":mode,"category":row["category"],"profile":row["profile"],
        "request":row["request"],"onset":row["onset"],"end":row["end"],"observation":null,
    });
    if mode.ends_with("-pilot") && !pilot(index) {
        verify_only(&cache, &pcm);
        return (cache, record);
    }
    let joined = (0..WAV)
        .flat_map(|i| std::iter::repeat_n(level(i, cut), FRAME_SAMPLES))
        .chain(pcm.iter().copied())
        .collect::<Vec<_>>();
    let input = Input {
        cache: cache.clone(),
        cut,
        position: Arc::default(),
    };
    let mut log = Capture {
        after_cut: true,
        synthetic_proof,
        ..Capture::default()
    };
    let replay = lab.replay(
        joined.into(),
        None,
        None,
        Some(Observation::AfterCut(input.clone())),
        Some(Observer::All(&mut log)),
        None,
    );
    let result = tokio::time::timeout(Duration::from_secs(11), replay)
        .await
        .unwrap();
    assert_eq!(result["frames"], frames + WAV);
    let p = input.position.lock().unwrap();
    let [wav, guarded, last] = p.elapsed_ms;
    assert_eq!(p.frame, frames + WAV);
    // Real monotonic observations at inference, not just source deadlines.
    assert!((600..1500).contains(&wav) && guarded >= 2100 && (guarded..11000).contains(&last));
    record["observation"] = observation(log, &result, &row, cut);
    record["observation"]["elapsed_ms"] = json!(p.elapsed_ms);
    (cache, record)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "HF31-C synthetic BA15 only, real cached scores and live Parakeet"]
async fn synthetic_after_cut() {
    for (k, _) in env::vars_os() {
        if k.to_string_lossy().starts_with("NEXA_LAB_") {
            assert!(matches!(
                k.to_str().unwrap(),
                "NEXA_LAB_BANK"
                    | "NEXA_LAB_MODELS"
                    | "NEXA_LAB_CACHE_READ"
                    | "NEXA_LAB_CAPTURE"
                    | "NEXA_LAB_AFTER_CUT"
            ));
        }
    }
    let mode = env::var("NEXA_LAB_AFTER_CUT").unwrap();
    assert!(matches!(
        mode.as_str(),
        "cut" | "intact" | "cut-pilot" | "intact-pilot" | "cut-proof" | "cut-proof-pilot"
    ));
    let root = path("NEXA_LAB_BANK");
    let models = path("NEXA_LAB_MODELS");
    let out = path("NEXA_LAB_CAPTURE");
    assert_eq!(
        out.parent()
            .unwrap()
            .metadata()
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o700
    );
    let manifest = pinned(&root.join("manifest.jsonl"), ADDRESSED.0);
    let primary = models.join("wakeword/nexa.onnx");
    let mut cache = Cache::open(&root, &models, &primary, true, None, &out).unwrap();
    assert_eq!(cache.loaded_sha256(), Some(ADDRESSED_CACHE));
    let lab = conventional(&models, &primary);
    let mut active = FuturesOrdered::new();
    let mut count = 0_usize;
    let mut waves = cases_from(root, manifest.as_slice()).enumerate();
    loop {
        while active.len() < 4
            && let Some((i, (row, samples))) = waves.next()
        {
            let pcm = Arc::<[f32]>::from(samples);
            let cursor = cache.start(&row, pcm.clone());
            active.push_back(run(&lab, row, pcm, cursor, i, &mode));
        }
        let Some((cursor, record)) = active.next().await else {
            break;
        };
        if !record["observation"].is_null() {
            count += 1;
            if count.is_multiple_of(24) {
                eprintln!("HF31-C {count}");
            }
        }
        cache.complete(cursor, &record, None, None);
    }
    assert_eq!(
        count,
        if mode.ends_with("-pilot") {
            24
        } else {
            ADDRESSED.1
        }
    );
    let output = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(out)
        .unwrap();
    cache.finish(output, lab.threshold, 0, 0, None, false);
}

#[test]
fn proof_preserves_tail_order_through_intermediate_publications() {
    let wake = json!({"kind":UtteranceKind::Command as i32, "rms":0.125, "shadow":"",
        "shadow_nonempty":false,"after_snapshot":false});
    let secondary = json!({"kind":UtteranceKind::MultiRateWake as i32, "rms":0.09, "shadow":"no",
        "shadow_nonempty":true,"after_snapshot":false});
    let mut clips = vec![
        wake,
        json!({"kind":UtteranceKind::Ambient as i32}),
        json!({"kind":UtteranceKind::FollowUp as i32}),
        secondary,
    ];
    let tails = json!([{"command_tail":"continued"},{"command_tail":"quiet"}]);
    bind_tails(&mut clips, &tails);
    assert_eq!(clips[0]["command_tail"], "continued");
    assert!(clips[1..3].iter().all(|c| c.get("command_tail").is_none()));
    assert_eq!(clips[3]["command_tail"], "quiet");
    for other in [
        json!([{"command_tail":"unknown"}]),
        json!([{"command_tail":"quiet"},{"command_tail":"unknown"},{"command_tail":"continued"}]),
        json!([{"command_tail":"quiet"},{"command_tail":"made_up"}]),
    ] {
        assert!(std::panic::catch_unwind(|| bind_tails(&mut clips.clone(), &other)).is_err());
    }
}

#[test]
fn pilot_covers_every_category_once_per_voice_and_profile() {
    let mut voices = [[0; 4]; 6];
    let mut profiles = voices;
    for i in (0..ADDRESSED.1).filter(|i| pilot(*i)) {
        let group = i / 48 % 6;
        voices[group][i / 288] += 1;
        profiles[group][i % 4] += 1;
    }
    assert_eq!(voices, [[1; 4]; 6]);
    assert_eq!(profiles, voices);
}

#[test]
fn reject_wrong_first_cut_and_never_project_artificial_samples_into_the_bank() {
    let n = FRAME_SAMPLES;
    let origin = n * WAV;
    let mut trace = vec![[0., 0.]; WAV + 5];
    trace[32][0] = 0.55;
    trace[WAV + 1][0] = 0.29;
    let result = json!({"trace":trace});
    let row = json!({"onset":n, "end":4*n,"samples":5*n});
    let project = |start: usize, cut: bool| {
        let mut log = Capture {
            after_cut: true,
            ..Capture::default()
        };
        let pcm = (0..WAV)
            .flat_map(|i| std::iter::repeat_n(level(i, true), n))
            .chain((1..=5).flat_map(|i| std::iter::repeat_n(i as f32 / 128., n)))
            .collect::<Vec<_>>();
        let deliver = |a: usize, b: usize| pcm[a..b].iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut u = AudioUtterance {
            room_id: "escritorio".into(),
            sample_rate: SAMPLE_RATE,
            utterance_id: "first".into(),
            kind: UtteranceKind::Command as i32,
            wake_score: 0.55,
            leading_speech_cut: true,
            uncontested_wake: true,
            pcm_f32le: deliver(17 * n, END * n),
            ..Default::default()
        };
        log.observe(&u, &pcm, false);
        u.utterance_id = "second".into();
        u.kind = UtteranceKind::Ambient as i32;
        u.leading_speech_cut = false;
        u.uncontested_wake = false;
        u.wake_score = 0.;
        u.pcm_f32le = deliver(start, origin + 4 * n);
        log.observe(&u, &pcm, false);
        log.published = Some(2);
        observation(log, &result, &row, cut)
    };
    let exact = project(origin + 2 * n, true);
    assert_eq!(exact["primary"], json!(0.29));
    assert_eq!(exact["clips"][0]["start"], 2 * n);
    assert_eq!(exact["clips"][0]["end"], 4 * n);
    assert_eq!(exact["clips"][0]["covered_samples"], 2 * n);
    assert_eq!(exact["clips"][0]["full_span"], false);
    let mixed = project(origin - n, true);
    assert!(mixed["clips"][0]["start"].is_null() && mixed["clips"][0]["end"].is_null());
    assert_eq!(mixed["clips"][0]["full_span"], true);
    assert!(std::panic::catch_unwind(|| project(origin, false)).is_err());
}
