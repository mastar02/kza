//! PC4-A. Observe the real, opt-in ambient path for the signed synthetic
//! pairs only. No service connection, speech text or audio in the output.

use std::collections::HashMap;
use std::fs;
use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nexa_audiod::dsp::{FRAME_SAMPLES, SAMPLE_RATE};
use nexa_proto::v1::{AudioUtterance, UtteranceKind};
use ring::digest::{SHA256, digest};
use serde_json::{Value, json};

use super::{
    Lab, OpenWakeWord, Parakeet, SharedShadow, Silero, Verifier, WakeBank, cadence, cases_from,
    env,
    inference_cache::{Cache, Cursor, Follows},
    init_cpu, probe_input,
};

#[path = "after_cut.rs"]
pub(super) mod after_cut;

const WAVES: usize = 360;
const MANIFEST: &str = "5930dbdbfdc5f50a59f46c4714118ee02ec8456f81a00785e71203ab90fa0dfb";
const SCORES: &str = "8d3c6d722fb28a0cbff61ab7c48af5078a4dff10f26a8e16cc813a24dc4d89bb";

pub(super) enum Observer<'a> {
    Follows(&'a mut Follows),
    All(&'a mut Capture),
}

impl Observer<'_> {
    pub(super) fn ambient(&self) -> bool {
        matches!(self, Self::All(_))
    }

    pub(super) fn observe(&mut self, u: &AudioUtterance, pcm: &[f32], late: bool) {
        match self {
            Self::Follows(log) => log.observe(u, pcm, late),
            Self::All(log) => log.observe(u, pcm, late),
        }
    }
}

fn sha(data: &[u8]) -> String {
    use std::fmt::Write;
    let mut result = String::with_capacity(64);
    for byte in digest(&SHA256, data).as_ref() {
        write!(result, "{byte:02x}").unwrap();
    }
    result
}

fn pinned(path: &Path, pin: &str) -> Vec<u8> {
    assert_eq!(path.canonicalize().unwrap(), path);
    assert!(!path.ancestors().any(|p| p.join(".git").exists()));
    let meta = path.symlink_metadata().unwrap();
    assert!(meta.is_file() && meta.len() <= 128 * 1024 * 1024);
    let bytes = fs::read(path).unwrap();
    assert!(sha(&bytes) == pin, "unexpected PC4-A input");
    bytes
}

/// Match exact f32le bytes at frame boundaries. A repeated prefix alone
/// cannot locate the delivery. There is no nearest-position fallback.
pub(super) fn interval(source: &[f32], bytes: &[u8]) -> (usize, usize) {
    assert!(!bytes.is_empty() && bytes.len().is_multiple_of(4 * FRAME_SAMPLES));
    let samples = bytes.as_chunks::<4>().0;
    let mut matching = (0..source.len()).step_by(FRAME_SAMPLES).filter(|&start| {
        source.get(start..start + samples.len()).is_some_and(|s| {
            s.iter()
                .map(|v| v.to_le_bytes())
                .eq(samples.iter().copied())
        })
    });
    let start = matching
        .next()
        .unwrap_or_else(|| panic!("delivery outside the synthetic WAV"));
    assert!(
        matching.next().is_none(),
        "ambiguous delivery in the synthetic WAV"
    );
    (start, start + samples.len())
}

#[derive(Default)]
pub(super) struct Capture {
    // Keep identifiers only while joining one in-memory subscription.
    seen: HashMap<String, Option<usize>>,
    clips: Vec<Value>,
    published: Option<usize>,
    after_cut: bool,
    // Only the opt-in HF32 trial with the pinned BA15 manifest sets this.
    synthetic_proof: bool,
}

impl Capture {
    fn observe(&mut self, u: &AudioUtterance, pcm: &[f32], late: bool) {
        assert_eq!(u.room_id, super::room().room_id);
        assert_eq!(u.capture_epoch, 0);
        assert_eq!(u.sample_rate, SAMPLE_RATE);
        assert_eq!(self.published.is_some(), late);
        let kind = u.kind();
        assert!(matches!(
            kind,
            UtteranceKind::Command
                | UtteranceKind::Ambient
                | UtteranceKind::FollowUp
                | UtteranceKind::RecoveredCommand
                | UtteranceKind::MultiRateWake
        ));
        let has_parent = !u.follow_up_of.is_empty();
        let parent = self.seen.get(&u.follow_up_of).copied().flatten();
        let ordinal = self.clips.len();
        let command = (kind == UtteranceKind::Command).then_some(ordinal);
        assert!(
            !u.utterance_id.is_empty()
                && self.seen.insert(u.utterance_id.clone(), command).is_none()
        );
        let (start, end) = interval(pcm, &u.pcm_f32le);
        if kind == UtteranceKind::Ambient {
            assert!(!has_parent && !u.uncontested_wake && !u.ambiguous_source);
            assert!(u.parakeet_shadow_text.is_empty() && u.parakeet_latency_ms == 0);
            assert!(end - start <= 192_000);
        }
        let clipped = pcm[start..end]
            .iter()
            .filter(|x| x.abs() >= 32441. / 32768.)
            .count();
        self.clips.push(json!({
            "ordinal":ordinal, "kind":u.kind, "has_parent":has_parent, "parent":parent,
            "after_snapshot":late, "start":start, "end":end, "samples":end-start,
            "pcm_sha256":sha(&u.pcm_f32le), "clipped_samples":clipped,
            "continues_segment":u.continues_segment, "leading_speech_cut":u.leading_speech_cut,
            "ambiguous_source":u.ambiguous_source, "uncontested_wake":u.uncontested_wake,
            "interrupted":null, "capped":null,
        }));
        if self.after_cut {
            let clip = self.clips.last_mut().unwrap();
            clip["wake_score"] = json!(u.wake_score);
            clip["shadow_nonempty"] = json!(!u.parakeet_shadow_text.trim().is_empty());
            if self.synthetic_proof
                && matches!(kind, UtteranceKind::Command | UtteranceKind::MultiRateWake)
            {
                assert!(!late, "unobserved tail for a synthetic wake");
                assert!(u.rms.is_finite() && (0.0..=1.0).contains(&u.rms));
                assert!(u.parakeet_shadow_text.len() <= 4096);
                clip["rms"] = json!(u.rms);
                clip["shadow"] = json!(u.parakeet_shadow_text);
            }
        }
    }

    /// The worker has stopped. Count publications before closing the sender
    /// and verify the subscriber received every one after the final drain.
    pub(super) fn seal(&mut self, detail: &str) {
        let metric = |key: &str| {
            detail
                .split("; ")
                .filter_map(|part| part.split_once('='))
                .find(|(name, _)| *name == key)
                .unwrap()
                .1
                .parse::<usize>()
                .unwrap()
        };
        for key in [
            "utterances_lagged",
            "capture_xruns",
            "ring_overruns",
            "watchdog_reboots",
        ] {
            assert_eq!(metric(key), 0, "incomplete synthetic capture: {key}");
        }
        assert!(
            self.published
                .replace(metric("utterances_published"))
                .is_none()
        );
    }

    fn finish(self, result: &Value, clock: Value, wall_us: u64) -> Value {
        assert_eq!(
            self.published,
            Some(self.clips.len()),
            "subscriber did not drain"
        );
        let late = clock["late_us"].as_array().unwrap();
        assert_eq!(result["frames"], late.len());
        assert!(
            wall_us
                >= 80_000 * u64::try_from(late.len()).unwrap()
                    + late.last().unwrap().as_u64().unwrap()
        );
        let mut observation = json!({
            "period_us":80_000, "late_us":late, "wall_us":wall_us, "clips":self.clips,
        });
        for key in [
            "detected",
            "selected",
            "dropped",
            "no_speech",
            "incomplete",
            "guard",
        ] {
            observation[key] = json!(result[key].as_u64().unwrap());
        }
        observation
    }
}

#[derive(Clone, Copy)]
struct Batch {
    index: usize,
    count: usize,
}

impl Batch {
    fn parse(value: &str) -> Self {
        let (i, n) = value
            .split_once('/')
            .unwrap_or_else(|| panic!("use a zero-based i/n batch"));
        let index = i.parse::<usize>().unwrap();
        let count = n.parse::<usize>().unwrap();
        assert!(index < count && count <= WAVES && value == format!("{index}/{count}"));
        Self { index, count }
    }

    fn contains(self, wave: usize) -> bool {
        assert!(wave < WAVES);
        wave * self.count / WAVES == self.index
    }
}

// Even non-selected rows must match the sealed WAV and every cached tick.
// Exercise only Cursor's read checks. Do not publish or claim a measurement.
fn verify_only(cursor: &Cursor, pcm: &[f32]) {
    cursor.reset_vad();
    cursor.reset_wake();
    for frame in pcm.as_chunks::<FRAME_SAMPLES>().0 {
        cursor.vad(frame, || panic!("requires read cache")).unwrap();
        cursor
            .wake(frame, || panic!("requires read cache"))
            .unwrap();
    }
}

fn conventional(models: &Path, path: &Path) -> Lab {
    init_cpu().unwrap();
    let open = || OpenWakeWord::open(path).unwrap();
    Lab {
        threshold: 0.4,
        input: probe_input::Input::Mixed,
        guard_rejections: 0,
        probe_delay_ms: 0,
        settle_ms: 0,
        probe: None,
        wake: Arc::new(Mutex::new(WakeBank::new(open(), Some([open(), open()])))),
        vad: Arc::new(Mutex::new(
            Silero::open(&models.join("vad/silero_vad.onnx")).unwrap(),
        )),
        verifier: Arc::new(SharedShadow::new(Verifier(
            Parakeet::open(&models.join("stt/nemo-parakeet-tdt-0.6b-v3")).unwrap(),
        ))),
    }
}

fn path(key: &str) -> PathBuf {
    PathBuf::from(env::var_os(key).unwrap_or_else(|| panic!("missing {key}")))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "PC4-A: sealed synthetic pairs and local inference assets, no hardware"]
async fn synthetic_ambient() {
    super::reject_quiet_trigger();
    for key in [
        "CACHE_WRITE",
        "FOLLOW_REPORT",
        "GUARD_REJECTIONS",
        "PACED",
        "PRIMARY_ONLY",
        "PROBE",
        "PROBE_DELAY_MS",
        "PROBE_MIN",
        "PROBE_REARM",
        "PROBE_SUBORDINATE",
        "SETTLE_MS",
        "TAIL_REPORT",
        "THRESHOLD",
        "WAKE",
    ] {
        assert!(
            env::var_os(format!("NEXA_LAB_{key}")).is_none(),
            "fixed PC4-A settings only"
        );
    }
    let batch = env::var_os("NEXA_LAB_AMBIENT_BATCH").map_or_else(
        || Batch::parse("0/1"),
        |v| Batch::parse(v.to_str().unwrap()),
    );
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
    let manifest = pinned(&root.join("manifest.jsonl"), MANIFEST);
    let primary = models.join("wakeword/nexa.onnx");
    let mut cache = Cache::open(&root, &models, &primary, true, None, &out).unwrap();
    assert!(cache.paced_pairs_only());
    assert_eq!(cache.loaded_sha256(), Some(SCORES));
    let lab = conventional(&models, &primary);
    for (index, (row, samples)) in cases_from(root, manifest.as_slice()).enumerate() {
        let id = row["id"].as_str().unwrap();
        let frames = samples.len() / FRAME_SAMPLES;
        let pcm: Arc<[f32]> = Arc::from(samples);
        let cursor = cache.start(&row, Arc::clone(&pcm));
        let observation = if batch.contains(index) {
            let clock = cadence::Cadence::default();
            let mut capture = Capture::default();
            let limit = Duration::from_secs(12) + cadence::PERIOD * u32::try_from(frames).unwrap();
            let started = Instant::now();
            let replay = lab.replay(
                pcm,
                Some(clock.clone()),
                None,
                Some(super::Observation::Cache(cursor.clone())),
                Some(Observer::All(&mut capture)),
                None,
            );
            let result = tokio::time::timeout(limit, replay)
                .await
                .unwrap_or_else(|_| panic!("capture timeout at {id}"));
            let wall_us = u64::try_from(started.elapsed().as_micros()).unwrap();
            eprintln!("PC4-A synthetic case {index} complete");
            capture.finish(&result, clock.report(id, frames), wall_us)
        } else {
            verify_only(&cursor, &pcm);
            Value::Null
        };
        let result = json!({"schema":"nexa-synthetic-ambient-v1","index":index,
            "id":id,"sha256":row["sha256"],"frames":frames,
            "batch":batch.index,"batches":batch.count,"observation":observation});
        cache.complete(cursor, &result, None, None);
    }
    let output = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(out)
        .unwrap();
    cache.finish(output, lab.threshold, 0, 0, None, false);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::catch_unwind;

    fn delivery(id: &str, kind: UtteranceKind, samples: &[f32]) -> AudioUtterance {
        AudioUtterance {
            sample_rate: SAMPLE_RATE,
            kind: kind as i32,
            room_id: super::super::room().room_id,
            utterance_id: id.to_owned(),
            pcm_f32le: samples.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ..Default::default()
        }
    }

    fn health(count: usize) -> String {
        format!(
            "ready; utterances_published={count}; utterances_lagged=0; capture_xruns=0; ring_overruns=0; watchdog_reboots=0"
        )
    }

    fn finish(capture: Capture) -> Value {
        let result = json!({"frames":3,"detected":0,"selected":0,"dropped":0,"no_speech":0,
            "incomplete":0,"guard":0,"clips":[{"shadow":"not exported"}]});
        capture.finish(&result, json!({"late_us":[1,2,3]}), 240_003)
    }

    #[test]
    fn batch_partition_has_no_gap_or_overlap() {
        for count in [1, 7, 12, WAVES] {
            let mut observed = Vec::new();
            for index in 0..count {
                let b = Batch::parse(&format!("{index}/{count}"));
                let part: Vec<_> = (0..WAVES).filter(|&wave| b.contains(wave)).collect();
                assert!(!part.is_empty());
                if count == 12 {
                    assert_eq!(part.len(), 30);
                }
                observed.extend(part);
            }
            assert_eq!(observed, (0..WAVES).collect::<Vec<_>>());
        }
        for invalid in ["", "00/1", "0/0", "1/1", "1/2/3", "-1/2", "0/361"] {
            assert!(catch_unwind(|| Batch::parse(invalid)).is_err());
        }
    }

    #[test]
    fn changed_input_invalidates_seal() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().canonicalize().unwrap().join("synthetic");
        let pin = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        fs::write(&path, b"abc").unwrap();
        assert_eq!(pinned(&path, pin), b"abc");
        fs::write(&path, b"abd").unwrap();
        assert!(catch_unwind(|| pinned(&path, pin)).is_err());
    }

    #[test]
    fn exact_pcm_rejects_misaligned_partial_changed_and_repeated_positions() {
        let pcm = vec![0.125; 2 * FRAME_SAMPLES];
        let utterance = delivery("test", UtteranceKind::Ambient, &pcm[..FRAME_SAMPLES]);
        let bytes = &utterance.pcm_f32le;
        assert!(catch_unwind(|| interval(&pcm, bytes)).is_err());
        let mut shifted = pcm;
        shifted[0] = 0.;
        shifted[2 * FRAME_SAMPLES - 1] = 0.;
        assert!(catch_unwind(|| interval(&shifted, bytes)).is_err());
        assert!(catch_unwind(|| interval(&shifted, &bytes[4..])).is_err());
        shifted[0] = 0.125;
        assert_eq!(interval(&shifted, bytes), (0, FRAME_SAMPLES));
        let mut changed = bytes.clone();
        changed[6] ^= 1;
        assert!(catch_unwind(|| interval(&shifted, &changed)).is_err());
    }

    #[test]
    fn publication_and_late_parent_keep_only_synthetic_coordinates() {
        let mut log = Capture::default();
        let mut pcm = vec![0.0; 3 * FRAME_SAMPLES];
        pcm[FRAME_SAMPLES..2 * FRAME_SAMPLES].fill(0.5);
        pcm[FRAME_SAMPLES] = 32440. / 32768.;
        pcm[FRAME_SAMPLES + 1] = -32441. / 32768.;
        pcm[FRAME_SAMPLES + 2] = 1. - 1. / 32768.;
        pcm[2 * FRAME_SAMPLES..].fill(-0.25);
        let mut a = delivery(
            "ambient-id",
            UtteranceKind::Ambient,
            &pcm[FRAME_SAMPLES..2 * FRAME_SAMPLES],
        );
        a.continues_segment = true;
        log.observe(&a, &pcm, false);
        let mut c = delivery("parent-id", UtteranceKind::Command, &pcm[..FRAME_SAMPLES]);
        c.parakeet_shadow_text = "not exported".into();
        c.leading_speech_cut = true;
        log.observe(&c, &pcm, false);
        let mut f = delivery(
            "child-id",
            UtteranceKind::FollowUp,
            &pcm[2 * FRAME_SAMPLES..],
        );
        f.follow_up_of = c.utterance_id;
        log.seal(&health(3));
        log.observe(&f, &pcm, true);
        let report = finish(log);
        let clips = report["clips"].as_array().unwrap();
        assert_eq!(
            clips[0],
            json!({
                "kind":2,"ordinal":0,"has_parent":false,"parent":null,
                "after_snapshot":false,"start":FRAME_SAMPLES,"end":2*FRAME_SAMPLES,
                "samples":FRAME_SAMPLES,"pcm_sha256":sha(&a.pcm_f32le),"clipped_samples":2,
                "continues_segment":true,"leading_speech_cut":false,"ambiguous_source":false,
                "uncontested_wake":false,"interrupted":null,"capped":null,
            })
        );
        assert_eq!(clips[1]["leading_speech_cut"], true);
        assert_eq!(clips[2]["has_parent"], true);
        assert_eq!(clips[2]["parent"], 1);
        assert_eq!(clips[2]["after_snapshot"], true);
        for marker in ["-id", "not exported", "pcm_f32le", "shadow", "captured_at"] {
            assert!(!report.to_string().contains(marker));
        }
    }

    #[test]
    fn observed_empty_requires_zero_publications_and_no_stream_loss() {
        let mut log = Capture::default();
        log.seal(&health(0));
        assert_eq!(finish(log)["clips"], json!([]));
        let mut truncated = Capture::default();
        truncated.seal(&health(1));
        assert!(catch_unwind(|| finish(truncated)).is_err());
        let missed = health(0).replace("utterances_lagged=0", "utterances_lagged=1");
        assert!(catch_unwind(|| Capture::default().seal(&missed)).is_err());
    }
}
