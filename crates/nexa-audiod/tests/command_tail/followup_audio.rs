//! OF6. Fresh native room, UDS, completion receipt and Silero for each
//! synthetic continuation. The only programmed wake belongs to the primer.
use super::*;
use nexa_audiod::dsp::frame_rms;
use nexa_audiod::hw::onnx::{Silero, init_cpu};
use ring::digest::{SHA256, digest};
use serde::Deserialize;
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::time::{Instant, sleep_until};

const MANIFEST: &str = "c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da";
const SILERO: &str = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3";
const ORT: &str = "12e097b0705253189cd2cde73a091febefb7348edcfe606cd54aec010a4bab2b";
const PERIOD: Duration = Duration::from_millis(80);
const PRIMER: usize = 14;
const WARM: usize = 24 + 3;
const BEFORE: u64 = (PRIMER + WARM) as u64;

fn sha(bytes: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for byte in digest(&SHA256, bytes).as_ref() {
        write!(hex, "{byte:02x}").unwrap();
    }
    hex
}

fn read(path: &Path, cap: usize, pin: &str) -> Vec<u8> {
    assert!(path.is_absolute() && path.canonicalize().unwrap() == path);
    let file = File::open(path).unwrap();
    let meta = file.metadata().unwrap();
    assert!(meta.is_file() && meta.nlink() == 1 && meta.len() <= cap as u64);
    let mut bytes = Vec::new();
    file.take(cap as u64 + 1).read_to_end(&mut bytes).unwrap();
    assert!(bytes.len() == meta.len() as usize && sha(&bytes) == pin);
    bytes
}

#[derive(Deserialize)]
struct Case {
    id: String,
    sha256: String,
    samples: usize,
    onset: usize,
    end: usize,
}

impl Case {
    fn load(&self, bank: &Path) -> Arc<[f32]> {
        assert!(self.onset == 30 * FRAME_SAMPLES && self.end > self.onset);
        assert!(self.samples >= self.end + 66 * FRAME_SAMPLES);
        assert!(self.samples.is_multiple_of(FRAME_SAMPLES) && self.samples < 512_000);
        let data = read(
            &bank.join(format!("{}.wav", self.id)),
            1 << 20,
            &self.sha256,
        );
        let mut source = hound::WavReader::new(std::io::Cursor::new(data)).unwrap();
        let spec = source.spec();
        assert_eq!(spec.sample_format, hound::SampleFormat::Int);
        assert_eq!(
            (spec.channels, spec.sample_rate, spec.bits_per_sample),
            (1, 16_000, 16)
        );
        let pcm: Arc<[f32]> = source
            .samples::<i16>()
            .map(|s| f32::from(s.unwrap()) / 32768.0)
            .collect();
        assert_eq!(pcm.len(), self.samples);
        pcm
    }
}

fn wall_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as u64
}

struct FirstOnly(bool);

impl WakeEngine for FirstOnly {
    fn wake_score(&mut self, _: &[f32]) -> Result<f32, AudioError> {
        Ok(if std::mem::take(&mut self.0) {
            0.9
        } else {
            0.0
        })
    }
}

#[derive(Default)]
struct Trace(Mutex<Vec<f32>>);

struct NativeVad {
    frame: usize,
    engine: Silero,
    trace: Arc<Trace>,
    pcm: Arc<[f32]>,
    start: usize,
}

impl VadEngine for NativeVad {
    fn reset(&mut self) {
        assert_eq!(self.frame, 0, "unexpected model restart");
        self.engine.reset();
    }

    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let n = self.frame;
        self.frame += 1;
        if n < PRIMER {
            return Detector.speech_probability(samples);
        }
        if let Some(i) = n.checked_sub(PRIMER + WARM) {
            // Check the actual frame reaching Silero after AEC masking.
            let a = self.start + i * FRAME_SAMPLES;
            assert!(samples == &self.pcm[a..a + FRAME_SAMPLES], "changed input");
        }
        let p = self.engine.speech_probability(samples)?;
        assert!((0.0..=1.0).contains(&p));
        self.trace.0.lock().unwrap().push(p);
        Ok(p)
    }
}

async fn prime(vad: NativeVad) -> (Lab, Turn) {
    let mut lab = lab_with_zones(
        true,
        [ZoneState {
            zone_id: "zone_living".into(),
            room_id: "living".into(),
            ma1260_zone: 1,
            ..Default::default()
        }],
    )
    .await;
    let (tx, rx) = mpsc::channel(8);
    let (stop, shutdown) = watch::channel(false);
    let worker = tokio::spawn(
        RoomPipeline::new(&room("living"), Source(rx), vad, FirstOnly(true), 0.4).run(
            lab.service.clone(),
            Arc::new(SharedShadow::new(DisabledShadow)),
            shutdown,
        ),
    );
    cue(&tx).await;
    let command = lab.events.message().await.unwrap().unwrap();
    assert_eq!(command.kind(), UtteranceKind::Command);
    assert_eq!(command.room_id, "living");
    assert!(command.uncontested_wake && !command.ambiguous_source);
    assert!(command.follow_up_of.is_empty() && !command.utterance_id.is_empty());
    assert_eq!(command.capture_epoch, 0);
    room_tone(&tx, 24).await;
    assert_eq!(
        inspect(lab.client.clone(), query(&command)).await,
        State::Quiet
    );
    (
        lab,
        Turn {
            command,
            tx,
            stop,
            worker,
        },
    )
}

async fn reply(lab: &mut Lab, tx: &mpsc::Sender<Input>) -> (Instant, u64) {
    let mut client = lab.client.clone();
    let (send, packets) = mpsc::channel(2);
    let produce = async {
        let mut tone = PlayAudioChunk {
            playback_id: "of6".into(),
            zone_id: "zone_living".into(),
            barge_in_token: "of6".into(),
            sample_rate: 24_000,
            pcm_f32le: (0..1920)
                .flat_map(|i| (if i % 12 < 6 { 0.05_f32 } else { -0.05 }).to_le_bytes())
                .collect(),
            ..Default::default()
        };
        send.send(tone.clone()).await.unwrap();
        loop {
            let zones = lab.client.get_zones(Empty {}).await.unwrap().into_inner();
            if zones
                .zones
                .iter()
                .any(|z| z.speaking && z.room_id == "living")
            {
                break;
            }
            tokio::task::yield_now().await;
        }
        room_tone(tx, 3).await;
        lab.processed("living", BEFORE).await;
        tone.is_final = true;
        send.send(tone).await.unwrap();
        drop(send);
    };
    let (result, ()) = tokio::join!(
        client.play_audio_stream(ReceiverStream::new(packets)),
        produce
    );
    let completed = (Instant::now(), wall_ms());
    let receipt = result.unwrap().into_inner();
    assert!(receipt.completed && !receipt.interrupted_by_barge_in && receipt.playback_id == "of6");
    completed
}

fn bounds(pcm: &[f32], start: usize, bytes: &[u8]) -> (usize, usize) {
    assert!(!bytes.is_empty() && bytes.len().is_multiple_of(4 * FRAME_SAMPLES));
    let len = bytes.len() / 4;
    assert!(len <= pcm.len() && start <= pcm.len() - len);
    let mut matches = (start..=pcm.len() - len)
        .step_by(FRAME_SAMPLES)
        .filter(|&a| {
            pcm[a..a + len]
                .iter()
                .zip(bytes.as_chunks::<4>().0)
                .all(|(x, word)| x.to_le_bytes() == *word)
        });
    let a = matches.next().unwrap();
    assert!(matches.next().is_none(), "nonunique synthetic interval");
    (a, a + len)
}

struct Delivery {
    follow: AudioUtterance,
    tail: State,
    received: u64,
    resolved: u64,
    elapsed: Duration,
}

impl Delivery {
    fn clip(self, parent: &AudioUtterance, pcm: &[f32], origin: usize, completed: u64) -> Value {
        let u = self.follow;
        assert_eq!(u.kind(), UtteranceKind::FollowUp);
        assert!(u.room_id == parent.room_id && u.capture_epoch == parent.capture_epoch);
        assert!(!u.utterance_id.is_empty() && u.utterance_id != parent.utterance_id);
        assert_eq!(u.follow_up_of, parent.utterance_id);
        assert_eq!(u.sample_rate, 16_000);
        assert_eq!(u.wake_score.to_bits(), 0);
        assert!(!u.uncontested_wake && !u.ambiguous_source && !u.continues_segment);
        assert!(u.parakeet_shadow_text.is_empty() && u.parakeet_latency_ms == 0);
        assert!((0.0..=1.0).contains(&u.speech_ratio));
        let (start, end) = bounds(pcm, origin, &u.pcm_f32le);
        assert_eq!(u.rms.to_bits(), frame_rms(&pcm[start..end]).to_bits());
        let tail = match self.tail {
            State::Quiet => "quiet",
            State::Continued => "continued",
            State::Unspecified => "unknown",
        };
        let captured = u.captured_at_unix_ms;
        let bound = u.audio_start_bound_unix_ms;
        assert!((completed..=self.received).contains(&captured));
        assert!(bound <= captured && self.received <= self.resolved);
        json!({
            "start":start,"end":end,"pcm":sha(&u.pcm_f32le),
            "kind":u.kind,"room":u.room_id,"epoch":u.capture_epoch,"parent_match":true,
            "score":u.wake_score,"solo":u.uncontested_wake,"ambiguous_source":u.ambiguous_source,
            "continues_segment":u.continues_segment,"leading_speech_cut":u.leading_speech_cut,
            "rms_bits":u.rms.to_bits(),"speech_ratio_bits":u.speech_ratio.to_bits(),
            "tail":tail,"received_ms":self.received-completed,"resolved_ms":self.resolved-completed,
            "monotonic_resolved_ms":self.elapsed.as_millis(),"captured_ms":captured-completed,
            "bound_ms":(bound!=0).then(|| i128::from(bound)-i128::from(completed)),
        })
    }
}

async fn receive(lab: &mut Lab, start: Instant, finish: Instant) -> Option<Delivery> {
    let follow = tokio::time::timeout_at(finish, lab.events.message())
        .await
        .ok()?
        .unwrap()
        .unwrap();
    let received = wall_ms();
    let tail = inspect(lab.client.clone(), query(&follow)).await;
    Some(Delivery {
        follow,
        tail,
        received,
        resolved: wall_ms(),
        elapsed: start.elapsed(),
    })
}

async fn close(lab: &mut Lab, turn: Turn, count: u64, delivered: bool) {
    lab.processed("living", count).await;
    let status = lab
        .client
        .get_microphones(Empty {})
        .await
        .unwrap()
        .into_inner();
    let mic = status
        .microphones
        .iter()
        .find(|m| m.room_id == "living")
        .unwrap();
    assert_eq!((mic.frames_captured, mic.recoveries), (count, 0));
    let wake = mic.wake.as_ref().unwrap();
    assert_eq!(
        (wake.detected, wake.selected, wake.published, wake.dropped),
        (1, 1, 1, 0)
    );
    turn.stop().await;
    // Timeout alone is never evidence of a missing utterance.
    let health = lab.client.get_health(Empty {}).await.unwrap().into_inner();
    let publications = if delivered {
        "utterances_published=2"
    } else {
        "utterances_published=1"
    };
    for item in [
        publications,
        "utterances_lagged=0",
        "utterances_dropped=0",
        "playbacks_failed=0",
    ] {
        assert!(health.detail.split("; ").any(|x| x == item), "{item}");
    }
}

async fn trial(case: &Case, pcm: Arc<[f32]>, model: &Path, paced: bool, gap: usize) -> Value {
    let origin = case.onset - gap * FRAME_SAMPLES;
    let trace = Arc::new(Trace::default());
    let (mut lab, turn) = prime(NativeVad {
        frame: 0,
        engine: Silero::open(model).unwrap(),
        trace: trace.clone(),
        pcm: pcm.clone(),
        start: origin,
    })
    .await;
    let (start, completed) = reply(&mut lab, &turn.tx).await;
    if !paced {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    let (frames, leftover) = pcm[origin..].as_chunks::<FRAME_SAMPLES>();
    assert!(leftover.is_empty());
    let push = |i: usize| {
        let tx = &turn.tx;
        async move {
            let deadline = start + PERIOD * (i as u32 + 1);
            if paced {
                sleep_until(deadline).await;
            }
            tx.send(Input::Pcm(Box::new(frames[i]))).await.unwrap();
            Instant::now().saturating_duration_since(deadline)
        }
    };
    let mut worst = push(0).await.max(push(1).await);
    lab.processed("living", BEFORE + 2).await;
    let send = async {
        for i in 2..frames.len() {
            worst = worst.max(push(i).await);
        }
    };
    let finish = start
        + Duration::from_millis(900)
        + if paced {
            PERIOD * frames.len() as u32
        } else {
            Duration::ZERO
        };
    let ((), delivered) = tokio::join!(send, receive(&mut lab, start, finish));
    assert!(!paced || worst < PERIOD, "missed an 80 ms deadline");
    let clip = delivered.map(|d| d.clip(&turn.command, &pcm, origin, completed));
    // frames_captured advances just before inference. Fence the last
    // native call before retiring this room, even on a missing delivery.
    let fence = timeout(Duration::from_secs(2), async {
        while trace.0.lock().unwrap().len() < WARM + frames.len() {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(fence.is_ok(), "last native VAD frame missing");
    close(&mut lab, turn, BEFORE + frames.len() as u64, clip.is_some()).await;
    lab.stop().await;
    let vad = trace.0.lock().unwrap();
    assert_eq!(vad.len(), WARM + frames.len());
    let pin = sha(&vad.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
    json!({
        "schema":"nexa.of6.v1","id":case.id,"sha256":case.sha256,"paced":paced,
        "gap_ms":gap*80,"origin":origin,"frames":frames.len(),"vad_sha256":pin,
        "first_vad":vad[WARM..].iter().position(|p| *p>=0.5),
        "worst_lag_us":paced.then_some(worst.as_micros()),"clip":clip,
    })
}

#[test]
fn of6_origin_matches_only_complete_pcm_frames() {
    let pcm = [0.012_f32, -0.031, 0.012, -0.013]
        .into_iter()
        .flat_map(|x| std::iter::repeat_n(x, FRAME_SAMPLES))
        .collect::<Vec<_>>();
    let bytes = pcm[FRAME_SAMPLES * 2..]
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect::<Vec<_>>();
    assert_eq!(
        bounds(&pcm, FRAME_SAMPLES, &bytes),
        (FRAME_SAMPLES * 2, pcm.len())
    );
    assert!(std::panic::catch_unwind(|| bounds(&pcm, 0, &bytes[..4 * FRAME_SAMPLES])).is_err());
    assert!(std::panic::catch_unwind(|| bounds(&pcm, 0, &bytes[4..])).is_err());
}

#[tokio::test]
#[ignore = "OF6 requires the sealed tune bank and native CPU Silero on Linux"]
async fn synthetic_followup_audio() {
    let path = |name| PathBuf::from(std::env::var_os(name).unwrap());
    let root = path("NEXA_OF6_ROOT");
    assert!(root.is_absolute() && root.is_dir() && root.canonicalize().unwrap() == root);
    assert!(!root.ancestors().any(|p| p.join(".git").exists()));
    let out = path("NEXA_OF6_OUT");
    assert_eq!(out.parent(), Some(root.as_path()));
    assert!(
        out.file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("of6-native-")
    );
    assert!(out.extension().is_some_and(|ext| ext == "jsonl") && !out.try_exists().unwrap());
    let bank = root.join("tune");
    let manifest = bank.join("manifest.jsonl");
    let model = root.join("assets/models/vad/silero_vad.onnx");
    let ort = path("ORT_DYLIB_PATH");
    assert_eq!(ort, root.join("assets/lib/libonnxruntime.so"));
    let check = || {
        read(&ort, 64 << 20, ORT);
        read(&model, 16 << 20, SILERO);
        read(&manifest, 1 << 20, MANIFEST)
    };
    let bytes = check();
    let cases: Vec<Case> = bytes
        .strip_suffix(b"\n")
        .unwrap()
        .split(|&x| x == b'\n')
        .map(|line| serde_json::from_slice(line).unwrap())
        .collect();
    assert_eq!(cases.len(), 348);
    init_cpu().unwrap();
    let mut results = Vec::new();
    let mut count = 0;
    let mut delivered = 0;
    for voice in 0..3 {
        for item in [0, 1, 18, 56] {
            let case = &cases[(58 * voice + item) * 2];
            assert_eq!(case.id, format!("tune-{voice}-{item:03}-0"));
            let pcm = case.load(&bank);
            let mut traces = Vec::new();
            for paced in [false, true] {
                for (i, gap) in [2, 7, 14].into_iter().enumerate() {
                    let row = timeout(
                        Duration::from_secs(20),
                        trial(case, pcm.clone(), &model, paced, gap),
                    )
                    .await
                    .unwrap();
                    if !paced {
                        traces.push(row["vad_sha256"].clone());
                    } else {
                        assert_eq!(traces[i], row["vad_sha256"]);
                    }
                    count += 1;
                    delivered += usize::from(!row["clip"].is_null());
                    serde_json::to_writer(&mut results, &row).unwrap();
                    results.push(b'\n');
                }
            }
            assert!(case.load(&bank) == pcm);
        }
    }
    assert_eq!(count, 72);
    assert!(check() == bytes);
    let mut file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .mode(0o600)
        .open(&out)
        .unwrap();
    file.write_all(&results).unwrap();
    file.sync_all().unwrap();
    let pin = sha(&results);
    read(&out, 1 << 20, &pin);
    println!("OF6 rows={count} delivered={delivered} sha256={pin}");
    assert!(delivered > 0, "no follow-up reached the reader");
}
