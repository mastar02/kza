//! Opt-in snapshots for frozen synthetic WAVs. Only inference values are
//! replayed. RoomPipeline still owns the PCM, policy, endpoint and verifier.

use std::collections::VecDeque;
use std::env;
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use nexa_audiod::dsp::{FRAME_SAMPLES, SAMPLE_RATE};
use nexa_audiod::traits::AudioError;
use nexa_proto::v1::{AudioUtterance, UtteranceKind};
use ring::digest::{Context, SHA256, digest};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    LabProbeRearm, RawWake,
    live_screen::{Audit, Trial},
};

const FORMAT: &str = "nexa-synthetic-inference-v1";
// The ordinary cache accepts arbitrary heads. The subordinate and guard
// trials also bind the reference head beyond checking the inference key.
const PRIMARY_HEAD: &str = "9d72210e285f2b6b940b7ebd686154552fa02d70d8084b72289674d5421fac11";
const P12_HEAD: &str = "9085e274c6232e4c0467ff44ed3675bd0319f0cb3460a482388ab2048d2e2184";
const PAIRS: (&str, usize) = (
    "5930dbdbfdc5f50a59f46c4714118ee02ec8456f81a00785e71203ab90fa0dfb",
    360,
);
const PAIRS_CACHE: &str = "5993dd541b13ab696db18cf366fa00f1ccc54da513bf1bc412b5fdf6af87217c";
pub(super) const ADDRESSED: (&str, usize) = (
    "44f21b682cc3f2bfa4d59a0a6354276092737caab9b622905e32c32f369e5dcf",
    1152,
);
const BANKS: [(&str, usize); 12] = [
    (
        "c315012268bfa3b014e7b42d47a7cb5fdcb8eb1d76ed1c1765dd8e04694778da",
        348,
    ),
    (
        "c1b3df9278ca225cbcd10097857fd03c091d2142f2427bb300ac518f861dbf07",
        576,
    ),
    (
        "ad400c763e6d2f5cc6a01317599c561d5547d952b5348172f25b8420a6cc3140",
        280,
    ),
    // 72 deterministic two-utterance sequences at five fixed gaps.
    PAIRS,
    // DIRECT_WISHES: 54 scripts at two distances, three tune and two holdout voices.
    (
        "d15ba06cf156fee273c43eb75182a1f4b5992ab2e140d52f1c346685a83ed754",
        324,
    ),
    (
        "575ec6381461016276334a5b38f95824b03e26d91daa281262de62e6fa94169d",
        216,
    ),
    // QC1: 24 request/control pairs, three synthetic voices, two distances.
    (
        "9d7a376bf9e82b86b55bd4c3fd0dfa3c9a8e245e7b48fdea71b88ad1b0ef952a",
        288,
    ),
    // EA3: 12 request/control pairs, four voices, four pauses, two profiles.
    (
        "7584e56358d37552ebdb1ffc8212f70cf1c4f8d0e87bd4ae3c553edb6c314d3b",
        768,
    ),
    // KS1: 12 request/control pairs, three Kokoro voices, three profiles.
    (
        "d51c69dcbe5fbbdbca023f19138f5a107e5f8d313c481c5828584af5dc286ee9",
        216,
    ),
    // LQ1: 12 paired requests/controls, four voices, three profiles.
    (
        "e22f12572b7aa76038f8fd2f869775a59bac76b396d27c0502c62994899bc85b",
        288,
    ),
    // MA1: 20 request/control pairs, four local voices, four profiles.
    (
        "657dc9b9ef2a62dfc8d090669558528c0953ca038d9953c8db49813754277e2b",
        640,
    ),
    // BA15: 72 paired scripts, four voices and four acoustic profiles.
    ADDRESSED,
];
// Pre-registered caches. A stored probe is fine, a requested one is not.
const GUARD_CACHES: [(&str, &str); 3] = [
    (
        BANKS[0].0,
        "bf04c1b58835283fb2e5898f8bc898c0ccdd9272b1a77201f1fec11ed5126246",
    ),
    (
        BANKS[1].0,
        "dc7d95751a90c2ec4ee28b3bcbff9c751c9d19cb7e176b9dd4019f89a15d5dde",
    ),
    (
        BANKS[2].0,
        "567af3f06d781237a154c8f6a3d89c8718750ca1711eb3655fa6dffa7cff55ae",
    ),
];

fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        write!(out, "{b:02x}").unwrap();
    }
    out
}

fn sha(data: &[u8]) -> String {
    hex(digest(&SHA256, data).as_ref())
}

fn external(path: &Path) {
    assert!(
        path.is_absolute() && !path.ancestors().any(|p| p.join(".git").exists()),
        "cache mode needs absolute paths outside Git"
    );
}

fn input(path: &Path) -> Vec<u8> {
    external(path);
    external(&path.canonicalize().unwrap());
    assert!(path.is_file(), "missing inference asset");
    fs::read(path).unwrap()
}

fn output(path: &Path) {
    let parent = path.parent().unwrap();
    external(parent);
    assert_eq!(
        parent
            .canonicalize()
            .unwrap_or_else(|error| panic!("cannot resolve cache output directory: {error}")),
        parent,
        "use a canonical directory for cache output"
    );
    match path.symlink_metadata() {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => (),
        Err(error) => panic!("cannot inspect cache output: {error}"),
        Ok(_) => panic!("cache output already exists"),
    }
}

fn read_cache(path: &Path) -> Vec<u8> {
    external(path);
    let metadata = path
        .symlink_metadata()
        .unwrap_or_else(|error| panic!("cannot inspect cache input: {error}"));
    assert!(
        metadata.is_file() && metadata.len() <= 128 * 1024 * 1024,
        "invalid cache file"
    );
    input(path)
}

fn publish(path: &Path, bytes: &[u8]) {
    let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap()).unwrap();
    tmp.write_all(bytes).unwrap();
    tmp.as_file().sync_all().unwrap();
    tmp.persist_noclobber(path).unwrap();
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Key {
    format: String,
    manifest: String,
    adapter: [String; 3],
    ort: String,
    arch: String,
    rate: u32,
    frame: usize,
    vad: String,
    primary: [String; 3],
    bank: bool,
    probe: Option<[String; 3]>,
}

impl Key {
    fn subordinate_heads(&self) -> bool {
        self.bank
            && self.primary[0] == PRIMARY_HEAD
            && self
                .probe
                .as_ref()
                .is_some_and(|p| p[0] == P12_HEAD && p[1..] == self.primary[1..])
    }

    fn verify(&self, request: &Self) {
        // A policy may omit a recorded input, never invent a missing one.
        let mut available = self.clone();
        available.bank &= request.bank;
        if request.probe.is_none() {
            available.probe = None;
        }
        assert!(
            available == *request,
            "incompatible inference key or missing engine"
        );
    }
}

struct Assets {
    manifest: PathBuf,
    ort: PathBuf,
    vad: PathBuf,
    primary: PathBuf,
    bank: bool,
    probe: Option<PathBuf>,
}

impl Assets {
    fn key(&self) -> Key {
        let head = |path: &Path| {
            [
                sha(&input(path)),
                sha(&input(&path.with_file_name("melspectrogram.onnx"))),
                sha(&input(&path.with_file_name("embedding_model.onnx"))),
            ]
        };
        Key {
            format: FORMAT.into(),
            manifest: sha(&input(&self.manifest)),
            adapter: [
                sha(include_bytes!("../../src/hw/onnx/mod.rs")),
                sha(include_bytes!("../../src/hw/onnx/wake.rs")),
                sha(include_bytes!("../../src/wake_bank.rs")),
            ],
            ort: sha(&input(&self.ort)),
            arch: env::consts::ARCH.into(),
            rate: SAMPLE_RATE,
            frame: FRAME_SAMPLES,
            vad: sha(&input(&self.vad)),
            primary: head(&self.primary),
            bank: self.bank,
            probe: self.probe.as_deref().map(head),
        }
    }
}

#[derive(Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
struct Signal {
    id: String,
    wav: String,
    pcm: String,
    frames: Vec<String>,
}

impl Signal {
    fn new(id: String, wav: String, pcm: &[f32]) -> Self {
        assert!(
            !pcm.is_empty() && pcm.len().is_multiple_of(FRAME_SAMPLES),
            "partial PCM"
        );
        let mut hash = Context::new(&SHA256);
        let mut bytes = [0u8; FRAME_SAMPLES * 4];
        let mut frames = Vec::with_capacity(pcm.len() / FRAME_SAMPLES);
        for frame in pcm.as_chunks::<FRAME_SAMPLES>().0.iter() {
            for (out, sample) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(frame) {
                out.copy_from_slice(&sample.to_le_bytes());
            }
            hash.update(&bytes);
            frames.push(sha(&bytes));
        }
        Self {
            id,
            wav,
            pcm: hex(hash.finish().as_ref()),
            frames,
        }
    }
}

// Preserve the exact IEEE-754 values (including near a decision boundary).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Scores {
    vad: u32,
    primary: u32,
    bank: Option<u32>,
    probe: Option<u32>,
    native_wake_ms: u32,
}

impl Scores {
    fn verify(&self, bank: bool, probe: bool) {
        assert!(
            self.bank.is_some() == bank && self.probe.is_some() == probe,
            "missing or extra secondary score"
        );
        for value in [Some(self.vad), Some(self.primary), self.bank, self.probe]
            .into_iter()
            .flatten()
        {
            assert!(
                (0.0..=1.0).contains(&f32::from_bits(value)),
                "invalid probability"
            );
        }
        let ms = f32::from_bits(self.native_wake_ms);
        assert!(ms.is_finite() && ms >= 0.0, "invalid native timing");
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wave {
    signal: Signal,
    scores: Vec<Scores>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Bank {
    key: Key,
    waves: VecDeque<Wave>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Archive {
    sha256: String,
    bank: Bank,
}

impl Archive {
    fn encode(bank: Bank) -> Vec<u8> {
        let sha256 = sha(&serde_json::to_vec(&bank).unwrap());
        serde_json::to_vec(&Self { sha256, bank }).unwrap()
    }

    fn decode(bytes: &[u8], key: &Key, count: usize) -> Bank {
        let Self { sha256, bank } =
            serde_json::from_slice(bytes).unwrap_or_else(|_| panic!("invalid cache encoding"));
        assert_eq!(
            sha256,
            sha(&serde_json::to_vec(&bank).unwrap()),
            "cache integrity failure"
        );
        bank.key.verify(key);
        assert_eq!(bank.waves.len(), count, "incomplete bank");
        for wave in &bank.waves {
            assert!(
                !wave.scores.is_empty() && wave.scores.len() == wave.signal.frames.len(),
                "incomplete frame scores"
            );
            for scores in &wave.scores {
                scores.verify(bank.key.bank, bank.key.probe.is_some());
            }
        }
        bank
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Phase {
    Start,
    ResetWake,
    Vad,
    Wake(u32),
}

struct Stream {
    meter: Option<late_tick::Meter>,
    pcm: Arc<[f32]>,
    wave: Wave,
    index: usize,
    phase: Phase,
    replay: bool,
    bank: bool,
    probe: bool,
    started: Instant,
    lookup_ms: f64,
}

impl Stream {
    fn check_samples(&self, samples: &[f32]) {
        let offset = self.index * FRAME_SAMPLES;
        assert!(
            samples.len() == FRAME_SAMPLES
                && offset + FRAME_SAMPLES <= self.pcm.len()
                && self.pcm[offset..offset + FRAME_SAMPLES]
                    .iter()
                    .zip(samples)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
            "model input mismatch at frame {}",
            self.index
        );
    }
}

#[derive(Clone)]
pub(super) struct Cursor(Arc<Mutex<Stream>>);

impl Cursor {
    fn begin(signal: Signal, pcm: Arc<[f32]>, loaded: Option<Wave>, key: &Key) -> Self {
        let replay = loaded.is_some();
        let wave = match loaded {
            Some(wave) => {
                assert!(
                    wave.signal == signal,
                    "different case, PCM or frame sequence"
                );
                wave
            }
            None => Wave {
                signal,
                scores: Vec::new(),
            },
        };
        Self(Arc::new(Mutex::new(Stream {
            meter: None,
            pcm,
            wave,
            index: 0,
            phase: Phase::Start,
            replay,
            bank: key.bank,
            probe: key.probe.is_some(),
            started: Instant::now(),
            lookup_ms: 0.,
        })))
    }

    pub(super) fn reset_vad(&self) {
        let mut stream = self.0.lock().unwrap();
        assert_eq!(stream.phase, Phase::Start, "unexpected model reset");
        stream.phase = Phase::ResetWake;
    }

    pub(super) fn reset_wake(&self) {
        let mut stream = self.0.lock().unwrap();
        assert_eq!(stream.phase, Phase::ResetWake, "unexpected wake reset");
        stream.phase = Phase::Vad;
    }

    pub(super) fn vad(
        &self,
        samples: &[f32],
        infer: impl FnOnce() -> Result<f32, AudioError>,
    ) -> Result<f32, AudioError> {
        let tick = Instant::now();
        let mut s = self.0.lock().unwrap();
        assert_eq!(s.phase, Phase::Vad, "unexpected VAD call");
        s.check_samples(samples);
        let value = if s.replay {
            f32::from_bits(s.wave.scores[s.index].vad)
        } else {
            infer()?
        };
        assert!((0.0..=1.0).contains(&value), "invalid VAD");
        s.phase = Phase::Wake(value.to_bits());
        if s.replay {
            s.lookup_ms += tick.elapsed().as_secs_f64() * 1000.;
        }
        Ok(value)
    }

    pub(super) fn wake(
        &self,
        samples: &[f32],
        infer: impl FnOnce() -> Result<RawWake, AudioError>,
    ) -> Result<RawWake, AudioError> {
        let tick = Instant::now();
        let mut s = self.0.lock().unwrap();
        let Phase::Wake(vad) = s.phase else {
            panic!("unexpected wake call")
        };
        s.check_samples(samples);
        let value = if s.replay {
            let row = s.wave.scores[s.index];
            RawWake {
                primary: f32::from_bits(row.primary),
                bank: row.bank.filter(|_| s.bank).map(f32::from_bits),
                probe: row.probe.filter(|_| s.probe).map(f32::from_bits),
                native_ms: f32::from_bits(row.native_wake_ms),
            }
        } else {
            let raw = infer()?;
            let row = Scores {
                vad,
                primary: raw.primary.to_bits(),
                bank: raw.bank.map(f32::to_bits),
                probe: raw.probe.map(f32::to_bits),
                native_wake_ms: raw.native_ms.to_bits(),
            };
            row.verify(s.bank, s.probe);
            s.wave.scores.push(row);
            raw
        };
        s.index += 1;
        s.phase = Phase::Vad;
        if s.replay {
            s.lookup_ms += tick.elapsed().as_secs_f64() * 1000.;
        }
        Ok(value)
    }

    fn finish(self) -> (Wave, f64, f64) {
        let s = Arc::try_unwrap(self.0)
            .unwrap_or_else(|_| panic!("inference worker still holds a cursor"))
            .into_inner()
            .unwrap();
        assert!(
            s.meter.is_none()
                && s.phase == Phase::Vad
                && s.index == s.wave.signal.frames.len()
                && s.index == s.wave.scores.len(),
            "incomplete inference sequence"
        );
        (
            s.wave,
            s.started.elapsed().as_secs_f64() * 1000.,
            s.lookup_ms,
        )
    }
}

// A diagnostic of what this synthetic subscriber actually received. No
// UUID, transcription or PCM leaves the in-memory join for a single WAV.
#[derive(Default)]
pub(super) struct Follows {
    parents: Vec<Option<String>>,
    late_normal: usize,
    rows: Vec<Value>,
    missing_parent: usize,
    ambiguous: usize,
    unmatched: usize,
}

impl Follows {
    pub(super) fn observe(&mut self, u: &AudioUtterance, pcm: &[f32], late: bool) {
        // This test constructs one room and the initial epoch on every wave.
        assert_eq!(u.room_id, super::room().room_id);
        assert_eq!(u.capture_epoch, 0);
        if u.kind() != UtteranceKind::FollowUp {
            assert!(matches!(
                u.kind(),
                UtteranceKind::Command | UtteranceKind::MultiRateWake
            ));
            if late {
                self.late_normal += 1;
            } else {
                assert!(!u.utterance_id.is_empty());
                self.parents
                    .push((u.kind() == UtteranceKind::Command).then(|| u.utterance_id.clone()));
            }
            return;
        }
        let mut parents = self
            .parents
            .iter()
            .enumerate()
            .filter_map(|(i, id)| (id.as_ref() == Some(&u.follow_up_of)).then_some(i));
        let parent = parents.next();
        assert!(parents.next().is_none(), "ambiguous synthetic parent");
        self.missing_parent += usize::from(parent.is_none());
        let (clip, rest) = u.pcm_f32le.as_chunks::<4>();
        let samples = clip.len();
        assert_eq!(u.sample_rate, SAMPLE_RATE);
        assert!(rest.is_empty() && samples > 0 && samples.is_multiple_of(FRAME_SAMPLES));
        let mut matches = 0_usize;
        let mut start = None;
        for i in (0..pcm.len()).step_by(FRAME_SAMPLES) {
            if i + samples <= pcm.len()
                && pcm[i..i + samples]
                    .iter()
                    .map(|v| v.to_le_bytes())
                    .eq(clip.iter().copied())
            {
                matches += 1;
                start = (matches == 1).then_some(i);
            }
        }
        self.ambiguous += usize::from(matches > 1);
        self.unmatched += usize::from(matches == 0);
        let before = self.parents.len() + self.late_normal;
        self.rows.push(json!({
            "ordinal": before + self.rows.len(), "normal_before":before, "parent":parent,
            "after_snapshot":late, "leading_speech_cut":u.leading_speech_cut,
            "samples":samples, "duration_ms":samples * 1000 / SAMPLE_RATE as usize,
            "pcm_sha256":sha(&u.pcm_f32le), "matches":matches, "start":start,
            "end":start.map(|offset| offset + samples),
        }));
    }

    fn finish(self, event: &Value) -> Value {
        assert_eq!(self.parents.len(), event["clips"].as_array().unwrap().len());
        json!({
            "id":event["id"], "sha256":event["sha256"],
            "normal":self.parents.len(), "late_normal":self.late_normal,
            "missing_parent":self.missing_parent, "ambiguous":self.ambiguous,
            "unmatched":self.unmatched, "followups":self.rows,
        })
    }
}

fn follow_report(value: Option<&std::ffi::OsStr>, replay: bool, bank: (&str, usize)) -> bool {
    let Some(flag) = value else { return false };
    assert!(
        flag == "1" && replay && bank == PAIRS,
        "follow report requires 1 and frozen read cache of the 360 pairs"
    );
    true
}

pub(super) struct Cache {
    guard_rejections: u8,
    cadence: Vec<Value>,
    follows: Option<Vec<Value>>,
    rearms: Option<Vec<Value>>,
    screen: Option<Audit>,
    path: PathBuf,
    report: PathBuf,
    assets: Assets,
    request: Key,
    data: Bank,
    loaded: Option<String>,
    count: usize,
    processed: usize,
    capture: Vec<u8>,
    wall_ms: f64,
    lookup_ms: f64,
    native_ms: f64,
    frames: usize,
}

fn require_rearm(flag: &std::ffi::OsStr, subordinate: bool, request: &Key, loaded: Option<&str>) {
    assert!(
        flag == "1"
            && subordinate
            && request.subordinate_heads()
            && loaded.is_some_and(|pin| {
                let source = (request.manifest.as_str(), pin);
                source == (PAIRS.0, PAIRS_CACHE) || GUARD_CACHES.contains(&source)
            }),
        "RA1 requires explicit 1, subordinate mode and a registered H90 read cache"
    );
}

fn rearm_event(id: &str, frames: usize, [armed, enqueued]: [Option<u64>; 2]) -> Value {
    let end = frames as u64;
    assert!(armed.is_none_or(|t| (27..=end).contains(&t)));
    assert!(
        enqueued
            .is_none_or(|t| t <= end && armed.is_some_and(|start| t.saturating_sub(start) > 24))
    );
    json!({"id": id, "armed": armed, "enqueued": enqueued})
}

fn report_rearm(report: &mut Value, cases: Vec<Value>) {
    assert_eq!(report["cases"], cases.len());
    assert_eq!(report["policy"]["probe_subordinate"], true);
    report["policy"]["probe_rearm"] = json!("ra1");
    report["probe_rearm_report"] = json!({
        "schema":"nexa-synthetic-rearm-v1","cases":cases
    });
}

fn guard_pressure(
    flag: &std::ffi::OsStr,
    key: &Key,
    loaded: Option<&str>,
    threshold: f32,
    settle_ms: u64,
    paced: bool,
) -> u8 {
    // GP1 binds the original adapter and its clocks. A distinct opt-in
    // replays the same probabilities with BA14's newer adapter and clocks.
    // Never let a bare GP1 flag, RA1 or a BA15 bank use that inventory.
    let Some(flag) = flag.to_str() else {
        panic!("invalid guard pressure flag");
    };
    let (inventory, count) = match flag.strip_prefix("ba14/") {
        Some(count) => (&SCREEN_CACHES, count),
        None => (&GUARD_CACHES, flag),
    };
    assert!(
        threshold == 0.40
            && settle_ms == 0
            && !paced
            && key.bank
            && key.primary[0] == PRIMARY_HEAD
            && key.probe.is_none()
            && loaded.is_some_and(|sha| inventory.contains(&(key.manifest.as_str(), sha))),
        "guard pressure requires a registered .40 read replay with reference heads and no probe"
    );
    match count {
        "0" => 0,
        "3" => 3,
        "9" => 9,
        _ => panic!("guard rejections must be exactly 0, 3 or 9"),
    }
}

fn policy(
    threshold: f32,
    settle_ms: u64,
    probe_delay_ms: u64,
    probe_min: Option<f32>,
    subordinate: bool,
    guard_rejections: u8,
) -> Value {
    let mut value = json!({
        "threshold":threshold, "settle_ms":settle_ms, "probe_min":probe_min,
        "probe_delay_ms":probe_delay_ms,
    });
    if subordinate {
        value["probe_subordinate"] = json!(true);
    }
    if guard_rejections != 0 {
        value["guard_rejections"] = json!(guard_rejections);
    }
    value
}

impl Cache {
    pub(super) fn configure_rearm(&mut self, flag: &std::ffi::OsStr, subordinate: bool) {
        assert!(self.screen.is_none());
        require_rearm(flag, subordinate, &self.request, self.loaded.as_deref());
        self.rearms = Some(Vec::with_capacity(self.count));
    }

    pub(super) fn configure_screen(&mut self, flag: &std::ffi::OsStr, subordinate: bool) {
        assert!(self.rearms.is_none() && self.follows.is_none() && self.screen.is_none());
        assert_eq!(self.processed, 0);
        require_screen(subordinate, &self.request, self.loaded.as_deref());
        self.screen = Some(Audit::new(flag));
    }

    pub(super) fn probe_trial(&self) -> Option<Trial> {
        self.rearms
            .as_ref()
            .map(|_| Trial::Rearm(Arc::default()))
            .or_else(|| self.screen.as_ref().map(Audit::start))
    }

    pub(super) fn configure_guard_pressure(
        &mut self,
        flag: &std::ffi::OsStr,
        threshold: f32,
        settle_ms: u64,
        paced: bool,
    ) -> u8 {
        self.guard_rejections = guard_pressure(
            flag,
            &self.request,
            self.loaded.as_deref(),
            threshold,
            settle_ms,
            paced,
        );
        self.guard_rejections
    }

    /// Digest of the same bytes that passed the decoder and adapter checks.
    pub(super) fn loaded_sha256(&self) -> Option<&str> {
        self.loaded.as_deref()
    }

    pub(super) fn paced_pairs_only(&self) -> bool {
        self.loaded.is_some()
            && self.follows.is_none()
            && (self.request.manifest.as_str(), self.count) == PAIRS
    }

    pub(super) fn require_subordinate_heads(&self) {
        assert!(
            self.request.subordinate_heads(),
            "subordinate probe requires the reference primary, rate bank and P12"
        );
    }

    pub(super) fn open(
        root: &Path,
        models: &Path,
        primary: &Path,
        bank: bool,
        probe: Option<&Path>,
        capture: &Path,
    ) -> Option<Self> {
        let requested = env::var_os("NEXA_LAB_FOLLOW_REPORT");
        let (path, replay) = match (
            env::var_os("NEXA_LAB_CACHE_WRITE"),
            env::var_os("NEXA_LAB_CACHE_READ"),
        ) {
            (None, None) => {
                assert!(requested.is_none(), "follow report requires a read cache");
                return None;
            }
            (Some(write), None) => (PathBuf::from(write), false),
            (None, Some(read)) => (PathBuf::from(read), true),
            _ => panic!("choose exactly one cache mode"),
        };
        let mut report = capture.as_os_str().to_os_string();
        report.push(".cache.json");
        let report = PathBuf::from(report);
        for dest in [path.as_path(), capture, report.as_path()] {
            assert!(
                !dest.starts_with(root) && !dest.starts_with(models),
                "cache outputs inside inputs"
            );
        }
        assert!(path != capture && path != report, "conflicting cache paths");
        output(capture);
        output(&report);
        if !replay {
            output(&path);
        }
        assert_eq!(
            probe.is_some(),
            env::var_os("NEXA_LAB_PROBE_MIN").is_some(),
            "incomplete P12 options"
        );
        let assets = Assets {
            manifest: root.join("manifest.jsonl"),
            ort: PathBuf::from(
                env::var_os("ORT_DYLIB_PATH")
                    .unwrap_or_else(|| panic!("cache requires ORT_DYLIB_PATH")),
            ),
            vad: models.join("vad/silero_vad.onnx"),
            primary: primary.to_path_buf(),
            bank,
            probe: probe.map(PathBuf::from),
        };
        let request = assets.key();
        let &(_, count) = BANKS
            .iter()
            .find(|(hash, _)| *hash == request.manifest)
            .unwrap_or_else(|| panic!("unknown synthetic bank"));
        let follows =
            follow_report(requested.as_deref(), replay, (&request.manifest, count)).then(Vec::new);
        let (data, loaded) = if replay {
            let bytes = read_cache(&path);
            (Archive::decode(&bytes, &request, count), Some(sha(&bytes)))
        } else {
            (
                Bank {
                    key: request.clone(),
                    waves: VecDeque::new(),
                },
                None,
            )
        };
        Some(Self {
            guard_rejections: 0,
            path,
            report,
            assets,
            request,
            data,
            loaded,
            count,
            processed: 0,
            cadence: Vec::new(),
            follows,
            rearms: None,
            screen: None,
            capture: Vec::new(),
            wall_ms: 0.,
            lookup_ms: 0.,
            native_ms: 0.,
            frames: 0,
        })
    }

    pub(super) fn start(&mut self, row: &Value, pcm: Arc<[f32]>) -> Cursor {
        assert!(self.processed < self.count, "too many WAVs");
        let signal = Signal::new(
            row["id"].as_str().unwrap().to_owned(),
            row["sha256"].as_str().unwrap().to_owned(),
            &pcm,
        );
        let cached = self
            .loaded
            .as_ref()
            .map(|_| self.data.waves.pop_front().unwrap());
        Cursor::begin(signal, pcm, cached, &self.request)
    }

    pub(super) fn follows(&self) -> Option<Follows> {
        self.follows.as_ref().map(|_| Follows::default())
    }

    pub(super) fn complete(
        &mut self,
        cursor: Cursor,
        result: &Value,
        follows: Option<Follows>,
        trial: Option<Trial>,
    ) {
        let (wave, ms, lookup_ms) = cursor.finish();
        assert_eq!(result["id"], wave.signal.id);
        assert_eq!(result["sha256"], wave.signal.wav);
        assert_eq!(result["frames"], wave.scores.len());
        self.wall_ms += ms;
        self.lookup_ms += lookup_ms;
        self.native_ms += wave
            .scores
            .iter()
            .map(|x| f64::from(f32::from_bits(x.native_wake_ms)))
            .sum::<f64>();
        self.frames += wave.scores.len();
        self.processed += 1;
        assert_eq!(self.follows.is_some(), follows.is_some());
        if let (Some(reports), Some(log)) = (&mut self.follows, follows) {
            reports.push(log.finish(result));
        }
        match (&mut self.rearms, &mut self.screen, trial) {
            (Some(cases), None, Some(Trial::Rearm(trial))) => cases.push(rearm_event(
                &wave.signal.id,
                wave.scores.len(),
                trial.frames(),
            )),
            (None, Some(audit), Some(Trial::Screen(trial))) => audit.record(result, trial.counts()),
            (None, None, None) => (),
            _ => panic!("probe policy changed while replaying"),
        }
        if self.loaded.is_none() {
            self.data.waves.push_back(wave);
        }
        writeln!(self.capture, "{result}").unwrap();
    }

    pub(super) fn cadence(&mut self, row: Value) {
        assert!(self.loaded.is_some());
        self.cadence.push(row);
        assert_eq!(self.cadence.len(), self.processed);
    }

    pub(super) fn finish(
        self,
        mut out: File,
        threshold: f32,
        settle_ms: u64,
        probe_delay_ms: u64,
        probe_min: Option<f32>,
        subordinate: bool,
    ) {
        assert!(
            self.processed == self.count && self.request == self.assets.key(),
            "incomplete bank or changed inference assets"
        );
        let stored_key = self.data.key.clone();
        let replay_lookup = self.loaded.as_ref().map(|_| self.lookup_ms);
        let (mode, trace, cache_sha) = if let Some(pin) = self.loaded {
            assert!(self.data.waves.is_empty(), "unconsumed waves");
            assert_eq!(sha(&input(&self.path)), pin, "cache changed during replay");
            ("read", "recorded_native_ms", pin)
        } else {
            assert_eq!(self.data.waves.len(), self.count);
            let bytes = Archive::encode(self.data);
            publish(&self.path, &bytes);
            ("write", "native_ms", sha(&bytes))
        };
        let mut report = json!({
            "schema":FORMAT,"mode":mode,"cases":self.count,"frames":self.frames,
            "capture_sha256":sha(&self.capture),"cache_sha256":cache_sha,
            "requested":self.request,"stored":stored_key,
            "policy":policy(threshold,settle_ms,probe_delay_ms,probe_min,subordinate,self.guard_rejections),
            "trace_wake_timing":trace,"recorded_wake_sum_ms":self.native_ms,
            "replay_lookup_sum_ms":replay_lookup,
            "pipeline_wall_sum_ms":self.wall_ms,"parakeet":"live",
        });
        if !self.cadence.is_empty() {
            assert_eq!(self.cadence.len(), self.count);
            report["source_clock"] = json!({"period_us":80_000,"cases":self.cadence});
        }
        if let Some(cases) = self.rearms {
            report_rearm(&mut report, cases);
        }
        if let Some(audit) = self.screen {
            audit.finish(&mut report);
        }
        if let Some(cases) = self.follows {
            assert_eq!(cases.len(), self.count);
            report["follow_report"] = json!({
                "schema":"nexa-synthetic-flow-follows-v1","cases":cases
            });
        }
        out.write_all(&self.capture).unwrap();
        out.sync_all().unwrap();
        publish(&self.report, &serde_json::to_vec_pretty(&report).unwrap());
    }
}

// BA14 only. The adapter hashes changed. On all 156,963 frames the four
// probabilities were bit-identical to BA1 (live_cache::proof). Keep these
// native timings separate from the registered guard/rearm campaigns.
const SCREEN_CACHES: [(&str, &str); 3] = [
    (
        BANKS[0].0,
        "958d42f787414da4ffbe967e5040d96792f855f4635ec885022795e2f7901829",
    ),
    (
        BANKS[1].0,
        "7556360a12ba85cf1fa732f35f5ed54e80a8f204dfd53dab3417edb0ee966b53",
    ),
    (
        BANKS[2].0,
        "0ef7747630107e31d4acb2d13abe657a69176f3cdd6e71cb83c1343e830b839d",
    ),
];

// BA15 is a separate, newly synthesized set with one native acquisition.
// Do not extend the BA14 bit-equivalence claim or the rearm inventory to it.
pub(super) const ADDRESSED_CACHE: &str =
    "ff3e79cdf014ed208e81896783df4c7ebf6ea6348c5d4f80a8b106b095084167";

fn require_screen(subordinate: bool, key: &Key, loaded: Option<&str>) {
    assert!(
        subordinate
            && key.subordinate_heads()
            && loaded.is_some_and(|pin| {
                SCREEN_CACHES.contains(&(key.manifest.as_str(), pin))
                    || (key.manifest == ADDRESSED.0 && pin == ADDRESSED_CACHE)
            }),
        "screen requires both subordinate heads and a registered BA14 or BA15 read cache"
    );
}

#[cfg(test)]
#[path = "late_tick.rs"]
mod late_tick;

#[cfg(test)]
#[path = "inference_cache_tests.rs"]
mod tests;

#[cfg(test)]
mod follow_tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn only_the_opted_in_paired_cache_can_add_a_follow_report() {
        assert!(!follow_report(None, true, PAIRS));
        assert!(follow_report(Some(OsStr::new("1")), true, PAIRS));
        for (value, replay, bank) in [
            ("1", false, PAIRS),
            ("0", true, PAIRS),
            ("", true, PAIRS),
            ("1", true, BANKS[1]),
            ("1", true, (PAIRS.0, 359)),
        ] {
            assert!(
                std::panic::catch_unwind(|| follow_report(Some(OsStr::new(value)), replay, bank))
                    .is_err()
            );
        }
    }

    #[test]
    fn follow_report_counts_only_unique_spans_and_prior_primary_parents() {
        let mut report = Follows::default();
        let pcm = [0.125_f32, 0.5, 0.125]
            .into_iter()
            .flat_map(|x| [x; FRAME_SAMPLES])
            .collect::<Vec<_>>();
        let mut event = AudioUtterance {
            room_id: crate::room().room_id,
            utterance_id: "test-parent".into(),
            kind: UtteranceKind::Command.into(),
            sample_rate: SAMPLE_RATE,
            ..Default::default()
        };
        report.observe(&event, &pcm, false);
        event.utterance_id = "test-secondary".into();
        event.kind = UtteranceKind::MultiRateWake.into();
        report.observe(&event, &pcm, false);
        event.kind = UtteranceKind::FollowUp.into();
        event.follow_up_of = "test-parent".into();
        event.leading_speech_cut = true;
        event.pcm_f32le = 0.5_f32.to_le_bytes().repeat(FRAME_SAMPLES);
        report.observe(&event, &pcm, false);
        event.follow_up_of = "test-secondary".into();
        event.pcm_f32le = 0.125_f32.to_le_bytes().repeat(FRAME_SAMPLES);
        report.observe(&event, &pcm, true);
        event.follow_up_of.clear();
        event.pcm_f32le = 0.75_f32.to_le_bytes().repeat(FRAME_SAMPLES);
        report.observe(&event, &pcm, true);
        event.kind = UtteranceKind::Command.into();
        report.observe(&event, &pcm, true);
        let value = report.finish(&json!({"id":"pair","sha256":"pin","clips":[{},{}]}));
        assert_eq!(value["normal"], 2);
        assert_eq!(value["late_normal"], 1);
        assert_eq!(value["missing_parent"], 2);
        assert_eq!(value["ambiguous"], 1);
        assert_eq!(value["unmatched"], 1);
        let list = &value["followups"];
        assert_eq!(list[0]["parent"], 0);
        assert_eq!(list[0]["start"], FRAME_SAMPLES);
        assert_eq!(list[0]["end"], FRAME_SAMPLES * 2);
        assert_eq!(list[0]["duration_ms"], 80);
        assert_eq!(list[0]["leading_speech_cut"], true);
        assert_eq!(list[1]["matches"], 2);
        assert_eq!(list[2]["matches"], 0);
        assert_eq!(list[2]["ordinal"], 4);
        for index in [1, 2] {
            assert_eq!(list[index]["after_snapshot"], true);
            for field in ["parent", "start", "end"] {
                assert!(list[index][field].is_null());
            }
        }
        assert!(!value.to_string().contains("test-"));
    }
}
