//! Offline replay of a frozen synthetic bank through the real capture state machine.
//! No ALSA, USB, network, user sockets, stored conversations or device adapters.
#![cfg(all(target_os = "linux", feature = "hardware"))]
#![allow(clippy::unwrap_used)]

use std::collections::HashSet;
use std::env;
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use nexa_audiod::capture_seal::{CaptureControl, CaptureState};
use nexa_audiod::dsp::FRAME_SAMPLES;
use nexa_audiod::grpc::AudioService;
use nexa_audiod::hw::amp::Ma1260;
use nexa_audiod::hw::onnx::{OpenWakeWord, Parakeet, Silero, init_cpu};
use nexa_audiod::hw::simulation::Simulation;
use nexa_audiod::ring::CaptureProducer;
#[cfg(feature = "voice-lab")]
use nexa_audiod::runtime::LabProbeRearm;
use nexa_audiod::runtime::{RoomPipeline, SharedShadow};
use nexa_audiod::traits::{
    AudioError, CaptureCounters, CaptureSource, ShadowStt, VadEngine, WakeEngine,
};
use nexa_audiod::wake_bank::WakeBank;
use nexa_config::{Ma1260Connection, RoomDefinition, XvfTuning};
use nexa_proto::v1::audio_service_server::AudioService as AudioRpc;
use nexa_proto::v1::{
    CommandTailState, Empty, SubscribeUtterancesRequest, UtteranceKind, WaitForCommandTailRequest,
};
use ring::digest::{SHA256, digest};
use serde_json::{Value, json};
use tokio::sync::watch;
use tokio_stream::StreamExt;
use tonic::Request;

#[cfg(feature = "voice-lab")]
#[path = "voice_lab/inference_cache.rs"]
mod inference_cache;

#[cfg(feature = "voice-lab")]
#[path = "voice_lab/live_screen.rs"]
mod live_screen;

#[cfg(feature = "voice-lab")]
#[path = "voice_lab/live_words.rs"]
mod live_words;

#[cfg(feature = "voice-lab")]
#[path = "voice_lab/ambient.rs"]
mod ambient;

#[cfg(feature = "voice-lab")]
#[path = "voice_lab/delayed_probe.rs"]
mod delayed_probe;

#[cfg(feature = "voice-lab")]
#[path = "voice_lab/dual_phase.rs"]
mod dual_phase;

#[cfg(feature = "voice-lab")]
#[path = "voice_lab/probe_input.rs"]
mod probe_input;

#[path = "voice_lab/cadence.rs"]
mod cadence;

#[cfg(feature = "voice-lab")]
#[path = "voice_lab/verifier_phase.rs"]
mod verifier_phase;

#[cfg(feature = "voice-lab")]
#[path = "voice_lab/early_tail.rs"]
mod early_tail;

#[cfg(feature = "voice-lab")]
#[path = "voice_lab/quiet_trigger.rs"]
mod quiet_trigger;

#[cfg(feature = "voice-lab")]
#[derive(Clone)]
enum Observation {
    Cache(inference_cache::Cursor),
    AfterCut(ambient::after_cut::Input),
    Quiet(quiet_trigger::Cursor),
}

fn reject_quiet_trigger() {
    assert!(
        env::var_os("NEXA_LAB_QUIET_TRIGGER").is_none(),
        "QD10 requires synthetic_capture and voice-lab"
    );
}

async fn tail_state(
    service: &AudioService<Ma1260, Simulation>,
    request: WaitForCommandTailRequest,
    timeout_ms: u64,
) -> &'static str {
    let result = tokio::time::timeout(
        Duration::from_millis(timeout_ms),
        service.wait_for_command_tail(Request::new(request)),
    )
    .await;
    match result
        .ok()
        .and_then(Result::ok)
        .map(|v| v.into_inner().state())
    {
        Some(CommandTailState::Quiet) => "quiet",
        Some(CommandTailState::Continued) => "continued",
        _ => "unknown",
    }
}

struct Pcm {
    samples: Arc<[f32]>,
    clock: Option<cadence::Cadence>,
    #[cfg(feature = "voice-lab")]
    after_cut: bool,
}

impl CaptureSource for Pcm {
    async fn start(&mut self) -> Result<(), AudioError> {
        Ok(())
    }

    async fn run(
        &mut self,
        mut producer: CaptureProducer,
        _: Arc<CaptureCounters>,
    ) -> Result<(), AudioError> {
        let start = tokio::time::Instant::now();
        for (i, frame) in self
            .samples
            .as_chunks::<FRAME_SAMPLES>()
            .0
            .iter()
            .enumerate()
        {
            #[cfg(feature = "voice-lab")]
            if self.after_cut && ambient::after_cut::PACED.contains(&i) {
                tokio::time::sleep(cadence::PERIOD).await;
            }
            let due = if self.clock.is_some() {
                Some(cadence::Cadence::wait(start, i).await)
            } else {
                None
            };
            producer
                .push(frame)
                .await
                .map_err(|_| AudioError::Unavailable)?;
            if let (Some(clock), Some(due)) = (&self.clock, due) {
                clock.published(due);
            }
        }
        // Closing the device aborts an in-flight endpoint, so await the test shutdown.
        std::future::pending().await
    }

    async fn stop(&mut self) -> Result<(), AudioError> {
        Ok(())
    }
}

struct Verifier(Parakeet);

impl ShadowStt for Verifier {
    fn additional_only(&self) -> bool {
        true
    }

    fn transcribe(&mut self, samples: &[f32]) -> Result<String, AudioError> {
        self.0.transcribe(samples)
    }
}

struct Engine<T> {
    model: Arc<Mutex<T>>,
    #[cfg(feature = "voice-lab")]
    cursor: Option<Observation>,
}

impl<T: VadEngine> VadEngine for Engine<T> {
    fn reset(&mut self) {
        #[cfg(feature = "voice-lab")]
        if let Some(cursor) = &self.cursor {
            match cursor {
                Observation::Cache(cache) => cache.reset_vad(),
                Observation::AfterCut(input) => input.cache.reset_vad(),
                Observation::Quiet(q) => q.reset_vad(),
            }
        }
        self.model.lock().unwrap().reset();
    }

    fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        let infer = || self.model.lock().unwrap().speech_probability(samples);
        #[cfg(feature = "voice-lab")]
        if let Some(cursor) = &self.cursor {
            return match cursor {
                Observation::Cache(cache) => cache.vad(samples, infer),
                Observation::AfterCut(input) => input.vad(samples),
                Observation::Quiet(q) => {
                    let value = infer()?;
                    q.vad(samples, value);
                    Ok(value)
                }
            };
        }
        infer()
    }
}

type Wake = WakeBank<OpenWakeWord>;

#[derive(Debug, Clone, Copy, PartialEq)]
struct RawWake {
    primary: f32,
    bank: Option<f32>,
    probe: Option<f32>,
    native_ms: f32,
}

impl RawWake {
    fn additional(self, minimum: Option<f32>) -> Result<Option<f32>, AudioError> {
        match (self.probe, minimum) {
            (None, None) => Ok(self.bank),
            (Some(score), Some(minimum)) => {
                // None cancels an in-progress capture. A probe below its
                // threshold still exists and supplies a live zero.
                let candidate = if score >= minimum { score } else { 0.0 };
                Ok(Some(candidate.max(self.bank.unwrap_or_default())))
            }
            _ => Err(AudioError::Rejected),
        }
    }
}

struct Measured<W, P> {
    #[cfg(feature = "voice-lab")]
    input: probe_input::Input,
    #[cfg(feature = "voice-lab")]
    delay: delayed_probe::Delay,
    engine: Arc<Mutex<W>>,
    probe: Option<(Arc<Mutex<P>>, f32)>,
    additional: Option<f32>,
    trace: Arc<Mutex<Vec<[f32; 3]>>>,
    #[cfg(feature = "voice-lab")]
    cursor: Option<Observation>,
}

impl<W: WakeEngine, P: WakeEngine> Measured<W, P> {
    fn infer(&self, samples: &[f32]) -> Result<RawWake, AudioError> {
        let mut engine = self.engine.lock().unwrap();
        let start = Instant::now();
        let primary = engine.wake_score(samples)?;
        let bank = engine.additional_score();
        let probe = self
            .probe
            .as_ref()
            .map(|(model, _)| model.lock().unwrap().wake_score(samples))
            .transpose()?;
        Ok(RawWake {
            primary,
            bank,
            probe,
            native_ms: start.elapsed().as_secs_f32() * 1000.,
        })
    }
}

impl<W: WakeEngine, P: WakeEngine> WakeEngine for Measured<W, P> {
    fn reset(&mut self) {
        #[cfg(feature = "voice-lab")]
        {
            self.delay.reset();
            self.input.clear();
        }
        #[cfg(feature = "voice-lab")]
        if let Some(cursor) = &self.cursor {
            match cursor {
                Observation::Cache(cache) => cache.reset_wake(),
                Observation::AfterCut(input) => input.cache.reset_wake(),
                Observation::Quiet(q) => q.reset_wake(),
            }
        }
        self.engine.lock().unwrap().reset();
        if let Some((probe, _)) = &self.probe {
            probe.lock().unwrap().reset();
        }
        self.additional = None;
    }

    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        #[cfg(feature = "voice-lab")]
        if !matches!(self.input, probe_input::Input::Mixed) {
            self.input.begin_frame();
            self.additional = None;
        }
        #[cfg(feature = "voice-lab")]
        let raw = match &self.cursor {
            Some(Observation::Cache(cache)) => cache.wake(samples, || self.infer(samples))?,
            Some(Observation::AfterCut(input)) => input.wake(samples)?,
            Some(Observation::Quiet(_)) | None => self.infer(samples)?,
        };
        #[cfg(not(feature = "voice-lab"))]
        let raw = self.infer(samples)?;
        // Policy belongs after inference, including when replaying a frozen bank.
        #[cfg(feature = "voice-lab")]
        let raw = self.delay.shift(raw);
        let minimum = self.probe.as_ref().map(|(_, minimum)| *minimum);
        #[cfg(feature = "voice-lab")]
        let additional = self.input.additional(raw, minimum)?;
        #[cfg(not(feature = "voice-lab"))]
        let additional = raw.additional(minimum)?;
        self.additional = additional;
        self.trace.lock().unwrap().push([
            raw.primary,
            self.additional.unwrap_or_default(),
            raw.native_ms,
        ]);
        // QD10 changes only the consumer-facing score, after the ordinary trace.
        #[cfg(feature = "voice-lab")]
        if let Some(Observation::Quiet(q)) = &self.cursor {
            return Ok(q.wake(samples, raw));
        }
        Ok(raw.primary)
    }

    fn additional_score(&self) -> Option<f32> {
        self.additional
    }

    #[cfg(feature = "voice-lab")]
    fn lab_probe_score(&self) -> Option<f32> {
        if let probe_input::Input::Temporal {
            tick,
            consumed,
            value: Some(value),
            ..
        } = self.input
        {
            if let Some(Observation::Cache(cache)) = &self.cursor {
                cache.observe_tick(consumed, value);
            }
            assert_eq!(value, if tick == Some(consumed) { 0.90 } else { 0.0 });
        }
        self.input.score()
    }
}

struct Lab<W = Wake> {
    #[cfg(feature = "voice-lab")]
    guard_rejections: u8,
    #[cfg(feature = "voice-lab")]
    input: probe_input::Input,
    #[cfg(feature = "voice-lab")]
    probe_delay_ms: u64,
    vad: Arc<Mutex<Silero>>,
    wake: Arc<Mutex<W>>,
    probe: Option<(Arc<Mutex<OpenWakeWord>>, f32)>,
    verifier: Arc<SharedShadow<Verifier>>,
    threshold: f32,
    #[cfg(feature = "voice-lab")]
    settle_ms: u64,
}

fn room() -> RoomDefinition {
    RoomDefinition {
        room_id: "escritorio".into(),
        name: "escritorio".into(),
        mic_usb_port: None,
        mic_serial: None,
        mic_channel: 0,
        ma1260_zone: 1,
        default_light: None,
        default_climate: None,
        xvf_tuning: XvfTuning {
            pp_agc_max_gain: 16.,
            pp_attns_mode: 1,
            pp_attns_slope: 1.,
            pp_min_nn: 0.51,
        },
    }
}

// Only the temporal experiment needs a unique, byte-exact witness.
// Ordinary replay keeps the first matching frame boundary, even on repeats.
fn replay_interval(
    pcm: &[f32],
    bytes: &[u8],
    #[cfg(feature = "voice-lab")] input: probe_input::Input,
) -> (usize, usize) {
    #[cfg(feature = "voice-lab")]
    if matches!(input, probe_input::Input::Temporal { .. }) {
        return ambient::interval(pcm, bytes);
    }

    let samples: Vec<_> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    let start = (0..=pcm.len() - samples.len())
        .step_by(FRAME_SAMPLES)
        .find(|&n| pcm[n..n + samples.len()] == samples)
        .unwrap();
    (start, start + samples.len())
}

#[test]
fn replay_interval_keeps_the_first_aligned_match() {
    let mut pcm = vec![0.25; 3 * FRAME_SAMPLES];
    pcm[0] = 0.0; // The first sample match is off the frame grid.
    let bytes = 0.25_f32.to_le_bytes().repeat(FRAME_SAMPLES);
    let expected = (FRAME_SAMPLES, 2 * FRAME_SAMPLES);
    assert_eq!(
        replay_interval(
            &pcm,
            &bytes,
            #[cfg(feature = "voice-lab")]
            probe_input::Input::Mixed,
        ),
        expected
    );
    #[cfg(feature = "voice-lab")]
    assert_eq!(
        replay_interval(&pcm, &bytes, probe_input::Input::Subordinate(None)),
        expected
    );
}

#[cfg(feature = "voice-lab")]
#[test]
#[should_panic(expected = "ambiguous delivery in the synthetic WAV")]
fn replay_interval_requires_a_unique_temporal_match() {
    let pcm = vec![0.25; 2 * FRAME_SAMPLES];
    let bytes = 0.25_f32.to_le_bytes().repeat(FRAME_SAMPLES);
    replay_interval(&pcm, &bytes, probe_input::Input::temporal(None, 2));
}

impl<W: WakeEngine + 'static> Lab<W> {
    async fn replay(
        &self,
        pcm: Arc<[f32]>,
        clock: Option<cadence::Cadence>,
        #[cfg(feature = "voice-lab")] mut readings: Option<&mut early_tail::Readings>,
        #[cfg(feature = "voice-lab")] cursor: Option<Observation>,
        #[cfg(feature = "voice-lab")] mut observer: Option<ambient::Observer<'_>>,
        #[cfg(feature = "voice-lab")] trial: Option<live_screen::Trial>,
    ) -> Value {
        let mut control = CaptureControl::restore(CaptureState::default(), true).unwrap();
        control.acknowledge_resumed(0).unwrap();
        let service = Arc::new(
            AudioService::new(
                Arc::new(Mutex::new(control)),
                Ma1260::new(Ma1260Connection::Simulation),
                Simulation,
                [],
            )
            .unwrap(),
        );
        #[cfg(feature = "voice-lab")]
        let include_ambient = observer.as_ref().is_some_and(ambient::Observer::ambient);
        #[cfg(not(feature = "voice-lab"))]
        let include_ambient = false;
        let mut events = service
            .subscribe_utterances(Request::new(SubscribeUtterancesRequest { include_ambient }))
            .await
            .unwrap()
            .into_inner();
        let (stop, shutdown) = watch::channel(false);
        let trace = Arc::new(Mutex::new(Vec::new()));
        let grace = clock.as_ref().map(|_| Duration::from_millis(2100));
        #[cfg(feature = "voice-lab")]
        let after_cut = matches!(cursor, Some(Observation::AfterCut(_)));
        #[cfg(feature = "voice-lab")]
        // HF31-C drains through the 1.8 s verifier budget without reaching
        // the 2 s idle device timeout after the last accelerated frame.
        let grace = if after_cut {
            Some(Duration::from_millis(1900))
        } else {
            grace
        };
        let pipe = RoomPipeline::new(
            &room(),
            Pcm {
                samples: pcm.clone(),
                clock,
                #[cfg(feature = "voice-lab")]
                after_cut,
            },
            Engine {
                model: self.vad.clone(),
                #[cfg(feature = "voice-lab")]
                cursor: cursor.clone(),
            },
            Measured {
                #[cfg(feature = "voice-lab")]
                input: self.input,
                #[cfg(feature = "voice-lab")]
                delay: delayed_probe::Delay::new(self.probe_delay_ms),
                engine: self.wake.clone(),
                probe: self.probe.clone(),
                additional: None,
                trace: trace.clone(),
                #[cfg(feature = "voice-lab")]
                cursor,
            },
            self.threshold,
        );
        #[cfg(feature = "voice-lab")]
        let pipe = pipe
            .with_lab_settle_ms(self.settle_ms)
            .with_lab_guard_rejections(self.guard_rejections);
        #[cfg(feature = "voice-lab")]
        let diagnostic = match &trial {
            Some(live_screen::Trial::Screen(s)) => Some(s.clone()),
            _ => None,
        };
        #[cfg(feature = "voice-lab")]
        let pipe = match trial {
            Some(live_screen::Trial::Rearm(report)) => pipe.with_lab_probe_rearm(report),
            Some(live_screen::Trial::Screen(report)) => pipe.with_lab_probe_screen(report),
            None => pipe,
        };
        let worker = tokio::spawn(pipe.run(service.clone(), self.verifier.clone(), shutdown));
        let frames = pcm.len() / FRAME_SAMPLES;
        let mut clips = Vec::new();
        let mut endpoints = Vec::new();
        let mut drained = false;
        let mut drain_since = None;
        let counts = loop {
            let status = service
                .get_microphones(Request::new(Empty {}))
                .await
                .unwrap()
                .into_inner();
            if let Some(r) = status.microphones.first() {
                assert_eq!(r.recoveries, 0, "unexpected capture restart");
                let w = r.wake.as_ref().unwrap();
                let complete = trace.lock().unwrap().len() == frames
                    && r.frames_captured as usize == frames
                    && w.selected <= w.published + w.dropped
                    && w.published as usize == clips.len();
                // Some drops can precede selection. In the paced trial only,
                // a disputed balance must outlive a final verifier (1.8 s)
                // and the quiet proof, while still consuming publications.
                let settled = if let Some(grace) = grace
                    && complete
                    && w.selected > w.published
                {
                    drain_since.get_or_insert_with(Instant::now).elapsed() >= grace
                } else {
                    drain_since = None;
                    true
                };
                if complete && drained && settled {
                    break *w;
                }
                drained = complete;
            }
            tokio::select! {
                event = events.next() => {
                    let u = event.unwrap().unwrap();
                    #[cfg(feature = "voice-lab")]
                    let received = readings.as_ref().map(|_| Instant::now());
                    #[cfg(feature = "voice-lab")]
                    if let Some(log) = observer.as_mut() {
                        log.observe(&u, &pcm, false);
                    }
                    if u.kind() == UtteranceKind::FollowUp || (include_ambient && u.kind() == UtteranceKind::Ambient) {
                        continue;
                    }
                    assert!(matches!(u.kind(), UtteranceKind::Command | UtteranceKind::MultiRateWake)
                        || (include_ambient && u.kind() == UtteranceKind::RecoveredCommand));
                    assert!(u.pcm_f32le.len().is_multiple_of(4));
                    #[cfg(feature = "voice-lab")]
                    if let Some(log) = &diagnostic {
                        log.received(&u.utterance_id, clips.len()+1);
                    }
                    endpoints.push(WaitForCommandTailRequest {
                        utterance_id: u.utterance_id,
                        room_id: u.room_id,
                        capture_epoch: u.capture_epoch,
                    });
                    #[cfg(feature = "voice-lab")]
                    if let Some(log) = readings.as_deref_mut() {
                        log.observe(received.unwrap(), &service, endpoints.last().unwrap());
                    }
                    // PC4-A has already bound the exact delivery to the WAV.
                    // Keep the ordinary publication count and tail calls, not the text.
                    if include_ambient {
                        clips.push(json!({}));
                        continue;
                    }
                    let (start, end) = replay_interval(
                        &pcm,
                        &u.pcm_f32le,
                        #[cfg(feature = "voice-lab")]
                        self.input,
                    );
                    clips.push(json!({
                        "start":start, "end":end, "kind":u.kind,
                        "score":u.wake_score, "rms":u.rms, "solo":u.uncontested_wake,
                        "leading_speech_cut":u.leading_speech_cut,
                        "shadow":u.parakeet_shadow_text, "shadow_ms":u.parakeet_latency_ms,
                    }));
                }
                _ = tokio::time::sleep(Duration::from_millis(2)) => {}
            }
        };
        // Query the actual audio service while the synthetic room is still
        // open. No zero-padding to manufacture missing follow-on silence.
        // Recorded decision time is not the latency of live capture.
        assert_eq!(endpoints.len(), clips.len());
        for (request, clip) in endpoints.into_iter().zip(&mut clips) {
            #[cfg(feature = "voice-lab")]
            let before = readings.as_ref().map(|_| Instant::now());
            let status = tail_state(&service, request, 250).await;
            #[cfg(feature = "voice-lab")]
            if let Some(log) = readings.as_deref_mut() {
                log.late(before.unwrap(), status);
            }
            clip["command_tail"] = json!(status);
        }
        #[cfg(feature = "voice-lab")]
        if let Some(log) = readings {
            log.drain().await;
        }
        stop.send_replace(true);
        worker.await.unwrap().unwrap();
        // Observe anything already published after the normal snapshot.
        // Neither extend the live window nor change the ordinary counters.
        #[cfg(feature = "voice-lab")]
        if let Some(mut log) = observer {
            if let ambient::Observer::All(capture) = &mut log {
                let health = service
                    .get_health(Request::new(Empty {}))
                    .await
                    .unwrap()
                    .into_inner();
                capture.seal(&health.detail);
            }
            drop(service);
            while let Some(event) = events.next().await {
                log.observe(&event.unwrap(), &pcm, true);
            }
        }
        let trace = trace.lock().unwrap();
        assert_eq!(trace.len(), frames);
        let peak = |i: usize| trace.iter().map(|row| row[i]).fold(0_f32, f32::max);
        json!({
            "detected":counts.detected, "selected":counts.selected, "dropped":counts.dropped,
            "no_speech":counts.no_speech, "incomplete":counts.incomplete,
            "guard":counts.guard_blocked_frames, "clips":clips,
            "frames":frames,"peak":peak(0),"secondary":peak(1),"max_wake_ms":peak(2),
            "trace": *trace,
        })
    }
}

fn cases(root: PathBuf) -> impl Iterator<Item = (Value, Vec<f32>)> {
    let manifest = File::open(root.join("manifest.jsonl")).unwrap();
    cases_from(root, manifest)
}

fn cases_from(
    root: PathBuf,
    manifest: impl std::io::Read,
) -> impl Iterator<Item = (Value, Vec<f32>)> {
    let mut ids = HashSet::new();
    BufReader::new(manifest)
        .lines()
        // Verify every WAV, including cases with no published clip.
        .map(move |line| {
            let row: Value = serde_json::from_str(&line.unwrap()).unwrap();
            assert_eq!(row["schema"], "nexa-synthetic-v1");
            let id = row["id"].as_str().unwrap();
            assert!((1..=96).contains(&id.len()) && ids.insert(id.to_owned()));
            assert!(id.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'));
            let split = row["split"].as_str().unwrap();
            assert!(matches!(split, "tune" | "holdout" | "guard" | "blind"));
            assert!(id.starts_with(&format!("{split}-")));
            let bytes = std::fs::read(root.join(format!("{id}.wav"))).unwrap();
            let actual = digest(&SHA256, &bytes);
            let expected = row["sha256"].as_str().unwrap().as_bytes();
            assert_eq!(expected.len(), 64);
            for (pair, byte) in expected.as_chunks::<2>().0.iter().zip(actual.as_ref()) {
                assert_eq!(
                    u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap(),
                    *byte
                );
            }
            let mut wav = hound::WavReader::new(std::io::Cursor::new(bytes)).unwrap();
            assert_eq!(
                (
                    wav.spec().sample_rate,
                    wav.spec().channels,
                    wav.spec().bits_per_sample
                ),
                (16000, 1, 16)
            );
            let pcm: Vec<_> = wav
                .samples::<i16>()
                .map(|s| f32::from(s.unwrap()) / 32768.)
                .collect();
            assert!(pcm.len().is_multiple_of(FRAME_SAMPLES));
            assert_eq!(row["samples"], pcm.len());
            (row, pcm)
        })
}

#[test]
#[ignore = "silero activity on known synthetic frames only, no device access"]
fn synthetic_activity() {
    reject_quiet_trigger();
    let root = PathBuf::from(env::var_os("NEXA_LAB_BANK").unwrap());
    let models = PathBuf::from(env::var_os("NEXA_LAB_MODELS").unwrap());
    let out = PathBuf::from(env::var_os("NEXA_LAB_ACTIVITY").unwrap());
    init_cpu().unwrap();
    let mut vad = Silero::open(&models.join("vad/silero_vad.onnx")).unwrap();
    let mut output = File::create_new(out).unwrap();
    let mut n = 0;
    for (row, pcm) in cases(root) {
        vad.reset();
        let activity: Vec<_> = pcm
            .as_chunks::<FRAME_SAMPLES>()
            .0
            .iter()
            .map(|chunk| {
                [
                    vad.speech_probability(chunk).unwrap(),
                    nexa_audiod::dsp::frame_rms(chunk),
                ]
            })
            .collect();
        writeln!(
            output,
            "{}",
            json!({"id":row["id"],"sha256":row["sha256"],"activity":activity})
        )
        .unwrap();
        n += 1;
    }
    assert!(n > 0);
}

#[test]
#[ignore = "numerical reference for the private review pair, synthetic inputs only"]
fn synthetic_replay_reference() {
    reject_quiet_trigger();
    let root = PathBuf::from(env::var_os("NEXA_LAB_BANK").unwrap());
    let models = PathBuf::from(env::var_os("NEXA_LAB_MODELS").unwrap());
    let out = PathBuf::from(env::var_os("NEXA_LAB_REFERENCE").unwrap());
    init_cpu().unwrap();
    let mut primary = OpenWakeWord::open(&models.join("wakeword/nexa.onnx")).unwrap();
    let mut probe = OpenWakeWord::open(&models.join("wakeword/probe-12.onnx")).unwrap();
    let mut output = File::create_new(out).unwrap();
    let mut replay = |pcm: &[f32]| {
        let silence = [0.0; FRAME_SAMPLES];
        let mut peaks = Vec::new();
        for model in [&mut primary, &mut probe] {
            model.reset();
            for _ in 0..30 {
                model.wake_score(&silence).unwrap();
            }
            let mut best = (-1.0_f32, 0);
            for (i, samples) in pcm
                .chunks(FRAME_SAMPLES)
                .chain(std::iter::repeat_n(silence.as_slice(), 10))
                .enumerate()
            {
                // A clipped interval can end partway through the last
                // block. Evaluate that signal once, then ten quiet blocks.
                let mut frame = [0.0; FRAME_SAMPLES];
                frame[..samples.len()].copy_from_slice(samples);
                let score = model.wake_score(&frame).unwrap();
                if score > best.0 {
                    best = (score, i + 1);
                }
            }
            peaks.push(best);
        }
        json!({"peaks":peaks,"blocks":pcm.len().div_ceil(FRAME_SAMPLES)})
    };
    for (n, (row, mut pcm)) in cases(root).enumerate() {
        // Exactly the oww-p12-v1 contract. No state between examples.
        pcm.truncate(12 * 16_000);
        let mut result = replay(&pcm);
        result["id"] = row["id"].clone();
        result["sha256"] = row["sha256"].clone();
        result["samples"] = json!(pcm.len());
        if n == 0 {
            // The fixed synthetic bank always contains whole frames.
            // Also test short and partial blocks without accepting new
            // external recordings or changing the bank's denominator.
            let mut edges = json!({});
            for count in [1_usize, 640, 1280, 1281, 1920, 191999, 192000] {
                let mut signal: Vec<_> = (0..count)
                    .map(|i| ((i * 997 % 16384) as f32 - 8192.) / 32768.)
                    .collect();
                signal[count - 1] = 0.875;
                edges[count.to_string()] = replay(&signal);
            }
            result["edges"] = edges;
        }
        writeln!(output, "{result}").unwrap();
    }
}

#[cfg(feature = "voice-lab")]
#[test]
#[ignore = "VT1, one CPU encoder setting per process on pinned synthetic SF-W2 clips"]
fn synthetic_verifier_cpu() {
    dual_phase::verifier_cpu::run();
}

#[cfg(feature = "voice-lab")]
#[test]
#[ignore = "VT2, four simultaneous synthetic calls to a single offline verifier"]
fn synthetic_verifier_bursts() {
    dual_phase::verifier_cpu::run_bursts();
}

#[cfg(feature = "voice-lab")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "VT3, one multi-rate room with three simultaneous primary capture pipelines"]
async fn synthetic_verifier_rooms() {
    dual_phase::verifier_cpu::room_load::run(false).await;
}

#[cfg(feature = "voice-lab")]
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "VT4-C, unchanged VT3 waves and primary models with the guarded synthetic arbiter"]
async fn synthetic_verifier_guarded_rooms() {
    dual_phase::verifier_cpu::room_load::run(true).await;
}

#[cfg(feature = "voice-lab")]
#[test]
#[ignore = "VP2, CPU verifier on pinned synthetic H90 crops only"]
fn synthetic_verifier_phase() {
    reject_quiet_trigger();
    verifier_phase::run();
}

#[test]
#[ignore = "ASR only on oracle or frozen synthetic crops, no detection or device access"]
fn synthetic_parakeet() {
    use std::fmt::Write as _;

    reject_quiet_trigger();

    let root = PathBuf::from(env::var_os("NEXA_LAB_BANK").unwrap());
    let models = PathBuf::from(env::var_os("NEXA_LAB_MODELS").unwrap());
    let out = PathBuf::from(env::var_os("NEXA_LAB_ASR").unwrap());
    let mut capture = env::var_os("NEXA_LAB_CAPTURE")
        .map(|path| BufReader::new(File::open(path).unwrap()).lines());
    init_cpu().unwrap();
    let mut model = Parakeet::open(&models.join("stt/nemo-parakeet-tdt-0.6b-v3")).unwrap();
    let mut output = File::create_new(out).unwrap();
    const MARGIN: usize = 4 * FRAME_SAMPLES;
    let mut n = 0;
    for (row, pcm) in cases(root) {
        let bounds: Vec<(usize, usize)> = if let Some(lines) = &mut capture {
            let event: Value = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
            assert_eq!(event["id"], row["id"]);
            assert_eq!(event["sha256"], row["sha256"]);
            event["clips"]
                .as_array()
                .unwrap()
                .iter()
                .map(|clip| {
                    (
                        usize::try_from(clip["start"].as_u64().unwrap()).unwrap(),
                        usize::try_from(clip["end"].as_u64().unwrap()).unwrap(),
                    )
                })
                .collect()
        } else {
            let Some(start) = (row["onset"].as_u64().unwrap() as usize).checked_sub(MARGIN) else {
                panic!("oracle requires a full leading margin");
            };
            let Some(end) = (row["end"].as_u64().unwrap() as usize)
                .checked_add(MARGIN)
                .filter(|&n| n <= pcm.len())
            else {
                panic!("oracle requires a full trailing margin");
            };
            vec![(start, end)]
        };
        for (clip, (start, end)) in bounds.into_iter().enumerate() {
            assert!(start < end && end <= pcm.len());
            let samples = &pcm[start..end];
            let before = Instant::now();
            let text = model.transcribe(samples).unwrap();
            let latency_ms = before.elapsed().as_secs_f64() * 1000.;
            let mut result = json!({
                "id": row["id"], "schema": row["schema"], "clip": clip,
                "sha256": row["sha256"], "samples": end-start,
                "reads": [{"text": text}], "latency_ms": latency_ms,
            });
            if capture.is_some() {
                let bytes: Vec<_> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
                let mut hash = String::with_capacity(64);
                for byte in digest(&SHA256, &bytes).as_ref() {
                    write!(hash, "{byte:02x}").unwrap();
                }
                result["start"] = json!(start);
                result["end"] = json!(end);
                result["pcm_f32le_sha256"] = json!(hash);
            }
            writeln!(output, "{result}").unwrap();
        }
        // Count cases, not activations. A guard bank can have no clips.
        n += 1;
    }
    assert!(n > 0);
    assert!(capture.is_none_or(|mut lines| lines.next().is_none()));
}

#[cfg(feature = "voice-lab")]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "SF-W2 requires sealed synthetic MA1 and local CPU models, no hardware access"]
async fn synthetic_dual_phase() {
    dual_phase::run().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "requires synthetic manifest and local ONNX assets, no hardware access"]
async fn synthetic_capture() {
    #[cfg(not(feature = "voice-lab"))]
    reject_quiet_trigger();
    let root = PathBuf::from(env::var_os("NEXA_LAB_BANK").unwrap());
    let models = PathBuf::from(env::var_os("NEXA_LAB_MODELS").unwrap());
    let out = PathBuf::from(env::var_os("NEXA_LAB_CAPTURE").unwrap());
    let threshold: f32 = env::var("NEXA_LAB_THRESHOLD")
        .unwrap_or("0.4".into())
        .parse()
        .unwrap();
    assert!((0.01..=1.0).contains(&threshold));
    let settle_ms = env::var_os("NEXA_LAB_SETTLE_MS")
        .map(|s| s.into_string().unwrap().parse::<u64>().unwrap())
        .unwrap_or_default();
    assert!(matches!(settle_ms, 0 | 720 | 800 | 880));
    assert!(
        settle_ms == 0 || cfg!(feature = "voice-lab"),
        "missing voice-lab feature"
    );
    let model_path = env::var_os("NEXA_LAB_WAKE")
        .map(PathBuf::from)
        .unwrap_or_else(|| models.join("wakeword/nexa.onnx"));
    let with_bank = env::var("NEXA_LAB_PRIMARY_ONLY").as_deref() != Ok("1");
    #[cfg(feature = "voice-lab")]
    let mut quiet = quiet_trigger::Trial::open(&root, &models, &out, threshold, with_bank);
    let probe_path = env::var_os("NEXA_LAB_PROBE").map(PathBuf::from);
    let probe_delay_ms = env::var_os("NEXA_LAB_PROBE_DELAY_MS")
        .map(|s| s.into_string().unwrap().parse::<u64>().unwrap())
        .unwrap_or_default();
    assert!(matches!(probe_delay_ms, 0 | 480 | 640 | 800));
    assert!(
        probe_delay_ms == 0
            || (probe_path.is_some()
                && with_bank
                && cfg!(feature = "voice-lab")
                && (env::var_os("NEXA_LAB_CACHE_READ").is_some()
                    || env::var_os("NEXA_LAB_CACHE_WRITE").is_some())),
        "delaying the probe requires a signed synthetic bank and both detectors"
    );
    let probe_min = probe_path.as_ref().map(|_| {
        let minimum: f32 = env::var("NEXA_LAB_PROBE_MIN").unwrap().parse().unwrap();
        assert!((0.55..=1.0).contains(&minimum));
        minimum
    });
    let subordinate = env::var_os("NEXA_LAB_PROBE_SUBORDINATE");
    let rearm_trial = env::var_os("NEXA_LAB_PROBE_REARM");
    let screening = env::var_os("NEXA_LAB_PROBE_SCREEN");
    let guard_trial = env::var_os("NEXA_LAB_GUARD_REJECTIONS");
    #[cfg(not(feature = "voice-lab"))]
    assert!(
        subordinate.is_none() && rearm_trial.is_none() && screening.is_none(),
        "subordinate probe requires voice-lab"
    );
    #[cfg(feature = "voice-lab")]
    let input = probe_input::Input::configure(
        subordinate.as_deref(),
        threshold,
        with_bank,
        probe_min,
        probe_delay_ms,
        settle_ms,
        env::var_os("NEXA_LAB_CACHE_READ").is_some()
            ^ env::var_os("NEXA_LAB_CACHE_WRITE").is_some(),
    );
    #[cfg(feature = "voice-lab")]
    let mut cache = inference_cache::Cache::open(
        &root,
        &models,
        &model_path,
        with_bank,
        probe_path.as_deref(),
        &out,
    );
    #[cfg(feature = "voice-lab")]
    if input.subordinate() {
        cache.as_ref().unwrap().require_subordinate_heads();
    }
    #[cfg(feature = "voice-lab")]
    if let Some(flag) = rearm_trial {
        assert!(guard_trial.is_none() && env::var_os("NEXA_LAB_TAIL_REPORT").is_none());
        cache
            .as_mut()
            .unwrap_or_else(|| panic!("RA1 requires a read cache"))
            .configure_rearm(&flag, input.subordinate());
    }
    #[cfg(not(feature = "voice-lab"))]
    assert!(
        env::var_os("NEXA_LAB_CACHE_WRITE").is_none()
            && env::var_os("NEXA_LAB_CACHE_READ").is_none()
            && env::var_os("NEXA_LAB_FOLLOW_REPORT").is_none()
            && guard_trial.is_none()
            && env::var_os("NEXA_LAB_TAIL_REPORT").is_none(),
        "inference cache and reports require voice-lab"
    );
    let paced = cadence::enabled(
        env::var_os("NEXA_LAB_PACED").as_deref(),
        cfg!(feature = "voice-lab") && env::var_os("NEXA_LAB_CACHE_READ").is_some(),
    );
    #[cfg(feature = "voice-lab")]
    if let Some(flag) = screening {
        assert!(!paced && guard_trial.is_none() && quiet.is_none());
        assert!(env::var_os("NEXA_LAB_TAIL_REPORT").is_none());
        cache
            .as_mut()
            .expect("BA14 requires a read cache")
            .configure_screen(&flag, input.subordinate());
    }
    #[cfg(feature = "voice-lab")]
    let guard_rejections = guard_trial.map_or(0, |flag| {
        cache
            .as_mut()
            .unwrap_or_else(|| panic!("guard pressure requires a read cache"))
            .configure_guard_pressure(&flag, threshold, settle_ms, paced)
    });
    #[cfg(feature = "voice-lab")]
    let mut report = early_tail::open(&out, paced, cache.as_ref());
    init_cpu().unwrap();
    let open = || OpenWakeWord::open(&model_path).unwrap();
    let extra = with_bank.then(|| [open(), open()]);
    let probe = probe_path.zip(probe_min).map(|(path, minimum)| {
        (
            Arc::new(Mutex::new(OpenWakeWord::open(&path).unwrap())),
            minimum,
        )
    });
    let lab = Lab {
        #[cfg(feature = "voice-lab")]
        guard_rejections,
        #[cfg(feature = "voice-lab")]
        input,
        #[cfg(feature = "voice-lab")]
        probe_delay_ms,
        #[cfg(feature = "voice-lab")]
        settle_ms,
        probe,
        vad: Arc::new(Mutex::new(
            Silero::open(&models.join("vad/silero_vad.onnx")).unwrap(),
        )),
        wake: Arc::new(Mutex::new(WakeBank::new(open(), extra))),
        verifier: Arc::new(SharedShadow::new(Verifier(
            Parakeet::open(&models.join("stt/nemo-parakeet-tdt-0.6b-v3")).unwrap(),
        ))),
        threshold,
    };
    // QD10 stages its own pair until both the bank and inputs are rechecked.
    #[cfg(feature = "voice-lab")]
    let direct_output = quiet.is_none();
    #[cfg(not(feature = "voice-lab"))]
    let direct_output = true;
    let mut output = direct_output.then(|| {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(out)
            .unwrap()
    });
    let mut n = 0;
    #[cfg(feature = "voice-lab")]
    let waves = quiet_trigger::waves(root, quiet.as_mut());
    #[cfg(not(feature = "voice-lab"))]
    let waves = cases(root);
    for (row, pcm) in waves {
        let id = row["id"].as_str().unwrap();
        let frames = pcm.len() / FRAME_SAMPLES;
        let limit = Duration::from_secs(12)
            + if paced {
                cadence::PERIOD * u32::try_from(frames).unwrap()
            } else {
                Duration::ZERO
            };
        let clock = paced.then(cadence::Cadence::default);
        let pcm = Arc::from(pcm);
        #[cfg(feature = "voice-lab")]
        let cursor = cache.as_mut().map(|c| c.start(&row, Arc::clone(&pcm)));
        #[cfg(feature = "voice-lab")]
        let low = quiet
            .as_ref()
            .map(|_| quiet_trigger::Cursor::new(Arc::clone(&pcm)));
        #[cfg(feature = "voice-lab")]
        let mut follows = cache.as_ref().and_then(inference_cache::Cache::follows);
        #[cfg(feature = "voice-lab")]
        let trial = cache.as_ref().and_then(inference_cache::Cache::probe_trial);
        #[cfg(feature = "voice-lab")]
        let mut readings = report.as_ref().map(|_| early_tail::Readings::default());
        #[cfg(feature = "voice-lab")]
        let replay = lab.replay(
            pcm,
            clock.clone(),
            readings.as_mut(),
            cursor
                .clone()
                .map(Observation::Cache)
                .or_else(|| low.clone().map(Observation::Quiet)),
            follows.as_mut().map(ambient::Observer::Follows),
            trial.clone(),
        );
        #[cfg(not(feature = "voice-lab"))]
        let replay = lab.replay(pcm, clock);
        let mut result = tokio::time::timeout(limit, replay)
            .await
            .unwrap_or_else(|_| panic!("capture timeout at {id}"));
        result["id"] = row["id"].clone();
        result["sha256"] = row["sha256"].clone();
        #[cfg(feature = "voice-lab")]
        if let Some(report) = &mut report {
            writeln!(report, "{}", readings.unwrap().finish(&result)).unwrap();
        }
        result["threshold"] = json!(threshold);
        if settle_ms != 0 {
            result["settle_ms"] = json!(settle_ms);
        }
        n += 1;
        #[cfg(feature = "voice-lab")]
        if let Some(cache) = &mut cache {
            cache.complete(cursor.unwrap(), &result, follows, trial);
            if let Some(clock) = clock {
                cache.cadence(clock.report(id, frames));
                if n % 12 == 0 {
                    eprintln!("paced synthetic cases {n}");
                }
            }
            continue;
        }
        #[cfg(feature = "voice-lab")]
        if let Some(report) = &mut quiet {
            report.complete(low.unwrap(), &row, &result);
            continue;
        }
        writeln!(output.as_mut().unwrap(), "{result}").unwrap();
    }
    assert!(n > 0);
    #[cfg(feature = "voice-lab")]
    if let Some(report) = quiet {
        report.finish(n);
    }
    #[cfg(feature = "voice-lab")]
    if let Some(cache) = cache {
        cache.finish(
            output.unwrap(),
            threshold,
            settle_ms,
            probe_delay_ms,
            probe_min,
            input.subordinate(),
        );
    }
}
