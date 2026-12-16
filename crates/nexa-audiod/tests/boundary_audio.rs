//! EA2. Replay a pinned synthetic bank without a microphone, speech
//! recognizer, action client or live service. Each settling trial runs
//! with and without one wake on the same uninterrupted Silero trace.
#![cfg(all(target_os = "linux", feature = "hardware", feature = "voice-lab"))]
#![allow(clippy::unwrap_used)]

use nexa_audiod::dsp::FRAME_SAMPLES;
use nexa_audiod::hw::onnx::{Silero, init_cpu};
use nexa_audiod::traits::VadEngine;
use ring::digest::{SHA256, digest};
use serde_json::json;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Duration;

#[path = "boundary_audio/input.rs"]
mod input;
#[path = "boundary_audio/replay.rs"]
mod replay;

fn sha(data: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for b in digest(&SHA256, data).as_ref() {
        write!(out, "{b:02x}").unwrap();
    }
    out
}

#[derive(Clone)]
struct Signal {
    pcm: Arc<[f32]>,
    vad: Arc<[f32]>,
}

impl Signal {
    fn infer(pcm: Arc<[f32]>, engine: &mut impl VadEngine) -> Self {
        let (frames, remainder) = pcm.as_chunks::<FRAME_SAMPLES>();
        assert!(remainder.is_empty() && !frames.is_empty());
        // Silero also keeps the remainder of each 512-sample inference.
        // No warm-up frame. Exactly one reset, even across repeated cases.
        engine.reset();
        let vad = frames
            .iter()
            .map(|frame| {
                let p = engine.speech_probability(frame).unwrap();
                assert!((0.0..=1.0).contains(&p));
                p
            })
            .collect();
        Self { pcm, vad }
    }

    fn vad_sha256(&self) -> String {
        sha(&self
            .vad
            .iter()
            .flat_map(|p| p.to_le_bytes())
            .collect::<Vec<_>>())
    }
}

// Only the ignored EA2 test interprets the selector. In particular a
// non-UTF-8 value cannot fall back to the reference by accident.
fn settle_ms(raw: Option<&OsStr>) -> Result<Option<u64>, &'static str> {
    match raw {
        None => Ok(None),
        Some(v) if v == "800" => Ok(Some(800)),
        Some(v) if v == "880" => Ok(Some(880)),
        Some(_) => Err("NEXA_EA_SETTLE_MS must be absent, 800 or 880"),
    }
}

async fn trial(signal: &Signal, pulse_end: usize, settle: Option<u64>) -> Option<replay::Clip> {
    tokio::time::timeout(Duration::from_secs(10), async {
        assert!(replay::arm(signal, None, settle).await.is_none());
        replay::arm(signal, Some(pulse_end), settle).await
    })
    .await
    .unwrap()
}

#[tokio::test]
#[ignore = "EA2 requires a pinned external synthetic bank and a CPU ONNX runtime"]
async fn synthetic_boundary_audio() {
    let settle = settle_ms(std::env::var_os("NEXA_EA_SETTLE_MS").as_deref()).unwrap();
    let bank = input::Bank::from_env();
    init_cpu().unwrap();
    let mut vad = Silero::open(&bank.model).unwrap();
    bank.check_model();

    let mut rows = Vec::new();
    let mut delivered = 0;
    let mut unknown = 0;
    for case in &bank.cases {
        let signal = Signal::infer(bank.wave(case), &mut vad);
        let pulse_end = case.pulse_end();
        let clip = trial(&signal, pulse_end, settle).await;
        delivered += usize::from(clip.is_some());
        unknown += usize::from(clip.as_ref().is_some_and(|c| c.tail == "unknown"));
        serde_json::to_writer(
            &mut rows,
            &json!({
                "id":case.id, "sha256":case.sha256, "samples":case.samples,
                "pulse_end":pulse_end, "no_wake_clips":0,
                "vad_sha256":signal.vad_sha256(), "clip":clip,
            }),
        )
        .unwrap();
        rows.push(b'\n');
    }

    bank.publish(&rows);
    println!(
        "waves={} delivered={delivered} unknown={unknown} sha256={}",
        bank.cases.len(),
        sha(&rows)
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use nexa_audiod::traits::AudioError;

    #[derive(Default)]
    struct Stub {
        calls: usize,
        resets: usize,
    }

    impl VadEngine for Stub {
        fn reset(&mut self) {
            self.resets += 1;
        }

        fn speech_probability(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
            self.calls += 1;
            assert_eq!(samples.len(), FRAME_SAMPLES);
            Ok(if samples[0] > 0.01 { 0.9 } else { 0.0 })
        }
    }

    fn signal(frames: usize, extra: Option<usize>, vad: &mut Stub) -> Signal {
        let pcm = (0..frames)
            .flat_map(|i| {
                // Vary the PCM of every block so the offsets must be unique.
                let loud = (32..45).contains(&i) || extra.is_some_and(|j| (j..j + 2).contains(&i));
                let value = if loud { 0.05 } else { 0.0005 } + i as f32 * 1e-6;
                (0..FRAME_SAMPLES).map(move |s| if s.is_multiple_of(2) { value } else { -value })
            })
            .collect();
        Signal::infer(pcm, vad)
    }

    #[test]
    fn only_canonical_trials_are_accepted() {
        use std::os::unix::ffi::OsStrExt;
        assert_eq!(settle_ms(None), Ok(None));
        for bad in [
            "", "0", "720", "0800", "+800", "800 ", " 880", "880\n", "800.0", "801",
        ] {
            assert!(settle_ms(Some(OsStr::new(bad))).is_err());
        }
        assert!(settle_ms(Some(OsStr::from_bytes(b"800\xff"))).is_err());
    }

    #[tokio::test]
    async fn settle_selector_changes_the_native_endpoint_and_tail() {
        // Post-wake voice [37,45), 800 ms gap, second voice [55,57).
        // D closes just before the return, E after the return.
        let wave = signal(96, Some(55), &mut Stub::default());
        for (raw, end, state) in [
            (None, 53, "continued"),
            (Some("800"), 55, "continued"),
            (Some("880"), 68, "quiet"),
        ] {
            let settle = settle_ms(raw.map(OsStr::new)).unwrap();
            let clip = trial(&wave, 37 * FRAME_SAMPLES, settle).await.unwrap();
            assert_eq!(clip.start, 21 * FRAME_SAMPLES);
            assert_eq!(clip.end, end * FRAME_SAMPLES);
            assert_eq!(clip.tail, state);
        }
    }

    #[tokio::test]
    async fn same_signal_once_per_wave_and_live_last_frame_verdict() {
        tokio::time::timeout(Duration::from_secs(10), async {
            let mut vad = Stub::default();
            let at = Some(37 * FRAME_SAMPLES);
            let wave = signal(96, None, &mut vad);
            assert!(replay::arm(&wave, None, None).await.is_none());
            let full = replay::arm(&wave, at, None).await.unwrap();
            assert_eq!((vad.resets, vad.calls), (1, 96));
            assert_eq!(full.tail, "quiet");
            assert!(full.start <= 32 * FRAME_SAMPLES && full.end >= 45 * FRAME_SAMPLES);
            assert!(full.end.is_multiple_of(FRAME_SAMPLES));
            let endpoint = full.end / FRAME_SAMPLES;
            let mut calls = 96;
            // Exactly zero, 23, and 24 post-endpoint frames. Also require a
            // speech pair ending *on* the last input frame to change the tail.
            for (count, extra, state) in [
                (0, None, "unknown"),
                (23, None, "unknown"),
                (24, None, "quiet"),
                (24, Some(endpoint + 22), "continued"),
            ] {
                let other = signal(endpoint + count, extra, &mut vad);
                calls += endpoint + count;
                let got = replay::arm(&other, at, None).await.unwrap();
                assert_eq!(
                    (got.start, got.end, got.cut),
                    (full.start, full.end, full.cut)
                );
                assert_eq!(got.pcm, full.pcm);
                assert_eq!(got.tail, state);
            }
            assert_eq!((vad.resets, vad.calls), (5, calls));
        })
        .await
        .unwrap();
    }
}
