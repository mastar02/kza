//! RW2-R. Hash real WakeBank outputs before any model, from synthetic PCM only.
#![cfg(feature = "voice-lab")]
#![allow(clippy::unwrap_used)]

use std::fmt::Write;
use std::sync::atomic::{AtomicUsize, Ordering};

use nexa_audiod::dsp::FRAME_SAMPLES as FRAME;
use nexa_audiod::traits::{AudioError, WakeEngine};
use nexa_audiod::wake_bank::WakeBank;
use ring::digest::{Context, SHA256};
use serde_json::{Value, json};

const LEAD: usize = 30;
const TAIL: usize = 10;
const LENGTHS: [usize; 12] = [
    1, 9, 10, 11, 1279, 1280, 1281, 6400, 11520, 12799, 191999, 192000,
];

fn synthetic(i: usize) -> f32 {
    let value = match i {
        0 => i16::MIN,
        1 => i16::MAX,
        2 => 0,
        3 => -1,
        4 => 1,
        _ => {
            let j = i as u64;
            (((40503 * j + 97 * (j >> 16)) % 65536) as i32 - 32768) as i16
        }
    };
    f32::from(value) / 32768.0
}

fn hex(hash: Context) -> String {
    let mut encoded = String::with_capacity(64);
    for b in hash.finish().as_ref() {
        write!(encoded, "{b:02x}").unwrap();
    }
    encoded
}

struct Tap<'a> {
    source: &'a AtomicUsize,
    rate: usize,
    blocks: usize,
    all: Context,
    scored: Context,
    converted: Context,
}

impl<'a> Tap<'a> {
    fn new(source: &'a AtomicUsize, rate: usize) -> Self {
        Self {
            source,
            rate,
            blocks: 0,
            all: Context::new(&SHA256),
            scored: Context::new(&SHA256),
            converted: Context::new(&SHA256),
        }
    }

    fn report(self) -> Value {
        let count = self.source.load(Ordering::Relaxed);
        let ignored = LEAD * self.rate / 10;
        assert_eq!(self.blocks, count * self.rate / 10);
        json!({
            "rate": self.rate, "blocks": self.blocks, "ignored": ignored,
            "scored": self.blocks - ignored,
            "unemitted_samples": count * FRAME * self.rate / 10 - self.blocks * FRAME,
            "pcm_f32le_sha256": hex(self.all),
            "scored_f32le_sha256": hex(self.scored),
            "trunc32767_f32le_sha256": hex(self.converted),
        })
    }
}

impl WakeEngine for &mut Tap<'_> {
    fn wake_score(&mut self, samples: &[f32]) -> Result<f32, AudioError> {
        assert_eq!(samples.len(), FRAME);
        self.blocks += 1;
        // Check exactly which source call emitted this block, including
        // every tenth/fifth call that completes two output blocks.
        assert_eq!(
            self.source.load(Ordering::Relaxed),
            (self.blocks * 10).div_ceil(self.rate),
        );
        let mut bytes = [0; FRAME * 4];
        for (word, sample) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(samples) {
            *word = sample.to_le_bytes();
        }
        self.all.update(&bytes);
        if self.blocks <= LEAD * self.rate / 10 {
            assert!(bytes.iter().all(|&b| b == 0));
        } else {
            self.scored.update(&bytes);
        }
        // Diagnostic only: reproduce the subsequent OpenWakeWord conversion,
        // before the spectrogram's 480-sample overlap.
        for (word, &sample) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(samples) {
            *word = (sample.clamp(-1.0, 1.0) * 32767.0).trunc().to_le_bytes();
        }
        self.converted.update(&bytes);
        Ok(0.0)
    }
}

fn reference(n: usize) -> Value {
    let source = AtomicUsize::new(0);
    let mut taps = [10, 11, 12].map(|rate| Tap::new(&source, rate));
    let [primary, a, b] = &mut taps;
    let mut bank = WakeBank::new(primary, Some([a, b]));
    let count = LEAD + n.div_ceil(FRAME) + TAIL;
    for i in 0..count {
        let mut frame = [0.0; FRAME];
        if i >= LEAD {
            let offset = (i - LEAD) * FRAME;
            for (j, dst) in frame.iter_mut().take(n.saturating_sub(offset)).enumerate() {
                *dst = synthetic(offset + j);
            }
        }
        source.store(i + 1, Ordering::Relaxed);
        assert_eq!(bank.wake_score(&frame).unwrap(), 0.0);
        assert_eq!(bank.additional_score(), Some(0.0));
    }
    json!({"samples": n, "source_blocks": count, "views": taps.map(Tap::report)})
}

#[test]
fn synthetic_wake_tempo_reference() {
    assert_eq!(FRAME, 1280);
    let result = json!({
        "schema": "nexa-wake-tempo-reference-v1",
        "frame": FRAME, "lead": LEAD, "tail": TAIL,
        "cases": LENGTHS.map(reference),
    });
    println!("\nRW2_REFERENCE={result}");
}
