//! LP2. Characterize quiet primary pressure at a fixed voice onset.
//! Only synthetic markers. See tests-v2/voice_lab/QUIET_PRESSURE.md.
#![cfg(feature = "voice-lab")]
#![allow(clippy::unwrap_used)]

use inputs::{Score, Wave};
use nexa_audiod::dsp::{FRAME_SAMPLES, frame_duration, frame_rms};
use ring::digest::{SHA256, digest};
use serde_json::{Value, json};
use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Duration;

// Share LP1's actual ring fence, frame counters, RoomPipeline and local
// subscriber. Supply only in-memory doubles, never its cache/file loader.
#[path = "late_pressure/replay.rs"]
mod replay;

mod inputs {
    use std::sync::Arc;

    #[derive(Clone, Copy)]
    pub(super) struct Score {
        pub vad: u32,
        pub primary: u32,
    }

    #[derive(Clone)]
    pub(super) struct Wave {
        pub pcm: Arc<[f32]>,
        pub scores: Arc<[Score]>,
    }
}

const FRAMES: usize = 128;
const ANCHOR: usize = 32;
const WORD: usize = 6;
const GAPS: [usize; 11] = [24, 28, 29, 30, 31, 32, 33, 34, 35, 38, 42];
const PULSE: f32 = 0.99; // Applied only by replay::arm, on quiet PCM.
const OWN: f32 = 0.90;
const VAD: f32 = 0.95;
const BACKGROUND: f32 = 0.001;
const LEVELS: [f32; 3] = [1. / 16., 1. / 32., 3. / 64.];

fn sha(data: &[u8]) -> String {
    let mut out = String::with_capacity(64);
    for b in digest(&SHA256, data).as_ref() {
        write!(out, "{b:02x}").unwrap();
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    Joined = 0,
    Paused = 1,
    Quiet = 2,
}

#[derive(Clone, Copy, Debug)]
struct Signal {
    shape: Shape,
    gap: usize,
}

impl Signal {
    fn onset(self) -> usize {
        ANCHOR + self.gap
    }

    fn starts(self) -> [usize; 3] {
        let verb = self.onset() + WORD + if self.shape == Shape::Paused { 3 } else { 0 };
        [self.onset(), verb, verb + WORD]
    }

    fn level(self, index: usize) -> f32 {
        if self.shape == Shape::Quiet {
            return BACKGROUND;
        }
        self.starts()
            .iter()
            .position(|&start| (start..start + WORD).contains(&index))
            .map_or(BACKGROUND, |word| LEVELS[word])
    }

    fn pcm(self) -> Arc<[f32]> {
        let mut pcm = Vec::with_capacity(FRAMES * FRAME_SAMPLES);
        for index in 0..FRAMES {
            let level = self.level(index);
            // Alternate polarity every 32 samples. Flip whole 64-sample
            // cycles to encode the relative frame number without changing
            // the RMS, DC balance or speech template at different offsets.
            let marker = u8::try_from(index + FRAMES - self.onset()).unwrap();
            let frame: [f32; FRAME_SAMPLES] = std::array::from_fn(|i| {
                let flip = marker & (1 << ((i / 64) % 8)) != 0;
                if (i % 64 < 32) ^ flip { level } else { -level }
            });
            assert_eq!(frame_rms(&frame), level);
            pcm.extend_from_slice(&frame);
        }
        pcm.into()
    }

    fn wave(self, pcm: &Arc<[f32]>, lag: usize) -> Wave {
        let mut scores: Vec<_> = (0..FRAMES)
            .map(|i| Score {
                vad: if self.level(i) == BACKGROUND {
                    0
                } else {
                    VAD.to_bits()
                },
                primary: 0,
            })
            .collect();
        if lag != 0 {
            // Complete five or eight frames from onset. In the paused
            // template, index +7 has zero VAD and unchanged quiet RMS.
            let index = self.onset() + lag - 1;
            let quiet = self.shape == Shape::Quiet || (self.shape == Shape::Paused && lag == 8);
            assert_eq!(scores[index].vad == 0, quiet);
            scores[index].primary = OWN.to_bits();
        }
        assert_eq!(self.level(ANCHOR), BACKGROUND);
        assert_eq!(scores[ANCHOR].vad, 0);
        assert_eq!(scores[ANCHOR].primary, 0);
        Wave {
            pcm: pcm.clone(),
            scores: scores.into(),
        }
    }
}

fn pin(wave: &Wave, pulse: bool) -> String {
    let mut bytes = Vec::with_capacity(FRAMES * 8);
    for (i, frame) in wave.scores.iter().enumerate() {
        bytes.extend(frame.vad.to_le_bytes());
        let score = if pulse && i == ANCHOR {
            PULSE.to_bits()
        } else {
            frame.primary
        };
        bytes.extend(score.to_le_bytes());
    }
    sha(&bytes)
}

fn number(field: &Value) -> usize {
    usize::try_from(field.as_u64().unwrap()).unwrap()
}

fn publication(signal: Signal, clip: &Value, trigger: usize, selected: usize) -> [i64; 8] {
    let peak = number(&clip["score"]);
    let source = if trigger == ANCHOR {
        assert_eq!(peak, PULSE.to_bits() as usize);
        1
    } else {
        assert_eq!(peak, OWN.to_bits() as usize);
        2
    };
    let start = number(&clip["start"]);
    let end = number(&clip["end"]);
    assert!(start <= trigger * FRAME_SAMPLES && trigger * FRAME_SAMPLES < end);
    assert_eq!(end.div_ceil(FRAME_SAMPLES), selected + 1);
    let origin = signal.onset() * FRAME_SAMPLES;
    let [name, verb, object] = signal.starts().map(|frame| {
        let first = frame * FRAME_SAMPLES;
        let last = first + WORD * FRAME_SAMPLES;
        last.min(end).saturating_sub(first.max(start)) as i64
    });
    [
        source,
        start as i64 - origin as i64,
        end as i64 - origin as i64,
        i64::from(clip["cut"].as_bool().unwrap()),
        i64::from((start..end).contains(&origin)),
        name,
        verb,
        object,
    ]
}

type Row = [i64; 30];

fn summarize(signal: Signal, lag: usize, pulse: bool, run: &Value) -> Row {
    let t = &run["timeline"];
    let clips = run["clips"].as_array().unwrap();
    let voiced = if signal.shape == Shape::Quiet {
        0
    } else {
        3 * WORD
    };
    assert_eq!(t["states"], "N".repeat(FRAMES));
    assert_eq!(t["voice"], json!([voiced, 0, 0]));
    assert_eq!(t["blocked"], json!([]));
    assert_eq!(t["yielded"], json!([]));
    assert_eq!(number(&t["dropped"]), 0);
    assert_eq!(number(&t["published"]), clips.len());

    let events = ["detected", "no_speech", "incomplete", "selected"].map(|key| {
        t[key]
            .as_array()
            .unwrap()
            .iter()
            .map(number)
            .collect::<Vec<_>>()
    });
    let [detected, rejected, incomplete, selected] = &events;
    let scheduled: Vec<_> = [
        pulse.then_some(ANCHOR),
        (lag != 0).then(|| signal.onset() + lag - 1),
    ]
    .into_iter()
    .flatten()
    .collect();
    assert_eq!(detected.first(), scheduled.first());
    assert!(detected.iter().all(|i| scheduled.contains(i)));
    let mut ends: Vec<_> = rejected
        .iter()
        .chain(incomplete)
        .chain(selected)
        .copied()
        .collect();
    ends.sort_unstable();
    assert_eq!(detected.len(), ends.len());
    assert_eq!(selected.len(), clips.len());
    for (i, (&begin, &end)) in detected.iter().zip(&ends).enumerate() {
        assert!(begin < end && end < FRAMES);
        assert!(i == 0 || ends[i - 1] < begin);
    }

    let mut row = [0; 30];
    row[..5].copy_from_slice(&[
        signal.shape as i64,
        signal.gap as i64,
        lag as i64,
        i64::from(pulse),
        FRAMES as i64,
    ]);
    for (slots, positions) in row[5..13].as_chunks_mut::<2>().0.iter_mut().zip(&events) {
        assert!(positions.len() <= 2);
        slots.fill(-1);
        for (slot, &frame) in slots.iter_mut().zip(positions) {
            *slot = frame.checked_sub(ANCHOR).unwrap() as i64;
        }
    }
    row[13] = clips.len() as i64;
    for (i, (clip, &end)) in clips.iter().zip(selected).enumerate() {
        let begin = detected[ends.binary_search(&end).unwrap()];
        let offset = 14 + 8 * i;
        row[offset..offset + 8].copy_from_slice(&publication(signal, clip, begin, end));
    }

    if signal.shape == Shape::Quiet {
        assert_eq!(*detected, scheduled);
        assert_eq!(
            *rejected,
            scheduled.iter().map(|&i| i + 32).collect::<Vec<_>>()
        );
        assert!(clips.is_empty());
    } else if !pulse && lag == 0 {
        assert!(detected.is_empty() && clips.is_empty());
    } else if !pulse {
        let word = (WORD * FRAME_SAMPLES) as i64;
        assert_eq!(clips.len(), 1);
        assert_eq!(row[14], 2);
        assert_eq!(row[17..22], [0, 1, word, word, word]);
    }
    row
}

async fn pair(signal: Signal, wave: &Wave, lag: usize) -> [Row; 2] {
    let run = |pulse: bool| async move {
        let expected = pin(wave, pulse);
        replay::arm(wave, signal.gap, pulse.then_some(ANCHOR), &expected).await
    };
    let control = run(false).await;
    let pressure = run(true).await;
    assert_eq!(pressure, run(true).await, "{signal:?} lag={lag}");
    assert_eq!(control, run(false).await, "{signal:?} lag={lag}");
    [
        summarize(signal, lag, false, &control),
        summarize(signal, lag, true, &pressure),
    ]
}

#[tokio::test]
#[ignore = "opt-in LP2 synthetic voice-onset and quiet-pulse characterization"]
async fn synthetic_onset_after_quiet_pressure() {
    assert_eq!(frame_duration(FRAME_SAMPLES), Duration::from_millis(80));
    assert_eq!(FRAME_SAMPLES, 1_280);
    let mut rows = Vec::new();
    for shape in [Shape::Joined, Shape::Paused, Shape::Quiet] {
        let (gaps, lags): (&[usize], &[usize]) = if shape == Shape::Quiet {
            (&[42], &[0, 8])
        } else {
            (&GAPS, &[0, 5, 8])
        };
        for &gap in gaps {
            let signal = Signal { shape, gap };
            let pcm = signal.pcm();
            for &lag in lags {
                let wave = signal.wave(&pcm, lag);
                let pair = tokio::time::timeout(Duration::from_secs(30), pair(signal, &wave, lag))
                    .await
                    .unwrap();
                rows.extend(pair);
            }
        }
    }
    assert_eq!(rows.len(), 136);
    for row in rows {
        println!("{}", row.map(|n| n.to_string()).join(" "));
    }
}
