//! Synthetic source, speaker conversion, delayed reflections and exact clip accounting.

use super::*;
use ring::digest::{SHA256, digest};
use std::io::Cursor;
use std::path::Path;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Sample {
    id: String,
    sha256: String,
    pub onset: usize,
    pub end: usize,
    samples: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Trial {
    pub source: usize,
    pub reply: usize,
    pub user: bool,
    pub lead: usize,
    pub gain: u16,
    pub delay_ms: usize,
}

pub(super) struct Signal {
    pcm: Vec<f32>,
    speech: Vec<bool>,
}

impl Sample {
    pub fn load(&self, bank: &Path, vad: &mut Silero) -> Signal {
        let id = self.id.as_bytes();
        assert!(
            id.len() == 12
                && id.starts_with(b"tune-")
                && matches!(id[5], b'0'..=b'2')
                && id[6] == b'-'
                && id[7..10].iter().all(u8::is_ascii_digit)
                && id[10] == b'-'
                && matches!(id[11], b'0' | b'1')
        );
        let path = bank.join(format!("{}.wav", self.id));
        assert!(path.is_file() && !path.is_symlink());
        let bytes = std::fs::read(path).unwrap();
        let hash = digest(&SHA256, &bytes);
        assert_eq!(self.sha256.len(), 64);
        for (pair, byte) in self
            .sha256
            .as_bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .zip(hash.as_ref())
        {
            assert_eq!(
                u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap(),
                *byte
            );
        }
        let mut wav = hound::WavReader::new(Cursor::new(bytes)).unwrap();
        let spec = wav.spec();
        assert_eq!(
            (spec.sample_rate, spec.channels, spec.bits_per_sample),
            (16_000, 1, 16)
        );
        let pcm: Vec<_> = wav
            .samples::<i16>()
            .map(|s| f32::from(s.unwrap()) / 32768.)
            .collect();
        assert_eq!(pcm.len(), self.samples);
        assert!(
            self.samples.is_multiple_of(FRAME_SAMPLES)
                && self.onset >= 16 * FRAME_SAMPLES
                && self.onset < self.end
                && self.end + 66 * FRAME_SAMPLES <= self.samples
        );
        // Keep the denominator independent of playback, the echo veto and
        // which regions the wake detector actually managed to capture.
        vad.reset();
        let speech = pcm
            .as_chunks::<FRAME_SAMPLES>()
            .0
            .iter()
            .map(|b| vad.speech_probability(b).unwrap() >= 0.5)
            .collect();
        Signal { pcm, speech }
    }

    pub fn answer<'a>(&self, audio: &'a Signal) -> &'a [f32] {
        &audio.pcm[self.onset..self.end]
    }
}

pub(super) struct Mix<'a> {
    pub source: &'a Sample,
    dry: &'a Signal,
    answer: &'a [f32],
    trial: &'a Trial,
    pub first: usize,
    pub end: usize,
    pub injected: Vec<f32>,
}

impl<'a> Mix<'a> {
    pub fn new(samples: &'a [Sample], signals: &'a [Signal], trial: &'a Trial) -> Self {
        let source = &samples[trial.source];
        let dry = &signals[trial.source];
        let answer = samples[trial.reply].answer(&signals[trial.reply]);
        let first = source.onset / FRAME_SAMPLES - trial.lead;
        let end = source.end.div_ceil(FRAME_SAMPLES) + 8;
        assert!(first > 0 && end < source.samples / FRAME_SAMPLES);
        assert!(trial.gain == 0 || trial.delay_ms >= 80);
        Self {
            source,
            dry,
            answer,
            trial,
            first,
            end,
            injected: Vec::with_capacity(source.samples),
        }
    }

    pub fn frames(&self) -> usize {
        self.source.samples / FRAME_SAMPLES
    }

    // The speaker runs at 24 kHz. Resample the same 16 kHz answer by 3/2,
    // not the incoming user. Wrap only inside the synthetic answer.
    pub fn packet(&self, n: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(1920 * 4);
        for i in 0..1920 {
            let pos = (n - self.first) * FRAME_SAMPLES + i * 2 / 3;
            let a = self.answer[pos % self.answer.len()];
            let b = self.answer[(pos + 1) % self.answer.len()];
            let f = (i * 2 % 3) as f32 / 3.;
            bytes.extend_from_slice(&(a + (b - a) * f).to_le_bytes());
        }
        bytes
    }

    pub fn input(&mut self, n: usize, emitted_until: usize) -> Vec<f32> {
        let start = self.first * FRAME_SAMPLES;
        let stop = emitted_until * FRAME_SAMPLES;
        let delay = self.trial.delay_ms * 16;
        let gain = f32::from(self.trial.gain) / 1000.;
        let mut frame = Vec::with_capacity(FRAME_SAMPLES);
        for i in n * FRAME_SAMPLES..(n + 1) * FRAME_SAMPLES {
            // The negative reuses only the frozen pre-onset noise. The
            // positive uses the entire original signal, including the tail.
            let at = if self.trial.user {
                i
            } else {
                i % self.source.onset
            };
            let reflected = |offset: usize| {
                i.checked_sub(offset)
                    .filter(|&k| k >= start && k < stop)
                    .map_or(0., |k| self.answer[(k - start) % self.answer.len()])
            };
            let echo = gain * (reflected(delay) + 0.14 * reflected(delay + 13 * 16));
            frame.push((self.dry.pcm[at] + echo).clamp(-1., 1.));
        }
        self.injected.extend_from_slice(&frame);
        frame
    }

    // Match each nonzero chunk exactly, even if intervening echo frames
    // were blanked. Credit only one unambiguous, ordered occurrence per
    // input frame, within the first publication. Never reconstruct speech.
    pub fn coverage(&self, first: Option<&AudioUtterance>) -> Value {
        if !self.trial.user {
            return Value::Null;
        }
        let mut kept = vec![0_usize; self.frames()];
        let mut unmatched = 0;
        let mut previous = None;
        if let Some(u) = first {
            assert_eq!(u.sample_rate, 16_000);
            assert!(u.pcm_f32le.len().is_multiple_of(4));
            let samples: Vec<_> = u
                .pcm_f32le
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            for chunk in samples.chunks(FRAME_SAMPLES) {
                if chunk.iter().all(|x| *x == 0.) {
                    continue;
                }
                let mut matches = self
                    .injected
                    .as_chunks::<FRAME_SAMPLES>()
                    .0
                    .iter()
                    .enumerate()
                    .filter_map(|(i, block)| block.starts_with(chunk).then_some(i));
                if let Some(index) = matches.next()
                    && matches.next().is_none()
                    && previous.is_none_or(|last| index > last)
                {
                    kept[index] = chunk.len();
                    previous = Some(index);
                } else {
                    unmatched += 1;
                }
            }
        }
        let mut spoken = 0;
        let mut spoken_kept = 0;
        let mut retained = 0;
        let mut prefix = 0;
        let mut first_sample = self.source.end;
        for i in self.source.onset..self.source.end {
            let voice = self.dry.speech[i / FRAME_SAMPLES];
            spoken += usize::from(voice);
            if i % FRAME_SAMPLES < kept[i / FRAME_SAMPLES] {
                first_sample = first_sample.min(i);
                retained += 1;
                spoken_kept += usize::from(voice);
                prefix += usize::from(i - self.source.onset < 4 * FRAME_SAMPLES);
            }
        }
        json!({
            "samples":self.source.end-self.source.onset,"retained":retained,
            "leading_lost":first_sample-self.source.onset,"prefix_kept":prefix,
            "speech":spoken,"speech_kept":spoken_kept,"unmatched_chunks":unmatched,
        })
    }
}

fn fixture() -> ([Sample; 2], [Signal; 2], Trial) {
    let sample = || Sample {
        id: String::new(),
        sha256: String::new(),
        onset: 16 * FRAME_SAMPLES,
        end: 20 * FRAME_SAMPLES,
        samples: 32 * FRAME_SAMPLES,
    };
    let signal = |value| Signal {
        pcm: vec![value; 32 * FRAME_SAMPLES],
        speech: vec![true; 32],
    };
    (
        [sample(), sample()],
        [signal(0.), signal(0.5)],
        Trial {
            source: 0,
            reply: 1,
            user: true,
            lead: 4,
            gain: 200,
            delay_ms: 80,
        },
    )
}

#[test]
fn interruption_keeps_only_the_real_delay_and_reflection_in_flight() {
    let (samples, signals, trial) = fixture();
    let mut mix = Mix::new(&samples, &signals, &trial);
    // Exactly one 80 ms speaker block was written before cancellation.
    assert!(mix.input(12, 12).iter().all(|x| *x == 0.));
    let main = mix.input(13, 13);
    assert!((main[0] - 0.1).abs() < 1e-6);
    assert!((main[208] - 0.114).abs() < 1e-6);
    let tail = mix.input(14, 13);
    assert!((tail[207] - 0.014).abs() < 1e-6);
    assert!(tail[208..].iter().all(|x| *x == 0.));
    assert!(mix.input(15, 13).iter().all(|x| *x == 0.));
}

#[test]
fn blanked_or_repeated_frames_never_inflate_retention() {
    let (samples, signals, trial) = fixture();
    let mut mix = Mix::new(&samples, &signals, &trial);
    mix.injected = (1..=32)
        .flat_map(|i| [i as f32 / 64.; FRAME_SAMPLES])
        .collect();
    let clip = AudioUtterance {
        sample_rate: 16_000,
        pcm_f32le: [0, 18, 18, 20]
            .into_iter()
            .flat_map(|i| (i as f32 / 64.).to_le_bytes().repeat(FRAME_SAMPLES))
            .collect(),
        ..Default::default()
    };
    let c = mix.coverage(Some(&clip));
    assert_eq!(c["samples"], 4 * FRAME_SAMPLES);
    assert_eq!(c["retained"], 2 * FRAME_SAMPLES);
    assert_eq!(c["leading_lost"], FRAME_SAMPLES);
    assert_eq!(c["speech_kept"], 2 * FRAME_SAMPLES);
    assert_eq!(c["unmatched_chunks"], 1);
    assert_eq!(mix.coverage(None)["retained"], 0);
}

#[tokio::test]
async fn in_process_rpc_proves_completion_and_barge_in_without_models() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (samples, signals, trial) = fixture();
        let mix = Mix::new(&samples, &signals, &trial);
        for interrupt in [true, false] {
            let mut output = playback::Playback::new(mix.first);
            for n in mix.first..=mix.end {
                output.advance(&mix, n).await;
                if interrupt && n == mix.first {
                    for i in 1..=3 {
                        let hits = output
                            .service
                            .observe_capture_frame("escritorio", 0, &[0.04; FRAME_SAMPLES])
                            .unwrap();
                        assert_eq!(hits, usize::from(i == 3));
                    }
                }
            }
            assert!(output.finished());
            assert_eq!(output.interrupted.is_some(), interrupt);
        }
    })
    .await
    .unwrap();
}
