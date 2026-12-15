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

#[derive(Default, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Mode {
    #[default]
    Ordinary,
    Reference,
    Mention,
    Invocation,
}

#[derive(Clone, Copy, Default, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
enum Acoustics {
    #[default]
    Pair,
    Diffuse,
    Moving,
}

impl Acoustics {
    /// Stress the two-path estimator with a different, hidden impulse
    /// response. All taps are causal and index only emitted speaker samples.
    fn echo(self, elapsed: usize, gain: f32, reflected: impl Fn(usize) -> f32) -> f32 {
        if self == Self::Pair {
            return gain * (reflected(0) + 0.14 * reflected(13 * 16));
        }
        if gain == 0. {
            return 0.;
        }
        let mut shift = 0;
        let mut fraction = 0.;
        let mut scale = gain;
        if self == Self::Moving {
            // Smooth relative clock drift (90 ppm) and a discrete change
            // of path after 960 ms of playback, independent of the speaker.
            let offset = 0.35 + elapsed as f32 * 0.00009;
            shift = offset as usize;
            fraction = offset.fract();
            if elapsed >= 960 * 16 {
                shift += 121;
                scale *= 0.62;
            }
        }
        let mut mixed = 0.;
        for (tap, amplitude) in [
            (0, 1.),
            (73, -0.31),
            (267, 0.26),
            (516, 0.19),
            (1021, -0.13),
            (1711, 0.09),
            (2601, 0.06),
        ] {
            let at = shift + tap;
            let sample = reflected(at);
            mixed += amplitude * (sample + fraction * (reflected(at + 1) - sample));
        }
        if self == Self::Moving {
            // Mild speaker compression, applied only to the echo branch.
            mixed = (mixed * 3.).tanh() / 3.;
        }
        scale * mixed
    }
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
    #[serde(default)]
    mode: Mode,
    #[serde(default)]
    acoustics: Acoustics,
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
    masked: Vec<bool>,
}

impl<'a> Mix<'a> {
    pub fn new(samples: &'a [Sample], signals: &'a [Signal], trial: &'a Trial) -> Self {
        let source = &samples[trial.source];
        let dry = &signals[trial.source];
        let answer = samples[trial.reply].answer(&signals[trial.reply]);
        let first = source.onset / FRAME_SAMPLES - trial.lead;
        let mut end = source.end.div_ceil(FRAME_SAMPLES) + 8;
        match trial.mode {
            Mode::Ordinary => {}
            Mode::Reference => assert!(trial.gain == 0 && trial.delay_ms == 0),
            Mode::Mention | Mode::Invocation => {
                let suffix = if trial.mode == Mode::Mention {
                    "-055-0"
                } else {
                    "-056-0"
                };
                assert!(!trial.user && samples[trial.reply].id.ends_with(suffix));
                // Even short source windows must schedule the entire negative.
                end = end.max(first + answer.len().div_ceil(FRAME_SAMPLES));
            }
        }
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
            masked: vec![false; source.samples / FRAME_SAMPLES],
        }
    }

    pub fn frames(&self) -> usize {
        self.source.samples / FRAME_SAMPLES
    }

    pub fn uses_playback(&self) -> bool {
        self.trial.mode != Mode::Reference
    }

    pub fn observe_vad(&mut self, n: usize, nonzero: bool, silent: bool) {
        // Don't attribute zero-valued input to the veto.
        self.masked[n] = silent && nonzero;
    }

    pub fn masked_frames(&self) -> usize {
        self.masked.iter().filter(|&&v| v).count()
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
            let echo = self
                .trial
                .acoustics
                .echo(i.saturating_sub(start), gain, |tap| reflected(delay + tap));
            frame.push((self.dry.pcm[at] + echo).clamp(-1., 1.));
        }
        self.injected.extend_from_slice(&frame);
        frame
    }

    fn unique_frame(audio: &[f32], chunk: &[f32]) -> Option<usize> {
        let mut matches = audio
            .as_chunks::<FRAME_SAMPLES>()
            .0
            .iter()
            .enumerate()
            .filter_map(|(i, block)| block.starts_with(chunk).then_some(i));
        let at = matches.next()?;
        matches.next().is_none().then_some(at)
    }

    // Match each nonzero chunk exactly, even if intervening echo frames
    // were blanked. Credit only one unambiguous, ordered occurrence per
    // input frame, within the first publication. Never reconstruct speech.
    pub fn coverage(
        &self,
        first: Option<&AudioUtterance>,
        submitted: &[f32],
        original_only: bool,
    ) -> Value {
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
                if let Some(index) = Self::unique_frame(submitted, chunk)
                    && previous.is_none_or(|last| index > last)
                {
                    // A changed block can prove delivery of processed PCM.
                    // It is never credited as the original microphone block.
                    if !original_only || Self::unique_frame(&self.injected, chunk) == Some(index) {
                        kept[index] = chunk.len();
                    }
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
        let mut masked = 0;
        let mut masked_prefix = 0;
        let mut first_sample = self.source.end;
        for i in self.source.onset..self.source.end {
            let voice = self.dry.speech[i / FRAME_SAMPLES];
            spoken += usize::from(voice);
            if self.masked[i / FRAME_SAMPLES] {
                masked += 1;
                masked_prefix += usize::from(i - self.source.onset < 4 * FRAME_SAMPLES);
            } else if i % FRAME_SAMPLES < kept[i / FRAME_SAMPLES] {
                first_sample = first_sample.min(i);
                retained += 1;
                spoken_kept += usize::from(voice);
                prefix += usize::from(i - self.source.onset < 4 * FRAME_SAMPLES);
            }
        }
        json!({
            "samples":self.source.end-self.source.onset,"retained":retained,
            "leading_lost":first_sample-self.source.onset,"prefix_kept":prefix,
            "masked":masked,"masked_prefix":masked_prefix,
            "speech":spoken,"speech_kept":spoken_kept,"unmatched_chunks":unmatched,
        })
    }

    // Oracle used only AFTER the pipeline has shut down. Neither this
    // score nor the dry signal enters the cancellation algorithm.
    pub fn deviation(&self, submitted: &[f32]) -> Value {
        let span = if self.trial.user {
            self.source.onset..self.source.end
        } else {
            0..self.source.samples
        };
        let mut input_error = 0.;
        let mut output_error = 0.;
        for i in span.clone() {
            let at = if self.trial.user {
                i
            } else {
                i % self.source.onset
            };
            let clean = f64::from(self.dry.pcm[at]);
            input_error += (f64::from(self.injected[i]) - clean).powi(2);
            output_error += (f64::from(submitted[i]) - clean).powi(2);
        }
        json!({"samples":span.len(),"input_error":input_error,"output_error":output_error})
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
            mode: Mode::Ordinary,
            acoustics: Acoustics::Pair,
        },
    )
}

#[test]
fn off_grid_echo_is_causal_and_distorted_playback_never_changes_the_source() {
    let (samples, mut signals, mut trial) = fixture();
    signals[1].pcm.fill(0.);
    signals[1].pcm[samples[1].onset] = 0.5;
    trial.acoustics = Acoustics::Diffuse;
    let mut diffuse = Mix::new(&samples, &signals, &trial);
    let at = diffuse.first;
    let stop = at + 1;
    assert!(diffuse.input(at, stop).iter().all(|&v| v == 0.));
    let echo = diffuse.input(at + 1, stop);
    assert_eq!(echo[0], 0.1);
    assert!((echo[73] + 0.031).abs() < 1e-6);
    assert_eq!(echo.iter().filter(|&&x| x != 0.).count(), 5);
    assert_eq!(
        diffuse
            .input(at + 2, stop)
            .iter()
            .filter(|&&x| x != 0.)
            .count(),
        1
    );
    assert_eq!(
        diffuse
            .input(at + 3, stop)
            .iter()
            .filter(|&&x| x != 0.)
            .count(),
        1
    );
    assert!(diffuse.input(at + 4, stop).iter().all(|&v| v == 0.));
    for profile in [Acoustics::Diffuse, Acoustics::Moving] {
        assert_eq!(profile.echo(20_000, 0., |_| 1.), 0.);
        assert_eq!(profile.echo(20_000, 1., |_| 0.), 0.);
    }
    let moving = Acoustics::Moving;
    assert!(moving.echo(400, 1., |_| 1.) < 0.34);
    assert!(moving.echo(20_000, 1., |_| 1.) < 0.21);
    assert!(moving.echo(20_000, 1., |tap| if tap < 121 { 1. } else { 0. }) == 0.);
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
    let c = mix.coverage(Some(&clip), &mix.injected, true);
    assert_eq!(c["samples"], 4 * FRAME_SAMPLES);
    assert_eq!(c["retained"], 2 * FRAME_SAMPLES);
    assert_eq!(c["leading_lost"], FRAME_SAMPLES);
    assert_eq!(c["speech_kept"], 2 * FRAME_SAMPLES);
    assert_eq!(c["unmatched_chunks"], 1);
    assert_eq!(mix.coverage(None, &mix.injected, true)["retained"], 0);
    let processed = mix.injected.clone();
    // Values are one-based. Altering the absent value 19 does not change
    // coverage. Altering delivered value 18 removes exactly one block,
    // despite its duplicate in the published clip.
    mix.injected[18 * FRAME_SAMPLES] += 0.05;
    assert_eq!(
        mix.coverage(Some(&clip), &processed, true)["retained"],
        2 * FRAME_SAMPLES
    );
    mix.injected[17 * FRAME_SAMPLES] += 0.05;
    assert_eq!(
        mix.coverage(Some(&clip), &processed, true)["retained"],
        FRAME_SAMPLES
    );
    assert_eq!(
        mix.coverage(Some(&clip), &processed, false)["retained"],
        2 * FRAME_SAMPLES
    );
    // Processing can also make repeated input frames distinguishable.
    // That still cannot turn them into unique original microphone evidence.
    mix.injected[18 * FRAME_SAMPLES..19 * FRAME_SAMPLES].fill(20. / 64.);
    assert_eq!(mix.coverage(Some(&clip), &processed, true)["retained"], 0);
    assert_eq!(
        mix.coverage(Some(&clip), &processed, false)["retained"],
        2 * FRAME_SAMPLES
    );
}

#[tokio::test]
async fn shadow_uses_baseline_writes_even_when_the_candidate_speaker_is_off() {
    let (samples, signals, trial) = fixture();
    let mut baseline = Mix::new(&samples, &signals, &trial);
    let mut playback = playback::Playback::new(&baseline);
    let mut tape = Vec::new();
    let mut original = comparison::Pass::new(Route::Baseline(Some(&mut tape)));
    for n in 0..baseline.frames() {
        original.frame(n, &mut baseline, &mut playback);
        playback.advance(&baseline, n).await;
    }
    assert!(playback.finished());
    let (_, _, mut inactive) = fixture();
    inactive.mode = Mode::Reference;
    inactive.gain = 0;
    inactive.delay_ms = 0;
    let mut silent = playback::Playback::new(&Mix::new(&samples, &signals, &inactive));
    for route in [Route::Live(&tape), Route::Shadow(&tape)] {
        let fixed = matches!(&route, Route::Shadow(_));
        let mut test = Mix::new(&samples, &signals, &trial);
        let mut pass = comparison::Pass::new(route);
        for n in 0..test.frames() {
            pass.frame(n, &mut test, &mut silent);
        }
        let result = pass.finish(&test, None, json!({}));
        assert_eq!(test.injected == baseline.injected, fixed);
        assert_eq!(result["cancel"]["same_input"], fixed);
        assert_eq!(
            result["cancel"]["active_ns"].as_array().unwrap().is_empty(),
            !fixed
        );
    }
}

#[tokio::test]
async fn reference_has_the_same_microphone_blocks_but_never_opens_output() {
    let (samples, mut signals, mut reference) = fixture();
    let (_, _, mut ordinary) = fixture();
    for (i, x) in signals[0].pcm.iter_mut().enumerate() {
        *x = (i % 131) as f32 / 1024.;
    }
    ordinary.gain = 0;
    ordinary.delay_ms = 0;
    reference.gain = 0;
    reference.delay_ms = 0;
    reference.mode = Mode::Reference;
    for user in [true, false] {
        ordinary.user = user;
        reference.user = user;
        let mut live = Mix::new(&samples, &signals, &ordinary);
        let mut dry = Mix::new(&samples, &signals, &reference);
        let mut output = playback::Playback::new(&dry);
        for n in 0..live.frames() {
            output.advance(&dry, n).await;
            assert!(output.finished() && output.interrupted.is_none());
            assert_eq!(output.emitted_until, dry.first);
            assert_eq!(live.input(n, n), dry.input(n, output.emitted_until));
            let zones = output
                .service
                .get_zones(Request::new(Empty {}))
                .await
                .unwrap()
                .into_inner();
            assert!(!zones.zones[0].speaking);
        }
    }
}

#[test]
fn named_reply_keeps_the_user_absent_and_is_scheduled_in_full() {
    let (mut samples, mut signals, mut trial) = fixture();
    samples[1].id = "tune-1-055-0".into();
    samples[1].onset = FRAME_SAMPLES;
    samples[1].end = 20 * FRAME_SAMPLES;
    signals[0].pcm[samples[0].onset..].fill(0.9);
    trial.mode = Mode::Mention;
    trial.user = false;
    trial.gain = 700;
    let mut mix = Mix::new(&samples, &signals, &trial);
    assert_eq!(mix.end - mix.first, 19);
    for n in 0..mix.frames() {
        let frame = mix.input(n, n.min(mix.end));
        // Only the delayed 0.5 reply at gain 0.7 and its reflection.
        assert!(frame.iter().all(|&x| (0.0..0.4).contains(&x)));
    }
    assert!(mix.injected.iter().any(|&x| x > 0.39));
    assert!(mix.coverage(None, &mix.injected, true).is_null());
}

#[test]
fn masking_requires_nonsilent_input_and_counts_only_the_intersection_with_the_prefix() {
    let (mut samples, signals, trial) = fixture();
    samples[0].onset += 320;
    samples[0].end += 320;
    let mut mix = Mix::new(&samples, &signals, &trial);
    mix.injected = vec![0.; samples[0].samples];
    mix.observe_vad(15, false, true);
    assert_eq!(mix.masked_frames(), 0);
    mix.injected[16 * FRAME_SAMPLES] = 0.01;
    mix.injected[17 * FRAME_SAMPLES] = 0.01;
    mix.observe_vad(16, true, true);
    mix.observe_vad(17, true, false);
    assert_eq!(mix.masked_frames(), 1);
    assert_eq!(
        mix.coverage(None, &mix.injected, true)["masked_prefix"],
        FRAME_SAMPLES - 320
    );
    assert_eq!(
        mix.coverage(None, &mix.injected, true)["masked"],
        FRAME_SAMPLES - 320
    );
}

#[tokio::test]
async fn in_process_rpc_proves_completion_and_barge_in_without_models() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (samples, signals, trial) = fixture();
        let mix = Mix::new(&samples, &signals, &trial);
        for interrupt in [true, false] {
            let mut output = playback::Playback::new(&mix);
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
