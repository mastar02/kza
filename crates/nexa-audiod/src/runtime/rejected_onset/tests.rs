//! No microphone, actor, transport or identity. The rejected endpoint is
//! represented by distinct PCM markers and a second synthetic channel.
#![allow(clippy::unwrap_used)]

use super::*;
use crate::{arbiter::WakeArbiter, ring::capture_ring};
use std::time::Duration;

struct Attempt {
    at: AmbientStamp,
    boundary: Boundary,
    arbiter: WakeArbiter,
    channels: bool,
}

impl Attempt {
    fn new() -> Self {
        Self {
            at: AmbientStamp::now(),
            boundary: Boundary::default(),
            arbiter: WakeArbiter::default(),
            channels: true,
        }
    }

    fn observation(&self, index: u64, raw: i16) -> Observation {
        let mut bound = self.at;
        bound.at += Duration::from_millis(80 * index);
        bound.unix_ms += 80 * index;
        bound.source_bound_ms += 80 * index;
        let rms = f32::from(raw) / 32768.0;
        let speech = if raw > 100 { 0.9 } else { 0.01 };
        let channels = self.channels.then(|| {
            let (mut tx, mut rx) = capture_ring();
            rx.compare_during(Some(31));
            assert!(
                tx.try_push_stereo(
                    &[rms; FRAME_SAMPLES],
                    &[raw, -41].repeat(FRAME_SAMPLES),
                    0,
                    Some(31),
                )
                .is_ok()
            );
            let mut out = [0.; FRAME_SAMPLES];
            assert_eq!(rx.try_read(&mut out), FRAME_SAMPLES);
            rx.take_channels(Some(31))
                .unwrap()
                .classify(speech, false)
                .unwrap()
        });
        Observation {
            origin: FrameOrigin {
                index,
                bound,
                channels,
            },
            speech,
            rms,
            level: 0.004,
        }
    }

    fn previous(
        &mut self,
        alter: impl Fn(u64, &mut Option<Observation>),
        finish: EndpointDecision,
        peer: bool,
    ) {
        let mut clip = Recording::new(UtteranceKind::Command, 0.9);
        let claim = self.arbiter.begin("a", self.at.at, 0.90, 0.001);
        let mut rival = None;
        for i in 1..=33 {
            let raw = match i {
                32 => 1111,
                33 => 2222,
                _ => 33,
            };
            let o = self.observation(i, raw);
            let mut input = Some(o);
            alter(i, &mut input);
            clip.append_stamped(&[o.rms; FRAME_SAMPLES], Some(o.origin));
            if i == 1 {
                self.boundary.begin(input, &claim, &clip, 0, true);
            } else {
                self.boundary.step(input, true);
            }
            if peer && i == 17 {
                rival = Some(self.arbiter.begin("b", o.origin.bound.at, 0.72, 0.02));
            }
        }
        if let Some(r) = rival {
            r.reject_endpoint()
        }
        self.boundary.rejected(finish, &claim, &clip);
        claim.reject_endpoint();
    }

    fn ready() -> Self {
        let mut a = Self::new();
        a.previous(|_, _| {}, EndpointDecision::NoSpeech, false);
        assert!(matches!(a.boundary.0, Some(State::Waiting(_))));
        a
    }

    fn next(&mut self, n: u64, edit: impl FnOnce(&mut Recording)) -> Recording {
        let o = self.observation(n, 3333);
        let mut clip = Recording::new(UtteranceKind::Command, 0.81);
        let claim = self.arbiter.begin("a", o.origin.bound.at, 0.81, o.rms);
        clip.time = o.origin.bound.unix_ms;
        clip.append_stamped(&[o.rms; FRAME_SAMPLES], Some(o.origin));
        self.boundary.begin(Some(o), &claim, &clip, 0, false);
        for (i, raw) in [4444, 33].into_iter().enumerate() {
            let p = self.observation(n + i as u64 + 1, raw);
            clip.append_stamped(&[p.rms; FRAME_SAMPLES], Some(p.origin));
            self.boundary.step(Some(p), true);
        }
        let expected = clip.decision_rms();
        clip.uncontested_wake = true;
        edit(&mut clip);
        self.boundary.selected(&mut clip);
        assert_eq!(expected.to_bits(), clip.decision_rms().to_bits());
        assert!(self.boundary.0.is_none());
        clip
    }
}

#[test]
fn two_context_frames_keep_exact_channels_time_order_and_decision_rms() {
    for channels in [true, false] {
        let mut a = Attempt::new();
        a.channels = channels;
        a.previous(|_, _| {}, EndpointDecision::NoSpeech, false);
        let clip = a.next(34, |_| {});
        let markers = [1111i16, 2222, 3333, 4444, 33];
        assert_eq!(clip.samples.len(), FRAME_SAMPLES * markers.len());
        assert_eq!(clip.onset_samples, FRAME_SAMPLES * 2);
        assert_eq!(clip.time, a.at.unix_ms + 34 * 80);
        assert_eq!(
            clip.audio_start_bound(a.observation(37, 33).origin.bound),
            a.at.source_bound_ms + 32 * 80
        );
        for (b, raw) in clip
            .samples
            .as_chunks::<FRAME_SAMPLES>()
            .0
            .iter()
            .zip(markers)
        {
            assert_eq!(*b, [f32::from(raw) / 32768.; FRAME_SAMPLES]);
        }
        if channels {
            let totals = clip.channels.unwrap();
            assert_eq!(totals.generation, 31);
            let card = totals.report(clip.samples.len()).unwrap();
            assert_eq!(card.voice_frames, 4);
            assert_eq!(card.background_frames, 1);
            let power = markers
                .map(|v| u64::from(v.unsigned_abs()).pow(2))
                .iter()
                .sum::<u64>();
            assert_eq!(
                card.energy,
                [
                    power * FRAME_SAMPLES as u64,
                    41 * 41 * 5 * FRAME_SAMPLES as u64
                ]
            );
        } else {
            assert!(clip.channels.is_none());
        }
    }
}

#[test]
fn earlier_voice_noise_or_uncertainty_veto_the_entire_transfer() {
    for index in [1, 2, 17, 31, 32, 33] {
        for (vad, rms) in [
            (0.2, 0.001),
            (0.4, 0.04),
            (0.7, 0.001),
            (0.0, 0.06),
            (0.0, 0.0),
            (f32::NAN, 0.08),
            (1.0, f32::NAN),
        ] {
            let mut a = Attempt::new();
            a.channels = false;
            a.previous(
                |i, x| {
                    if i == index {
                        let o = x.as_mut().unwrap();
                        (o.speech, o.rms) = (vad, rms);
                    }
                },
                EndpointDecision::NoSpeech,
                false,
            );
            assert!(a.boundary.0.is_none(), "{index} {vad} {rms}");
        }
        let mut a = Attempt::new();
        a.previous(
            |i, x| {
                if i == index {
                    *x = None
                }
            },
            EndpointDecision::NoSpeech,
            false,
        );
        assert!(a.boundary.0.is_none());
    }
}

#[test]
fn no_reuse_after_another_claim_in_either_position_or_after_a_veto() {
    let mut a = Attempt::new();
    a.previous(|_, _| {}, EndpointDecision::NoSpeech, true);
    assert_eq!(a.next(34, |_| {}).onset_samples, 0);
    let mut a = Attempt::ready();
    a.arbiter.begin("b", a.at.at, 0.6, 0.1).reject_silence();
    assert_eq!(a.next(34, |_| {}).onset_samples, 0);
    for finish in [
        EndpointDecision::IncompleteAtMax,
        EndpointDecision::Complete,
    ] {
        let mut a = Attempt::new();
        a.previous(|_, _| {}, finish, false);
        assert_eq!(a.next(34, |_| {}).onset_samples, 0);
    }
    for variant in 0..5 {
        let mut a = Attempt::ready();
        let out = a.next(34, |c| match variant {
            0 => c.uncontested_wake = false,
            1 => c.ambiguous_source = true,
            2 => c.follow_up_of = Some(uuid::Uuid::new_v4()),
            3 => c.leading_speech_cut = true,
            _ => c.kind = UtteranceKind::RecoveredCommand,
        });
        assert_eq!(out.onset_samples, 0);
        assert_eq!(out.samples.len(), 3 * FRAME_SAMPLES);
        assert_eq!(out.leading_speech_cut, variant == 3);
    }
}

#[test]
fn observation_loss_change_of_listener_or_shifted_clock_cannot_join_two_turns() {
    for mode in 0..7 {
        let mut a = Attempt::ready();
        let o = a.observation(34, 3000);
        match mode {
            0 => a.boundary.step(Some(o), false),
            1 => a.boundary.clear(),
            2 => a.boundary.step(None, true),
            3 => a.at.unix_ms += 4,
            4 => a.boundary.step(Some(a.observation(34, 33)), true),
            5 => a.arbiter = WakeArbiter::default(),
            _ => (),
        }
        assert_eq!(
            a.next(if mode == 6 { 35 } else { 34 }, |_| {})
                .onset_samples,
            0
        );
    }
}
