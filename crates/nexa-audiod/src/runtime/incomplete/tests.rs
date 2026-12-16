//! Synthetic endpoint boundaries, including the half-frame cap.
#![allow(clippy::unwrap_used)]

use super::*;
use crate::runtime::{FRAME_TIMEOUT, FrameOrigin};
use std::time::Duration;

fn later(mut stamp: AmbientStamp, ms: u64) -> AmbientStamp {
    stamp.at += Duration::from_millis(ms);
    stamp.unix_ms += ms;
    stamp.source_bound_ms += ms;
    stamp
}

struct Attempt {
    clip: Recording,
    endpoint: PostWakeEndpoint,
    frame: u64,
    now: AmbientStamp,
    fence: Boundary,
}

impl Attempt {
    fn at_limit(prefix: usize, voiced: usize, lost: Option<u64>) -> Self {
        let start = AmbientStamp::now();
        let mut clip = Recording::new(UtteranceKind::Command, 0.9);
        clip.time = later(start, prefix as u64 * 80).unix_ms;
        let mut endpoint = PostWakeEndpoint::new(0.001);
        let mut frame = 0;
        let mut decision = EndpointDecision::Listening;
        let mut push = |n: usize, level: f32| {
            frame += 1;
            clip.append_stamped(
                &[level; FRAME_SAMPLES][..n],
                (lost != Some(frame)).then(|| FrameOrigin {
                    index: frame,
                    bound: later(start, (frame - 1) * 80),
                    channels: None,
                }),
            );
        };
        for _ in 0..prefix {
            push(FRAME_SAMPLES, 0.25);
        }
        for i in 0..63 {
            let ms = if i == 62 { 40 } else { 80 };
            push(ms * 16, if i == 62 { -0.25 } else { 0.125 });
            let vad = if i < voiced { 0.9 } else { 0.01 };
            decision = endpoint.observe(0.125, Some(vad), Duration::from_millis(ms as u64));
        }
        assert_eq!(decision, EndpointDecision::IncompleteAtMax);
        Self {
            clip,
            endpoint,
            frame,
            now: later(start, frame * 80),
            fence: Boundary::default(),
        }
    }

    fn candidate(&self) -> Option<Rejected<'_>> {
        self.fence.rejected(
            &self.clip,
            &self.endpoint,
            EndpointDecision::IncompleteAtMax,
            self.frame,
            17,
            self.now,
        )
    }
}

#[test]
fn min_vad_and_full_length_retain_exact_half_frame_and_no_new_audio() {
    for (prefix, voiced, expected) in [(1, 3, 240), (16, 62, 4960), (25, 63, 5000)] {
        let a = Attempt::at_limit(prefix, voiced, None);
        let r = a.candidate().unwrap();
        assert_eq!((r.epoch, r.id, r.vad_voice_ms), (17, a.clip.id, expected));
        assert_eq!(r.captured - r.start, prefix as u64 * 80);
        assert_eq!(r.pcm.len(), prefix * FRAME_SAMPLES + 80_000);
        assert!(r.pcm.ends_with(&[-0.25; FRAME_SAMPLES / 2]));
        assert_eq!(r.pcm.as_ptr(), a.clip.samples.as_ptr());
    }
    for (prefix, voiced) in [(0, 3), (26, 3), (16, 2)] {
        assert!(
            Attempt::at_limit(prefix, voiced, None)
                .candidate()
                .is_none()
        );
    }
}

#[test]
fn every_stamp_and_every_frame_after_the_last_veto_are_required() {
    for missing in [1, 2, 16, 17, 47, 78, 79] {
        assert!(
            Attempt::at_limit(16, 4, Some(missing))
                .candidate()
                .is_none()
        );
    }
    let mut a = Attempt::at_limit(16, 4, None);
    // Move the absolute frame origin forward. A veto just before the
    // pre-roll is fine. One anywhere within it (or later) invalidates it.
    a.frame += 20;
    a.clip.sample_span.as_mut().unwrap().1.index = a.frame;
    a.fence.exclude_through(20);
    assert!(a.candidate().is_some());
    for bad in [21, 36, 37, 98, 99] {
        a.fence.exclude_through(bad);
        a.fence.exclude_through(0);
        assert!(a.candidate().is_none());
    }
}

#[test]
fn reject_followups_truncation_stalls_and_discontinuous_clocks() {
    let mut a = Attempt::at_limit(15, 63, None);
    for decision in [
        EndpointDecision::Listening,
        EndpointDecision::NoSpeech,
        EndpointDecision::Complete,
    ] {
        assert!(
            a.fence
                .rejected(&a.clip, &a.endpoint, decision, a.frame, 17, a.now)
                .is_none()
        );
    }
    assert!(
        a.fence
            .rejected(
                &a.clip,
                &PostWakeEndpoint::new(0.001),
                EndpointDecision::IncompleteAtMax,
                a.frame,
                17,
                a.now
            )
            .is_none()
    );
    for kind in [
        UtteranceKind::Ambient,
        UtteranceKind::FollowUp,
        UtteranceKind::RecoveredCommand,
        UtteranceKind::MultiRateWake,
    ] {
        a.clip.kind = kind;
        assert!(a.candidate().is_none());
    }
    a.clip.kind = UtteranceKind::Command;
    a.clip.follow_up_of = Some(uuid::Uuid::new_v4());
    assert!(a.candidate().is_none());
    a.clip.follow_up_of = None;
    a.clip.leading_speech_cut = true;
    assert!(a.candidate().is_none());
    a.clip.leading_speech_cut = false;
    a.clip.disputed_tail_cut = true;
    assert!(a.candidate().is_none());
    a.clip.disputed_tail_cut = false;
    a.clip.continues_segment = true;
    assert!(a.candidate().is_none());
    a.clip.continues_segment = false;
    a.frame += 1;
    assert!(a.candidate().is_none());
    a.frame -= 1;
    let now = a.now;
    a.now.unix_ms += 3;
    assert!(a.candidate().is_none());
    a.now = later(now, FRAME_TIMEOUT.as_millis() as u64);
    assert!(a.candidate().is_none());
    a.now = now;
    assert!(a.candidate().is_some());
    a.clip.samples.pop();
    assert!(a.candidate().is_none());
}
