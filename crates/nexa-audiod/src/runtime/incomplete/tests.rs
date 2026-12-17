//! Synthetic endpoint boundaries, including the half-frame cap.
#![allow(clippy::unwrap_used)]

use super::*;
use crate::{grpc::AmbientDemand, runtime::FRAME_TIMEOUT};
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
        assert!(r.energy.is_none());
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

// HF24 characterization. All source frames are real stereo pairs in the
// synthetic ring. Only the endpoint decides how many live samples to append.
#[test]
fn hf24_sealed_peer_blocks_do_not_imply_a_pair_for_a_half_frame_endpoint() {
    for prefix in 1..=25 {
        for live in 0..2 {
            check_sealed_cap(prefix, live, Fault::None);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    None,
    MissingTail,
    MissingPrefix,
    DuplicateBlock,
    WrongIndex,
    GenerationBefore,
    PausedBefore,
    PausedAfter,
    NewDemand,
    DemandClosed,
    SubscriberChange,
    NewAttempt,
    NextFrame,
}

#[test]
fn hf25_only_matching_evidence_can_augment_an_eligible_mono_observation() {
    // Exercise the second guard on the observation by itself. The caller's
    // earlier gate still rejects a changed audience for the whole archive.
    for fault in [
        Fault::MissingTail,
        Fault::MissingPrefix,
        Fault::DuplicateBlock,
        Fault::WrongIndex,
        Fault::GenerationBefore,
        Fault::PausedBefore,
        Fault::PausedAfter,
        Fault::NewDemand,
        Fault::DemandClosed,
        Fault::SubscriberChange,
        Fault::NewAttempt,
        Fault::NextFrame,
    ] {
        check_sealed_cap(16, 1, fault);
    }
}

fn check_sealed_cap(prefix: usize, live: usize, fault: Fault) {
    use crate::channel_comparison::{OtherRing, Totals};
    use crate::ring::capture_ring;

    const N: usize = FRAME_SAMPLES;
    const LEASE: u64 = 93;
    const GENERATION: Option<u64> = Some(12);
    let mut a = Attempt::at_limit(prefix, 63, None);
    let first = a.clip.sample_span.unwrap().0;
    let expected = std::mem::replace(&mut a.clip, Recording::new(UtteranceKind::Command, 0.9));
    let (demand, receiver) = tokio::sync::watch::channel(AmbientDemand::for_test(12));
    let mut clock = AmbientClock::new(receiver);
    let mut power = [0_u64; 2];
    a.clip.time = expected.time;
    let (mut tx, mut rx) = capture_ring();
    let ring = OtherRing::default();
    tx.set_other(ring.clone());
    rx.compare_during(GENERATION);
    assert!(ring.grant(LEASE));

    for (i, chunk) in expected.samples.chunks(N).enumerate() {
        // Deliberately distinguish the second half of the last physical
        // block. Rounding up would include samples after the rejected clip.
        let before = tx.stereo_snapshot(Some(0));
        let mut active = [0.5; N];
        active[..chunk.len()].copy_from_slice(chunk);
        let mut stereo = [[0_i16; 2]; N];
        let mark = i as i16 + 1;
        for (j, pair) in stereo.iter_mut().enumerate() {
            pair[live] = (active[j] * 32768.) as i16;
            pair[1 - live] = if j < chunk.len() { mark } else { -mark - 101 };
            if j < chunk.len() {
                for side in 0..2 {
                    power[side] += i64::from(pair[side]).pow(2) as u64;
                }
            }
        }
        tx.try_push_compared(&active, stereo.as_flattened(), live, before)
            .unwrap();
        let mut received = [0.; N];
        assert_eq!(rx.try_read(&mut received), N);
        let channels = rx
            .take_channels(GENERATION)
            .unwrap()
            .classify(0.9, false)
            .unwrap();
        let mut origin = FrameOrigin {
            index: i as u64 + 1,
            bound: later(first, (i * 80) as u64),
            channels: Some(channels),
        };
        clock.frame = origin.index;
        if chunk.len() == N {
            assert!(Tail::capture(&a.clip, N, Some(&origin), &clock).is_none());
            a.clip.append_stamped(&received, Some(origin));
            continue;
        }
        let prior = a.clip.channels.unwrap();
        match fault {
            Fault::MissingTail => origin.channels = None,
            Fault::MissingPrefix => a.clip.channels = None,
            Fault::DuplicateBlock => a.clip.channels = prior.append(channels, N),
            Fault::WrongIndex => clock.frame += 1,
            Fault::GenerationBefore => {
                demand.send(AmbientDemand::for_test(13)).unwrap();
                clock.generation = clock.demand.borrow_and_update().generation();
            }
            Fault::PausedBefore => demand.send(AmbientDemand::default()).unwrap(),
            _ => (),
        }
        let cap = Tail::capture(&a.clip, chunk.len(), Some(&origin), &clock);
        assert_eq!(
            cap.is_none(),
            matches!(
                fault,
                Fault::MissingTail
                    | Fault::MissingPrefix
                    | Fault::WrongIndex
                    | Fault::GenerationBefore
                    | Fault::PausedBefore
            ),
            "{fault:?}"
        );
        a.clip
            .append_stamped(&received[..chunk.len()], Some(origin));
        match fault {
            Fault::WrongIndex => clock.frame -= 1,
            Fault::PausedAfter => demand.send(AmbientDemand::default()).unwrap(),
            Fault::NewDemand => {
                demand.send(AmbientDemand::default()).unwrap();
                demand.send(AmbientDemand::for_test(13)).unwrap();
            }
            Fault::DemandClosed => drop(demand),
            Fault::SubscriberChange => demand.send(AmbientDemand::for_test(12)).unwrap(),
            Fault::NewAttempt => a.clip.id = uuid::Uuid::new_v4(),
            Fault::NextFrame => clock.frame += 1,
            _ => (),
        }
        assert_eq!((i, chunk.len()), (prefix + 62, N / 2));
        assert!(a.clip.channels.is_none());
        let reviewed = a.candidate().unwrap().with_cap(cap, &clock);
        assert!(reviewed.pcm == expected.samples);
        assert_eq!(reviewed.pcm.as_ptr(), a.clip.samples.as_ptr());
        assert_eq!(
            reviewed.energy.as_ref().map(|v| v.reading()),
            (fault == Fault::None).then_some((12, live as u8, power)),
            "{fault:?}"
        );
        if fault != Fault::None {
            ring.clear();
            return;
        }
        // The original HF24 check only inspects physical blocks in the
        // unchanged synthetic session. The production measurement never opens them.
        assert!(prior.report(i * N).is_some());
        let preceding = ring.read(prior, LEASE).unwrap();
        assert_eq!(preceding.len(), i * N * 2);
        for (j, block) in preceding.as_chunks::<{ N * 2 }>().0.iter().enumerate() {
            assert!(
                block
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .all(|v| i16::from_le_bytes(*v) == j as i16 + 1)
            );
        }
        let last = Totals::default().append(channels, N).unwrap();
        let physical = ring.read(last, LEASE).unwrap();
        assert!(physical[..N] == mark.to_le_bytes().repeat(N / 2));
        assert!(physical[N..] == (-mark - 101).to_le_bytes().repeat(N / 2));
        let rounded = prior.append(channels, N).unwrap();
        assert!(rounded.report(expected.samples.len()).is_none());
        // The 7000 ms endpoint alone spans 88 physical blocks. Earlier
        // durations fit in 87 but the rounded interval is always wrong.
        assert_eq!(ring.read(rounded, LEASE).is_some(), prefix < 25);
        ring.clear();
        assert!(ring.read(last, LEASE).is_none());
        return;
    }
    panic!("missing terminal half frame");
}
