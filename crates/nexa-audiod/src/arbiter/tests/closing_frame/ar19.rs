//! AR19. Distinguish a queued decision from common recorded speech. The
//! stamps date completed frames, not the physical source of a command.
//! A has five voiced post-wake frames, without any louder transient.
use super::*;

#[derive(Clone, Copy, PartialEq)]
enum Condition {
    None,
    MissingB(u64),
    MissingA(u64),
    TransportB,
    EarlierA(u64),
    VoicedLeadB,
    RepeatedB,
    ShortClockB,
    MissingObservationB,
    OtherEndA,
}

#[derive(Debug, PartialEq)]
enum Route {
    Solo,
    Ambiguous,
    Blocked,
}

fn opening(
    arb: &WakeArbiter,
    room: &str,
    time: FrameTime,
    (rms, vad): (f32, f32),
    voices: usize,
) -> Mic {
    if voices == 0 {
        return Mic::open(arb, room, time, (rms, vad));
    }
    // Up to two adjacent frames seed the rank. The third qualifies the retained
    // interval as a voiced prefix, as in runtime::prefix_time::VoiceTimes.
    assert!((1..=3).contains(&voices));
    let prefix = (voices == 3).then_some((
        time.arrived - Duration::from_millis(240),
        time.arrived - Duration::from_millis(80),
    ));
    let endpoint = PostWakeEndpoint::with_preroll_speech(NOISE_FLOOR_DEFAULT, prefix.is_some());
    let threshold = endpoint.level_threshold();
    let mut lead = [rms / threshold; 2];
    if voices == 1 {
        lead[0] = 0.;
    }
    let claim = arb.begin_with_lead(room, time.with_preroll(prefix), 0.8, rms, lead);
    claim.observe_frame_at(rms, vad, threshold, Some(time));
    let mut levels = vec![NOISE_FLOOR_DEFAULT; 16];
    levels[15 - voices..].fill(rms);
    Mic {
        endpoint,
        claim,
        levels,
    }
}

// Delays are whole frames plus fixed 1/2/3 ms processing offsets. B queues
// only its terminal decision. A can be several PCM frames behind throughout.
fn scene(
    first: u64,
    [lag_a, lag_b]: [u64; 2],
    voices: usize,
    third: bool,
    condition: Condition,
) -> Route {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let stamp = |pcm: u64, delay: u64, room: u64, missing: bool| {
        let arrival = t + Duration::from_millis(80 * pcm);
        let decided = arrival + Duration::from_millis(80 * delay + room);
        let earlier = match (room, condition) {
            (2, Condition::EarlierA(ms)) => Duration::from_millis(ms),
            (1, Condition::RepeatedB) if pcm == 32 => Duration::from_millis(80),
            (1, Condition::ShortClockB) => Duration::from_millis(pcm),
            _ => Duration::ZERO,
        };
        FrameTime::captured(decided, (!missing).then_some(arrival - earlier), decided)
    };
    let mut b = Some(opening(
        &arb,
        LONG,
        stamp(0, 0, 1, condition == Condition::MissingB(0)),
        STRONG,
        usize::from(condition == Condition::VoicedLeadB),
    ));
    let mut a = None;
    let mut c = None;
    let start = first + lag_a;
    let mut answer = None;

    for n in 1..=86 {
        if n == 61 && condition == Condition::TransportB {
            // A ring discontinuity discards the claim, not just a stamp.
            drop(b.take().expect("live B"));
        } else if n == 32 && condition == Condition::MissingObservationB {
            // Fault injection: the audio endpoint advances but the arbiter
            // never sees this frame. All remaining stamps still increase.
            let endpoint = &mut b.as_mut().expect("live B").endpoint;
            assert_eq!(
                endpoint.observe(STRONG.0, Some(STRONG.1), frame_duration(FRAME_SAMPLES)),
                Listening
            );
        } else if n < 63
            && let Some(b) = &mut b
        {
            b.step(
                stamp(n, 0, 1, condition == Condition::MissingB(n)),
                STRONG,
                Listening,
            );
        } else if n == 63 + lag_b
            && let Some(mut capped) = b.take()
        {
            let last = stamp(63, lag_b, 1, condition == Condition::MissingB(63));
            capped.step(last, STRONG, IncompleteAtMax);
            capped.claim.reject_endpoint();
        }
        if (start..=start + 13).contains(&n) {
            let pcm = n - lag_a;
            let time = stamp(pcm, lag_a, 2, condition == Condition::MissingA(pcm));
            if n == start {
                a = Some(opening(&arb, SHORT, time, MEDIUM, voices));
            } else if n < start + 13 {
                let level = if n <= start + 5 { MEDIUM } else { BACKGROUND };
                a.as_mut().expect("live A").step(time, level, Listening);
            } else {
                let mut complete = a.take().expect("live A");
                complete.step(time, BACKGROUND, Complete);
                let end = if condition == Condition::OtherEndA {
                    stamp(pcm, lag_a, 3, false)
                } else {
                    time
                };
                let (out, hold, source) = complete.finish(end);
                assert!(
                    hold.is_none(),
                    "distant triggers or a third room preclude a reserve"
                );
                answer = Some(if out == ArbitrationOutcome::Won {
                    assert_ne!(source.alone, source.ambiguous);
                    if source.alone {
                        Route::Solo
                    } else {
                        Route::Ambiguous
                    }
                } else {
                    assert_eq!(out, yielded_to(LONG));
                    assert_eq!(source, SourceEvidence::default());
                    Route::Blocked
                });
            }
        }
        if third {
            let time = stamp(n, 0, 3, false);
            if n == 54 {
                c = Some(Mic::open(&arb, "cocina", time, BACKGROUND));
            } else if n == 86 {
                let mut silent = c.take().expect("live C");
                silent.step(time, BACKGROUND, EndpointDecision::NoSpeech);
                silent.claim.reject_silence_at(Some(time));
            } else if let Some(c) = &mut c {
                c.step(time, BACKGROUND, Listening);
            }
        }
    }
    assert!(a.is_none() && b.is_none() && c.is_none());
    answer.expect("completed A")
}

#[test]
fn a_delayed_rejection_must_not_suppress_a_separate_pair_recording() {
    // B's final PCM arrives at 5040 ms. A starts at 5120 ms with a quiet
    // lead. With a 161 ms lag B rejects at 5201 ms, after A's 5122 ms wake.
    assert_eq!(scene(64, [0, 0], 0, false, Condition::None), Route::Solo);
    assert_eq!(
        scene(64, [0, 2], 0, true, Condition::None),
        Route::Ambiguous
    );
    assert_eq!(
        scene(64, [0, 2], 0, false, Condition::None),
        Route::Ambiguous
    );
}

#[test]
fn a_pair_cannot_claim_separation_on_shared_frames_or_voiced_lead() {
    for voices in [0, 2, 3] {
        // Same decision clocks as the disjoint pair. A's trigger audio is
        // now 320 ms older, sharing frames #60..#63 with B.
        assert_eq!(
            scene(60, [4, 2], voices, false, Condition::None),
            Route::Blocked
        );
        assert_eq!(
            scene(59, [0, 0], voices, false, Condition::None),
            Route::Blocked
        );
    }
    // The last-sample marks alone cannot separate two frames by 1 ms.
    for ms in 1..=80 {
        assert_eq!(
            scene(64, [0, 2], 0, false, Condition::EarlierA(ms)),
            Route::Blocked
        );
    }
    for voices in [1, 2, 3] {
        assert_eq!(
            scene(64, [0, 2], voices, false, Condition::None),
            Route::Blocked
        );
    }
}

#[test]
fn losing_a_stamp_never_proves_pair_separation() {
    for loss in (0..=63)
        .map(Condition::MissingB)
        .chain((64..=77).map(Condition::MissingA))
        .chain([
            Condition::VoicedLeadB,
            Condition::RepeatedB,
            Condition::ShortClockB,
            Condition::MissingObservationB,
            Condition::OtherEndA,
        ])
    {
        assert_eq!(scene(64, [0, 2], 0, false, loss), Route::Blocked);
    }
}

#[test]
fn a_third_room_requires_positive_overlap_evidence_not_a_transport_loss() {
    // A and B have six complete voiced frames in common. A lost timestamp
    // invalidates MeasuredRun, while actual PCM loss aborts B outright.
    for third in [false, true] {
        assert_eq!(scene(56, [0, 0], 0, third, Condition::None), Route::Blocked);
        for loss in [Condition::MissingB(32), Condition::MissingA(60)] {
            let expected = if third {
                Route::Ambiguous
            } else {
                Route::Blocked
            };
            assert_eq!(scene(56, [0, 0], 0, third, loss), expected);
        }
        assert_eq!(
            scene(56, [0, 0], 0, third, Condition::TransportB),
            Route::Ambiguous
        );
    }
}

#[test]
fn only_a_complete_later_order_can_outlive_two_independent_queue_delays() {
    let mut counts = [0_usize; 3];
    for first in 64..=67 {
        for lag_a in 0..=2 {
            for lag_b in 0..=6 {
                // For equal scheduler ticks B retires 1 ms before A starts.
                let after = 63 + lag_b > first + lag_a;
                for voices in 0..=3 {
                    let route = scene(first, [lag_a, lag_b], voices, false, Condition::None);
                    let expected = if !after {
                        Route::Solo
                    } else if voices == 0 {
                        Route::Ambiguous
                    } else {
                        Route::Blocked
                    };
                    assert_eq!(route, expected, "{first}/{lag_a}/{lag_b}/{voices}");
                    counts[match route {
                        Route::Solo => 0,
                        Route::Ambiguous => 1,
                        Route::Blocked => 2,
                    }] += 1;
                }
            }
        }
    }
    println!(
        "AR19 solo={} ambiguous={} blocked={}",
        counts[0], counts[1], counts[2]
    );
    assert_eq!(counts, [216, 30, 90]);
}
