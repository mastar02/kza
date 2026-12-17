//! AR17. The endpoints receive the same 80 ms frames in both runs. Only the
//! lag of the last frame of the capped room moves (29 vs 31 ms). The other
//! room finishes on 640 ms of silence, with one or two loud non-VAD frames
//! during otherwise weaker speech. No third claim, playback or device loss.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Route {
    Ordinary(SourceEvidence),
    Restricted,
    Suppressed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Standby {
    Available,
    Disabled,
    Superseded,
}

fn clash(
    [capped, complete]: [&str; 2],
    offset_ms: u64,
    peer: (f32, f32),
    impact_frames: u64,
    reject_first: bool,
    standby: Standby,
) -> Route {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let stamp = |frame, lag| {
        let arrival = t + Duration::from_millis(80 * frame);
        FrameTime::new(arrival + Duration::from_millis(lag), arrival)
    };
    // Keep all queue delays strictly below one frame. The decision clock
    // determines eligibility at 1500 ms, independently of PCM arrival.
    let first = (offset_ms + 40) / 80;
    let lag = 30 + offset_ms - first * 80;
    assert!((1..80).contains(&lag));
    let mut long = Mic::open(&arb, capped, stamp(0, 30), peer);
    for n in 1..first {
        long.step(stamp(n, 30), peer, Listening);
    }
    if lag >= 30 {
        long.step(stamp(first, 30), peer, Listening);
    }
    let mut short = Mic::open(&arb, complete, stamp(first, lag), MEDIUM);
    if lag < 30 {
        long.step(stamp(first, 30), peer, Listening);
    }
    for n in first + 1..63 {
        long.step(stamp(n, 30), peer, Listening);
        let level = if n >= 56 {
            BACKGROUND
        } else if (6..6 + impact_frames).contains(&(n - first)) {
            (0.26, 0.02)
        } else {
            MEDIUM
        };
        short.step(stamp(n, 31), level, Listening);
    }

    let close = |mut mic: Mic| {
        let end = stamp(63, if reject_first { 29 } else { 31 });
        mic.step(end, peer, IncompleteAtMax);
        mic.claim.reject_endpoint();
    };
    let mut last = Some(long);
    if reject_first {
        close(last.take().expect("capped peer"));
    }
    let end = stamp(63, 30);
    short.step(end, BACKGROUND, Complete);
    let (outcome, hold, source) =
        short
            .claim
            .finish_capture(frame_rms(&short.levels), end, standby != Standby::Disabled);
    if let Some(mic) = last {
        close(mic);
    }
    assert!(!source.alone);
    if outcome == ArbitrationOutcome::Won {
        assert!(hold.is_none());
        return Route::Ordinary(source);
    }
    assert_eq!(outcome, yielded_to(capped));
    let Some(hold) = hold else {
        return Route::Suppressed;
    };
    assert!(standby != Standby::Disabled && offset_ms <= 1500);
    let now = stamp(64, 30).decided;
    let result = hold.poll(now, standby == Standby::Superseded);
    assert_eq!(hold.poll(now, false), Some(yielded_to(capped)));
    if standby == Standby::Available {
        assert_eq!(result, Some(ArbitrationOutcome::Won));
        Route::Restricted
    } else {
        assert_eq!(result, Some(yielded_to(capped)));
        Route::Suppressed
    }
}

fn grid(peer: (f32, f32), widths: &[u64], offsets: &[u64]) {
    let mut ordinary = 0;
    let mut recovered = 0;
    let mut blocked = 0;
    let mut expected_recoveries = 0;
    let mut errors = 0;
    let mut first_error = None;
    for rooms in [[SHORT, LONG], [LONG, SHORT]] {
        for &offset in offsets {
            for &width in widths {
                for standby in [Standby::Available, Standby::Disabled, Standby::Superseded] {
                    for reject_first in [false, true] {
                        let expected = if offset <= 1500 && standby == Standby::Available {
                            expected_recoveries += 1;
                            Route::Restricted
                        } else {
                            Route::Suppressed
                        };
                        let actual = clash(rooms, offset, peer, width, reject_first, standby);
                        match actual {
                            Route::Ordinary(source) => {
                                assert!(source.ambiguous);
                                ordinary += 1;
                            }
                            Route::Restricted => recovered += 1,
                            Route::Suppressed => blocked += 1,
                        }
                        if expected != actual {
                            errors += 1;
                            first_error.get_or_insert((
                                offset,
                                width,
                                standby,
                                reject_first,
                                actual,
                            ));
                        }
                    }
                }
            }
        }
    }
    println!(
        "AR17 n={} ordinary={ordinary} recovered={recovered} blocked={blocked} expected_recoveries={expected_recoveries} errors={errors}",
        ordinary + recovered + blocked
    );
    assert_eq!(errors, 0, "first divergence {first_error:?}");
}

#[test]
fn a_louder_impact_must_not_promote_the_weaker_voice_after_rejection() {
    grid(STRONG, &[1, 2], &[80, 1440, 1499, 1500]);
}

#[test]
fn an_overlapping_but_distant_trigger_cannot_recover_or_upgrade_the_loser() {
    grid(STRONG, &[1, 2], &[1501, 1520]);
}

#[test]
fn a_nearby_stronger_peak_still_requires_recovery_in_either_order() {
    grid(STRONG, &[0], &[80, 1440, 1499, 1500]);
}

#[test]
fn a_true_sustained_leader_or_unmeasured_competitor_keeps_the_ordinary_route() {
    for peer in [WEAK, (STRONG.0, 0.3)] {
        for offset in [80, 1499, 1500, 1501, 1520] {
            for early in [false, true] {
                let Route::Ordinary(source) =
                    clash([LONG, SHORT], offset, peer, 1, early, Standby::Available)
                else {
                    panic!("a weaker peer or peak fallback suppressed the winner");
                };
                assert_eq!(source.ambiguous, early || peer == (STRONG.0, 0.3));
            }
        }
    }
}

#[test]
fn equal_sustained_levels_retain_the_live_confidence_and_start_tiebreak() {
    // Both at 0.80 confidence. The capped room registered first.
    grid(MEDIUM, &[1], &[1499, 1500, 1501]);
}

#[test]
fn new_measured_speech_can_overtake_a_rejected_leader_but_not_localize() {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let at = |n: u64| {
        let arrival = t + Duration::from_millis(80 * n);
        FrameTime::new(arrival + Duration::from_millis(4), arrival)
    };
    let mut long = Mic::open(&arb, LONG, at(0), STRONG);
    for n in 1..=18 {
        long.step(at(n), STRONG, Listening);
    }
    let mut short = Mic::open(&arb, SHORT, at(18), MEDIUM);
    for n in 19..=62 {
        long.step(at(n), STRONG, Listening);
        short.step(
            at(n),
            if n == 25 { (0.26, 0.02) } else { MEDIUM },
            Listening,
        );
    }
    long.step(at(63), STRONG, IncompleteAtMax);
    long.claim.reject_endpoint();
    for n in 63..=65 {
        short.step(at(n), (0.14, 0.95), Listening);
    }
    for n in 66..=73 {
        short.step(
            at(n),
            BACKGROUND,
            if n == 73 { Complete } else { Listening },
        );
    }
    let (result, hold, evidence) = short.finish(at(73));
    assert_eq!(result, ArbitrationOutcome::Won);
    assert!(hold.is_none() && evidence.ambiguous && !evidence.alone);
}
