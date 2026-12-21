//! AR166-E. Exercise the arbiter solely through claims and the returned
//! publication and standby decisions. All times below are synthetic ms.
use super::*;
use crate::dsp::{NOISE_FLOOR_DEFAULT, frame_rms};
use crate::endpoint::{
    EndpointDecision::{self, Complete, IncompleteAtMax, Listening},
    PostWakeEndpoint,
};

mod retired;

fn queued(t: Instant, arrived: u64, decided: u64) -> FrameTime {
    assert!(arrived <= decided);
    FrameTime::new(at(t, decided), at(t, arrived)).in_epoch(EPOCH)
}

#[test]
fn multiple_departures_preserve_the_earliest_direct_veto_on_a_delayed_winner() {
    let t = Instant::now();
    for prefix in [false, true] {
        // With prefixes the later trigger has the earlier contact.
        let (early, late) = if prefix { (1360, 1440) } else { (1600, 1680) };
        let contact = |i: u64, edge: u64| {
            let trigger = if prefix { 1680 - i * 80 } else { edge };
            queued(t, trigger, 1750 + i * 10)
                .with_preroll(prefix.then(|| (at(t, edge), at(t, edge + 80))))
        };
        for (left, right) in [(true, true), (true, false), (false, true), (false, false)] {
            for reverse in [false, true] {
                for yield_first in [false, true] {
                    for last in [early - 1, early, early + 1, late - 1, late, late + 1] {
                        let arb = WakeArbiter::default();
                        let main = begin(&arb, 0, queued(t, 0, 1740), HIGH);
                        let a = begin(&arb, 1, contact(0, early).with_prefix_cut(left), LOW);
                        let b = begin(&arb, 2, contact(1, late).with_prefix_cut(right), LOW);
                        let (first, second) = if reverse { (b, a) } else { (a, b) };
                        if yield_first {
                            assert!(yield_to(first, 0, stamp(t, 2800), false).is_none());
                            drop(second);
                        } else {
                            drop(first);
                            assert!(yield_to(second, 0, stamp(t, 2800), false).is_none());
                        }
                        // The two departing claims overlap one another.
                        // The earlier unmarked one cannot relay a later veto.
                        let veto = (left && last >= early) || (right && last >= late);
                        winner(main, queued(t, last, 2860), veto);
                    }
                }
            }
        }
    }
}

const BLOCKER: f32 = 0.04;

struct Mic {
    claim: WakeClaim,
    endpoint: PostWakeEndpoint,
}

impl Mic {
    fn open(arb: &WakeArbiter, room: usize, start: FrameTime, level: f32) -> Self {
        let claim = begin(arb, room, start, level);
        let endpoint = PostWakeEndpoint::new(NOISE_FLOOR_DEFAULT);
        claim.observe_frame_at(level, 0.9, endpoint.level_threshold(), Some(start));
        Self { claim, endpoint }
    }

    fn frame(&mut self, at: FrameTime, level: f32, expected: EndpointDecision) {
        let vad = if level == NOISE_FLOOR_DEFAULT {
            0.02
        } else {
            0.9
        };
        self.claim
            .observe_frame_at(level, vad, self.endpoint.level_threshold(), Some(at));
        let used = self.endpoint.remaining().min(Duration::from_millis(80));
        assert_eq!(self.endpoint.observe(level, Some(vad), used), expected);
    }

    fn short_frame(&mut self, at: FrameTime, n: u64, level: f32) {
        self.frame(
            at,
            if n <= 5 { level } else { NOISE_FLOOR_DEFAULT },
            if n == 13 { Complete } else { Listening },
        );
    }
}

fn short_rms(level: f32) -> f32 {
    // 15 quiet frames, trigger and 5 voiced frames, then 8 quiet.
    let mut frames = [NOISE_FLOOR_DEFAULT; 29];
    frames[15..21].fill(level);
    frame_rms(&frames)
}

fn yielded() -> ArbitrationOutcome {
    ArbitrationOutcome::Yielded {
        winner_room: ROOMS[0].into(),
    }
}

fn start_pair(
    arb: &WakeArbiter,
    t: Instant,
    marked: bool,
    voiced_after_trigger: u64,
) -> (Mic, PendingWake) {
    let level = |n: u64| {
        if n <= voiced_after_trigger {
            BLOCKER
        } else {
            NOISE_FLOOR_DEFAULT
        }
    };
    let a_time = |n: u64| queued(t, 80 * n, 1200 + 80 * n);
    let b_time = |n: u64| queued(t, 1920 + 80 * n, 1921 + 80 * n);
    let mut a = Mic::open(arb, 0, a_time(0).with_prefix_cut(marked), BLOCKER);
    for n in 1..=9 {
        a.frame(a_time(n), level(n), Listening);
    }
    let mut b = Mic::open(arb, 1, b_time(0), LOW);
    for n in 1..=13 {
        a.frame(a_time(n + 9), level(n + 9), Listening);
        b.short_frame(b_time(n), n, LOW);
    }
    // B closes at 2961. A has consumed through 1760, still short of
    // B's trigger at 1920. The original hold expires at 5461.
    let (outcome, held, _, _) = b.claim.finish_recording(short_rms(LOW), b_time(13), true);
    assert_eq!(outcome, yielded());
    let held = held.unwrap();
    assert_eq!(held.poll(at(t, 2962), false), None);
    (a, held)
}

fn reserve(arb: &WakeArbiter, t: Instant, marked: bool) -> (Mic, PendingWake) {
    let (mut a, held) = start_pair(arb, t, marked, 22);
    // Drain at 51 ms per 80 ms frame. Frame 62 arrives at 4960, is
    // decided at 5000 and is fully used by A. The cap trims only #63.
    for n in 23..=62 {
        a.frame(queued(t, 80 * n, 2960 + (n - 22) * 51), BLOCKER, Listening);
    }
    assert_eq!(a.endpoint.remaining(), Duration::from_millis(40));
    assert_eq!(held.poll(at(t, 5001), false), None);
    (a, held)
}

fn retire(mut a: Mic, t: Instant) {
    a.frame(queued(t, 5040, 5051), BLOCKER, IncompleteAtMax);
    a.claim.reject_endpoint();
}

// C's arrival and level timeline are independent of the three decisions
// at 5050, 5051 and 5052. Return both localization and the actual veto.
fn replacement(marked: bool, arrival: u64, decision: u64) -> (bool, bool, bool) {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let (a, held) = reserve(&arb, t, marked);
    let open = || Mic::open(&arb, 2, queued(t, arrival, decision), HIGH);
    let c = if decision < 5051 {
        let c = open();
        assert_eq!(held.poll(at(t, decision), false), Some(yielded()));
        retire(a, t);
        c
    } else {
        retire(a, t);
        if decision >= 5461 {
            assert_eq!(held.poll(at(t, 5461), false), Some(yielded()));
        }
        let c = open();
        assert_eq!(held.poll(at(t, decision), false), Some(yielded()));
        c
    };
    finish_c(c, t, arrival, decision)
}

fn finish_c(mut c: Mic, t: Instant, arrival: u64, decision: u64) -> (bool, bool, bool) {
    let when = |n: u64| queued(t, arrival + 80 * n, decision + 80 * n);
    for n in 1..=13 {
        c.short_frame(when(n), n, HIGH);
    }
    let (outcome, held, source, rival_cut) =
        c.claim.finish_recording(short_rms(HIGH), when(13), true);
    assert_eq!(outcome, ArbitrationOutcome::Won);
    assert!(held.is_none());
    (source.alone, source.ambiguous, rival_cut)
}

#[test]
fn a_third_room_supersedes_standby_without_borrowing_an_indirect_cut() {
    // C sees A's last full frame but not B. No mark can come from B.
    assert_eq!(replacement(true, 4960, 5050), (false, true, true));
    assert_eq!(replacement(false, 4960, 5052), (false, false, false));
    // Both original recordings have ended. No contact even when the
    // standby is still live, and no live reservation after 5461.
    assert_eq!(replacement(true, 5120, 5121), (true, false, false));
    assert_eq!(replacement(true, 5600, 5601), (true, false, false));
    // Even a delayed copy cannot renew evidence at the original deadline.
    assert_eq!(replacement(true, 4960, 5461), (true, false, false));
}

#[test]
fn a_direct_cut_survives_replacement_one_ms_after_the_blocker_retires() {
    // C's W0 is precisely A's complete frame #62, from 4880 to 4960.
    // B ended at 2960, so B cannot be an acoustic bridge to C.
    // Move C's decision across A's rejection, keeping both claims inside
    // the original reserve deadline. A's own cut must accompany its voice.
    let before = replacement(true, 4960, 5050);
    let after = replacement(true, 4960, 5052);
    assert_eq!(before, (false, true, true));
    assert_eq!(after, before, "lost a direct veto on the same queued frame");
}
