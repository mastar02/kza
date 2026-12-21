//! VT5-R. Two ordinary primary claims. The PCM arrival clock is shared.
//! Only the inference completion of one already arrived frame moves by 2 ms.
//! Inject only frame statistics and monotonic timestamps. Stops at selection.
use super::*;
use crate::dsp::{NOISE_FLOOR_DEFAULT, frame_rms};
use crate::endpoint::{
    EndpointDecision::{self, Complete, IncompleteAtMax, Listening},
    PostWakeEndpoint,
};

mod ar163;
mod ar17;
mod ar18;
mod ar19;
mod ar20;
mod ar24;
mod ar25;
mod grid;

const LONG: &str = "escritorio";
const SHORT: &str = "living";
const WEAK: (f32, f32) = (0.020, 0.90);
const MEDIUM: (f32, f32) = (0.060, 0.90);
const STRONG: (f32, f32) = (0.120, 0.90);
const BACKGROUND: (f32, f32) = (NOISE_FLOOR_DEFAULT, 0.02);
const CLEAR: SourceEvidence = SourceEvidence {
    alone: false,
    ambiguous: false,
};

struct Mic {
    endpoint: PostWakeEndpoint,
    claim: WakeClaim,
    levels: Vec<f32>,
}

impl Mic {
    fn open(arb: &WakeArbiter, room: &str, at: FrameTime, (rms, vad): (f32, f32)) -> Self {
        // Fifteen quiet lead frames. W0 starts a claim and enters the
        // arbiter's three-frame rank, but not the post-wake endpoint.
        let endpoint = PostWakeEndpoint::new(NOISE_FLOOR_DEFAULT);
        let claim = arb.begin_with_lead(room, at, 0.80, rms, [0.; 2]);
        claim.observe_frame_at(rms, vad, endpoint.level_threshold(), Some(at));
        let mut levels = vec![NOISE_FLOOR_DEFAULT; 15];
        levels.push(rms);
        Self {
            endpoint,
            claim,
            levels,
        }
    }

    fn step(&mut self, at: FrameTime, (rms, vad): (f32, f32), expected: EndpointDecision) {
        self.levels.push(rms);
        self.claim
            .observe_frame_at(rms, vad, self.endpoint.level_threshold(), Some(at));
        let used = self.endpoint.remaining().min(frame_duration(FRAME_SAMPLES));
        assert_eq!(
            self.endpoint
                .observe_primary(rms, Some(vad), used, true, || false),
            expected
        );
    }

    fn finish(self, end: FrameTime) -> (ArbitrationOutcome, Option<PendingWake>, SourceEvidence) {
        // Complete endpoints use only whole, equal-length frames here.
        self.claim
            .finish_capture(frame_rms(&self.levels), end, true)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Tail {
    Weak,
    Pair,
    Interference,
    Triple,
    ToCap,
}

fn scene(tail: Tail, lag_ms: u64) -> Option<(&'static str, SourceEvidence)> {
    let t = Instant::now();
    let stamp = |n: u64, delay: u64| {
        let pcm = t + Duration::from_millis(80 * n);
        FrameTime::captured(pcm + Duration::from_millis(delay), Some(pcm), pcm)
    };
    let arb = WakeArbiter::default();
    let mut long = Mic::open(&arb, LONG, stamp(0, 3), WEAK);
    let mut short = Mic::open(&arb, SHORT, stamp(0, 4), MEDIUM);
    for n in 1..=12 {
        let level = match (tail, n) {
            (Tail::Weak, _) | (_, 1..=10) => WEAK,
            // A loud transient without VAD (e.g. a TV sound) breaks the run.
            (Tail::Interference, 12) => (STRONG.0, 0.02),
            _ => STRONG,
        };
        long.step(stamp(n, 3), level, Listening);
        short.step(
            stamp(n, 4),
            if n <= 5 { MEDIUM } else { BACKGROUND },
            Listening,
        );
    }

    // The short endpoint has 640 ms of trailing quiet. In the other room
    // the endpoint remains open. Both already have sustained voice evidence.
    let third = if matches!(tail, Tail::Weak | Tail::Pair) {
        WEAK
    } else {
        STRONG
    };
    let long_at = stamp(13, lag_ms);
    let short_at = stamp(13, 4);
    assert_eq!(long_at.arrived, short_at.arrived);
    assert!(matches!(lag_ms, 3 | 5));
    if lag_ms == 3 {
        long.step(long_at, third, Listening);
    }
    short.step(short_at, BACKGROUND, Complete);
    let (early, mut hold, early_source) = short.finish(short_at);
    if lag_ms == 5 {
        long.step(long_at, third, Listening);
    }

    // No playback, superseding wake or queue backpressure. Standby is
    // polled on the short room's next frames, after the long room's step.
    let capped = tail == Tail::ToCap;
    if capped {
        assert_eq!(early, yielded_to(LONG));
        assert_eq!(early_source, SourceEvidence::default());
        assert!(hold.is_some());
    }
    let last = if capped { 63 } else { 21 };
    for n in 14..last {
        long.step(
            stamp(n, 3),
            if capped { STRONG } else { BACKGROUND },
            Listening,
        );
        if let Some(pending) = &hold {
            let result = pending.poll(stamp(n, 4).decided, false);
            // The 2500 ms reserve ends at 3544 ms, between polls 44 and 45.
            if n == 45 {
                assert_eq!(result, Some(yielded_to(LONG)));
                hold = None;
            } else {
                assert_eq!(result, None);
            }
        }
    }
    let end = stamp(last, 3);
    if capped {
        long.step(end, STRONG, IncompleteAtMax);
        long.claim.reject_endpoint();
        assert!(hold.is_none());
        return None;
    }
    long.step(end, BACKGROUND, Complete);
    let (late, other_hold, late_source) = long.finish(end);
    assert!(other_hold.is_none());
    if let Some(pending) = hold {
        assert_eq!(
            pending.poll(stamp(last, 4).decided, false),
            Some(yielded_to(LONG))
        );
    }
    // Selection of a single clip and attribution of its origin are
    // different questions. Expiry, no winner or two winners all fail.
    match (early, late) {
        (ArbitrationOutcome::Won, other) => {
            assert_eq!(other, yielded_to(SHORT));
            assert_eq!(late_source, SourceEvidence::default());
            Some((SHORT, early_source))
        }
        (other, ArbitrationOutcome::Won) => {
            assert_eq!(other, yielded_to(LONG));
            assert_eq!(early_source, SourceEvidence::default());
            Some((LONG, late_source))
        }
        other => panic!("expected exactly one selected capture, got {other:?}"),
    }
}

fn yielded_to(room: &str) -> ArbitrationOutcome {
    ArbitrationOutcome::Yielded {
        winner_room: room.into(),
    }
}

#[test]
fn the_third_strong_frame_before_close_selects_the_clear_sustained_leader() {
    assert_eq!(scene(Tail::Triple, 3), Some((LONG, CLEAR)));
}

#[test]
fn a_two_ms_scheduling_change_cannot_certify_the_opposite_room() {
    let Some((room, source)) = scene(Tail::Triple, 5) else {
        panic!("lost both complete endpoints")
    };
    assert!(!source.alone);
    assert!(
        room == LONG || source.ambiguous,
        "selected {room} with {source:?}"
    );
}

#[test]
fn a_stable_gain_lead_and_an_unvoiced_transient_do_not_invert_the_winner() {
    for tail in [Tail::Weak, Tail::Interference] {
        for delay in [3, 5] {
            assert_eq!(scene(tail, delay), Some((SHORT, CLEAR)));
        }
    }
}

#[test]
fn two_strong_frames_alone_cannot_promote_the_longer_capture() {
    assert_eq!(scene(Tail::Pair, 3), Some((SHORT, CLEAR)));
    // At 1044 ms the missing third frame and the strong third frame
    // are indistinguishable. The earlier choice can remain ambiguous.
    let Some((room, source)) = scene(Tail::Pair, 5) else {
        panic!("lost both complete endpoints")
    };
    assert_eq!(room, SHORT);
    assert!(!source.alone);
}

#[test]
fn rejection_at_the_cap_cannot_revive_an_expired_standby() {
    assert_eq!(scene(Tail::ToCap, 3), None);
}
