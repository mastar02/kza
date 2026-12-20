//! HF84. Ordinary arbiter and endpoints, synthetic VAD and RMS, 80 ms frames.
//! A yields a complete recording to B. C can have exactly the same queued
//! voice as A even if it processes W0 after B disappears. Nothing here
//! executes or infers the physical location of a speaker.
use super::*;
use crate::dsp::frame_rms;
use crate::endpoint::{EndpointDecision, PostWakeEndpoint};
use EndpointDecision::{Complete, Listening, NoSpeech};

const FLOOR: f32 = 0.01 / 1.8;
const IMPACT: f32 = 0.15;
const EPOCH: u64 = 7;
const START: u64 = 15;
const END: u64 = START + 14;
const RETIRE: u64 = 32;
const ROOMS: [&str; 4] = ["hall", "cocina", "living", "escritorio"];
const CLEAR: SourceEvidence = SourceEvidence {
    alone: false,
    ambiguous: false,
};
const UNSURE: SourceEvidence = SourceEvidence {
    alone: false,
    ambiguous: true,
};
const ALONE: SourceEvidence = SourceEvidence {
    alone: true,
    ambiguous: false,
};

fn stamp(t: Instant, n: u64, delay: u64) -> FrameTime {
    let arrived = t + Duration::from_millis(80 * n);
    FrameTime::new(arrived + Duration::from_millis(delay), arrived).in_epoch(EPOCH)
}

struct Mic {
    claim: WakeClaim,
    endpoint: PostWakeEndpoint,
    levels: Vec<f32>,
}

impl Mic {
    // Pre-roll has fifteen frames, the last three sharing the specified
    // accent. W0 enters rank, but is not charged to the endpoint.
    fn open(arb: &WakeArbiter, room: &str, time: FrameTime, level: f32, accent: f32) -> Self {
        let voiced = accent > 0.;
        let endpoint = PostWakeEndpoint::with_preroll_speech(FLOOR, voiced);
        let threshold = endpoint.level_threshold();
        let earlier = accent / threshold;
        let before = |n: u64| time.arrived - Duration::from_millis(80 * n);
        let begin = time.with_preroll(voiced.then(|| (before(3), before(1))));
        let claim = arb.begin_with_floor(
            room,
            begin,
            0.9,
            level,
            VoiceLead {
                open: [earlier; 2],
                earlier,
            },
            1.,
        );
        let vad = if level == IMPACT { 0. } else { 0.95 };
        claim.observe_frame_at(level, vad, threshold, Some(time));
        let mut levels = vec![FLOOR; 15];
        if voiced {
            levels[12..].fill(accent);
        }
        levels.push(level);
        Self {
            claim,
            endpoint,
            levels,
        }
    }

    fn step(&mut self, time: FrameTime, level: f32, expected: EndpointDecision) {
        let vad = if level == FLOOR { 0. } else { 0.95 };
        self.claim
            .observe_frame_at(level, vad, self.endpoint.level_threshold(), Some(time));
        self.levels.push(level);
        assert_eq!(
            self.endpoint
                .observe(level, Some(vad), Duration::from_millis(80)),
            expected
        );
    }

    fn finish(self, time: FrameTime) -> (ArbitrationOutcome, Option<PendingWake>, SourceEvidence) {
        self.claim
            .finish_capture(frame_rms(&self.levels), time, true)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ExitAt32 {
    Ready,
    Lost,
}

fn pair(arb: &WakeArbiter, t: Instant, exit: ExitAt32, accents: [f32; 2]) -> (PendingWake, Mic) {
    let ready = exit == ExitAt32::Ready;
    let onset = if ready { 0 } else { START };
    let level = if ready { FLOOR } else { 0.03 };
    let mut b = Mic::open(
        arb,
        ROOMS[1],
        stamp(t, onset, 1),
        if ready { IMPACT } else { level },
        accents[1],
    );
    for n in onset + 1..=START {
        b.step(stamp(t, n, 1), level, Listening);
    }
    let mut a = Mic::open(arb, ROOMS[0], stamp(t, START, 2), 0.02, accents[0]);
    for n in START + 1..=END {
        b.step(stamp(t, n, 1), level, Listening);
        a.step(
            stamp(t, n, 2),
            if n <= END - 8 { 0.02 } else { FLOOR },
            if n == END { Complete } else { Listening },
        );
    }
    let (out, pending, source) = a.finish(stamp(t, END, 2));
    assert_eq!(
        out,
        ArbitrationOutcome::Yielded {
            winner_room: ROOMS[1].into()
        }
    );
    assert_eq!(source, SourceEvidence::default());
    let pending = pending.expect("two-room standby");
    for n in END + 1..=RETIRE {
        b.step(
            stamp(t, n, 1),
            level,
            if ready && n == RETIRE {
                NoSpeech
            } else {
                Listening
            },
        );
        if n < RETIRE {
            assert_eq!(pending.poll(stamp(t, n, 2).decided, false), None);
        }
    }
    (pending, b)
}

#[derive(Clone, Copy, Debug)]
struct Replay {
    start: u64,
    epoch: u64,
    level: f32,
    accent: f32,
    // None for three rooms. Otherwise vary the order of the final two.
    fourth_first: Option<bool>,
}
const COPY: Replay = Replay {
    start: START,
    epoch: EPOCH,
    level: 0.06,
    accent: 0.,
    fourth_first: None,
};

fn replace(exit: ExitAt32, accents: [f32; 2], copy: Replay) -> SourceEvidence {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let (hold, b) = pair(&arb, t, exit, accents);
    match exit {
        ExitAt32::Lost => drop(b),
        ExitAt32::Ready => b.claim.reject_silence_at(Some(stamp(t, RETIRE, 1))),
    }
    // B closes at +1 ms. C/D process their W0s before A's next standby
    // poll, except that a real loss already retired any hold. At most
    // 23 frames queued (<24 and <2 s), drained at 3 ms each.
    let at = |i: u64, slot: u64| {
        let arrival = stamp(t, copy.start + i, 0).arrived;
        let fence = stamp(t, RETIRE, 2 + i * 3 + slot).decided;
        let decided = fence.max(arrival + Duration::from_millis(2 + slot));
        FrameTime::new(decided, arrival).in_epoch(copy.epoch)
    };
    let poll = |pending: &PendingWake| {
        assert_eq!(
            pending.poll(stamp(t, RETIRE, 4).decided, false),
            Some(ArbitrationOutcome::Yielded {
                winner_room: ROOMS[1].into()
            })
        );
    };
    if copy.start > RETIRE {
        assert_eq!(exit, ExitAt32::Lost);
        poll(&hold);
    }
    let mut mics = Vec::new();
    for slot in 0..=usize::from(copy.fourth_first.is_some()) {
        let d = copy.fourth_first == Some(slot == 0);
        let (room, level, accent) = if d {
            (ROOMS[3], 0.015, 0.)
        } else {
            (ROOMS[2], copy.level, copy.accent)
        };
        mics.push((
            d,
            level,
            Mic::open(&arb, room, at(0, slot as u64), level, accent),
        ));
    }
    if copy.start <= RETIRE {
        poll(&hold);
    }
    for i in 1..14 {
        for (slot, (_, level, mic)) in mics.iter_mut().enumerate() {
            mic.step(
                at(i, slot as u64),
                if i <= 6 { *level } else { FLOOR },
                Listening,
            );
        }
    }
    let mut winner = None;
    let mut reserve = None;
    for (slot, (d, _, mut mic)) in mics.into_iter().enumerate() {
        mic.step(at(14, slot as u64), FLOOR, Complete);
        let (out, hold, source) = mic.finish(at(14, slot as u64));
        if d {
            assert_eq!(
                out,
                ArbitrationOutcome::Yielded {
                    winner_room: ROOMS[2].into()
                }
            );
            reserve = hold;
        } else {
            assert_eq!(out, ArbitrationOutcome::Won);
            assert!(hold.is_none() && winner.replace(source).is_none());
        }
    }
    if let Some(hold) = reserve {
        assert_eq!(
            hold.poll(at(15, 1).decided, false),
            Some(ArbitrationOutcome::Yielded {
                winner_room: ROOMS[2].into()
            })
        );
    }
    winner.unwrap()
}

#[test]
fn the_original_pair_already_considers_the_uninterrupted_accent() {
    for (level, expected) in [(0., CLEAR), (0.08, UNSURE)] {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        let (hold, mut b) = pair(&arb, t, ExitAt32::Lost, [level, 0.]);
        for n in RETIRE + 1..=RETIRE + 8 {
            b.step(
                stamp(t, n, 1),
                FLOOR,
                if n == RETIRE + 8 { Complete } else { Listening },
            );
        }
        let (out, other, source) = b.finish(stamp(t, RETIRE + 8, 1));
        assert_eq!(out, ArbitrationOutcome::Won);
        assert!(other.is_none());
        assert_eq!(source, expected);
        assert_eq!(
            hold.poll(stamp(t, RETIRE + 8, 2).decided, false),
            Some(ArbitrationOutcome::Yielded {
                winner_room: ROOMS[1].into()
            })
        );
    }
}

#[test]
fn earlier_evidence_is_not_transitive_and_cannot_cross_the_epoch() {
    for (copy, expected) in [
        (Replay { epoch: 8, ..COPY }, ALONE),
        // Only B shares this frame. A's earlier accent is not B's.
        (
            Replay {
                start: END + 1,
                ..COPY
            },
            CLEAR,
        ),
        (
            Replay {
                start: RETIRE,
                ..COPY
            },
            CLEAR,
        ),
        (
            Replay {
                level: 0.12,
                ..COPY
            },
            CLEAR,
        ),
        (
            Replay {
                accent: 0.12,
                ..COPY
            },
            CLEAR,
        ),
        // The older sustained comparison still vetoes this ordinary tie.
        (
            Replay {
                level: 0.03,
                accent: 0.12,
                ..COPY
            },
            UNSURE,
        ),
    ] {
        assert_eq!(
            replace(ExitAt32::Lost, [0.08, 0.], copy),
            expected,
            "{copy:?}"
        );
    }
}

#[test]
fn an_overlapping_reserve_or_blocker_cannot_lose_its_own_accent() {
    let mut false_clear = 0;
    for (exit, accents) in [
        (ExitAt32::Ready, [0.08, 0.]),
        (ExitAt32::Lost, [0.08, 0.]),
        (ExitAt32::Lost, [0., 0.08]),
    ] {
        for fourth_first in [None, Some(false), Some(true)] {
            let copy = Replay {
                fourth_first,
                ..COPY
            };
            let control = replace(exit, [0., 0.], copy);
            assert_eq!(control, CLEAR);
            let source = replace(exit, accents, copy);
            assert!(!source.alone);
            false_clear += usize::from(!source.ambiguous);
        }
    }
    assert_eq!(false_clear, 0);
}

#[test]
fn a_buffered_start_can_first_touch_the_leftover_evidence_while_draining() {
    // C starts at #9 (<24 frames behind B), before A starts even its
    // prefix at #12. By #23 it covers both microphones.
    let earlier = Replay { start: 9, ..COPY };
    assert_eq!(replace(ExitAt32::Lost, [0.; 2], earlier), CLEAR);
    assert_eq!(replace(ExitAt32::Lost, [0.08, 0.], earlier), UNSURE);
}

#[test]
fn the_last_real_contact_can_be_in_the_new_prefix_only() {
    for (offset, expected) in [(4, ALONE), (3, UNSURE)] {
        // C has three low voiced frames before W0. Its trigger is
        // later than both endpoints even at the inclusive boundary.
        let late = Replay {
            start: RETIRE + offset,
            accent: 0.02,
            ..COPY
        };
        assert_eq!(replace(ExitAt32::Lost, [0., 0.08], late), expected);
    }
}

#[test]
fn a_snapshot_before_expiry_survives_its_own_endpoint_without_renewal() {
    for (remaining, expected) in [(0, ALONE), (1, UNSURE)] {
        let arb = WakeArbiter::default();
        let t = Instant::now();
        let (hold, b) = pair(&arb, t, ExitAt32::Lost, [0., 0.08]);
        drop(b);
        assert!(matches!(
            hold.poll(stamp(t, RETIRE, 4).decided, false),
            Some(ArbitrationOutcome::Yielded { .. })
        ));
        let deadline = stamp(t, END, 2).decided + RESERVE_WINDOW;
        let start = deadline - Duration::from_millis(remaining);
        let time = |i: u64| {
            let arrived = stamp(t, 44 + i, 0).arrived;
            FrameTime::new(start + Duration::from_millis(3 * i), arrived).in_epoch(EPOCH)
        };
        // Three real marks #30..32 inside the ordinary fifteen-frame
        // history, followed by a gap in speech. No open lead for C.
        let prefix = Some((stamp(t, 30, 0).arrived, stamp(t, 32, 0).arrived));
        let endpoint = PostWakeEndpoint::with_preroll_speech(FLOOR, true);
        let claim = arb.begin_with_lead(ROOMS[2], time(0).with_preroll(prefix), 0.9, 0.06, [0.; 2]);
        claim.observe_frame_at(0.06, 0.95, endpoint.level_threshold(), Some(time(0)));
        let mut levels = vec![FLOOR; 16];
        levels[1..=3].fill(0.06);
        levels[15] = 0.06;
        let mut c = Mic {
            claim,
            endpoint,
            levels,
        };
        for n in 1..=14 {
            c.step(
                time(n),
                if n <= 6 { 0.06 } else { FLOOR },
                if n == 14 { Complete } else { Listening },
            );
        }
        let (out, pending, source) = c.finish(time(14));
        assert_eq!(out, ArbitrationOutcome::Won);
        assert!(pending.is_none());
        assert_eq!(source, expected);
    }
}

#[test]
fn a_nearby_trigger_alone_does_not_link_the_accent_to_a_fresh_phrase() {
    // A's standby was ready. Its ordinary sustained level remains in
    // scope for 1500 ms. A's recording and C's have no sample in common.
    let copy = Replay {
        start: END + 1,
        ..COPY
    };
    assert_eq!(replace(ExitAt32::Ready, [0.08, 0.], copy), CLEAR);
    let tie = Replay {
        level: 0.02,
        ..copy
    };
    assert_eq!(replace(ExitAt32::Ready, [0.08, 0.], tie), UNSURE);
}
