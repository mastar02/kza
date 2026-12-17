//! AR20. Exercise the gap between a pair's endpoint decisions and the next
//! standby poll. Times are simulated. Counting selection and origin only,
//! never successful delivery, physical location or an action.
use super::*;
use crate::endpoint::EndpointDecision::NoSpeech;

// A, B, C and optionally D. A has the strongest continuous voice. B has a
// non-voiced wake transient and then silence. C and D hear A's same seven
// frames at lower levels, or a separate utterance in the fresh control.
const ROOMS: [&str; 4] = ["escritorio", "living", "cocina", "hall"];
const VOICE: [(f32, f32); 4] = [STRONG, BACKGROUND, MEDIUM, WEAK];
const PEAK: f32 = 0.24;
const POLL: usize = 4;

#[derive(Default, Debug)]
struct Decisions {
    held: bool,
    recovered: bool,
    ordinary: Vec<(usize, SourceEvidence)>,
}

impl Decisions {
    fn wins(&self) -> usize {
        self.ordinary.len() + usize::from(self.recovered)
    }
}

// The same #18..24 utterance can also end at W0 (#24) or be entirely
// within the ordinary 15-frame prefix (#32). Use the latest three voice
// stamps, and seed the rank only for voice leading directly into W0.
fn with_prefix(arb: &WakeArbiter, room: usize, stamp: FrameTime, trigger: u64) -> Mic {
    assert!(matches!(trigger, 24 | 32));
    let endpoint = PostWakeEndpoint::with_preroll_speech(NOISE_FLOOR_DEFAULT, true);
    let threshold = endpoint.level_threshold();
    let voiced = VOICE[room];
    let last = 24.min(trigger - 1);
    let prior = |n| stamp.arrived - Duration::from_millis((trigger - n) * 80);
    let opening = stamp.with_preroll(Some((prior(last - 2), prior(last))));
    let (level, lead) = if trigger == 24 {
        (voiced, [voiced.0 / threshold; 2])
    } else {
        (BACKGROUND, [0.; 2])
    };
    let claim = arb.begin_with_lead(ROOMS[room], opening, 0.80, level.0, lead);
    claim.observe_frame_at(level.0, level.1, threshold, Some(stamp));
    let levels = (trigger - 15..=trigger)
        .map(|n| {
            if (18..=24).contains(&n) {
                voiced.0
            } else {
                BACKGROUND.0
            }
        })
        .collect();
    Mic {
        endpoint,
        claim,
        levels,
    }
}

// B's #32 (NoSpeech after 2560 ms) coincides with A's #14 (Complete
// after eight quiet blocks). Only their serialization and that of the
// delayed triggers varies by 1..3 ms. Later frames drain at 4 ms per step,
// never before arrival. The oldest queued trigger is 15 frames behind,
// within the 24-frame ring and 2 s watchdog. No discontinuity or playback.
fn run(order: &[usize], peak: f32, trigger: u64, release_ms: u64) -> Decisions {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let at = |ms| t + Duration::from_millis(ms);
    let onset = if trigger >= 50 { trigger } else { 18 };
    let starts = [18, 0, trigger, trigger];
    let late_end = if trigger == onset {
        onset + 14
    } else {
        trigger + 15
    };
    let ends = [32, 32, late_end, late_end];
    let mut steps = vec![(33 * 80 + 2, POLL, 33)];
    for (slot, &room) in order.iter().enumerate() {
        for frame in starts[room]..=ends[room] {
            let ready = if room < 2 {
                frame * 80
            } else {
                (frame * 80).max(release_ms + 4 * (frame - trigger))
            };
            steps.push((ready + 3 + slot as u64, room, frame));
        }
    }
    steps.sort_unstable();
    let mut active: [Option<Mic>; 4] = std::array::from_fn(|_| None);
    let mut pending: Option<PendingWake> = None;
    let mut later = Vec::new();
    let mut result = Decisions::default();
    for (ms, room, frame) in steps {
        if room == POLL {
            if let Some(hold) = pending.take() {
                match hold.poll(at(ms), false) {
                    Some(ArbitrationOutcome::Won) => result.recovered = true,
                    Some(ArbitrationOutcome::Yielded { .. }) => (),
                    other => panic!("both endpoints have closed: {other:?}"),
                }
            }
            continue;
        }
        let stamp = FrameTime::new(at(ms), at(frame * 80)).in_epoch(7);
        let first = if room < 2 { 18 } else { onset };
        let level = if room == 1 && frame == 0 {
            (peak, 0.02)
        } else if (first..first + 7).contains(&frame) {
            VOICE[room]
        } else {
            BACKGROUND
        };
        if room >= 2 && frame == trigger && trigger != onset {
            active[room] = Some(with_prefix(&arb, room, stamp, trigger));
            continue;
        }
        if frame == starts[room] {
            let mut mic = Mic::open(&arb, ROOMS[room], stamp, level);
            if room == 1 {
                mic.endpoint = mic.endpoint.with_late_onset_allowed(true);
            }
            active[room] = Some(mic);
            continue;
        }
        let closing = frame == ends[room];
        let decision = if !closing {
            Listening
        } else if room == 1 {
            NoSpeech
        } else {
            Complete
        };
        active[room]
            .as_mut()
            .expect("open")
            .step(stamp, level, decision);
        if !closing {
            continue;
        }
        let mic = active[room].take().expect("terminal frame");
        if room == 1 {
            assert!(mic.endpoint.telemetry().peak_vad < 0.2);
            mic.claim.reject_silence_at(Some(stamp));
            continue;
        }
        let (outcome, hold, source) = mic.finish(stamp);
        if let Some(hold) = hold {
            if room == 0 {
                assert_eq!(outcome, yielded_to(ROOMS[1]));
                result.held = true;
                pending = Some(hold);
            } else {
                // C and D can form a separate pair. The loser's hold
                // must be gone once the other endpoint has completed.
                later.push((hold, at(((frame + 1) * 80 + 8).max(ms + 4))));
            }
        }
        match outcome {
            ArbitrationOutcome::Won => result.ordinary.push((room, source)),
            ArbitrationOutcome::Yielded { .. } => assert_eq!(source, SourceEvidence::default()),
            ArbitrationOutcome::Expired => panic!("live claim expired"),
        }
    }
    assert!(active.iter().all(Option::is_none) && pending.is_none());
    for (hold, now) in later {
        assert!(matches!(
            hold.poll(now, false),
            Some(ArbitrationOutcome::Yielded { .. })
        ));
    }
    result
}

fn orders(mut check: impl FnMut(&[usize])) {
    for order in completion_orders() {
        if order[3] == 3 {
            check(&order[..3]);
        }
        check(&order);
    }
}

#[test]
fn an_ordinary_or_recovered_selection_blocks_the_queued_copies_only() {
    let mut controls = 0;
    orders(|order| {
        for trigger in [18, 24, 32] {
            let normal = run(order, WEAK.0, trigger, 32 * 80);
            assert!(!normal.held && !normal.recovered);
            assert_eq!(normal.ordinary.len(), 1);
            assert_eq!(normal.ordinary[0].0, 0);
            assert!(normal.ordinary[0].1.ambiguous);
            let after = run(order, PEAK, trigger, 33 * 80 + 10);
            assert!(after.held && after.recovered && after.wins() == 1);
            controls += 2;
        }
        let fresh = run(order, PEAK, 50, 50 * 80);
        assert!(fresh.held && fresh.recovered && fresh.wins() == 2);
        assert_eq!(fresh.ordinary[0].0, 2);
        assert_eq!(fresh.ordinary[0].1.alone, order.len() == 3);
        assert!(!fresh.ordinary[0].1.ambiguous);
        controls += 1;
    });
    assert_eq!(controls, 210);
}
