//! Same live PCM and election, different queue occupancy when review renews.
//! No subscriber, device, recognizer or publisher is needed.
mod hf128;
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Edge {
    Empty,
    Queued,
    Partial,
    QueuedTrigger,
    PartialTrigger,
    Jump,
    Loss,
}

const NEAR: f32 = 3072. / 32768.;
const FAR: f32 = 1024. / 32768.;
const BODY: f32 = 256. / 32768.;
const QUIET: f32 = 32. / 32768.;

fn at(t: AmbientStamp, n: u64) -> AmbientStamp {
    AmbientStamp {
        at: t.at + Duration::from_millis(80 * n),
        unix_ms: t.unix_ms + 80 * n,
        source_bound_ms: t.source_bound_ms + 80 * n,
    }
}

struct Prefix {
    clock: AmbientClock,
    samples: VecDeque<PrerollFrame>,
    start: usize,
    trigger: Option<FrameOrigin>,
    renewed: AmbientStamp,
}

fn prefix(edge: Edge, peak: f32) -> Prefix {
    let (grant, demand) = watch::channel(AmbientDemand::for_test(1));
    let mut clock = AmbientClock::new(demand);
    let (mut tx, mut rx) = capture_ring_with_frames(2);
    let mut history = VecDeque::new();
    // The trigger is frame 25. Use a synthetic 80 ms cadence on both
    // sides of the actual renew() snapshot, with no wall-clock sleeps.
    let handoff = if matches!(edge, Edge::QueuedTrigger | Edge::PartialTrigger) {
        25
    } else {
        24
    };
    let mut t = clock.bounds[0].1;
    t.at -= Duration::from_millis(1920);
    t.unix_ms -= 1920;
    t.source_bound_ms = t.unix_ms;
    clock.bounds[0].1 = t;
    let origin = |index, bound| FrameOrigin {
        index,
        bound,
        channels: None,
    };
    let mut frame = [0.; FRAME_SAMPLES];
    let mut renewed = t;
    let mut trigger = None;
    for i in 1..=25 {
        let level = match i {
            1..=7 => QUIET,
            8..=22 => BODY,
            _ => peak,
        };
        let samples = [level; FRAME_SAMPLES];
        let mut filled = 0;
        if i == handoff {
            // One ALSA half-read already consumed, or the whole frame
            // written but not yet consumed, when the same demand arrives.
            if matches!(edge, Edge::Partial | Edge::PartialTrigger) {
                tx.try_push(&samples[..FRAME_SAMPLES / 2]).unwrap();
                filled = rx.try_read(&mut frame);
                assert_eq!(filled, FRAME_SAMPLES / 2);
            }
            if edge != Edge::Empty {
                tx.try_push(&samples[filled..]).unwrap();
            }
            grant.send_replace(AmbientDemand::for_test(2));
            clock.generation = clock.demand.borrow_and_update().generation();
            rx.compare_during(clock.generation);
            clock.renew(&rx, filled);
            renewed = clock.bounds[0].1;
            if edge == Edge::Loss {
                tx.mark_discontinuity();
            }
        }
        if i != handoff || edge == Edge::Empty {
            tx.try_push(&samples).unwrap();
        }
        assert_eq!(rx.try_read(&mut frame[filled..]), FRAME_SAMPLES - filled);
        assert_eq!(frame, samples);
        if rx.discard_if_discontinuous().unwrap().is_some() {
            assert_eq!(edge, Edge::Loss);
            // Even retaining the old history for this negative control
            // cannot restore a mark after the physical loss barrier.
            clock.reset(&rx, 0);
            history.push_back((frame, true, None));
            assert!(!clock.primary.confirms(&history, 3, 25));
            history.clear();
            continue;
        }
        let mut end = if i < handoff {
            at(t, i)
        } else {
            at(renewed, i - handoff + 1)
        };
        if edge == Edge::Jump && i >= handoff {
            end.unix_ms += 1000;
        }
        let stamp = clock.finish_frame(&rx, end).map(|s| origin(clock.frame, s));
        if i == 25 {
            trigger = stamp;
        } else {
            history.push_back((frame, i >= 8, stamp));
        }
    }
    let start = primary_preroll_start(&history, false, 0.002, |k| {
        clock.primary.confirms(&history, k, clock.frame)
    });
    Prefix {
        clock,
        samples: history,
        start,
        trigger,
        renewed,
    }
}

#[test]
fn a_handoff_keeps_the_onset_but_never_reissues_a_consent_stamp() {
    for edge in [
        Edge::Empty,
        Edge::Queued,
        Edge::Partial,
        Edge::QueuedTrigger,
        Edge::PartialTrigger,
        Edge::Jump,
        Edge::Loss,
    ] {
        let p = prefix(edge, NEAR);
        let mut rec = Recording::new(UtteranceKind::Command, 0.8);
        rec.time = at(p.renewed, 2).unix_ms;
        for (frame, _, stamp) in p.samples.range(p.start..) {
            rec.append_stamped(frame, *stamp);
        }
        rec.append_stamped(&[NEAR; FRAME_SAMPLES], p.trigger);
        let bound = rec.audio_start_bound(at(p.renewed, 3));
        match edge {
            Edge::Empty => assert!((1..=p.renewed.unix_ms).contains(&bound)),
            Edge::Queued | Edge::Partial => {
                assert!(p.trigger.is_some());
                assert_eq!(p.start, 3);
                assert_eq!(bound, 0);
                assert_eq!(late_voice_level(&p.samples, p.start, true), 0.);
                assert!(!independent_onset(&p.samples, 0.002));
            }
            Edge::QueuedTrigger | Edge::PartialTrigger => {
                assert!(p.trigger.is_none());
                assert!(continuous_prefix(&p.samples, p.start));
                assert_eq!(p.start, 3);
                assert_eq!(bound, 0);
            }
            Edge::Jump => {
                // A new stamp after the jump cannot prove a connection
                // with the frame pending before it. Only the VAD-only
                // fallback (15 ordinary plus five onset frames) survives.
                assert!(!p.trigger.unwrap().bound.same_clock(p.renewed));
                assert_eq!(p.samples.len() - p.start, WAKE_HISTORY_FRAMES);
                assert_eq!(
                    voice_lead(&p.clock, &p.samples, p.start, [true; 2], p.trigger, 0.002),
                    [0.; 2]
                );
                assert_eq!(p.start, 4);
                assert_eq!(bound, 0);
            }
            Edge::Loss => {
                assert_eq!(rec.samples.len(), FRAME_SAMPLES);
                assert_eq!(p.start, 0);
                assert!(p.samples.is_empty());
                // A full new frame after reset may be stamped. No pre-loss
                // audio survives, so the only possible bound is its own.
                let fresh = p.trigger.expect("first frame in the new span");
                assert!(fresh.bound.at >= p.renewed.at);
                assert_eq!(bound, fresh.bound.source_bound_ms);
                assert_eq!(
                    voice_lead(&p.clock, &p.samples, 0, [true; 2], p.trigger, 0.002),
                    [0.; 2]
                );
            }
        }
    }
}

#[test]
fn a_queued_trigger_only_credits_the_proved_strong_suffix() {
    let mut p = prefix(Edge::PartialTrigger, NEAR);
    let end = p.samples.len();
    let lead = |p: &Prefix, strong| {
        voice_lead(&p.clock, &p.samples, p.start, strong, p.trigger, NEAR / 2.)
    };
    assert_eq!(lead(&p, [true; 2]), [2., 2.]);
    assert_eq!(lead(&p, [true, false]), [0.; 2]);
    assert_eq!(lead(&p, [false, true]), [0., 2.]);
    let last = p.samples[end - 1].2.unwrap();
    let older = p.samples[end - 2].2;
    p.samples[end - 2].2 = None;
    assert_eq!(lead(&p, [true; 2]), [0., 2.]);
    p.samples[end - 2].2 = older;
    p.samples[end - 1].2.as_mut().unwrap().index -= 1;
    assert_eq!(lead(&p, [true; 2]), [0.; 2]);
    p.samples[end - 1].2 = Some(last);
    p.samples[end - 1].2.as_mut().unwrap().bound.unix_ms -= 5;
    assert_eq!(lead(&p, [true; 2]), [0.; 2]);
    p.samples[end - 1].2 = Some(last);
    // An inconsistent real origin cannot be overwritten by a mark
    // for the correct frame. Nor can a mark move to another trigger.
    p.trigger = Some(last);
    assert_eq!(lead(&p, [true; 2]), [0.; 2]);
    p.trigger = None;
    p.clock.frame += 1;
    assert_eq!(lead(&p, [true; 2]), [0.; 2]);
}

#[test]
fn only_a_proved_late_primary_can_rank_pcm_across_a_handoff() {
    for edge in [
        Edge::Empty,
        Edge::Queued,
        Edge::Partial,
        Edge::QueuedTrigger,
        Edge::PartialTrigger,
        Edge::Jump,
        Edge::Loss,
    ] {
        let mut p = prefix(edge, NEAR);
        let rank = |p: &Prefix, quiet, first| {
            late_primary_level(&p.samples, first, quiet, || {
                p.clock
                    .primary
                    .through_trigger(&p.samples, first, p.clock.frame, p.trigger)
            })
        };
        assert_eq!(rank(&p, false, p.start), 0.);
        assert_eq!(
            rank(
                &p,
                true,
                p.samples.len().saturating_sub(WAKE_PREROLL_FRAMES)
            ),
            0.
        );
        if matches!(edge, Edge::Jump | Edge::Loss) {
            assert_eq!(rank(&p, true, p.start), 0.);
            continue;
        }
        assert_eq!(rank(&p, true, p.start), NEAR);
        // A hole at the far end of the retained prefix must still veto
        // this comparison, even if the loud pair itself is intact.
        p.samples[p.start].2 = None;
        assert_eq!(rank(&p, true, p.start), 0.);
    }
}

struct Contender {
    claim: WakeClaim,
    endpoint: PostWakeEndpoint,
    clip: Recording,
}

fn time(epoch: Instant, i: u64) -> FrameTime {
    let t = epoch + Duration::from_millis(80 * (24 + i));
    FrameTime::new(t, t)
}

fn contender(arb: &WakeArbiter, room: &str, epoch: Instant, peak: f32, edge: Edge) -> Contender {
    let p = prefix(edge, peak);
    assert_eq!(p.start, 3);
    let mut guard = PrefixGuard::default();
    let mut times = prefix_time::VoiceTimes::default();
    for (i, (frame, voiced, _)) in p.samples.iter().enumerate() {
        guard.push(*voiced, frame_rms(frame));
        times.push(*voiced, epoch + Duration::from_millis(80 * i as u64));
    }
    let kept = p.samples.len() - p.start;
    assert!(!guard.clipped_speech(kept));
    let endpoint = PostWakeEndpoint::with_preroll_speech(0.002, true);
    let threshold = endpoint.level_threshold();
    let lead = voice_lead(
        &p.clock, &p.samples, p.start, [true; 2], p.trigger, threshold,
    );
    let trigger = time(epoch, 0).with_preroll(times.take(kept));
    let claim = arb.begin_with_floor(room, trigger, 0.8, peak, lead, 1.);
    claim.observe_frame_at(peak, 0.95, threshold, Some(trigger));
    let mut clip = Recording::new(UtteranceKind::Command, 0.8);
    clip.onset_samples = (kept - WAKE_PREROLL_FRAMES) * FRAME_SAMPLES;
    for (pcm, _, stamp) in p.samples.range(p.start..) {
        clip.append_stamped(pcm, *stamp);
    }
    clip.append_stamped(&[peak; FRAME_SAMPLES], p.trigger);
    Contender {
        claim,
        endpoint,
        clip,
    }
}

fn election(edge: Edge, begin_near: bool, finish_near: bool) -> (&'static str, bool) {
    let arb = WakeArbiter::default();
    let t = Instant::now();
    let near = || contender(&arb, "escritorio", t, NEAR, edge);
    let far = || contender(&arb, "living", t, FAR, Edge::Empty);
    let (mut a, mut b) = if begin_near {
        (near(), far())
    } else {
        let b = far();
        (near(), b)
    };
    // The stressed 240 ms passage straddles the hit. The same quieter
    // 240 ms passage and 800 ms of silence follow on both microphones.
    for i in 1..=13 {
        let (rms, vad) = if i <= 3 { (BODY, 0.95) } else { (QUIET, 0.) };
        for c in [&mut a, &mut b] {
            c.clip.samples.extend_from_slice(&[rms; FRAME_SAMPLES]);
            c.claim
                .observe_frame_at(rms, vad, c.endpoint.level_threshold(), Some(time(t, i)));
            let decision = c
                .endpoint
                .observe(rms, Some(vad), Duration::from_millis(80));
            assert_eq!(decision.dispatches(), i == 13);
        }
    }
    let finish = |c: Contender| {
        c.claim
            .finish_capture(c.clip.decision_rms(), time(t, 13), true)
    };
    let (first, second) = if finish_near { (a, b) } else { (b, a) };
    let left = finish(first);
    let right = finish(second);
    let first_won = left.0 == ArbitrationOutcome::Won;
    assert_ne!(first_won, right.0 == ArbitrationOutcome::Won);
    let source = if first_won { left.2 } else { right.2 };
    assert!(!source.alone);
    let room = if first_won == finish_near {
        "escritorio"
    } else {
        "living"
    };
    (room, source.ambiguous)
}

#[test]
fn renewal_must_not_move_a_clear_source_to_a_weaker_microphone() {
    let mut changes = Vec::new();
    for begin_near in [true, false] {
        for finish_near in [true, false] {
            let vote = |edge| election(edge, begin_near, finish_near);
            assert_eq!(vote(Edge::Empty), ("escritorio", false));
            for edge in [
                Edge::Queued,
                Edge::Partial,
                Edge::QueuedTrigger,
                Edge::PartialTrigger,
            ] {
                let outcome = vote(edge);
                if outcome != ("escritorio", false) {
                    changes.push((edge, begin_near, finish_near, outcome));
                }
            }
        }
    }
    assert!(changes.is_empty(), "clear source changed: {changes:?}");
}
