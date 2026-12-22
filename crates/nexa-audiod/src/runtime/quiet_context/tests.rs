use super::*;

mod edge;
mod late_window;
mod soft;
mod tickets;

const FRAME: usize = FRAME_SAMPLES;
const QUIET: f32 = 0.001;
const SPEECH: f32 = 0.04;

struct Scene {
    tx: watch::Sender<AmbientDemand>,
    clock: AmbientClock,
    trigger: FrameOrigin,
    frames: VecDeque<PrerollFrame>,
    history: History,
}

impl Scene {
    fn new() -> Self {
        let (tx, demand) = watch::channel(AmbientDemand::for_test(7));
        let mut clock = AmbientClock::new(demand);
        let now = Instant::now();
        let mut history = History::default();
        let mut frames = VecDeque::new();
        for i in 0..=24 {
            let index = i as u64 + 1;
            let at = now + Duration::from_millis(index * 80);
            let unix_ms = 10_000 + index * 80;
            let stamp = FrameOrigin {
                index,
                bound: AmbientStamp {
                    at,
                    unix_ms,
                    source_bound_ms: unix_ms - 40,
                },
                channels: None,
            };
            let voiced = i >= START;
            let (vad, level) = if voiced { (0.5, SPEECH) } else { (0.01, QUIET) };
            assert!(history.observe(index, Some(at), vad, level));
            frames.push_back(([level; FRAME], voiced, Some(stamp)));
        }
        let trigger = frames.pop_back().unwrap().2.unwrap();
        clock.frame = trigger.index;
        Self {
            tx,
            clock,
            trigger,
            frames,
            history,
        }
    }

    fn lead(&self) -> Option<Box<Lead>> {
        self.history.prepare(
            &self.frames,
            &self.clock,
            Some(self.trigger),
            PrefixGuard::default(),
            PrefixGuard::default(),
            false,
        )
    }

    fn capture(&self) -> Recording {
        let mut rec = Recording::new(UtteranceKind::Command, 0.9);
        rec.time = self.trigger.bound.unix_ms;
        rec.quiet_lead = self.lead();
        assert!(rec.quiet_lead.is_some());
        rec.uncontested_wake = true;
        for (pcm, _, origin) in self.frames.range(START..) {
            rec.append_stamped(pcm, *origin);
        }
        rec.append_stamped(&[SPEECH; FRAME], Some(self.trigger));
        rec
    }
}

fn finish(rec: &mut Recording) {
    rec.quiet_lead.take().unwrap().commit(rec);
}

#[test]
fn preserve_the_original_election_and_all_final_vetoes() {
    let scene = Scene::new();
    for fault in 0..9 {
        let mut rec = scene.capture();
        match fault {
            0 => rec.follow_up_of = Some(uuid::Uuid::new_v4()),
            1 => rec.leading_speech_cut = true,
            2 => rec.disputed_tail_cut = true,
            3 => rec.cut_owned_by = Some(3),
            4 => rec.kind = UtteranceKind::RecoveredCommand,
            5 => rec.uncontested_wake = false,
            6 => rec.ambiguous_source = true,
            7 => rec.onset_samples = FRAME,
            _ => rec.kind = UtteranceKind::MultiRateWake,
        }
        let before = (
            rec.id,
            rec.samples.clone(),
            rec.onset_samples,
            rec.clipped_prefix(),
        );
        finish(&mut rec);
        let cut = rec.clipped_prefix();
        assert_eq!(before, (rec.id, rec.samples, rec.onset_samples, cut));
    }
}

#[test]
fn a_valid_lead_includes_the_earliest_original_source_bound_and_keeps_rms() {
    let mut scene = Scene::new();
    scene.frames[START - 1]
        .2
        .as_mut()
        .unwrap()
        .bound
        .source_bound_ms = 551;
    let mut rec = scene.capture();
    let now = scene.trigger.bound;
    let original = (rec.id, rec.time, rec.decision_rms());
    assert!(rec.audio_start_bound(now) > 551);
    finish(&mut rec);
    assert_eq!(rec.audio_start_bound(now), 551);
    assert_eq!(original, (rec.id, rec.time, rec.decision_rms()));
    assert_eq!(rec.onset_samples, EXTRA * FRAME);
    assert_eq!(rec.samples.len(), (WIDE + 1) * FRAME);
    assert_eq!(rec.samples[..EXTRA * FRAME], vec![QUIET; EXTRA * FRAME]);
    assert!(rec.channels.is_none());
}

#[test]
fn missing_origins_break_physical_proof_and_invalid_bounds_only_retire_review() {
    for i in BEGIN..START {
        for fault in 0..5 {
            let mut scene = Scene::new();
            let stamp = scene.frames[i].2.as_mut().unwrap();
            match fault {
                0 => stamp.index += 1,
                1 => stamp.bound.unix_ms += 10,
                2 => scene.frames[i].2 = None,
                3 => stamp.bound.source_bound_ms = 0,
                _ => stamp.bound.source_bound_ms = stamp.bound.unix_ms + 1,
            }
            if fault < 3 {
                assert!(scene.lead().is_none());
            } else {
                let mut rec = scene.capture();
                finish(&mut rec);
                assert_eq!(rec.onset_samples, EXTRA * FRAME);
                assert_eq!(rec.audio_start_bound(scene.trigger.bound), 0);
                assert!(rec.channels.is_none());
            }
        }
    }
}

#[test]
fn lost_source_or_subscriber_after_the_lead_never_grants_a_review() {
    for fault in 0..4 {
        let scene = Scene::new();
        let mut rec = scene.capture();
        match fault {
            0 => rec.append_stamped(&[SPEECH; FRAME], None),
            1 => {
                scene.tx.send_replace(AmbientDemand::for_test(7));
            }
            2 => {
                scene.tx.send_replace(AmbientDemand::default());
                scene.tx.send_replace(AmbientDemand::for_test(7));
            }
            _ => drop(scene.tx),
        }
        finish(&mut rec);
        assert_eq!(rec.onset_samples, EXTRA * FRAME);
        assert_eq!(rec.audio_start_bound(scene.trigger.bound), 0);
        assert!(rec.channels.is_none());
    }
}

#[test]
fn no_detached_weak_frame_or_stale_frame_can_prove_a_quiet_lead() {
    let arrival = Instant::now();
    for (vad, rms, accepted) in [
        (0.20_f32.next_down(), 0.004, true),
        (0.20, 0.004, false),
        (0.0, 0.0, false),
        (0.01, 0.004_f32.next_up(), false),
        (0.01, 0.006, false),
        (f32::NAN, QUIET, false),
        (-0.01, QUIET, false),
    ] {
        let mut scene = Scene::new();
        scene.history = History::default();
        for i in 0..=24 {
            let (p, v) = if i == 7 {
                (vad, rms)
            } else if i >= START {
                (0.50, 0.006)
            } else {
                (0.01, QUIET)
            };
            scene.history.observe(i as u64 + 1, Some(arrival), p, v);
        }
        assert_eq!(scene.lead().is_some(), accepted);
    }
    for fault in 0..3 {
        let mut scene = Scene::new();
        let at = scene.history.last.unwrap().1;
        let (index, t) = match fault {
            0 => (27, Some(at)),
            1 => (26, Some(at - Duration::from_millis(1))),
            _ => (26, None),
        };
        assert!(!scene.history.observe(index, t, 0.0, QUIET));
        assert!(scene.lead().is_none());
        assert!(scene.history.levels.iter().all(|s| *s == Level::Unknown));
    }
}

#[test]
fn an_earlier_clause_or_an_unresolved_secondary_invalidates_the_extra_edge() {
    let scene = Scene::new();
    let mut guard = PrefixGuard::default();
    for i in (1..=24).rev() {
        let v = matches!(i, 19..=21 | 16 | 12..=14);
        guard.push(v, if v { SPEECH } else { QUIET });
    }
    assert!(!guard.clipped_speech(WAKE_PREROLL_FRAMES));
    assert!(guard.clipped_speech(WIDE) && guard.clipped_tail(WIDE));
    let none = PrefixGuard::default();
    for (a, b) in [(guard, none), (none, guard)] {
        assert!(
            scene
                .history
                .prepare(
                    &scene.frames,
                    &scene.clock,
                    Some(scene.trigger),
                    a,
                    b,
                    false
                )
                .is_none()
        );
    }
}

mod rise;
