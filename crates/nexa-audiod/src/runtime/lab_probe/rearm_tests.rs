//! Exercise the actual probe on synthetic frames. No asynchronous wall-clock
//! assumptions about the verifier: the test explicitly releases each record.
use super::*;
use crate::command_tail::CommandTails;

struct Wave<'a> {
    probe: Probe,
    report: Arc<LabProbeRearm>,
    history: VecDeque<PrerollFrame>,
    prefix: PrefixGuard,
    arbiter: WakeArbiter,
    guard: AmbientGuard,
    tails: Monitor<'a>,
    base: AmbientStamp,
    index: u64,
    records: Vec<Recording>,
}

fn replay(enabled: bool, run: impl FnOnce(&mut Wave<'_>)) {
    let registry = CommandTails::default();
    let (_closed, closed) = watch::channel(false);
    let (_stop, stop) = watch::channel(false);
    let report = Arc::new(LabProbeRearm::default());
    run(&mut Wave {
        probe: Probe::new(enabled.then(|| Arc::clone(&report))),
        report,
        history: VecDeque::new(),
        prefix: PrefixGuard::default(),
        arbiter: WakeArbiter::default(),
        guard: AmbientGuard::default(),
        tails: registry.open("lab", 1, closed, stop),
        base: AmbientStamp::now(),
        index: 0,
        records: Vec::new(),
    });
}

impl Wave<'_> {
    fn now(&self) -> AmbientStamp {
        let ms = self.index * 80;
        AmbientStamp {
            at: self.base.at + Duration::from_millis(ms),
            unix_ms: self.base.unix_ms + ms,
            source_bound_ms: self.base.unix_ms + ms,
        }
    }

    fn tick(&mut self, voice: bool, change: impl FnOnce(&mut Frame<'_>)) {
        self.index += 1;
        let observed = self.now();
        let rms = if voice { 0.04 } else { 0.0003 };
        let samples = [rms; FRAME_SAMPLES];
        let mut f = Frame {
            available: true,
            room_id: "escritorio",
            primary: 0.01,
            bank_pending: false,
            bank: Some(0.01),
            score: Some(0.04),
            samples: &samples,
            speech: if voice { 0.9 } else { 0.01 },
            rms,
            floor: 0.002,
            history: &self.history,
            prefix: self.prefix,
            origin: Some(FrameOrigin {
                index: self.index,
                bound: observed,
                channels: None,
            }),
            observed,
            time: observed.at.into(),
            arbiter: &self.arbiter,
            guard: &self.guard,
            tails: &self.tails,
        };
        change(&mut f);
        self.tails.frame(f.speech, f.rms, !f.available);
        // process_frames feeds both policies the primary veto via availability.
        // Only RA1 also checks the raw primary level when counting quiet.
        f.available &= (0.0..0.40).contains(&f.primary);
        let voiced = f.speech >= PREROLL_VAD_THRESHOLD;
        let previous = (*f.samples, voiced, f.origin);
        let level = f.rms;
        if let Some(rec) = self.probe.step(f) {
            assert!(self.tails.lab_quiet(rec.id));
            assert!(!rec.leading_speech_cut);
            self.probe.enqueued(self.index);
            self.records.push(rec);
        }
        if self.history.len() == WAKE_LOOKBACK_FRAMES {
            self.history.pop_front();
        }
        self.history.push_back(previous);
        self.prefix.push(voiced, level);
    }

    fn blocks(&mut self, voice: bool, count: usize) {
        for _ in 0..count {
            self.tick(voice, |_| {});
        }
    }

    fn stop(&mut self) {
        self.blocks(true, 2);
        self.tick(true, |f| f.primary = 0.40);
        assert!(matches!(self.probe.0, Stage::Stopped));
    }

    fn request(&mut self) {
        self.blocks(true, 10);
        self.tick(true, |f| f.score = Some(PROBE_MIN));
        self.blocks(true, 5);
        self.tick(true, |f| f.score = Some(0.97));
        self.blocks(true, 8);
        self.blocks(false, 45);
    }
}

#[test]
fn exactly_24_new_quiet_frames_and_a_new_crossing_allow_one_more_attempt_only() {
    for (enabled, gap) in [(false, 80)]
        .into_iter()
        .chain((0..=24).map(|gap| (true, gap)))
    {
        replay(enabled, |w| {
            w.stop();
            w.blocks(false, gap);
            assert_eq!(w.report.frames(), [None, None]);
            let onset = w.index + 1;
            w.request();
            if !enabled || gap < 24 {
                assert!(w.records.is_empty(), "enabled={enabled}, gap={gap}");
                // With a short gap the first possible run of 24 starts
                // *after* the 25 voiced frames of the second request.
                let later = enabled.then_some(onset + 25 + 24);
                assert_eq!(w.report.frames(), [later, None], "gap={gap}");
                return;
            }
            assert_eq!(w.records.len(), 1);
            let rec = &w.records[0];
            assert_eq!(rec.score, 0.97);
            let (_, last) = rec.sample_span.unwrap();
            let start = last.index + 1 - (rec.samples.len() / FRAME_SAMPLES) as u64;
            // Ten voiced frames before the crossing, then eight of delay.
            assert_eq!(start, 28 + 18 - WAKE_LOOKBACK_FRAMES as u64);
            assert!(
                rec.samples[..6 * FRAME_SAMPLES]
                    .iter()
                    .all(|s| *s == 0.0003)
            );
            let marks = [Some(28), Some(last.index + u64::from(FRAMES))];
            assert_eq!(w.report.frames(), marks);
            w.records.clear();
            w.blocks(false, 100);
            w.request();
            assert!(w.records.is_empty());
            assert_eq!(w.report.frames(), marks);
        });
    }
}

#[test]
fn earlier_clause_is_never_erased_by_rearm_or_by_an_unverified_attempt() {
    for gap in [24, 31, 32] {
        replay(true, |w| {
            w.blocks(true, 5);
            w.stop();
            w.blocks(false, gap);
            w.request();
            assert!(w.report.frames()[0].is_some());
            assert_eq!(w.records.len(), usize::from(gap == 32));
        });
    }
}

#[test]
fn submitted_permit_and_outstanding_work_require_fresh_quiet_after_release() {
    for revoke in [false, true] {
        replay(true, |w| {
            w.blocks(false, 29);
            w.request();
            assert_eq!(w.records.len(), 1);
            let permit = w.records[0].lab_permit.as_ref().unwrap().clone();
            if revoke {
                w.tick(false, |f| f.available = false);
            }
            assert_eq!(permit.upgrade().is_none(), revoke);
            w.blocks(false, 60);
            assert_eq!(w.report.frames(), [None, None]);
            w.records.clear();
            if !revoke {
                w.blocks(false, 60);
                assert_eq!(w.report.frames(), [None, None]);
            }
            drop(permit);
            let start = w.index + 25;
            w.blocks(false, 24);
            assert_eq!(w.report.frames(), [None, None]);
            w.request();
            assert_eq!(w.report.frames()[0], Some(start));
            assert_eq!(w.records.len(), 1);
            let next = w.records[0].lab_permit.as_ref().unwrap();
            assert!(next.upgrade().is_some());
            w.tick(false, |f| f.bank = Some(0.55));
            assert!(
                w.records[0]
                    .lab_permit
                    .as_ref()
                    .unwrap()
                    .upgrade()
                    .is_none()
            );
        });
    }
}

#[test]
fn pending_ordinary_work_blocks_the_whole_wait_even_after_the_capture_ended() {
    for kind in [
        UtteranceKind::Command,
        UtteranceKind::RecoveredCommand,
        UtteranceKind::MultiRateWake,
        UtteranceKind::FollowUp,
    ] {
        replay(true, |w| {
            w.stop();
            let mut rec = Recording::new(kind, 0.93);
            w.probe.track(&mut rec);
            w.blocks(false, 80);
            assert_eq!(w.report.frames(), [None, None]);
            drop(rec);
            w.blocks(false, 24);
            assert_eq!(w.report.frames(), [None, None]);
            w.tick(true, |_| {});
            assert_eq!(w.report.frames(), [Some(w.index), None]);
        });
    }
}

#[test]
fn blanks_vad_level_pulses_and_reservations_reset_the_run_at_the_exact_limits() {
    for rule in 0..8 {
        replay(true, |w| {
            w.stop();
            w.blocks(false, 23);
            w.tick(false, |f| match rule {
                0 => {
                    f.rms = 0.;
                    f.samples = &[0.; FRAME_SAMPLES];
                }
                1 => f.speech = 0.20,
                2 => f.rms = 0.002,
                3 => f.score = Some(0.55),
                4 => f.bank = Some(0.55),
                5 => f.primary = 0.40,
                6 => f.bank_pending = true,
                _ => f.available = false,
            });
            w.blocks(false, 24);
            assert_eq!(w.report.frames(), [None, None], "rule {rule}");
            w.tick(true, |_| {});
            assert_eq!(w.report.frames(), [Some(w.index), None], "rule {rule}");
        });
    }
}

#[test]
fn a_hole_bad_clock_missing_score_or_explicit_loss_disables_ra1_for_this_wave() {
    for rule in 0..9 {
        replay(true, |w| {
            w.stop();
            w.blocks(false, 12);
            if rule == 0 {
                w.probe.veto();
            } else {
                w.tick(false, |f| match rule {
                    1 => f.origin = None,
                    2 => f.origin.as_mut().unwrap().index += 1,
                    3 => f.origin.as_mut().unwrap().bound.unix_ms += 12,
                    4 => f.bank = None,
                    5 => f.score = Some(f32::NAN),
                    6 => f.primary = 1.1,
                    7 => f.rms = f32::INFINITY,
                    _ => f.speech = -0.01,
                });
            }
            w.blocks(false, 80);
            w.request();
            assert!(w.records.is_empty(), "rule {rule}");
            assert_eq!(w.report.frames(), [None, None]);
        });
    }
}

#[test]
fn two_adjacent_voiced_frames_are_required_and_guard_and_arbitration_still_win() {
    for rule in 0..3 {
        replay(true, |w| {
            if rule == 0 {
                w.tick(true, |f| f.primary = 0.4);
            } else {
                w.stop();
            }
            if rule == 1 {
                let now = w.now().at;
                for _ in 0..3 {
                    w.guard.record(now, CaptureOutcome::Rejected);
                }
            }
            w.blocks(false, 24);
            let _claim = (rule == 2).then(|| w.arbiter.begin("other", w.now().at, 0.8, 0.04));
            w.tick(true, |_| {});
            assert_eq!(w.report.frames(), [None, None]);
        });
    }
}

#[test]
fn a_stale_peak_cannot_cross_the_boundary_and_a_fresh_peak_does_not_resurrect_twice() {
    replay(true, |w| {
        w.stop();
        w.tick(true, |f| f.score = Some(1.));
        w.blocks(false, 40);
        w.blocks(true, 25);
        w.blocks(false, 45);
        assert_eq!(w.report.frames(), [Some(29), None]);
        w.tick(false, |f| f.score = Some(1.));
        w.blocks(false, 50);
        w.request();
        assert!(w.records.is_empty());
        assert_eq!(w.report.frames(), [Some(29), None]);
    });
}
