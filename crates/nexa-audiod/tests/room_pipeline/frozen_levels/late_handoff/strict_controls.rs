//! HF786. An already open secondary, an eligible primary and a pending
//! secondary are different states. Keep the same 76 frames and seven votes.
use super::*;
use nexa_proto::v1::WakeCounters;

// Inject model outputs after the fixture parser. A non-finite value models
// a failed reading and would never be accepted in a sealed FT97 record.
fn script(base: &Slot, primary: &[(usize, f32)], bank: &[(usize, f32)]) -> Arc<Slot> {
    let mut scores = base.scores.clone();
    for &(i, p) in primary {
        scores[i][2] = p;
    }
    for &(i, p) in bank {
        scores[i][3] = p;
    }
    Arc::new(Slot {
        index: 0,
        seal: String::new(),
        pcm: base.pcm.clone(),
        scores,
    })
}

fn no_delivery(result: &Value, w: WakeCounters) {
    assert_eq!((w.selected, w.published, w.recovered), (0, 0, 0));
    assert_eq!((w.no_speech, w.incomplete, w.yielded), (0, 0, 0));
    assert_eq!(result["clips"], json!([]));
    assert_eq!(result["replies"], json!([]));
}

#[test]
fn strict_block_cancels_a_pending_bank_even_on_its_due_frame() {
    replay(async {
        tokio::time::pause();
        let base = scene(None, true, 0.01);
        // The single bank hit at 21 waits ten frames. A block before it
        // has no pending state to clear. A hit on 21 cannot arm at all.
        for at in [20, 21, 22, 26, 30, 31] {
            for score in [0.40_f32.next_down(), 0.42] {
                let slot = script(&base, &[(at, score)], &[]);
                let (result, marks, w) = observe_guard(slot, true, 3).await;
                let blocked = score == 0.42;
                assert_eq!(w.guard_strict_frames, 76);
                assert_eq!(w.guard_blocked_frames, u64::from(blocked));
                assert_eq!(w.guard_strict_blocked_frames, u64::from(blocked));
                assert_eq!(
                    w.guard_strict_blocked_voice_frames,
                    u64::from(blocked && at <= 26)
                );
                assert_eq!(w.dropped, 0);
                if blocked && at >= 21 {
                    assert!(marks.is_empty());
                    assert_eq!(w.detected, 0);
                    no_delivery(&result, w);
                } else {
                    assert_eq!(marks, [Secondary(24, 7), Complete(40 * 80)]);
                    assert_eq!(w.detected, 1);
                    published(&result, UtteranceKind::MultiRateWake, 7, 47, 0.70);
                }
            }
        }
    });
}

#[test]
fn cooldown_discards_the_open_bank_below_the_primary_override() {
    replay(async {
        tokio::time::pause();
        let base = scene(None, true, 0.01);
        // A .90 bank can open in Cooldown. Its ordinary .70 would be
        // ineligible and could hide a failure to drop an open recording.
        for score in [0.39, 0.42, 0.8, 0.85_f32.next_down(), 0.85] {
            let slot = script(&base, &[(32, score)], &[(21, 0.90)]);
            let (result, marks, w) = observe_guard(slot, true, 9).await;
            assert_eq!(w.guard_cooldown_frames, 76);
            assert_eq!(w.guard_strict_blocked_frames, 0);
            assert_eq!(
                w.guard_cooldown_blocked_frames,
                u64::from((0.40..0.85).contains(&score))
            );
            if score == 0.39 {
                assert_eq!(marks, [Secondary(24, 7), Complete(40 * 80)]);
                assert_eq!((w.detected, w.dropped), (1, 0));
                published(&result, UtteranceKind::MultiRateWake, 7, 47, 0.90);
            } else if score == 0.85 {
                assert_eq!(
                    marks,
                    [
                        Secondary(24, 7),
                        Superseded,
                        Primary(15, 7, false),
                        Complete(31 * 80)
                    ]
                );
                assert_eq!((w.detected, w.dropped), (2, 1));
                published(&result, UtteranceKind::Command, 17, 48, score);
            } else {
                assert_eq!(marks, [Secondary(24, 7), Superseded]);
                assert_eq!((w.detected, w.dropped), (1, 1));
                no_delivery(&result, w);
            }
        }

        // Blocking consecutive candidates must not consume the override
        // or leave two opportunities to publish the same seven voice frames.
        let slot = script(&base, &[(32, 0.42), (33, 0.80), (34, 0.85)], &[(21, 0.90)]);
        let (result, marks, w) = observe_guard(slot, true, 9).await;
        assert_eq!(w.guard_cooldown_frames, 76);
        assert_eq!(w.guard_cooldown_blocked_frames, 2);
        assert_eq!((w.detected, w.dropped), (2, 1));
        assert_eq!(
            marks,
            [
                Secondary(24, 7),
                Superseded,
                Primary(15, 7, false),
                Complete(31 * 80)
            ]
        );
        published(&result, UtteranceKind::Command, 19, 50, 0.85);
    });
}

#[test]
fn a_blocked_score_does_not_spend_the_next_allowed_primary() {
    replay(async {
        tokio::time::pause();
        let base = scene(None, true, 0.01);
        // The secondary can be superseded on 32 or at the takeover.
        // The only published primary must keep its own score and PCM.
        for (at, start, votes) in [(33, 18, 7), (39, 16, 3)] {
            for next in [0., 0.90] {
                let slot = script(&base, &[(32, 0.42), (at, 0.45), (at + 1, next)], &[]);
                let (result, marks, w) = observe_guard(slot, true, 3).await;
                assert_eq!(w.guard_strict_frames, 76);
                assert_eq!(w.guard_blocked_frames, 1);
                assert_eq!(w.guard_strict_blocked_frames, 1);
                assert_eq!((w.detected, w.dropped), (2, 1));
                assert_eq!(
                    marks,
                    [
                        Secondary(24, 7),
                        Superseded,
                        Primary((at - start) as u64, votes, false),
                        Complete(((at + 16 - start) * 80) as u64)
                    ]
                );
                published(&result, UtteranceKind::Command, start, at + 16, 0.45);
            }
        }
    });
}

// The parent witness intentionally accepts only primary_threshold_met.
// Read the exact veto for invalid readings without broadening that oracle.
#[derive(Clone, Default)]
struct Causes(Arc<Mutex<Vec<String>>>);

impl Visit for Causes {
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "cause" {
            self.0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(value.to_owned());
        }
    }
    fn record_debug(&mut self, _: &Field, _: &dyn std::fmt::Debug) {}
}

impl<S: tracing::Subscriber> Layer<S> for Causes {
    fn on_event(&self, event: &tracing::Event<'_>, _: Context<'_, S>) {
        if event.metadata().target() == "nexa_audiod::wake_drop" {
            let mut fields = Fields::default();
            event.record(&mut fields);
            if fields.dropped && fields.provisional {
                event.record(&mut self.clone());
            }
        }
    }
}

#[test]
fn an_invalid_score_on_the_same_frame_still_vetoes_the_open_bank() {
    replay(async {
        tokio::time::pause();
        let base = scene(None, true, 0.01);
        for (primary, extra, blocked, cause) in [
            (0.42, f32::NAN, 1, "secondary_score_invalid"),
            (0.42, 1_f32.next_up(), 1, "secondary_score_invalid"),
            (f32::NAN, 0., 0, "primary_score_invalid"),
            (1_f32.next_up(), 0., 0, "primary_score_invalid"),
        ] {
            let slot = script(&base, &[(32, primary)], &[(32, extra)]);
            let marks = Arc::new(Mutex::new(Vec::new()));
            let causes = Causes::default();
            let reporter = tracing_subscriber::registry()
                .with(Witness(marks.clone()))
                .with(causes.clone());
            let (_, service) = services();
            let run = run_seeded(Feed(slot.clone()), service, slot, true, 3, |_| {});
            let (result, w) =
                tokio::time::timeout(Duration::from_secs(6), run.with_subscriber(reporter))
                    .await
                    .unwrap();
            assert_eq!(
                *marks.lock().unwrap(),
                [Secondary(24, 7), Unexpected("drop")]
            );
            assert_eq!(*causes.0.lock().unwrap(), [cause]);
            assert_eq!(w.guard_strict_frames, 76);
            assert_eq!(w.guard_blocked_frames, blocked);
            assert_eq!(w.guard_strict_blocked_frames, blocked);
            assert_eq!((w.detected, w.dropped), (1, 1));
            no_delivery(&result, w);
        }
    });
}
