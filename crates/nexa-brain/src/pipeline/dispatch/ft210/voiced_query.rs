//! An indirect light read needs valid evidence twice. Capture age may
//! cross the deadline after recognition but before local dispatch.
use super::*;

const QUERY: &str = "Nexa, ¿me decís si quedó prendida la luz del escritorio?";

#[derive(Debug)]
struct AfterRecognition {
    script: Arc<Script>,
    checks: AtomicUsize,
}

impl Clock for AfterRecognition {
    fn now(&self) -> i64 {
        // Keep the first check after STT recent. All subsequent checks
        // see the next millisecond. No sleeps or wall-clock tolerances.
        if self.script.reads.load(Ordering::Relaxed) == 0 {
            return self.script.now();
        }
        self.script.now() + i64::from(self.checks.fetch_add(1, Ordering::Relaxed) > 0)
    }

    fn monotonic(&self) -> Duration {
        self.script.monotonic()
    }
}

#[tokio::test]
async fn voseo_light_query_rechecks_age_before_reading() -> Result<(), BrainError> {
    let edge = NOW - RECOVERY_MAX_AGE_MS;
    for (captured, tick, expected) in [
        (edge + 1, false, true),
        (edge + 2, true, true),
        (edge + 1, true, false),
        (edge, false, false),
        (NOW + 1, false, false),
        (0, false, false),
    ] {
        let dir = tempfile::tempdir()?;
        let script = Arc::new(Script {
            text: QUERY,
            tail: Tail::Quiet,
            reads: AtomicUsize::new(0),
            checks: AtomicUsize::new(0),
        });
        let mut u = capture(QUERY, Context::Clear);
        u.captured_at_unix_ms = captured;
        u.audio_start_bound_unix_ms = captured.saturating_sub(2_000);
        let mut brain = fresh_brain(&dir, script.clone(), Context::Clear, false, &u).await?;
        let clock = Arc::new(AfterRecognition {
            script: script.clone(),
            checks: AtomicUsize::new(0),
        });
        if tick {
            Arc::get_mut(&mut brain).expect("isolated test brain").clock = clock.clone();
        }
        let generation = brain.active.followups.generation();
        let result = prepare(&brain, &script, &u, generation).await?;
        let reason = &result.payload["reason"];
        assert_eq!(result.admitted, expected, "{captured} tick={tick} {reason}");
        assert_eq!(script.checks.load(Ordering::Relaxed), 0);
        if tick {
            assert!(clock.checks.load(Ordering::Relaxed) >= 2);
        }
        if expected {
            assert_eq!(reason, "named_local_read");
            let (p, _) = result.prepared.expect("fresh local read");
            assert!(p.model_window.is_none());
            assert!(matches!(p.routed.route, Route::HomeState(
                nexa_nlu::grammar::HomeStateQuery::Light(room)) if room == ROOM));
        } else {
            assert_eq!(reason, "unverified_light_state");
            assert!(result.payload["transcript"].is_null());
            assert!(result.payload["normalized"].is_null());
            assert!(result.prepared.is_none());
        }
    }
    Ok(())
}
