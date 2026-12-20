//! The alarm is independent of active work and tied to one archive.
//! Do not carry an archive, row, key or review lock across an await.
use super::*;
use std::sync::Arc;

async fn timer(brain: &Brain) {
    let mut owner = None;
    loop {
        let Some((change, next)) = ({
            let mut state = brain.review.lock();
            state
                .window
                .as_mut()
                .and_then(|w| w.archive.as_mut())
                .and_then(|a| a.rw29_alarm(brain.now(), owner.as_ref()))
        }) else {
            return;
        };
        owner.get_or_insert_with(|| Arc::clone(&change));
        if let Some(at) = next {
            tokio::select! {
                biased;
                _ = change.notified() => (),
                _ = sleep_until(at) => (),
            }
        } else {
            change.notified().await;
        }
    }
}

pub(in crate::pipeline::review::tests::rw3::rw27) async fn monitored<T>(
    brain: &Brain,
    run: impl Future<Output = T>,
) -> T {
    tokio::pin!(run);
    tokio::select! {
        biased;
        result = &mut run => result,
        () = timer(brain) => run.await,
    }
}

fn visible(brain: &Brain) -> Option<Value> {
    let mut state = brain.review.lock();
    if !state.private_ready() || brain.shutdown.is_cancelled() {
        return None;
    }
    let window = state.window.as_mut()?;
    if window.closed.is_cancelled() {
        return None;
    }
    window.archive.as_mut()?.rw29_report(brain.now())
}

pub(super) fn report(brain: &Brain) -> Value {
    visible(brain).unwrap()
}

pub(super) fn verify(actual: &Value, predicted: &Value) {
    for key in [
        "active_compact_bytes",
        "extra_reserved_bytes",
        "eligible_complete",
        "extra_visible",
        "total_rows",
        "expired",
        "capacity",
        "peak_reserved_bytes",
        "peak_rows",
    ] {
        assert_eq!(actual[key], predicted[key], "{key}");
    }
    assert_eq!(actual["unreadable"], 0);
    assert_eq!(actual["forgotten"], 0);
}

#[tokio::test(start_paused = true)]
async fn rw29_pilot() -> Result<(), BrainError> {
    study(10, PILOT_BYTES, true).await
}

#[tokio::test(start_paused = true)]
#[ignore = "RW29 encrypted passive FIFO vs A and RW28, 768 MiB, three and four rooms"]
async fn rw29_full() -> Result<(), BrainError> {
    study(3_000, archive::LIMIT_MIB as usize * 1024 * 1024, true).await
}

// Positive controls. With three conversations already present there is
// space for the command but not for its optional opposite-channel offer.
// Let all assigned work finish, then apply pressure without polling the
// worker again. Subsequent expiration cannot be attributed to the worker.
async fn retained(unissued: bool) -> Result<(tempfile::TempDir, Arc<Brain>, Instant), BrainError> {
    let charges = Charges {
        command: calibrate(COMMAND).await?,
        talk: calibrate(TALKING).await?,
    };
    let limit = 3 * (charges.talk.compact + charges.talk.saved) + usize::from(unissued) * 70_000;
    let mut audit = Audit {
        encrypted: true,
        ledger: Some(Ledger::new(limit, charges)),
        ..Default::default()
    };
    let lane = lane(COST);
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    configure(&brain, limit, Some(archive::Archive::enable_rw29));
    let clear = AmbientControlStatus::default();
    let mut session = brain.review.pair_session(0, brain.now(), clear).unwrap();
    advance(Duration::from_secs(10)).await;
    let first = Instant::now();
    let target = if unissued { 3 } else { 0 };
    let mut inputs = Vec::new();
    let mut push = |i, due, session: &mut Session| {
        let grant = session.renew(&clear, brain.now()).unwrap();
        let source = if i == target { COMMAND } else { TALKING };
        let clip = Clip {
            room: i % 4,
            due,
            ..source
        };
        let before = occupancy(&brain);
        let head = i - before.0;
        let old = score::read(&brain, &inputs, head..(head + 2).min(i));
        let delivered = deliver(&brain, session, &grant, i, clip);
        assert_eq!(delivered, i != target || !unissued);
        let after = occupancy(&brain);
        inputs.push(Input {
            clip,
            peer: i == target && delivered,
        });
        audit.arrival(
            &brain,
            before,
            after,
            &inputs,
            &old[..before.0 + 1 - after.0],
        );
    };
    for i in 0..=target {
        push(i, 0, &mut session);
    }
    let wait = async {
        for t in 1..=90 {
            sleep_until(first + Duration::from_secs(t)).await;
            session.renew(&clear, brain.now()).unwrap();
        }
    };
    tokio::select! {
        biased;
        () = wait => (),
        () = TRACE.scope(brain.review.clone(), brain.run_command_review()) => panic!("worker quit"),
    }
    for i in (target + 1)..(4 + target + usize::from(unissued)) {
        push(i, 90, &mut session);
    }
    assert_eq!(occupancy(&brain).0, 3);
    audit.observe(&brain, &lane, first);
    let actual = &audit.actual[0];
    verify(actual, &audit.reports[0]);
    assert_eq!(actual["extra_visible"], 1);
    assert_eq!(actual["visible_unissued"], usize::from(unissued));
    assert_eq!(actual["visible_paired"], usize::from(!unissued));
    assert!(actual["extra_charge_bytes"].as_u64().unwrap() < charges.command.compact as u64);
    Ok((dir, brain, first))
}

fn with_archive<T>(brain: &Brain, f: impl FnOnce(&mut archive::Archive) -> T) -> T {
    let mut state = brain.review.lock();
    f(state.window.as_mut().unwrap().archive.as_mut().unwrap())
}

#[tokio::test(start_paused = true)]
async fn rw29_expiry_without_any_activity_or_active_purge() -> Result<(), BrainError> {
    let (_dir, brain, first) = retained(false).await?;
    let visible_end = first + Duration::from_millis(24 * 3_600_000 - 65_000 - COMMAND.ms);
    let active_end = with_archive(&brain, |a| {
        a.next_deadline(brain.now(), Instant::now()).unwrap()
    });
    assert!(visible_end < active_end);
    let idle = async {
        tokio::task::yield_now().await;
        advance(visible_end - Instant::now() - Duration::from_millis(1)).await;
        tokio::task::yield_now().await;
        assert_eq!(with_archive(&brain, |a| a.rw29_count()), 1);
        advance(Duration::from_millis(1)).await;
        tokio::task::yield_now().await;
        assert_eq!(with_archive(&brain, |a| a.rw29_count()), 0);
    };
    monitored(&brain, idle).await;
    assert_eq!(report(&brain)["expired"], 1);
    assert_eq!(
        with_archive(&brain, |a| a.next_deadline(brain.now(), Instant::now())),
        Some(active_end)
    );
    brain.shutdown();
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw29_unissued_peer_and_civil_expiry_do_not_cancel_other_work() -> Result<(), BrainError> {
    let (_dir, brain, first) = retained(true).await?;
    let end =
        brain.now() - first.elapsed().as_millis() as u64 + 24 * 3_600_000 - 65_000 - COMMAND.ms;
    with_archive(&brain, |a| {
        assert!(!a.purge(end - 1));
        assert_eq!(a.rw29_count(), 1);
        assert!(!a.purge(end));
        assert_eq!(a.rw29_count(), 0);
        assert!(!a.purge(end - 1));
        assert_eq!(a.rw29_count(), 0);
    });
    assert_eq!(report(&brain)["expired"], 1);
    assert_eq!(occupancy(&brain).0, 3);
    brain.shutdown();
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw29_forgetting_a_command_or_losing_credit_drops_it_permanently() -> Result<(), BrainError>
{
    for forget_command in [true, false] {
        let (_dir, brain, _) = retained(false).await?;
        if forget_command {
            brain.review.forget(&utterance_id(0));
            assert_eq!(report(&brain)["forgotten"], 1);
        } else {
            for i in 1..4 {
                brain.review.forget(&utterance_id(i));
            }
            assert_eq!(report(&brain)["capacity"], 1);
        }
        assert_eq!(report(&brain)["extra_visible"], 0);
        brain.shutdown();
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw29_pause_destroys_only_window_and_alarm_before_regrant() -> Result<(), BrainError> {
    let (_dir, brain, _) = retained(false).await?;
    let pause = async {
        tokio::task::yield_now().await;
        let paused = brain
            .review
            .configure(request_state(false, ""), brain.clock.clone())
            .await
            .unwrap();
        assert!(visible(&brain).is_none());
        assert!(brain.review.lock().window.is_none());
        paused
    };
    let (paused, ()) = tokio::join!(biased; pause, timer(&brain));
    brain
        .review
        .configure(all_present(&paused.revision), brain.clock.clone())
        .await
        .unwrap();
    assert!(visible(&brain).is_none());
    configure(&brain, PILOT_BYTES, Some(archive::Archive::enable_rw29));
    assert_eq!(report(&brain)["extra_visible"], 0);
    brain.shutdown();
    Ok(())
}
