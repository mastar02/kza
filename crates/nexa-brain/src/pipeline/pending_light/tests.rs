use super::*;
use nexa_ha::Operation;
use std::sync::{
    Barrier,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;
use tokio::time::timeout;

fn stamp(captured_ms: u64) -> Stamp {
    Stamp {
        generation: 7,
        epoch: 0,
        captured_ms,
    }
}

fn lamp() -> EffectIntent {
    EffectIntent {
        entity_id: "light.internal_test_lamp".into(),
        operation: Operation::TurnOff,
    }
}

fn pending() -> Arc<PendingLight> {
    PendingLight::new(
        "private-owner",
        &CancellationToken::new(),
        stamp(1000),
        lamp(),
    )
}

async fn finished(p: &PendingLight) {
    assert!(timeout(Duration::from_secs(1), p.wait(true)).await.is_ok());
}

#[tokio::test]
async fn early_failure_releases_but_only_silences_a_replaced_owner() {
    for replaced in [true, false] {
        let p = pending();
        if replaced {
            assert!(p.yield_to(stamp(1001)).is_some());
        }
        p.finish_without_send();
        finished(&p).await;
        assert_eq!(p.stop_owner.is_cancelled(), replaced);
        assert!(!p.abandon());
        assert!(
            p.send::<()>("private-owner", &lamp(), 7, 1002, |_| panic!(
                "already closed"
            ))
            .is_err()
        );
    }
}

#[tokio::test]
async fn receipt_gate_outlives_owner_without_transferring_authority() {
    let p = pending();
    assert!(!format!("{p:?}").contains("internal_test_lamp"));
    assert!(!format!("{p:?}").contains("private-owner"));
    for ms in [1001, 1002] {
        assert!(matches!(
            p.yield_to(stamp(ms)),
            Some(Handoff::BeforeSubmission)
        ));
    }
    assert!(
        p.send::<()>("reader", &lamp(), 7, 1003, |_| panic!("not owner"))
            .is_err()
    );
    let Ok(observation) = p.send("private-owner", &lamp(), 7, 1003, Ok) else {
        panic!("owner rejected")
    };
    assert!(p.stop_owner.is_cancelled());
    assert!(matches!(
        p.yield_to(stamp(1004)),
        Some(Handoff::AfterSubmission)
    ));
    assert!(!p.abandon());
    assert!(
        p.send::<()>("private-owner", &lamp(), 7, 1005, |_| panic!(
            "resubmission"
        ))
        .is_err()
    );
    assert!(timeout(Duration::from_secs(1), p.wait(false)).await.is_ok());
    tokio::select! {
        biased;
        ()=p.wait(true) => panic!("state reply raced the observer"),
        ()=std::future::ready(()) => {}
    }
    observation.cancel();
    finished(&p).await;
}

#[tokio::test]
async fn yielded_switch_rechecks_target_stream_age_and_result() {
    use super::super::dispatch::RECOVERY_MAX_AGE_MS;
    for next in [
        stamp(1000),
        stamp(1),
        Stamp {
            generation: 8,
            ..stamp(1001)
        },
        Stamp {
            epoch: 1,
            ..stamp(1001)
        },
    ] {
        let p = pending();
        assert!(p.yield_to(next).is_none());
        assert!(p.abandon());
        finished(&p).await;
    }
    let other = EffectIntent {
        entity_id: "light.other".into(),
        ..lamp()
    };
    for (action, generation, now) in [
        (lamp(), 8, 1005),
        (lamp(), 7, 999),
        (lamp(), 7, 1000 + RECOVERY_MAX_AGE_MS),
        (other, 7, 1005),
    ] {
        let p = pending();
        assert!(p.yield_to(stamp(1001)).is_some());
        assert!(
            p.send::<()>("private-owner", &action, generation, now, |_| panic!(
                "invalid switch"
            ))
            .is_err()
        );
        finished(&p).await;
    }
    let p = pending();
    assert!(p.yield_to(stamp(1001)).is_some());
    let denied = p.send::<()>("private-owner", &lamp(), 7, 1002, |_| {
        Err(Status::permission_denied("test grant"))
    });
    assert!(matches!(denied,Err(e) if e.code()==tonic::Code::PermissionDenied));
    assert!(p.stop_owner.is_cancelled());
    finished(&p).await;
}

#[tokio::test]
async fn unwinding_a_submission_never_strands_the_reader() {
    let p = pending();
    assert!(p.yield_to(stamp(1001)).is_some());
    let fail = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = p.send::<()>("private-owner", &lamp(), 7, 1002, |_| panic!("mock submit"));
    }));
    assert!(fail.is_err());
    finished(&p).await;
    assert!(p.yield_to(stamp(1003)).is_none());
    assert!(!p.abandon());
}

#[tokio::test]
async fn withdrawal_and_submission_have_a_single_winner() {
    for _ in 0..48 {
        let p = pending();
        assert!(p.yield_to(stamp(1001)).is_some());
        let barrier = Barrier::new(2);
        let sent = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let withdrawn = scope.spawn(|| {
                barrier.wait();
                p.abandon()
            });
            barrier.wait();
            let receipt = p.send("private-owner", &lamp(), 7, 1002, |observed| {
                sent.fetch_add(1, Ordering::SeqCst);
                observed.cancel();
                Ok(())
            });
            let Ok(withdrawn) = withdrawn.join() else {
                panic!("mock withdrawal failed")
            };
            assert_ne!(withdrawn, receipt.is_ok());
            assert_eq!(sent.load(Ordering::SeqCst), usize::from(!withdrawn));
        });
        finished(&p).await;
    }
}

#[test]
fn an_exclaimed_prohibition_cannot_cross_a_stream_boundary_or_undo_submission() {
    let text = "¡Nexa! No apagues la luz.";
    let mut u = AudioUtterance {
        room_id: "escritorio".into(),
        parakeet_shadow_text: "Nexa, no apagues la luz.".into(),
        captured_at_unix_ms: 1001,
        ..Default::default()
    };
    let p = pending();
    assert!(!p.withdraw(&u, 8, text));
    u.capture_epoch = 1;
    assert!(!p.withdraw(&u, 7, text));
    u.capture_epoch = 0;
    for ms in [0, 999, 1000] {
        u.captured_at_unix_ms = ms;
        assert!(!p.withdraw(&u, 7, text));
    }
    u.captured_at_unix_ms = 1001;
    let Ok(observation) = p.send("private-owner", &lamp(), 7, 1002, Ok) else {
        panic!("owner rejected")
    };
    assert!(!p.withdraw(&u, 7, text));
    assert!(!p.stop_owner.is_cancelled());
    observation.cancel();

    let waiting = pending();
    assert!(waiting.withdraw(&u, 7, text));
    assert!(waiting.stop_owner.is_cancelled());
    assert!(!waiting.withdraw(&u, 7, text));
}
