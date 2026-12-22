use super::*;
use nexa_proto::v1::ReleaseRejectedWakeRequest as Rejection;

fn pending(m: &Monitor<'_>) -> (Uuid, WaitForCommandTailRequest, Rejection) {
    let read = begin(m);
    let id = Uuid::try_parse(&read.utterance_id).unwrap();
    let mark = Rejection {
        room_id: read.room_id.clone(),
        utterance_id: read.utterance_id.clone(),
        capture_epoch: read.capture_epoch,
    };
    (id, read, mark)
}

fn remaining(m: &Monitor<'_>, id: Uuid, frames: u8) -> u32 {
    (0..frames)
        .map(|_| u32::from(m.frame_with_parent(0., 0.001, false, Some(id))))
        .sum()
}

#[tokio::test(start_paused = true)]
async fn only_the_matching_parent_on_the_original_quiet_boundary() {
    for received_after in [0, 1, 22, 23, 24, 25] {
        let lab = Lab::new();
        let m = lab.open();
        let (id, read, notice) = pending(&m);
        assert_eq!(remaining(&m, id, received_after), 0);
        assert_eq!(
            lab.tails.rejected_wake(&notice, &lab.status.subscribe()),
            received_after < FRAMES,
        );
        assert!(!lab.tails.rejected_wake(&notice, &lab.status.subscribe()));
        if received_after < FRAMES {
            assert!(lab.tails.find(&read).unwrap().done.borrow().is_none());
            assert_eq!(remaining(&m, id, FRAMES - 1 - received_after), 0);
            assert!(m.frame_with_parent(0., 0.001, false, Some(id)));
        }
        assert_eq!(lab.wait(&read).await, State::Quiet);
        lab.tails.rejected_wake(&notice, &lab.status.subscribe());
        assert_eq!(remaining(&m, id, FRAMES), 0);
        assert_eq!(lab.wait(&read).await, State::Quiet);
    }
}

#[tokio::test(start_paused = true)]
async fn marks_cannot_follow_a_replacement_or_resurrect_an_old_id() {
    let lab = Lab::new();
    let m = lab.open();
    let (a, read_a, mark_a) = pending(&m);
    lab.tails.rejected_wake(&mark_a, &lab.status.subscribe());
    let (b, read_b, _) = pending(&m);
    assert_eq!(remaining(&m, b, FRAMES), 0);
    for read in [&read_a, &read_b] {
        assert_eq!(lab.wait(read).await, State::Quiet);
    }
    assert_eq!(remaining(&m, a, FRAMES), 0);
    for gap in [false, true] {
        let old = lab.open();
        old.begin(a);
        assert!(lab.tails.rejected_wake(&mark_a, &lab.status.subscribe()));
        old.update(|room| {
            assert!(
                room.entries
                    .iter()
                    .any(|entry| entry.id == a && entry.rejected)
            );
        });
        let fresh = if gap {
            old.gap();
            old
        } else {
            lab.open()
        };
        fresh.begin(a);
        assert_eq!(remaining(&fresh, a, FRAMES), 0);
        assert_eq!(lab.wait(&read_a).await, State::Quiet);
    }
}

#[tokio::test(start_paused = true)]
async fn wrong_or_noncanonical_identity_does_not_mark_a_live_ticket() {
    let lab = Lab::new();
    let m = lab.open();
    let id = Uuid::from_u128(0xabcd);
    m.begin(id);
    m.begin(Uuid::nil());
    let request = Rejection {
        room_id: ROOM.into(),
        utterance_id: id.to_string(),
        capture_epoch: EPOCH,
    };
    for bad in [
        Rejection {
            room_id: "hall".into(),
            ..request.clone()
        },
        Rejection {
            capture_epoch: EPOCH + 1,
            ..request.clone()
        },
        Rejection {
            utterance_id: id.to_string().to_uppercase(),
            ..request.clone()
        },
        Rejection {
            utterance_id: id.simple().to_string(),
            ..request.clone()
        },
        Rejection {
            utterance_id: "bad".into(),
            ..request.clone()
        },
        Rejection {
            utterance_id: Uuid::nil().to_string(),
            ..request.clone()
        },
    ] {
        assert!(!lab.tails.rejected_wake(&bad, &lab.status.subscribe()));
    }
    m.update(|room| {
        assert_eq!(room.entries.len(), 2);
        assert!(room.entries.iter().all(|e| !e.rejected));
    });
    assert_eq!(remaining(&m, id, FRAMES), 0);
}

#[tokio::test(start_paused = true)]
async fn invalid_or_unseen_final_capture_status_cannot_release() {
    let lab = Lab::new();
    let m = lab.open();
    let (id, read, notice) = pending(&m);
    let mut status = *lab.status.borrow();
    status.revision += 1;
    let (tx, rx) = watch::channel(status);
    lab.tails.rejected_wake(&notice, &rx);
    tx.send_replace(*lab.status.borrow());
    assert!(rx.has_changed().unwrap());
    drop(tx);
    assert!(rx.has_changed().is_err());
    lab.tails.rejected_wake(&notice, &rx);
    assert_eq!(remaining(&m, id, FRAMES), 0);
    assert_eq!(lab.wait(&read).await, State::Quiet);
}

#[tokio::test(start_paused = true)]
async fn a_notice_cannot_mark_an_expired_or_closed_observation_before_its_next_frame() {
    for cause in [
        "deadline",
        "revoked",
        "closed",
        "shutdown",
        "room_gone",
        "stop_gone",
    ] {
        let lab = Lab::new();
        let m = lab
            .tails
            .open(ROOM, EPOCH, lab.room.subscribe(), lab.shutdown.subscribe());
        let (id, _, notice) = pending(&m);
        let capture = lab.status.subscribe();
        assert_eq!(remaining(&m, id, FRAMES - 1), 0);
        match cause {
            "deadline" => advance(PENDING).await,
            "revoked" => {
                lab.status.send_modify(|state| state.revision += 1);
            }
            "closed" => {
                lab.room.send_replace(true);
            }
            "shutdown" => {
                lab.shutdown.send_replace(true);
            }
            "room_gone" => drop(lab.room),
            "stop_gone" => drop(lab.shutdown),
            _ => unreachable!(),
        }
        assert!(!lab.tails.rejected_wake(&notice, &capture), "{cause}");
        let mut found = false;
        m.update(|room| {
            found = room
                .entries
                .iter()
                .any(|entry| entry.id == id && !entry.rejected);
        });
        assert!(found, "{cause}");
        assert_eq!(remaining(&m, id, 1), 0, "{cause}");
    }
}

#[tokio::test(start_paused = true)]
async fn continued_or_defective_observations_never_release_a_parent() {
    for why in [
        "continued",
        "last",
        "masked",
        "blank",
        "invalid",
        "late",
        "gap",
        "shutdown",
        "closed",
    ] {
        let lab = Lab::new();
        let m = lab.open();
        let (id, read, notice) = pending(&m);
        lab.tails.rejected_wake(&notice, &lab.status.subscribe());
        assert_eq!(remaining(&m, id, FRAMES - 2), 0);
        let (vad, rms, mask) = match why {
            "continued" => (0.9, 0.03, false),
            "masked" => (0., 0.01, true),
            "blank" => (0., 0., false),
            "invalid" => (f32::NAN, 0.01, false),
            _ => (0., 0.001, false),
        };
        assert!(!m.frame_with_parent(vad, rms, mask, Some(id)));
        match why {
            "gap" => m.gap(),
            "late" => advance(PENDING).await,
            "shutdown" => {
                lab.shutdown.send_replace(true);
            }
            "closed" => {
                lab.room.send_replace(true);
            }
            _ => {}
        }
        let last = if matches!(why, "continued" | "last") {
            0.9
        } else {
            0.
        };
        assert!(!m.frame_with_parent(last, 0.03, false, Some(id)), "{why}");
        assert_eq!(remaining(&m, id, FRAMES), 0, "{why}");
        let expect = if why == "continued" {
            State::Continued
        } else {
            State::Unspecified
        };
        assert_eq!(lab.wait(&read).await, expect, "{why}");
    }
}
