//! RW31-E. Three rooms already have valid offers on the *same* exchange.
//! Change only the order of the replies. Do not run a signal reader. An
//! attachment means an actual pending opposite view, never a measured pair.
use super::*;
use crate::control::rw31::exchange;
use crate::pipeline::review::{pair::Delivery, vault::MAX_HOURS};
use tokio::time::timeout;
use v1::{ReviewFrame, review_directive::Body as Directive, review_frame::Body as Frame};

const ABC: [usize; 3] = [0, 1, 2];
const ACB: [usize; 3] = [0, 2, 1];
const MS: [u64; 3] = [1920, 1920, 960];
// S16LE plus the same independently predicted debit as RW30.
const A: usize = 1920 * 16 * 2 + 608;
const B: usize = A;
const C: usize = 960 * 16 * 2 + 608;

fn command(i: usize, now: u64) -> AudioUtterance {
    let samples = MS[i] as usize * 16;
    let energy = [2048u64, 1024].map(|s| s * s * samples as u64).to_vec();
    AudioUtterance {
        room_id: ROOMS[i].into(),
        utterance_id: utterance_id(i),
        sample_rate: 16_000,
        audio_start_bound_unix_ms: now - MS[i],
        captured_at_unix_ms: now - MS[i] + 80,
        kind: UtteranceKind::Command.into(),
        speech_ratio: 1.0,
        pcm_f32le: 0.0625_f32.to_le_bytes().repeat(samples),
        channels: Some(v1::ChannelComparison {
            live_channel: Some(0),
            voice_frames: (samples / 1280) as u32,
            energy: energy.clone(),
            voice_energy: energy,
            background_energy: vec![0; 2],
            clipped_samples: vec![0; 2],
            zero_frames: vec![0; 2],
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn primary_bytes() -> usize {
    let mut archive = archive::Archive::new().unwrap();
    for i in ABC {
        assert!(archive.insert(i, 1000, &command(i, 10_000), 10_000, None));
    }
    archive.synthetic_usage()
}

fn coverage(brain: &Brain) -> ([Value; 3], [bool; 3]) {
    let state = brain.review.lock();
    let archive = state.window.as_ref().unwrap().archive.as_ref().unwrap();
    let mut pending = [false; 3];
    let primary = ABC.map(|i| {
        let room = brain
            .review
            .scope
            .iter()
            .position(|r| r == ROOMS[i])
            .unwrap();
        let mut page = archive
            .acoustic_page(room, ROOMS[i], 0, brain.now(), true)
            .unwrap();
        assert_eq!(page["rows"].as_array().unwrap().len(), 1);
        let mut row = page["rows"][0].take();
        assert_eq!(row["room_id"], ROOMS[i]);
        assert_eq!(row["index"], i + 1);
        assert_eq!(row["kind"], "command");
        assert_eq!(row["command_origin"], "direct");
        assert_eq!(row["pair_available"], false);
        assert_eq!(row["trial_coverage"][0]["trial_state"], "pending");
        let other = row["trial_coverage"][1].take();
        pending[i] = other["trial_state"] == "pending";
        let label = if pending[i] { "pending" } else { "absent" };
        assert_eq!(
            other,
            json!({"trial_state": label, "trial_signal":"none","trial_margin":"unknown"})
        );
        row
    });
    (primary, pending)
}

#[derive(Clone, Copy, PartialEq)]
enum Replies {
    Valid,
    WrongEnergy,
    Expired,
    Paused,
}

#[derive(Debug, PartialEq)]
struct Outcome {
    pending: [bool; 3],
    debit: usize,
    renewed: bool,
}

async fn observe(
    order: [usize; 3],
    free: usize,
    replies: Replies,
) -> Result<Option<Outcome>, BrainError> {
    let dir = tempfile::tempdir_in("/tmp")?;
    let mut brain = open(dir.path(), lane(COST)).await?;
    let primary = primary_bytes();
    configure(&brain, primary + free, None);
    let (send, mut output) = exchange(&mut brain, dir.path().join("peer.sock")).await?;
    let first = timeout(Duration::from_secs(1), output.message()).await??;
    let Some(Directive::Grant(initial)) = first.and_then(|d| d.body) else {
        panic!("missing initial grant")
    };
    advance(Duration::from_secs(3)).await;
    let now = brain.now();
    for i in ABC {
        brain.review.attempt(&command(i, now), now);
    }
    let mut fetches = Vec::new();
    // Wait for all three distinct tickets before returning a single response.
    while fetches.len() < ABC.len() {
        let next = timeout(Duration::from_millis(100), output.message()).await??;
        match next.and_then(|d| d.body).unwrap() {
            Directive::Grant(g) => assert_eq!(g.session, initial.session),
            Directive::Fetch(f) => {
                let i = fetches.len();
                assert_eq!(f.session, initial.session);
                assert_eq!(f.ticket, (i + 1) as u64);
                assert_eq!(f.room_id, ROOMS[i]);
                assert_eq!(f.utterance_id, utterance_id(i));
                assert_eq!(f.samples as u64, MS[i] * 16);
                fetches.push(f);
            }
        }
    }
    assert_eq!(occupancy(&brain), (3, primary));
    let (before, pending) = coverage(&brain);
    assert_eq!(pending, [false; 3]);
    let work = brain.review.status(now).await.archive_work.unwrap();
    if replies == Replies::Expired {
        advance(Duration::from_secs(2)).await;
    }
    if replies == Replies::Paused {
        brain
            .review
            .configure(request_state(false, ""), brain.clock.clone())
            .await?;
    }
    for i in order {
        let f = &fetches[i];
        // A valid envelope can still disagree with B's channel measurement.
        let unit = if replies == Replies::WrongEnergy && i == 1 {
            -1023i16
        } else {
            -1024
        };
        let pcm = Zeroizing::new(unit.to_le_bytes().repeat(f.samples as usize));
        let sealed = seal(f, pcm).unwrap();
        send.try_send(ReviewFrame {
            body: Some(Frame::Sealed(sealed)),
        })?;
    }
    // The exchange sends no ACK. Require a later renewal on the same stream,
    // ignoring a tick already due when expired replies were submitted.
    let submitted = brain.now();
    match replies {
        Replies::Valid | Replies::WrongEnergy => assert_eq!(submitted, now),
        Replies::Expired => assert_eq!(submitted, now + 2_000),
        Replies::Paused => {}
    }
    let renewed = loop {
        let Some(next) = timeout(Duration::from_millis(1200), output.message()).await?? else {
            break false;
        };
        let Some(Directive::Grant(g)) = next.body else {
            panic!("unexpected fourth offer")
        };
        assert_eq!(g.session, initial.session);
        if g.issued_at_unix_ms > submitted {
            break true;
        }
    };
    let status = brain.review.status(brain.now()).await;
    if replies == Replies::Paused {
        assert!(!renewed && !status.enabled && status.archive_work.is_none());
        brain.shutdown();
        return Ok(None);
    }
    if replies != Replies::Expired {
        // Even the next grant must precede the two-second response deadline.
        assert!(brain.now() < now + 2_000);
    }
    assert_eq!(status.archive_work, Some(work));
    let (after, pending) = coverage(&brain);
    assert_eq!(before, after);
    let (rows, used) = occupancy(&brain);
    assert_eq!(rows, 3);
    let debit = used.checked_sub(primary).unwrap();
    assert!(debit <= free);
    assert_eq!(
        debit,
        ABC.into_iter()
            .filter(|&i| pending[i])
            .map(|i| [A, B, C][i])
            .sum::<usize>()
    );
    brain.shutdown();
    Ok(Some(Outcome {
        pending,
        debit,
        renewed,
    }))
}

#[tokio::test(start_paused = true)]
async fn rw31_capacity_refusal_must_not_drop_another_rooms_valid_reply() -> Result<(), BrainError> {
    let result = observe(ABC, A + C, Replies::Valid).await?.unwrap();
    assert_eq!(
        result,
        Outcome {
            pending: [true, false, true],
            debit: A + C,
            renewed: true
        }
    );
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw31_controls_exact_fit_shortfall_and_no_balance() -> Result<(), BrainError> {
    for order in [ABC, ACB] {
        let all = observe(order, A + B + C, Replies::Valid).await?.unwrap();
        assert_eq!(
            all,
            Outcome {
                pending: [true; 3],
                debit: A + B + C,
                renewed: true
            }
        );
        for free in [A + C - 1, A] {
            let short = observe(order, free, Replies::Valid).await?.unwrap();
            assert_eq!((short.pending, short.debit), ([true, false, false], A));
            assert!(short.renewed);
        }
    }
    let exact = observe(ACB, A + C, Replies::Valid).await?.unwrap();
    assert_eq!((exact.pending, exact.debit), ([true, false, true], A + C));
    assert!(exact.renewed);
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw31_controls_invalid_expired_or_revoked_is_not_budget_pressure() -> Result<(), BrainError>
{
    for free in [A, A + C, A + B + C] {
        let invalid = observe(ABC, free, Replies::WrongEnergy).await?.unwrap();
        assert_eq!(
            invalid,
            Outcome {
                pending: [true, false, false],
                debit: A,
                renewed: false
            }
        );
    }
    let late = observe(ABC, A + B + C, Replies::Expired).await?.unwrap();
    assert_eq!(
        late,
        Outcome {
            pending: [false; 3],
            debit: 0,
            renewed: false
        }
    );
    assert_eq!(observe(ABC, A + B + C, Replies::Paused).await?, None);
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw31_no_space_consumes_the_ticket_and_only_expiry_interrupts() -> Result<(), BrainError> {
    for expire in [false, true] {
        let dir = tempfile::tempdir()?;
        let brain = open(dir.path(), lane(COST)).await?;
        let review = &brain.review;
        advance(Duration::from_secs(3)).await;
        // An older, much smaller row cannot pay for A even if purged.
        let mut old = command(2, brain.now());
        old.channels = None;
        old.pcm_f32le.truncate(1280 * 4);
        old.audio_start_bound_unix_ms = brain.now() - 160;
        old.captured_at_unix_ms = brain.now() - 80;
        review.attempt(&old, brain.now());
        let (rows, older) = occupancy(&brain);
        assert!(rows == 1 && older < A);
        let expiry = old.audio_start_bound_unix_ms + (u64::from(MAX_HOURS) * 3600 - 60) * 1000;
        advance(Duration::from_millis(expiry - brain.now() - 3100)).await;
        let clear = AmbientControlStatus::default();
        let mut session = review.pair_session(0, brain.now(), clear).unwrap();
        advance(Duration::from_secs(3)).await;
        review.attempt(&command(0, brain.now()), brain.now());
        let fetch = session.next().now_or_never().unwrap().unwrap();
        let pcm = Zeroizing::new((-1024i16).to_le_bytes().repeat(fetch.samples as usize));
        let reply = seal(&fetch, pcm).unwrap();
        let (rows, used) = occupancy(&brain);
        assert_eq!(rows, 2);
        // Exhaust the remaining balance after the offer without adding work.
        review
            .lock()
            .window
            .as_mut()
            .unwrap()
            .archive
            .as_mut()
            .unwrap()
            .cap_at_current_usage();
        assert!(review.change.notified().now_or_never().is_some());
        let interrupted = review.change.notified();
        if expire {
            advance(Duration::from_millis(100)).await;
        }
        assert_eq!(
            session.receive(reply.clone(), &clear, brain.now()),
            Delivery::NoSpace
        );
        assert_eq!(interrupted.now_or_never().is_some(), expire);
        assert!(review.change.notified().now_or_never().is_none());
        let remaining = if expire { (1, used - older) } else { (2, used) };
        assert_eq!(occupancy(&brain), remaining);
        assert_eq!(
            session.renew(&clear, brain.now()).unwrap().session,
            fetch.session
        );
        assert_eq!(
            session.receive(reply, &clear, brain.now()),
            Delivery::Rejected
        );
        assert!(review.change.notified().now_or_never().is_none());
        assert_eq!(occupancy(&brain), remaining);
        brain.shutdown();
    }
    Ok(())
}
