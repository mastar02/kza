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

// RV545. Force h2 backpressure without relying on how much fits in a socket.
// Production audiod continuously reads with a two-second renewal budget
// and hyper 1.13's default 2 MiB stream window. Our synthetic peer stops
// reading with a 32-byte window, but keeps the UDS and request side open.
#[tokio::test]
async fn rv545_an_undrained_renewal_holds_ingress_across_pause() -> Result<(), BrainError> {
    use crate::{clients::MemoryClient, control::BoundControl};
    use hyper_util::rt::TokioIo;
    use nexa_proto::{sockets, v1::review_ingress_client::ReviewIngressClient};
    use tokio::{
        net::{UnixListener, UnixStream},
        sync::Notify,
    };
    use tokio_stream::StreamExt;
    use tonic::transport::{Channel, Endpoint, Uri};

    #[derive(Debug, Default)]
    struct Ambient(Notify);

    #[tonic::async_trait]
    impl MemoryClient for Ambient {
        async fn ambient_control(&self) -> Result<AmbientControlStatus, Status> {
            self.0.notify_one();
            Ok(Default::default())
        }

        async fn query(
            &self,
            _: v1::QueryMemoryRequest,
        ) -> Result<v1::QueryMemoryResponse, Status> {
            unreachable!()
        }

        async fn observe_voice(
            &self,
            _: v1::RecordVoiceObservationRequest,
        ) -> Result<v1::VoiceObservationReceipt, Status> {
            unreachable!()
        }
    }

    // Keep the request open without sending any sealed replies.
    async fn connect(channel: Channel) -> Result<tonic::Streaming<v1::ReviewDirective>, Status> {
        let hello = ReviewFrame {
            body: Some(Frame::Hello(v1::ReviewHello {
                capture_epoch: Some(0),
                cap_levels: true,
            })),
        };
        let output = ReviewIngressClient::new(channel)
            .max_decoding_message_size(2048)
            .max_encoding_message_size(224 * 1024)
            .exchange(tokio_stream::once(hello).chain(tokio_stream::pending()))
            .await?;
        Ok(output.into_inner())
    }

    const LIMIT: Duration = Duration::from_secs(2);
    async fn next(
        stream: &mut tonic::Streaming<v1::ReviewDirective>,
    ) -> Result<Directive, BrainError> {
        timeout(LIMIT, stream.message())
            .await??
            .and_then(|msg| msg.body)
            .ok_or_else(|| "missing directive".into())
    }

    async fn refused(path: &std::path::Path) -> Result<(), BrainError> {
        let refusal = timeout(LIMIT, connect(channel(path)))
            .await?
            .err()
            .ok_or("unexpected second stream")?;
        assert_eq!(refusal.code(), tonic::Code::Unavailable);
        Ok(())
    }

    async fn jump(ms: u64) {
        tokio::time::pause();
        advance(Duration::from_millis(ms)).await;
        tokio::time::resume();
    }

    // Age the session past the longest command without ever missing a
    // renewal on a healthy stream. The optional keys stay enabled too.
    async fn renew_twice(
        stream: &mut tonic::Streaming<v1::ReviewDirective>,
        initial: &v1::ReviewGrant,
    ) -> Result<(), BrainError> {
        let mut prior = initial.issued_at_unix_ms;
        for _ in 0..2 {
            jump(1_050).await;
            let Directive::Grant(g) = next(stream).await? else {
                panic!("missing renewal");
            };
            assert_eq!(g.session, initial.session);
            assert!((1..2_000).contains(&(g.issued_at_unix_ms - prior)));
            assert!(!g.incomplete_keys.is_empty());
            prior = g.issued_at_unix_ms;
        }
        Ok(())
    }

    let dir = tempfile::tempdir_in("/tmp")?;
    let mut brain = open(dir.path(), lane(COST)).await?;
    let ambient = Arc::new(Ambient::default());
    Arc::get_mut(&mut brain).unwrap().memory = Some(ambient.clone());
    let path = dir.path().join("run").join(sockets::BRAIN);
    let bound = BoundControl::bind(&path).await?;
    let _audio = UnixListener::bind(path.with_file_name(sockets::AUDIO))?;
    let service = brain.clone();
    let server = tokio::spawn(async move { bound.serve(service).await });
    let addr = path.clone();
    let narrow = Endpoint::from_static("http://[::]:50051")
        .initial_stream_window_size(32)
        .connect_with_connector_lazy(tower::service_fn(move |_: Uri| {
            let addr = addr.clone();
            async move { UnixStream::connect(addr).await.map(TokioIo::new) }
        }));
    let mut blocked = timeout(LIMIT, connect(narrow)).await??;
    let Directive::Grant(grant) = next(&mut blocked).await? else {
        panic!("missing grant");
    };
    // Active and still draining. Reject a competitor but keep renewing.
    assert!(!brain.review.pair_available());
    refused(&path).await?;
    renew_twice(&mut blocked, &grant).await?;
    let now = brain.now();
    for i in [2, 1] {
        brain.review.attempt(&command(i, now), now);
    }
    let Directive::Fetch(fetch) = next(&mut blocked).await? else {
        panic!("missing first fetch");
    };
    assert_eq!(fetch.session, grant.session);
    assert_eq!(fetch.utterance_id, utterance_id(2));
    assert_eq!(occupancy(&brain).0, 2);
    // No sealed answer. Leave the second fetch in the stream and wait
    // for the next renewal, so hyper cannot poll the generator again.
    assert!(ambient.0.notified().now_or_never().is_some());
    jump(1_050).await;
    timeout(LIMIT, ambient.0.notified()).await?;
    let before_pause = brain.now();
    assert!(before_pause - now < 2_000);
    let paused = brain
        .review
        .configure(request_state(false, ""), brain.clock.clone())
        .await?;
    assert!(!paused.enabled && paused.archive_work.is_none());
    let resumed = brain
        .review
        .configure(all_present(&paused.revision), brain.clock.clone())
        .await?;
    assert!(resumed.enabled && brain.review.pair_available());
    assert_eq!(occupancy(&brain), (0, 0));
    // Past both offer lifetimes, logical admission is free but the
    // suspended exchange still holds the service's only transport permit.
    jump(5_000).await;
    refused(&path).await?;
    assert!(brain.review.pair_available());
    assert!(ambient.0.notified().now_or_never().is_none());
    // The new window can retain commands while ingress is still occupied.
    let now = brain.now();
    brain.review.attempt(&command(0, now), now);
    assert_eq!(occupancy(&brain).0, 1);
    let Directive::Fetch(other) = next(&mut blocked).await? else {
        panic!("missing second fetch");
    };
    assert_eq!(other.session, grant.session);
    assert_eq!(other.utterance_id, utterance_id(1));
    let Directive::Grant(old) = next(&mut blocked).await? else {
        panic!("missing pre-pause renewal");
    };
    assert_eq!(old.session, grant.session);
    assert!(!old.incomplete_keys.is_empty());
    assert!(old.issued_at_unix_ms <= before_pause);
    assert!(brain.now() - old.issued_at_unix_ms >= 5_000);
    assert!(timeout(LIMIT, blocked.message()).await??.is_none());
    let mut output = timeout(LIMIT, connect(channel(&path))).await??;
    let Directive::Grant(fresh) = next(&mut output).await? else {
        panic!("missing replacement grant");
    };
    assert_ne!(fresh.session, old.session);
    assert_eq!(occupancy(&brain).0, 1);
    // The missed ticket is not replayed. Only a later offer reaches audiod.
    renew_twice(&mut output, &fresh).await?;
    let now = brain.now();
    brain.review.attempt(&command(1, now), now);
    let Directive::Fetch(recovered) = next(&mut output).await? else {
        panic!("missing new fetch");
    };
    assert_eq!(recovered.session, fresh.session);
    assert_eq!(recovered.utterance_id, utterance_id(1));
    assert_eq!(recovered.audio_start_bound_unix_ms, now - MS[1]);
    assert_eq!(recovered.ticket, 2);
    assert_eq!(occupancy(&brain).0, 2);
    drop(output);
    brain.shutdown();
    timeout(LIMIT, server).await???;
    Ok(())
}
