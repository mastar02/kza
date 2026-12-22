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
mod rv552 {
    use super::*;
    use crate::{clients::MemoryClient, control::BoundControl};
    use hyper_util::rt::TokioIo;
    use nexa_proto::{
        sockets,
        v1::{
            ReviewDirective, ReviewFetch,
            review_ingress_client::ReviewIngressClient,
            review_ingress_server::{ReviewIngress, ReviewIngressServer},
        },
    };
    use std::{
        path::PathBuf,
        sync::atomic::{AtomicBool, Ordering},
    };
    use tokio::{
        io::AsyncReadExt,
        net::{UnixListener, UnixStream},
        sync::{Notify, mpsc},
    };
    use tokio_stream::wrappers::ReceiverStream;
    use tonic::{
        Streaming,
        transport::{Channel, Endpoint, Uri, server::Connected},
    };

    const LIMIT: Duration = Duration::from_secs(2);

    #[derive(Debug, Default)]
    struct Ambient {
        lookup: Notify,
        hold: AtomicBool,
        fail: AtomicBool,
    }

    #[tonic::async_trait]
    impl MemoryClient for Ambient {
        async fn ambient_control(&self) -> Result<AmbientControlStatus, Status> {
            self.lookup.notify_one();
            if self.fail.swap(false, Ordering::SeqCst) {
                return Err(Status::internal("synthetic lookup error"));
            }
            if self.hold.swap(false, Ordering::SeqCst) {
                // Leave the lookup stalled. Only cancellation or the
                // existing one-second lookup deadline can end this wait.
                std::future::pending::<()>().await;
            }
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

    struct Peer {
        tx: mpsc::Sender<ReviewFrame>,
        output: Streaming<ReviewDirective>,
    }

    impl Peer {
        async fn connect(channel: Channel) -> Result<Self, Status> {
            Self::start(
                channel,
                Some(v1::ReviewHello {
                    capture_epoch: Some(0),
                    cap_levels: true,
                }),
            )
            .await
        }

        async fn start(channel: Channel, hello: Option<v1::ReviewHello>) -> Result<Self, Status> {
            let (tx, rx) = mpsc::channel(2);
            if let Some(hello) = hello {
                tx.try_send(ReviewFrame {
                    body: Some(Frame::Hello(hello)),
                })
                .unwrap();
            }
            let output = ReviewIngressClient::new(channel)
                .max_decoding_message_size(2048)
                .max_encoding_message_size(224 * 1024)
                .exchange(ReceiverStream::new(rx))
                .await?;
            Ok(Self {
                tx,
                output: output.into_inner(),
            })
        }

        async fn next(&mut self) -> Result<Directive, BrainError> {
            timeout(LIMIT, self.output.message())
                .await??
                .and_then(|msg| msg.body)
                .ok_or_else(|| "missing directive".into())
        }

        async fn grant(&mut self) -> Result<ReviewGrant, BrainError> {
            let Directive::Grant(g) = self.next().await? else {
                panic!("missing grant");
            };
            assert!(!g.incomplete_keys.is_empty());
            Ok(g)
        }

        async fn fetch(&mut self) -> Result<ReviewFetch, BrainError> {
            let Directive::Fetch(f) = self.next().await? else {
                panic!("missing fetch");
            };
            Ok(f)
        }

        async fn renew(&mut self, prior: &ReviewGrant) -> Result<ReviewGrant, BrainError> {
            jump(1_050).await;
            let g = self.grant().await?;
            assert_eq!(g.session, prior.session);
            assert!((1..2_000).contains(&(g.issued_at_unix_ms - prior.issued_at_unix_ms)));
            Ok(g)
        }

        fn reply(&self, f: &ReviewFetch) {
            let pcm = Zeroizing::new((-1024i16).to_le_bytes().repeat(f.samples as usize));
            self.tx
                .try_send(ReviewFrame {
                    body: Some(Frame::Sealed(seal(f, pcm).unwrap())),
                })
                .unwrap();
        }

        async fn eof(&mut self) -> Result<(), BrainError> {
            assert!(timeout(LIMIT, self.output.message()).await??.is_none());
            Ok(())
        }
    }

    async fn jump(ms: u64) {
        tokio::time::pause();
        advance(Duration::from_millis(ms)).await;
        tokio::time::resume();
    }

    struct Lab {
        brain: Arc<Brain>,
        path: PathBuf,
        ambient: Arc<Ambient>,
        server: tokio::task::JoinHandle<Result<(), BrainError>>,
        audio: UnixListener,
        _dir: tempfile::TempDir,
    }

    struct Blocked {
        peer: Peer,
        first: ReviewFetch,
        before_pause: u64,
    }

    impl Blocked {
        async fn drain(mut self, brain: &Brain) -> Result<(), BrainError> {
            let other = self.peer.fetch().await?;
            assert_eq!(other.session, self.first.session);
            assert_eq!(other.utterance_id, utterance_id(1));
            let old = self.peer.grant().await?;
            assert_eq!(old.session, self.first.session);
            assert!(old.issued_at_unix_ms <= self.before_pause);
            assert!(brain.now() - old.issued_at_unix_ms >= 5_000);
            self.peer.eof().await
        }
    }

    impl Lab {
        async fn new() -> Result<Self, BrainError> {
            Self::configured(true).await
        }

        async fn configured(enabled: bool) -> Result<Self, BrainError> {
            let dir = tempfile::tempdir_in("/tmp")?;
            let mut brain = open(dir.path(), lane(COST)).await?;
            let ambient = Arc::new(Ambient::default());
            let setup = Arc::get_mut(&mut brain).unwrap();
            setup.memory = Some(ambient.clone());
            if !enabled {
                setup.config.core.memory.ambient_enabled = false;
            }
            let path = dir.path().join("run").join(sockets::BRAIN);
            let bound = BoundControl::bind(&path).await?;
            let audio = UnixListener::bind(path.with_file_name(sockets::AUDIO))?;
            let service = brain.clone();
            let server = tokio::spawn(async move { bound.serve(service).await });
            Ok(Self {
                brain,
                ambient,
                path,
                server,
                audio,
                _dir: dir,
            })
        }

        fn direct(&self) -> ReviewIngressServer<impl ReviewIngress + use<>> {
            BoundControl::synthetic_pair_server(
                self.brain.clone(),
                self.path.with_file_name(sockets::AUDIO),
            )
        }

        async fn close(self) -> Result<(), BrainError> {
            self.brain.shutdown();
            timeout(LIMIT, self.server).await???;
            Ok(())
        }

        async fn refused(&self) -> Result<(), BrainError> {
            unavailable(timeout(LIMIT, Peer::connect(channel(&self.path))).await?);
            Ok(())
        }

        // check_peer closes its temporary connection before reading Hello.
        // The caller supplies a running timer or the frozen-clock watchdog.
        async fn peer_checked(&self) -> Result<(), BrainError> {
            let (mut peer, _) = self.audio.accept().await?;
            assert_eq!(peer.read(&mut [0u8]).await?, 0);
            Ok(())
        }

        async fn rearm(&self) -> Result<(), BrainError> {
            let brain = &self.brain;
            let paused = brain
                .review
                .configure(request_state(false, ""), brain.clock.clone())
                .await?;
            assert!(!paused.enabled && paused.archive_work.is_none());
            assert!(!brain.review.pair_available());
            let resumed = brain
                .review
                .configure(all_present(&paused.revision), brain.clock.clone())
                .await?;
            assert!(resumed.enabled && brain.review.pair_available());
            assert_eq!(occupancy(brain), (0, 0));
            Ok(())
        }

        async fn block(&self) -> Result<Blocked, BrainError> {
            let brain = &self.brain;
            let addr = self.path.clone();
            let narrow = Endpoint::from_static("http://[::]:50051")
                .initial_stream_window_size(32)
                .connect_with_connector_lazy(tower::service_fn(move |_: Uri| {
                    let addr = addr.clone();
                    async move { UnixStream::connect(addr).await.map(TokioIo::new) }
                }));
            let mut peer = timeout(LIMIT, Peer::connect(narrow)).await??;
            let grant = peer.grant().await?;
            assert!(!brain.review.pair_available());
            self.refused().await?;
            let g = peer.renew(&grant).await?;
            peer.renew(&g).await?;
            let now = brain.now();
            for i in [2, 1] {
                brain.review.attempt(&command(i, now), now);
            }
            let first = peer.fetch().await?;
            assert_eq!(first.session, grant.session);
            assert_eq!(first.utterance_id, utterance_id(2));
            assert_eq!(occupancy(brain).0, 2);
            // Leave the second fetch unread. Once hyper buffers the next
            // renewal it cannot poll the generator again until we drain.
            assert!(self.ambient.lookup.notified().now_or_never().is_some());
            jump(1_050).await;
            timeout(LIMIT, self.ambient.lookup.notified()).await?;
            let before_pause = brain.now();
            assert!(before_pause - now < 2_000);
            self.rearm().await?;
            jump(5_000).await;
            Ok(Blocked {
                peer,
                first,
                before_pause,
            })
        }

        async fn first_offer(&self) -> Result<(Peer, ReviewGrant, ReviewFetch), BrainError> {
            let mut fresh = timeout(LIMIT, Peer::connect(channel(&self.path))).await??;
            let initial = fresh.grant().await?;
            assert!(!self.brain.review.pair_available());
            self.refused().await?;
            let grant = fresh.renew(&initial).await?;
            let now = self.brain.now();
            self.brain.review.attempt(&command(2, now), now);
            let f = fresh.fetch().await?;
            assert_eq!(f.session, grant.session);
            assert_eq!(f.utterance_id, utterance_id(2));
            assert_eq!(f.audio_start_bound_unix_ms, now - MS[2]);
            assert_eq!(f.ticket, 1);
            assert_eq!(occupancy(&self.brain).0, 1);
            Ok((fresh, grant, f))
        }
    }

    #[tokio::test]
    async fn rv545_first_offer_precedes_drain_and_survives_it() -> Result<(), BrainError> {
        let lab = Lab::new().await?;
        let old = lab.block().await?;
        let (mut live, grant, f) = lab.first_offer().await?;
        assert_eq!(old.first.ticket, f.ticket);
        assert_ne!(old.first.session, f.session);
        let primary = occupancy(&lab.brain);
        old.peer.reply(&old.first);
        old.drain(&lab.brain).await?;
        assert_eq!(occupancy(&lab.brain), primary);
        assert!(!lab.brain.review.pair_available());
        lab.refused().await?;
        // The old session's Drop must not remove the new Sink. Only the
        // reply for this session can attach the synthetic opposite view.
        assert!(lab.brain.review.change.notified().now_or_never().is_some());
        live.reply(&f);
        timeout(LIMIT, lab.brain.review.change.notified()).await?;
        assert_eq!(occupancy(&lab.brain), (1, primary.1 + C));
        live.renew(&grant).await?;
        drop(live);
        lab.close().await
    }

    #[tokio::test]
    async fn two_undrained_revocations_exhaust_the_bound() -> Result<(), BrainError> {
        let lab = Lab::new().await?;
        let a = lab.block().await?;
        let b = lab.block().await?;
        assert_ne!(a.first.session, b.first.session);
        lab.refused().await?;
        assert!(lab.brain.review.pair_available());
        assert!(lab.ambient.lookup.notified().now_or_never().is_none());
        a.drain(&lab.brain).await?;
        // With one old stream still blocked, a malformed Hello must
        // return the last seat without looking up consent.
        let missing_epoch = v1::ReviewHello {
            capture_epoch: None,
            cap_levels: true,
        };
        unavailable(timeout(LIMIT, Peer::start(channel(&lab.path), Some(missing_epoch))).await?);
        assert!(lab.ambient.lookup.notified().now_or_never().is_none());
        let (mut live, _, f) = lab.first_offer().await?;
        // A previous window's sealed reply has the same ticket, room and
        // nominal utterance. Relaying it on the new stream must close it.
        assert_eq!(b.first.ticket, f.ticket);
        assert_eq!(b.first.utterance_id, f.utterance_id);
        assert_ne!(b.first.session, f.session);
        let before = occupancy(&lab.brain);
        live.reply(&b.first);
        live.eof().await?;
        assert_eq!(occupancy(&lab.brain), before);
        b.drain(&lab.brain).await?;
        lab.close().await
    }

    // Tokio inhibits automatic time jumps while a blocking task is alive.
    // Keep the RPC clock under test control even when the UDS reactor is idle.
    // Wall time only bounds a hung test. Dropping this future also disconnects
    // the receiver and resumes time, including on panic.
    async fn clocked_io<T>(
        run: impl std::future::Future<Output = Result<T, BrainError>>,
    ) -> Result<T, BrainError> {
        struct Resume;
        impl Drop for Resume {
            fn drop(&mut self) {
                tokio::time::resume();
            }
        }

        let (release, held) = std::sync::mpsc::channel();
        let mut watchdog = tokio::task::spawn_blocking(move || {
            held.recv_timeout(2 * LIMIT)
                .map_err(|e| format!("frozen RPC watchdog: {e}"))
        });
        tokio::time::pause();
        let resume = Resume;
        let result = tokio::select! {
            biased;
            result = run => result,
            joined = &mut watchdog => {
                joined??;
                unreachable!("watchdog released before RPC completion");
            }
        };
        drop(resume);
        // A timeout or join failure can race the release. Join in either
        // case, but preserve the RPC's own error if both failed.
        let _ = release.send(());
        let joined = watchdog.await;
        let value = result?;
        joined??;
        Ok(value)
    }

    #[tokio::test]
    async fn rv580_cancelled_clock_guard_restores_time() -> Result<(), BrainError> {
        let mut waiting = Box::pin(clocked_io::<()>(std::future::pending()));
        assert!(futures_util::poll!(&mut waiting).is_pending());
        drop(waiting);
        // Re-entering would panic if cancellation left the clock paused.
        clocked_io(async { Ok(()) }).await
    }

    async fn revoke_waiting_greeting(send_hello: bool) -> Result<(), BrainError> {
        let lab = Lab::new().await?;
        lab.ambient.hold.store(send_hello, Ordering::SeqCst);
        clocked_io(async {
            let start = Instant::now();
            let waiting = if send_hello {
                tokio::spawn(Peer::connect(channel(&lab.path)))
            } else {
                tokio::spawn(Peer::start(channel(&lab.path), None))
            };
            // In this current-thread runtime, the listener drops its temporary
            // socket and polls the Hello in one turn, without yielding in between.
            lab.peer_checked().await?;
            if send_hello {
                lab.ambient.lookup.notified().await;
            }
            assert!(lab.brain.review.pair_available());
            unavailable(Peer::connect(channel(&lab.path)).await);
            // Both paths verified the listener. Only the first may negotiate.
            lab.peer_checked().await?;
            assert!(lab.ambient.lookup.notified().now_or_never().is_none());
            assert!(!waiting.is_finished());
            lab.rearm().await?;

            // No Hello or lookup result is supplied. Neither one-second deadline
            // can account for this refusal on the real h2 connection.
            unavailable(waiting.await?);
            assert_eq!(start.elapsed(), Duration::ZERO);
            Ok(())
        })
        .await?;
        let mut live = timeout(LIMIT, Peer::connect(channel(&lab.path))).await??;
        let grant = live.grant().await?;
        lab.refused().await?;
        live.renew(&grant).await?;
        drop(live);
        lab.close().await
    }

    #[tokio::test]
    async fn rv559_pause_during_missing_hello_releases_admission() -> Result<(), BrainError> {
        revoke_waiting_greeting(false).await
    }

    #[tokio::test]
    async fn rv559_pause_during_ambient_lookup_releases_admission() -> Result<(), BrainError> {
        revoke_waiting_greeting(true).await
    }

    #[tokio::test]
    async fn rv559_peer_check_precedes_busy_refusal() -> Result<(), BrainError> {
        let lab = Lab::new().await?;
        let audio = lab.path.with_file_name(sockets::AUDIO);
        let parked = audio.with_extension("absent");
        std::fs::rename(&audio, &parked)?;
        lab.refused().await?;
        assert!(lab.brain.review.pair_available());
        assert!(lab.ambient.lookup.notified().now_or_never().is_none());
        std::fs::rename(&parked, &audio)?;
        let mut live = timeout(LIMIT, Peer::connect(channel(&lab.path))).await??;
        let grant = live.grant().await?;
        timeout(LIMIT, lab.peer_checked()).await??;
        std::fs::rename(&audio, &parked)?;
        lab.refused().await?;
        assert!(!lab.brain.review.pair_available());
        std::fs::rename(&parked, &audio)?;
        lab.refused().await?;
        timeout(LIMIT, lab.peer_checked()).await??;
        live.renew(&grant).await?;
        drop(live);
        lab.close().await
    }

    #[tokio::test]
    async fn rv559_finish_rechecks_the_original_window_after_resume() -> Result<(), BrainError> {
        let lab = Lab::new().await?;
        // A pause during listener verification invalidates the captured
        // witness, including a finish that raced the cancellation branch.
        let before = lab.brain.review.begin_pair().unwrap();
        assert!(before.available());
        lab.rearm().await?;
        assert!(!before.available());
        assert!(
            before
                .finish(0, lab.brain.now(), AmbientControlStatus::default())
                .is_none()
        );
        // Another valid handshake completed during peer verification.
        let concurrent = lab.brain.review.begin_pair().unwrap();
        let (live, _, _) = lab.first_offer().await?;
        assert!(!concurrent.available());
        assert!(
            concurrent
                .finish(0, lab.brain.now(), AmbientControlStatus::default())
                .is_none()
        );
        drop(live);
        lab.close().await
    }

    async fn rpc(
        server: ReviewIngressServer<impl ReviewIngress>,
        hello: bool,
    ) -> Result<Peer, Status> {
        let (peer, _other) = UnixStream::pair().unwrap();
        let (tx, rx) = mpsc::channel(1);
        if hello {
            tx.try_send(ReviewFrame {
                body: Some(Frame::Hello(v1::ReviewHello {
                    capture_epoch: Some(0),
                    cap_levels: true,
                })),
            })
            .unwrap();
        }
        let mut request = tonic::Request::new(ReceiverStream::new(rx));
        request.extensions_mut().insert(peer.connect_info());
        let output = ReviewIngressClient::new(server)
            .exchange(request)
            .await?
            .into_inner();
        Ok(Peer { tx, output })
    }

    fn unavailable<T>(result: Result<T, Status>) {
        let error = result.err().expect("unexpected grant");
        assert_eq!(error.code(), tonic::Code::Unavailable);
        assert_eq!(error.message(), "private channel unavailable");
    }

    #[tokio::test]
    async fn rv567_disabled_never_contacts_the_audio_socket() -> Result<(), BrainError> {
        let mut lab = Lab::configured(false).await?;
        lab.refused().await?;
        let listener = lab.audio.into_std()?;
        assert!(matches!(
            listener.accept(), Err(e) if e.kind() == std::io::ErrorKind::WouldBlock
        ));
        lab.audio = UnixListener::from_std(listener)?;
        assert!(lab.ambient.lookup.notified().now_or_never().is_none());
        lab.close().await
    }

    #[tokio::test]
    async fn rv567_bad_first_frame_or_lookup_releases_the_greeting() -> Result<(), BrainError> {
        let lab = Lab::new().await?;
        let wrong = ReviewFrame {
            body: Some(Frame::Sealed(Default::default())),
        };
        let mut client = ReviewIngressClient::new(channel(&lab.path));
        for frames in [vec![], vec![ReviewFrame { body: None }], vec![wrong]] {
            unavailable(timeout(LIMIT, client.exchange(tokio_stream::iter(frames))).await?);
            assert!(lab.ambient.lookup.notified().now_or_never().is_none());
        }
        lab.ambient.fail.store(true, Ordering::SeqCst);
        lab.refused().await?;
        assert!(lab.ambient.lookup.notified().now_or_never().is_some());
        let mut fresh = timeout(LIMIT, Peer::connect(channel(&lab.path))).await??;
        fresh.grant().await?;
        drop(fresh);
        drop(client);
        lab.close().await
    }

    #[tokio::test]
    async fn rv567_peer_checks_are_bounded_before_any_hello() -> Result<(), BrainError> {
        let lab = Lab::new().await?;
        let service = lab.direct();
        let mut a = Box::pin(rpc(service.clone(), true));
        let mut b = Box::pin(rpc(service.clone(), true));
        // On the current-thread runtime, connect waits for the reactor.
        // Do not turn it until both admission checks are outstanding.
        assert!(futures_util::poll!(&mut a).is_pending());
        assert!(futures_util::poll!(&mut b).is_pending());
        unavailable(
            rpc(service.clone(), true)
                .now_or_never()
                .expect("unbounded listener checks"),
        );
        let (_a, _) = timeout(LIMIT, lab.audio.accept()).await??;
        let (_b, _) = timeout(LIMIT, lab.audio.accept()).await??;
        assert!(lab.ambient.lookup.notified().now_or_never().is_none());
        lab.rearm().await?;
        unavailable(timeout(LIMIT, a).await?);
        unavailable(timeout(LIMIT, b).await?);
        assert!(lab.ambient.lookup.notified().now_or_never().is_none());
        let mut fresh = timeout(LIMIT, rpc(service, true)).await??;
        fresh.grant().await?;
        drop(fresh);
        lab.close().await
    }

    #[tokio::test]
    async fn rv580_a_departing_check_releases_its_slot_without_cancelling_the_other()
    -> Result<(), BrainError> {
        let lab = Lab::new().await?;
        let service = lab.direct();
        let mut leaving = Box::pin(rpc(service.clone(), true));
        assert!(futures_util::poll!(&mut leaving).is_pending());
        let (mut old, _) = timeout(LIMIT, lab.audio.accept()).await??;
        let mut live = Box::pin(rpc(service.clone(), true));
        assert!(futures_util::poll!(&mut live).is_pending());
        let (_live, _) = timeout(LIMIT, lab.audio.accept()).await??;
        let assert_checks_full = || {
            unavailable(
                rpc(service.clone(), true)
                    .now_or_never()
                    .expect("third listener check not rejected immediately"),
            );
            assert!(lab.audio.accept().now_or_never().is_none());
        };
        assert_checks_full();
        drop(leaving);
        assert_eq!(timeout(LIMIT, old.read(&mut [0])).await??, 0);

        // Refill the vacated check without driving it to completion.
        let mut replacement = Box::pin(rpc(service.clone(), true));
        assert!(futures_util::poll!(&mut replacement).is_pending());
        let (other, _) = timeout(LIMIT, lab.audio.accept()).await??;
        assert_checks_full();
        assert!(lab.ambient.lookup.notified().now_or_never().is_none());
        let mut peer = timeout(LIMIT, live).await??;
        let grant = peer.grant().await?;
        assert!(
            other
                .try_read(&mut [0])
                .is_err_and(|e| e.kind() == std::io::ErrorKind::WouldBlock)
        );
        // The late check must now see the active session, not steal its seat.
        unavailable(timeout(LIMIT, replacement).await?);
        peer.renew(&grant).await?;
        drop(peer);
        lab.close().await
    }

    #[tokio::test]
    async fn rv567_retry_after_a_revoked_greeting_is_polled() -> Result<(), BrainError> {
        for send in [false, true] {
            let lab = Lab::new().await?;
            let service = lab.direct();
            lab.ambient.hold.store(send, Ordering::SeqCst);
            let mut pending = Box::pin(rpc(service.clone(), send));
            let old = clocked_io(async {
                let start = Instant::now();
                tokio::select! {
                    biased;
                    _ = &mut pending => panic!("greeting unexpectedly finished"),
                    result = lab.peer_checked() => result?,
                }
                assert_eq!(lab.ambient.lookup.notified().now_or_never().is_some(), send);
                // Hold the old future even after revocation. Its drop guards have
                // not run and must still exclude a second physical greeting.
                lab.rearm().await?;
                unavailable(rpc(service.clone(), true).await);
                assert!(lab.ambient.lookup.notified().now_or_never().is_none());
                let old = pending
                    .now_or_never()
                    .expect("revocation needs another wake");
                assert_eq!(start.elapsed(), Duration::ZERO);
                Ok(old)
            })
            .await?;
            // audiod retries serially after two seconds (Hub::reconnect).
            // Exercise an earlier retry, without waiting on the old client.
            let mut immediate = timeout(LIMIT, rpc(service, true)).await??;
            immediate.grant().await?;
            unavailable(old);
            drop(immediate);
            lab.close().await?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn rv567_shutdown_interrupts_peer_and_greeting_waits() -> Result<(), BrainError> {
        for stage in ["peer", "hello", "control"] {
            let lab = Lab::new().await?;
            lab.ambient.hold.store(true, Ordering::SeqCst);
            let mut waiting = Box::pin(rpc(lab.direct(), stage == "control"));
            assert!(futures_util::poll!(&mut waiting).is_pending());
            if stage != "peer" {
                tokio::select! {
                    biased;
                    _ = &mut waiting => panic!("greeting unexpectedly finished"),
                    result = timeout(LIMIT, lab.peer_checked()) => result??,
                }
                assert_eq!(
                    lab.ambient.lookup.notified().now_or_never().is_some(),
                    stage == "control"
                );
            }
            lab.brain.shutdown();
            unavailable(
                waiting
                    .now_or_never()
                    .expect("shutdown did not end admission"),
            );
            lab.close().await?;
        }
        Ok(())
    }

    #[tokio::test]
    async fn rv567_hello_and_control_each_time_out_when_not_revoked() -> Result<(), BrainError> {
        let lab = Lab::new().await?;
        let service = lab.direct();
        for send in [false, true] {
            lab.ambient.hold.store(send, Ordering::SeqCst);
            let mut waiting = Box::pin(rpc(service.clone(), send));
            clocked_io(async {
                let start = Instant::now();
                tokio::select! {
                    biased;
                    _ = &mut waiting => panic!("greeting unexpectedly finished"),
                    result = lab.peer_checked() => result?,
                }
                assert_eq!(lab.ambient.lookup.notified().now_or_never().is_some(), send);
                assert_eq!(start.elapsed(), Duration::ZERO);
                advance(Duration::from_millis(999)).await;
                assert!(futures_util::poll!(&mut waiting).is_pending());
                // Allow for Tokio's millisecond timer wheel rounding up.
                advance(Duration::from_millis(3)).await;
                unavailable(waiting.now_or_never().expect("RPC pending at +1002 ms"));
                assert_eq!(start.elapsed(), Duration::from_millis(1_002));
                Ok(())
            })
            .await?;
        }
        let mut fresh = timeout(LIMIT, rpc(service, true)).await??;
        fresh.grant().await?;
        drop(fresh);
        lab.close().await
    }
}
