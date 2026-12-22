//! AM333-T. Two real private exchanges on the same in-memory room pipeline.
//! Drop the first listener with a publication still awaiting its AM1 receipt.

use super::*;
use futures_util::FutureExt;
use nexa_proto::v1::PrivateAmbientCoverage;

type Service = AudioService<Ma1260, Simulation>;

// A different session cannot be granted as a renewal of an existing exchange.
// Scope the one-shot Brain and the real UDS client to this grant, without
// waiting for the transport's reconnect timer or restarting the microphone.
async fn session(service: &Service, nonce: u8, exercise: impl Future<Output = ()>) {
    let hub = service.paired.as_ref().unwrap();
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let path = dir.path().join("brain.sock");
    let listener = UnixListener::bind(&path).unwrap();
    let (open, incoming) = oneshot::channel();
    let (send, recv) = mpsc::channel(4);
    let server = Server::builder()
        .add_service(ReviewIngressServer::new(Brain(Mutex::new(Some((
            open, recv,
        ))))))
        .serve_with_incoming(UnixListenerStream::new(listener));
    let (_stop, shutdown) = watch::channel(false);
    let grant_and_exercise = async {
        let mut stream = incoming.await.unwrap();
        let Some(Frame::Hello(hello)) = stream.message().await.unwrap().unwrap().body else {
            panic!("missing private hello")
        };
        assert_eq!(hello.capture_epoch, Some(0));
        let issued = unix_ms();
        let mut permit = ReviewGrant {
            session: vec![nonce; 16],
            since_unix_ms: issued,
            issued_at_unix_ms: issued,
            ..grant()
        };
        let _keys = pair::incomplete::issue(&mut permit).unwrap();
        send.send(Ok(ReviewDirective {
            body: Some(Directive::Grant(permit)),
        }))
        .await
        .unwrap();
        until(|| hub.sources.lock().unwrap()[ROOM].incomplete.latest() == Some(issued)).await;
        let lease = hub.sources.lock().unwrap()[ROOM].current_lease().unwrap();
        assert_eq!(lease.nonce, [nonce; 16]);
        // As in the original capture fixture, the source bound must be
        // strictly later than the grant *receipt*, not just its issue time.
        let bound = unix_ms();
        until(|| unix_ms() > bound).await;
        exercise.await;
    };
    tokio::select! {
        _ = server => panic!("private server exited early"),
        () = service.review_pairs(path, shutdown) => panic!("private client exited early"),
        () = grant_and_exercise => (),
    }
}

pub(super) async fn rotate(
    service: &Service,
    feed: &mpsc::Sender<f32>,
    meter: &coverage::Crossings,
    mut output: <Service as AudioRpc>::SubscribeUtterancesStream,
    witness: &UnixStream,
) {
    let hub = service.paired.as_ref().unwrap();
    let source = hub.sources.lock().unwrap()[ROOM].identity.clone();
    let demand = service.ambient_demand();
    let old_generation = demand.borrow().generation().unwrap();
    session(service, 7, async {
        coverage::silence(service, feed, 2).await;
        coverage::silence(service, feed, 94).await;
        for _ in 0..9 {
            feed.send(0.03125).await.unwrap();
        }
        // End on eight negatives, then four idle rejections (two of
        // each kind). At the inclusive twelve-frame edge this is one
        // pair in the old grant, never a credit in its replacement.
        for level in [0.; 8]
            .into_iter()
            .chain([1. / 32768., 0., 1. / 32768., 0.])
            .chain([0.0625; 6])
        {
            feed.send(level).await.unwrap();
        }
        coverage::silence(service, feed, 710).await;
        let first = coverage::view(service, Some(witness.connect_info()), &["am1"])
            .await
            .unwrap();
        assert_eq!(first.measured_frames, 750);
        assert_eq!(
            first.ambient,
            Some(PrivateAmbientCoverage {
                unknown: 1,
                vad_rejected: 716,
                level_rejected: 2,
                opened: 2,
                ongoing: 29,
                too_short: 2,
                near_minimum: 1,
                bridgeable_pairs: 1,
                ..Default::default()
            })
        );

        // Six quiet prefix frames plus 144 votes close exactly at the cap.
        // Unlike a silence closure, this starts no wall-clock cooldown.
        // Receipt of the clip is a barrier. With no more input, its terminal
        // is still pending when we withdraw the subscription.
        for i in 0..144 {
            feed.send(if i % 2 == 0 { 0.125 } else { -0.125 })
                .await
                .unwrap();
        }
        let clip = output.next().await.unwrap().unwrap();
        assert_eq!(clip.kind(), UtteranceKind::Ambient);
        assert_eq!(clip.pcm_f32le.len(), 150 * N * 4);
        assert_eq!(clip.speech_ratio, 1.);
        // The first two silent frames bracket the grant boundary. Beyond
        // that and the 32 warmup frames the meter saw the whole burst.
        assert_eq!(coverage::frames(service).await, 977);
        assert!((943..=945).contains(&meter.count()));
        assert!(output.next().now_or_never().is_none());
        assert_eq!(
            coverage::view(service, Some(witness.connect_info()), &["am1"]).await,
            Some(first)
        );
        drop(output);
        assert_eq!(demand.borrow().generation(), None);
        coverage::verify_absent(service, witness).await;
        until(|| hub.sources.lock().unwrap()[ROOM].current_lease().is_none()).await;
    })
    .await;

    let previous = meter.count();
    let (peer, _local) = UnixStream::pair().unwrap();
    let mut req = Request::new(SubscribeUtterancesRequest {
        include_ambient: true,
    });
    req.extensions_mut().insert(peer.connect_info());
    let mut fresh = service
        .subscribe_utterances(req)
        .await
        .unwrap()
        .into_inner();
    assert_eq!(
        demand.borrow().generation(),
        Some(old_generation.wrapping_add(1))
    );
    coverage::verify_absent(service, &peer).await;

    session(service, 8, async {
        assert!(Arc::ptr_eq(
            &source,
            &hub.sources.lock().unwrap()[ROOM].identity
        ));
        coverage::verify_absent(service, &peer).await;
        coverage::silence(service, feed, 2).await;
        coverage::silence(service, feed, 94).await;
        feed.send(1. / 32768.).await.unwrap();
        for _ in 0..6 {
            feed.send(0.0625).await.unwrap();
        }
        coverage::silence(service, feed, 608).await;
        // Even allowing for one in-flight call, carrying the old unfinished
        // block over this boundary would already expose a snapshot.
        let partial = meter.count() - previous;
        assert!(partial < 750 && previous - 750 + partial > 750);
        coverage::verify_absent(service, &peer).await;
        coverage::silence(service, feed, 128).await;
        let mut block = coverage::view(service, Some(peer.connect_info()), &["am1"])
            .await
            .unwrap();
        assert_eq!(block.measured_frames, 750);
        assert_eq!(
            block.ambient.take(),
            Some(PrivateAmbientCoverage {
                unknown: 1,
                level_rejected: 1,
                vad_rejected: 734,
                opened: 1,
                ongoing: 13,
                too_short: 1,
                bridgeable_pairs: 0,
                ..Default::default()
            })
        );
        assert_eq!(block.primary_frames, 0);
        assert_eq!(
            Some(block),
            coverage::view(service, Some(peer.connect_info()), &["pc1"]).await
        );
        assert!(fresh.next().now_or_never().is_none());
        let health = service
            .get_health(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner();
        assert!(
            health
                .detail
                .contains("utterances_published=1; utterances_dropped=0; utterances_lagged=0;")
        );
        drop(fresh);
        coverage::verify_absent(service, &peer).await;
    })
    .await;
}

#[tokio::test]
async fn a_new_grant_forgets_the_closed_block_partial_and_pending_ambient_terminal() {
    timeout(Duration::from_secs(8), super::run(Trial::Reset))
        .await
        .unwrap();
}
