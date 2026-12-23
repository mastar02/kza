//! A clock fault in one source ends the shared review window. Exercise the
//! actual reconnect loop and both capture orientations on a private test UDS.
use super::*;

type Sender = mpsc::Sender<Result<ReviewDirective, Status>>;

fn arm(brain: &Brain) -> (Sender, oneshot::Receiver<Streaming<ReviewFrame>>) {
    let (output, input) = oneshot::channel();
    let (tx, rx) = mpsc::channel(8);
    assert!(brain.0.lock().unwrap().replace((output, rx)).is_none());
    (tx, input)
}

async fn hello(input: oneshot::Receiver<Streaming<ReviewFrame>>) -> Streaming<ReviewFrame> {
    timeout(Duration::from_secs(6), async {
        let mut stream = input.await.unwrap();
        let frame = stream.message().await.unwrap().unwrap();
        assert!(matches!(frame.body, Some(Frame::Hello(h)) if h.capture_epoch == Some(0)));
        stream
    })
    .await
    .unwrap()
}

async fn issue(tx: &Sender, grant: ReviewGrant) {
    tx.send(Ok(ReviewDirective {
        body: Some(Directive::Grant(grant)),
    }))
    .await
    .unwrap();
}

fn all_bound(hub: &Hub, session: Option<&[u8]>) -> bool {
    let sources = hub.sources.lock().unwrap();
    ROOMS.iter().all(|room| {
        let source = &sources[*room];
        match (source.current_lease(), session) {
            (Some(lease), Some(nonce)) => lease.nonce == nonce,
            (None, None) => source.slots.iter().all(Option::is_none),
            _ => false,
        }
    })
}

#[tokio::test]
async fn four_rooms_reconnect_after_three_slow_samples_without_replaying_prior_frames() {
    let hub = Hub::default();
    let mut inputs = ROOMS.map(|id| {
        let (mut tx, mut rx) = capture_ring();
        let source = hub
            .register(&mut tx, id, 0, watch::channel(false).1)
            .unwrap();
        rx.compare_during(DEMAND);
        (source, tx, rx)
    });
    let dir = tempfile::tempdir_in("/tmp").unwrap();
    let socket = dir.path().join("clock.sock");
    let listener = UnixListener::bind(&socket).unwrap();
    let brain = Arc::new(Brain(Mutex::new(None)));
    let (first, connect) = arm(&brain);
    let server = tokio::spawn(
        Server::builder()
            .add_service(ReviewIngressServer::from_arc(brain.clone()))
            .serve_with_incoming(UnixListenerStream::new(listener)),
    );
    let (witness, _local) = UnixStream::pair().unwrap();
    let mut request = Request::new(());
    request.extensions_mut().insert(witness.connect_info());
    let subscription = hub.subscriber(&request).unwrap();
    let (_capture, status) = watch::channel(CaptureControlStatus {
        phase: CapturePhase::Running.into(),
        ..Default::default()
    });
    let peer = hub.clone();
    let client = tokio::spawn(async move { peer.reconnect(socket, status).await });
    let _original = hello(connect).await;
    let (second, reconnect) = arm(&brain);

    let now = unix_ms();
    let mut prior = ReviewGrant {
        session: vec![8; 16],
        issued_at_unix_ms: now - 10,
        since_unix_ms: now - 10_000,
        room_ids: ROOMS.map(str::to_owned).to_vec(),
        ..grant()
    };
    let sent = Instant::now();
    issue(&first, prior.clone()).await;
    until(|| all_bound(&hub, Some(&prior.session))).await;
    let mut saved = Vec::new();
    for (i, (_, tx, rx)) in inputs.iter_mut().enumerate() {
        let (mut u, totals, expected) = capture(tx, rx, i % 2, 3);
        u.room_id = ROOMS[i].into();
        u.audio_start_bound_unix_ms = now - 8000;
        u.captured_at_unix_ms = now - 6000;
        hub.note(&u, totals);
        let sources = hub.sources.lock().unwrap();
        let s = &sources[ROOMS[i]];
        assert_eq!(s.slots.iter().flatten().count(), 1);
        let number = s.current_lease().unwrap().number;
        assert_eq!(s.ring.read(totals, number).unwrap().as_slice(), expected);
        saved.push((s.ring.clone(), totals, number));
    }
    // Keep both endpoints and the listener alive. Only the third room fails.
    saved[2].0.stall_renewal_for_test(saved[2].2);
    for (i, (ring, totals, _)) in saved.iter().enumerate() {
        assert_eq!(ring.still_current(totals), i != 2);
    }
    prior.issued_at_unix_ms = now;
    issue(&first, prior).await;
    until(|| all_bound(&hub, None)).await;
    // A missed two-second renewal must not masquerade as fault propagation.
    assert!(sent.elapsed() < Duration::from_secs(2));
    for (i, (_, tx, rx)) in inputs.iter_mut().enumerate() {
        let (ring, totals, number) = &saved[i];
        assert!(ring.read(*totals, *number).is_none());
        // capture() also checks the exact primary PCM while review is down.
        let (_, during, _) = capture(tx, rx, i % 2, 1);
        assert!(during.ring_mark().is_none());
    }

    let mut stream = hello(reconnect).await;
    assert!(all_bound(&hub, None));
    let now = unix_ms();
    let fresh = ReviewGrant {
        issued_at_unix_ms: now,
        since_unix_ms: now - 1000,
        room_ids: ROOMS.map(str::to_owned).to_vec(),
        ..grant()
    };
    issue(&second, fresh.clone()).await;
    until(|| all_bound(&hub, Some(&fresh.session))).await;
    for (i, (_, tx, rx)) in inputs.iter_mut().enumerate() {
        let (ring, old, previous) = &saved[i];
        let current = hub.sources.lock().unwrap()[ROOMS[i]]
            .current_lease()
            .unwrap();
        assert_ne!(current.number, *previous);
        assert!(ring.read(*old, *previous).is_none());
        assert!(ring.read(*old, current.number).is_none());
        // Reuse the utterance ID and swap active channels. Only the new
        // samples may be returned, and only under the new session.
        let (mut u, totals, expected) = capture(tx, rx, 1 - i % 2, 2);
        u.room_id = ROOMS[i].into();
        u.audio_start_bound_unix_ms = now - 500;
        u.captured_at_unix_ms = now - 100;
        hub.note(&u, totals);
        let (fetch, key) = fetch(&u);
        second
            .send(Ok(ReviewDirective {
                body: Some(Directive::Fetch(fetch)),
            }))
            .await
            .unwrap();
        let reply = timeout(Duration::from_secs(1), stream.message())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let Some(Frame::Sealed(sealed)) = reply.body else {
            panic!("missing new review frame")
        };
        assert_eq!(key.open(sealed).unwrap().as_slice(), expected);
    }
    drop(subscription);
    until(|| all_bound(&hub, None)).await;
    client.abort();
    server.abort();
    let _ = client.await;
    let _ = server.await;
}
