//! A loopback-only synthetic Brain peer. Drop each side of the connection
//! independently and require revocation even if capture never runs again.
use super::*;
use crate::runtime::unix_ms;
use nexa_proto::v1::{
    CaptureControlStatus, CapturePhase, ReviewDirective, ReviewFrame,
    review_directive::Body as Directive,
    review_frame::Body as Frame,
    review_ingress_server::{ReviewIngress, ReviewIngressServer},
};
use tokio::{
    net::{UnixListener, UnixStream},
    sync::{mpsc, oneshot},
    time::{sleep, timeout},
};
use tokio_stream::wrappers::{ReceiverStream, UnixListenerStream};
use tonic::{
    Response, Status, Streaming,
    transport::{Server, server::Connected},
};

type Input = oneshot::Sender<Streaming<ReviewFrame>>;
type Output = mpsc::Receiver<Result<ReviewDirective, Status>>;

mod capture;
mod clock_recovery;

struct Brain(Mutex<Option<(Input, Output)>>);

#[tonic::async_trait]
impl ReviewIngress for Brain {
    type ExchangeStream = ReceiverStream<Result<ReviewDirective, Status>>;
    async fn exchange(
        &self,
        request: Request<Streaming<ReviewFrame>>,
    ) -> Result<Response<Self::ExchangeStream>, Status> {
        let (input, output) = self
            .0
            .lock()
            .unwrap()
            .take()
            .ok_or_else(|| Status::unavailable("duplicate"))?;
        input
            .send(request.into_inner())
            .map_err(|_| Status::cancelled("closed"))?;
        Ok(Response::new(ReceiverStream::new(output)))
    }
}

async fn until(ok: impl Fn() -> bool) {
    timeout(Duration::from_secs(2), async {
        while !ok() {
            sleep(Duration::from_millis(5)).await
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn real_uds_bridges_only_the_witnessed_epoch_and_revokes_on_each_disconnect() {
    for close in 0..3 {
        let hub = Hub::default();
        let (mut tx, mut rx) = capture_ring();
        let _source = hub
            .register(&mut tx, ROOM, 0, watch::channel(false).1)
            .unwrap();
        rx.compare_during(DEMAND);
        let dir = tempfile::tempdir_in("/tmp").unwrap();
        let socket = dir.path().join("brain.sock");
        let listener = UnixListener::bind(&socket).unwrap();
        let (open, incoming) = oneshot::channel();
        let (send, recv) = mpsc::channel(4);
        let server = tokio::spawn(
            Server::builder()
                .add_service(ReviewIngressServer::new(Brain(Mutex::new(Some((
                    open, recv,
                ))))))
                .serve_with_incoming(UnixListenerStream::new(listener)),
        );
        let mut req = Request::new(());
        assert!(hub.subscriber(&req).is_none());
        let (witness, _local) = UnixStream::pair().unwrap();
        req.extensions_mut().insert(witness.connect_info());
        let subscription = hub.subscriber(&req).unwrap();
        let (state, status) = watch::channel(CaptureControlStatus {
            phase: CapturePhase::Running.into(),
            ..Default::default()
        });
        let peer = hub.clone();
        let client = tokio::spawn(async move { peer.reconnect(socket, status).await });
        let mut stream = timeout(Duration::from_secs(2), incoming)
            .await
            .unwrap()
            .unwrap();
        let hello = stream.message().await.unwrap().unwrap().body.unwrap();
        assert!(matches!(hello,Frame::Hello(h) if h.capture_epoch==Some(0)));
        let now = unix_ms();
        let permit = ReviewGrant {
            issued_at_unix_ms: now,
            since_unix_ms: now - 10_000,
            ..grant()
        };
        send.send(Ok(ReviewDirective {
            body: Some(Directive::Grant(permit)),
        }))
        .await
        .unwrap();
        until(|| hub.sources.lock().unwrap()[ROOM].lease.is_some()).await;
        let (mut u, totals, expected) = capture(&mut tx, &mut rx, close % 2, 87);
        u.audio_start_bound_unix_ms = now - 8_000;
        u.captured_at_unix_ms = now - 6_000;
        hub.note(&u, totals);
        let (fetch, key) = fetch(&u);
        let command = ReviewDirective {
            body: Some(Directive::Fetch(fetch)),
        };
        send.send(Ok(command.clone())).await.unwrap();
        let reply = timeout(Duration::from_secs(1), stream.message())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        let Some(Frame::Sealed(sealed)) = reply.body else {
            panic!("missing sealed reply")
        };
        assert_eq!(key.open(sealed).unwrap().as_slice(), expected);
        send.send(Ok(command)).await.unwrap();
        assert!(
            timeout(Duration::from_millis(30), stream.message())
                .await
                .is_err()
        );
        let slot = hub.sources.lock().unwrap()[ROOM].ring.clone();
        let lease = hub.sources.lock().unwrap()[ROOM].current_lease().unwrap();
        match close {
            0 => drop(subscription),
            1 => {
                state.send_modify(|s| {
                    s.revision = 1;
                    s.phase = CapturePhase::Muting.into()
                });
            }
            _ => drop(send),
        }
        until(|| hub.sources.lock().unwrap()[ROOM].lease.is_none()).await;
        assert!(slot.read(totals, lease.number).is_none());
        client.abort();
        server.abort();
        let _ = client.await;
        let _ = server.await;
    }
}
