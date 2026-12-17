//! Connect once per active capture epoch and consenting Brain subscription.
//! Losing either endpoint destroys the window even without further requests.
use super::{Hub, Window, incomplete};
use crate::{
    capture_seal::running_epoch,
    grpc::AudioService,
    runtime::unix_ms,
    traits::{AmpTransport, PlaybackOutput},
};
use hyper_util::rt::TokioIo;
use nexa_proto::v1::{
    CaptureControlStatus, ReviewFrame, ReviewHello, review_directive::Body as Directive,
    review_frame::Body as Frame, review_ingress_client::ReviewIngressClient,
};
use std::{
    io,
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::{
    net::UnixStream,
    sync::{mpsc, watch},
    time::{sleep, timeout},
};
use tonic::transport::{Endpoint, Uri};

impl<A: AmpTransport, P: PlaybackOutput> AudioService<A, P> {
    /// A failure here can lose a diagnostic only. This future owns no
    /// capture task, inference permit or output transport.
    pub async fn review_pairs(&self, brain: PathBuf, mut stop: watch::Receiver<bool>) {
        let Some(hub) = &self.paired else { return };
        let capture = self.capture_status_receiver();
        tokio::select! {
            biased;
            _=stop.wait_for(|s| *s)=>(),
            _=hub.reconnect(brain,capture)=>(),
        }
    }
}

impl Hub {
    pub(super) async fn reconnect(
        &self,
        path: PathBuf,
        mut capture: watch::Receiver<CaptureControlStatus>,
    ) {
        loop {
            let epoch = running_epoch(&capture.borrow());
            if let Some(epoch) = epoch
                && !self.listeners.borrow().is_empty()
            {
                let observed = capture.clone();
                tokio::select! {
                    biased;
                    _=capture.wait_for(|s| running_epoch(s)!=Some(epoch))=>(),
                    _=self.connect(&path,epoch,observed)=>(),
                }
            }
            sleep(Duration::from_secs(2)).await;
        }
    }

    async fn connect(
        &self,
        path: &Path,
        epoch: u64,
        capture: watch::Receiver<CaptureControlStatus>,
    ) -> Option<()> {
        let socket = timeout(Duration::from_secs(1), UnixStream::connect(path))
            .await
            .ok()?
            .ok()?;
        let peer = socket.peer_cred().ok()?;
        if peer.uid() != rustix::process::geteuid().as_raw() {
            return None;
        }
        let pid = peer.pid().filter(|p| *p > 0)?;
        let mut listeners = self.listeners.subscribe();
        let witness = listeners.borrow().get(&pid)?.clone();
        // The client body can be polled independently of the read side.
        // Recheck the exact subscription and epoch before yielding diagnostics.
        let observed = listeners.clone();
        let expected = witness.clone();
        let scope = incomplete::Scope::new(witness.clone(), capture.clone());
        let live = move || {
            expected.live()
                && capture.has_changed().is_ok()
                && running_epoch(&capture.borrow()) == Some(epoch)
                && observed.borrow().get(&pid) == Some(&expected)
        };
        tokio::select! {
            biased;
            _=listeners.wait_for(|map|map.get(&pid)!=Some(&witness))=>None,
            result=self.exchange(socket,epoch,live,scope)=>result,
        }
    }

    async fn exchange(
        &self,
        socket: UnixStream,
        epoch: u64,
        live: impl Fn() -> bool + Send + Sync + 'static,
        scope: incomplete::Scope,
    ) -> Option<()> {
        // Never allow an automatic reconnect by path behind a verified
        // peer. Re-admission always requires a fresh credential check.
        let mut one = Some(socket);
        let channel = Endpoint::from_static("http://[::]:50051")
            .connect_timeout(Duration::from_secs(1))
            .connect_with_connector(tower::service_fn(move |_: Uri| {
                let stream = one.take();
                async move {
                    stream
                        .map(TokioIo::new)
                        .ok_or_else(|| io::Error::from(io::ErrorKind::NotConnected))
                }
            }))
            .await
            .ok()?;
        let mut client = ReviewIngressClient::new(channel)
            .max_decoding_message_size(2048)
            .max_encoding_message_size(224 * 1024);
        // Even four concurrent pairs of requests have bounded space. A
        // slow consumer never stalls the capture or the renewal timer.
        let (tx, rx) = mpsc::channel(super::ROOMS.len() * nexa_proto::pair::IN_FLIGHT_PER_ROOM);
        let (mut sink, outgoing) = incomplete::outgoing(rx, live);
        sink.scope = Some(scope);
        tx.try_send(ReviewFrame {
            body: Some(Frame::Hello(ReviewHello {
                capture_epoch: Some(epoch),
                cap_levels: true,
            })),
        })
        .ok()?;
        let mut stream = timeout(Duration::from_secs(2), client.exchange(outgoing))
            .await
            .ok()?
            .ok()?
            .into_inner();
        let mut window = Window::new(self.clone(), epoch);
        window.incomplete = Some(sink);
        loop {
            let left = Duration::from_secs(2).checked_sub(window.renewed.elapsed())?;
            let directive = timeout(left, stream.message()).await.ok()?.ok()??.body?;
            match directive {
                Directive::Grant(permit) => window.refresh(permit, unix_ms())?,
                Directive::Fetch(request) => {
                    if let Some(sealed) = window.reply(&request, unix_ms()) {
                        // Bounded, ciphertext-only queue. Do not wait behind
                        // the transport while a revocation may be pending.
                        tx.try_send(ReviewFrame {
                            body: Some(Frame::Sealed(sealed)),
                        })
                        .ok()?;
                    }
                }
            }
        }
    }
}
