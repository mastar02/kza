//! Private audiod -> Brain stream, never mounted on the panel or its API.
//! UDS ownership alone is insufficient: the peer also has to be the current
//! process listening on the configured audio socket.
use super::*;
use crate::pipeline::review::pair::Delivery;
use nexa_proto::v1::{
    ReviewDirective, ReviewFrame,
    review_directive::Body as Directive,
    review_frame::Body as Frame,
    review_ingress_server::{ReviewIngress, ReviewIngressServer},
};
use tokio::{
    net::UnixStream,
    sync::Semaphore,
    time::{MissedTickBehavior, timeout},
};
use tonic::{Streaming, transport::server::UdsConnectInfo};

pub(super) struct Ingress {
    brain: Arc<Brain>,
    audio: PathBuf,
    greeting: Semaphore,
    capacity: Arc<Semaphore>,
}

pub(super) fn server(brain: Arc<Brain>, audio: PathBuf) -> ReviewIngressServer<Ingress> {
    ReviewIngressServer::new(Ingress {
        brain,
        audio,
        // One negotiation at a time. Reserve room for a single stalled
        // predecessor, never an unbounded sequence of revoked exchanges.
        greeting: Semaphore::new(1),
        capacity: Arc::new(Semaphore::new(2)),
    })
    .max_decoding_message_size(224 * 1024)
    .max_encoding_message_size(2048)
}

fn unavailable() -> Status {
    Status::unavailable("private channel unavailable")
}

fn peer_pid<T>(request: &Request<T>) -> Result<i32, Status> {
    let peer = request
        .extensions()
        .get::<UdsConnectInfo>()
        .and_then(|info| info.peer_cred.as_ref())
        .ok_or_else(unavailable)?;
    let pid = peer.pid().filter(|&pid| pid > 0).ok_or_else(unavailable)?;
    let uid = rustix::process::geteuid().as_raw();
    if peer.uid() != uid {
        return Err(unavailable());
    }
    Ok(pid)
}

async fn check_peer(pid: i32, socket: &Path) -> Result<(), Status> {
    let uid = rustix::process::geteuid().as_raw();
    let target = timeout(Duration::from_millis(400), UnixStream::connect(socket))
        .await
        .map_err(|_| unavailable())?
        .map_err(|_| unavailable())?;
    let target = target.peer_cred().map_err(|_| unavailable())?;
    if target.uid() != uid || target.pid() != Some(pid) {
        return Err(unavailable());
    }
    Ok(())
}

#[tonic::async_trait]
impl ReviewIngress for Ingress {
    type ExchangeStream = StreamOf<Result<ReviewDirective, Status>>;

    async fn exchange(
        &self,
        request: Request<Streaming<ReviewFrame>>,
    ) -> Result<Response<Self::ExchangeStream>, Status> {
        let pid = peer_pid(&request)?;
        let brain = Arc::clone(&self.brain);
        // Bind to the window before the first yield. Authenticate the
        // listener before returning a readiness error or taking any seat.
        let pending = brain.review.begin_pair();
        check_peer(pid, &self.audio).await?;
        if !brain.config.core.memory.ambient_enabled {
            return Err(unavailable());
        }
        // A competing handshake could have finished during check_peer.
        // Recheck under the greeting guard, before waiting on this client.
        let _greeting = self.greeting.try_acquire().map_err(|_| unavailable())?;
        let pending = pending.filter(|p| p.available()).ok_or_else(unavailable)?;
        let permit = Arc::clone(&self.capacity)
            .try_acquire_owned()
            .map_err(|_| unavailable())?;
        let mut input = request.into_inner();
        let stop = brain.shutdown_token();
        let (epoch, cap_levels, ambient) = tokio::select! {
            biased;
            _ = stop.cancelled() => return Err(unavailable()),
            _ = pending.cancelled() => return Err(unavailable()),
            result = async {
                let Some(Frame::Hello(hello)) = timeout(Duration::from_secs(1), input.message())
                    .await
                    .map_err(|_| unavailable())?
                    .map_err(|_| unavailable())?
                    .and_then(|f| f.body)
                else {
                    return Err(unavailable());
                };
                let epoch = hello.capture_epoch.ok_or_else(unavailable)?;
                let ambient = brain.ambient_control().await.map_err(|_| unavailable())?;
                Ok((epoch, hello.cap_levels, ambient))
            } => result?,
        };
        let mut session = pending
            .finish(epoch, brain.now(), ambient)
            .ok_or_else(unavailable)?
            .with_cap_levels(cap_levels);
        let revoked = session.cancelled.clone();
        let output = async_stream::stream! {
            let _permit=permit;
            let mut renewal=tokio::time::interval(Duration::from_secs(1));
            renewal.set_missed_tick_behavior(MissedTickBehavior::Delay);
            let mut remaining = 0_usize;
            loop {
                let directive=tokio::select!{
                    biased;
                    _=stop.cancelled()=>break,
                    _=revoked.cancelled()=>break,
                    _=renewal.tick()=>{
                        let Ok(current)=brain.ambient_control().await else {break};
                        let Some(grant)=session.renew(&current,brain.now()) else {break};
                        // One observation per room from this or the previous
                        // grant. Never spend an ambient-control lookup on
                        // excess frames or interfere with a paired response.
                        remaining = 2 * grant.incomplete_keys.len();
                        Directive::Grant(grant)
                    },
                    request=session.next()=>{
                        let Some(fetch)=request else {break};
                        Directive::Fetch(fetch)
                    },
                    frame=input.message()=>{
                        let Ok(Some(ReviewFrame {body:Some(body)}))=frame else {break};
                        if matches!(&body, Frame::Incomplete(_)) {
                            if remaining == 0 {continue}
                            remaining -= 1;
                        }
                        let Ok(current)=brain.ambient_control().await else {break};
                        match body {
                            Frame::Sealed(sealed) => {
                                match session.receive(sealed, &current, brain.now()) {
                                    Delivery::Attached => tracing::debug!("private paired reading attached"),
                                    Delivery::NoSpace => tracing::debug!("private paired reading skipped for lack of archive space"),
                                    Delivery::Rejected => break,
                                }
                            }
                            Frame::Incomplete(observation) => {
                                // A stale optional measurement cannot tear down the
                                // exchange of paired readings for live requests.
                                if session.accept_incomplete(observation,&current,|| brain.now()) {
                                    tracing::debug!("private incomplete observation retained");
                                }
                            }
                            Frame::Hello(_) => break,
                        }
                        continue
                    }
                };
                if stop.is_cancelled() || revoked.is_cancelled() {break}
                yield Ok(ReviewDirective{body:Some(directive)});
            }
        };
        Ok(Response::new(Box::pin(output)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::UnixListener;
    use tonic::transport::server::Connected;

    #[tokio::test]
    async fn paired_peer_must_own_the_listening_audio_socket()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir_in("/tmp")?;
        let socket = dir.path().join("audio.sock");
        let mut request = Request::new(());
        assert!(peer_pid(&request).is_err());
        let (client, _server) = UnixStream::pair()?;
        request.extensions_mut().insert(client.connect_info());
        let pid = peer_pid(&request)?;
        assert_eq!(pid, i32::try_from(std::process::id())?);
        assert!(check_peer(pid, &socket).await.is_err());
        let listener = UnixListener::bind(&socket)?;
        check_peer(pid, &socket).await?;
        assert!(check_peer(pid.saturating_add(1), &socket).await.is_err());
        drop(listener);
        assert!(check_peer(pid, &socket).await.is_err());
        Ok(())
    }
}
