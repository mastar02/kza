//! Drive the private exchange directly through the generated tonic codecs.
//! No transport task. Only the peer check uses a temporary local socket.
use super::*;
use tokio::{net::UnixStream, sync::mpsc};
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Streaming, transport::server::Connected};
use v1::{
    ReviewDirective, ReviewFrame, review_frame::Body, review_ingress_client::ReviewIngressClient,
};

#[derive(Debug)]
struct Ambient;

#[tonic::async_trait]
impl MemoryClient for Ambient {
    async fn ambient_control(&self) -> Result<v1::AmbientControlStatus, Status> {
        Ok(Default::default())
    }

    async fn query(&self, _: v1::QueryMemoryRequest) -> Result<v1::QueryMemoryResponse, Status> {
        unreachable!()
    }

    async fn observe_voice(
        &self,
        _: v1::RecordVoiceObservationRequest,
    ) -> Result<v1::VoiceObservationReceipt, Status> {
        unreachable!()
    }
}

pub(crate) async fn exchange(
    brain: &mut Arc<Brain>,
    socket: PathBuf,
) -> Result<(mpsc::Sender<ReviewFrame>, Streaming<ReviewDirective>), BrainError> {
    Arc::get_mut(brain).ok_or("shared test brain")?.memory = Some(Arc::new(Ambient));
    let _listener = UnixListener::bind(&socket)?;
    let (peer, _other) = UnixStream::pair()?;
    let (send, receive) = mpsc::channel(4);
    let mut request = Request::new(ReceiverStream::new(receive));
    request.extensions_mut().insert(peer.connect_info());
    send.try_send(ReviewFrame {
        body: Some(Body::Hello(v1::ReviewHello {
            capture_epoch: Some(0),
            cap_levels: false,
        })),
    })?;
    let mut client = ReviewIngressClient::new(pair::server(brain.clone(), socket));
    Ok((send, client.exchange(request).await?.into_inner()))
}
