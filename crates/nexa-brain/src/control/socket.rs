use super::*;
use nexa_proto::sockets;
use rustix::fs::{FlockOperation, OFlags, flock};
use std::{ffi::OsStr, future::Future, os::unix::fs::OpenOptionsExt};
use tokio::{net::UnixStream, sync::oneshot};

fn recoverable_socket(metadata: &fs::Metadata, uid: u32) -> bool {
    // UMask=0077 creates the socket as 0700. SIGKILL may precede the
    // chmod to 0600. Neither state grants access to group or other users.
    metadata.file_type().is_socket()
        && metadata.uid() == uid
        && metadata.nlink() == 1
        && matches!(metadata.mode() & 0o7777, 0o600 | 0o700)
}

/// Serialize inspection, cleanup and binding, including during startup and
/// shutdown. Leave the empty lock inode in place so waiters cannot split.
fn lock_owner(dir: &Path, uid: u32) -> io::Result<fs::File> {
    let path = dir.join("brain.sock.lock");
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags((OFlags::NOFOLLOW | OFlags::NONBLOCK).bits() as i32)
        .open(&path)?;
    let file = lock.metadata()?;
    if !file.is_file()
        || file.uid() != uid
        || file.nlink() != 1
        || file.mode() & 0o7777 != 0o600
        || file.len() != 0
    {
        return Err(io::ErrorKind::PermissionDenied.into());
    }
    flock(&lock, FlockOperation::NonBlockingLockExclusive)?;
    let current = fs::symlink_metadata(path)?;
    if current.dev() != file.dev() || current.ino() != file.ino() {
        return Err(io::ErrorKind::AddrInUse.into());
    }
    Ok(lock)
}

/// A dead daemon cannot unlink its own socket after SIGKILL. Only an
/// explicit refusal and an unchanged private socket identify a stale path.
async fn recover_socket(path: &Path, uid: u32) -> io::Result<()> {
    let old = match fs::symlink_metadata(path) {
        Ok(metadata) if recoverable_socket(&metadata, uid) => metadata,
        Ok(_) => return Err(io::ErrorKind::AlreadyExists.into()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    match tokio::time::timeout(
        Duration::from_millis(250),
        tokio::net::UnixStream::connect(path),
    )
    .await
    {
        Ok(Err(error)) if error.kind() == io::ErrorKind::ConnectionRefused => (),
        _ => return Err(io::ErrorKind::AddrInUse.into()),
    }
    let current = fs::symlink_metadata(path)?;
    if !recoverable_socket(&current, uid)
        || current.mode() != old.mode()
        || current.dev() != old.dev()
        || current.ino() != old.ino()
    {
        return Err(io::ErrorKind::AddrInUse.into());
    }
    fs::remove_file(path)
}

/// A bound socket whose inode is removed when this owner exits.
#[derive(Debug)]
pub struct BoundControl {
    listener: UnixListener,
    path: PathBuf,
    inode: u64,
    device: u64,
    _owner: fs::File,
}

impl BoundControl {
    pub async fn bind(path: &Path) -> io::Result<Self> {
        if path.file_name() != Some(OsStr::new(sockets::BRAIN)) {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        let dir = path
            .parent()
            .ok_or_else(|| io::Error::other("brain socket requires a parent directory"))?;
        let mut builder = fs::DirBuilder::new();
        builder.recursive(true).mode(0o700).create(dir)?;
        let uid = rustix::process::geteuid().as_raw();
        let metadata = fs::symlink_metadata(dir)?;
        if !metadata.is_dir() || metadata.uid() != uid {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "runtime directory is not owned by daemon UID",
            ));
        }
        if metadata.mode() & 0o7777 != 0o700 {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "runtime directory mode must be 0700",
            ));
        }
        let owner = lock_owner(dir, uid)?;
        recover_socket(path, uid).await?;
        let listener = UnixListener::bind(path)?;
        let metadata = fs::symlink_metadata(path)?;
        if !metadata.file_type().is_socket() || metadata.uid() != uid || metadata.nlink() != 1 {
            return Err(io::ErrorKind::PermissionDenied.into());
        }
        let bound = Self {
            listener,
            path: path.to_owned(),
            inode: metadata.ino(),
            device: metadata.dev(),
            _owner: owner,
        };
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
        Ok(bound)
    }

    pub async fn serve(&self, brain: Arc<Brain>) -> Result<(), BrainError> {
        let listener = &self.listener;
        let (failure, failed) = oneshot::channel();
        let incoming = connections(
            move || async move { listener.accept().await.map(|(stream, _)| stream) },
            failure,
        );
        let stop = brain.shutdown_token();
        let server = Server::builder()
            .add_service(pair::server(
                Arc::clone(&brain),
                self.path.with_file_name(sockets::AUDIO),
            ))
            .add_service(BrainControlServiceServer::new(Control(brain)))
            .serve_with_incoming_shutdown(incoming, stop.cancelled_owned());
        supervise(server, failed).await
    }
}

// Allow a short resource burst to clear without tearing down voice state.
// A sustained failure must still reach the service manager. Total 750 ms,
// inside the two-second graceful drain budget.
const ACCEPT_DELAYS_MS: [u64; 5] = [10, 30, 90, 220, 400];

fn transient_accept(error: &io::Error) -> bool {
    use rustix::io::Errno;
    matches!(
        error.kind(),
        io::ErrorKind::Interrupted | io::ErrorKind::ConnectionAborted
    ) || error.raw_os_error().is_some_and(|code| {
        [Errno::MFILE, Errno::NFILE, Errno::NOBUFS, Errno::NOMEM]
            .iter()
            .any(|resource| resource.raw_os_error() == code)
    })
}

fn connections<F>(
    mut accept: impl FnMut() -> F,
    failure: oneshot::Sender<io::Error>,
) -> impl tokio_stream::Stream<Item = io::Result<UnixStream>>
where
    F: Future<Output = io::Result<UnixStream>>,
{
    async_stream::stream! {
        let uid = rustix::process::geteuid().as_raw();
        let mut retries = 0;
        loop {
            match accept().await {
                Ok(stream) => {
                    retries = 0;
                    if stream.peer_cred().is_ok_and(|peer| peer.uid() == uid) {
                        yield Ok(stream);
                    } else {
                        tracing::warn!("rejected brain socket peer");
                    }
                }
                Err(error) if retries < ACCEPT_DELAYS_MS.len() && transient_accept(&error) => {
                    let delay = Duration::from_millis(ACCEPT_DELAYS_MS[retries]);
                    retries += 1;
                    tracing::debug!(%error, retries, "retrying brain socket accept");
                    tokio::time::sleep(delay).await;
                }
                Err(error) => {
                    let _ = failure.send(error);
                    break;
                }
            }
        }
    }
}

// Tonic 0.12 skips incoming errors, then treats EOF as graceful shutdown.
// Report listener failure separately even if clients are still draining.
async fn supervise(
    server: impl Future<Output = Result<(), tonic::transport::Error>>,
    mut failed: oneshot::Receiver<io::Error>,
) -> Result<(), BrainError> {
    tokio::select! {
        biased;
        result = server => {
            // The failure and normal EOF can happen in the same poll.
            if let Ok(error) = failed.try_recv() {
                return Err(error.into());
            }
            result?;
            Ok(())
        }
        Ok(error) = &mut failed => Err(error.into()),
    }
}

impl Drop for BoundControl {
    fn drop(&mut self) {
        if fs::symlink_metadata(&self.path).is_ok_and(|metadata| {
            metadata.file_type().is_socket()
                && metadata.ino() == self.inode
                && metadata.dev() == self.device
        }) {
            let _ = fs::remove_file(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::{pending, ready};
    use tokio_stream::StreamExt;

    #[tokio::test]
    async fn accept_retries_reset_after_a_connection_and_permanent_errors_survive_eof() {
        use io::ErrorKind::{ConnectionAborted, Interrupted, PermissionDenied};
        let (failure, failed) = oneshot::channel();
        // macOS may no longer return peer credentials after the other
        // end has closed. Exercise the same live peer as the real client.
        let mut peers = Vec::new();
        let mut calls = 0;
        let incoming = connections(
            || {
                calls += 1;
                ready(match calls {
                    1 | 4 => Err(Interrupted.into()),
                    2 | 5 | 6 => Err(ConnectionAborted.into()),
                    3 | 7 => UnixStream::pair().map(|(socket, peer)| {
                        peers.push(peer);
                        socket
                    }),
                    8 => Err(PermissionDenied.into()),
                    _ => panic!("retried a permanent error"),
                })
            },
            failure,
        );
        let mut delivered = 0;
        let server = async {
            tokio::pin!(incoming);
            while let Some(item) = incoming.next().await {
                assert!(item.is_ok());
                delivered += 1;
            }
            // Tonic can complete normally in the same poll as EOF.
            Ok(())
        };
        let Err(error) = supervise(server, failed).await else {
            panic!("lost the listener failure");
        };
        assert_eq!(delivered, 2);
        assert_eq!(calls, 8);
        assert_eq!(
            error.downcast_ref::<io::Error>().map(io::Error::kind),
            Some(PermissionDenied)
        );
    }

    #[tokio::test]
    async fn a_short_resource_burst_clears_before_the_service_is_restarted() {
        use rustix::io::Errno;
        let (failure, failed) = oneshot::channel();
        let mut errors = [Errno::MFILE, Errno::NFILE, Errno::NOBUFS, Errno::NOMEM].into_iter();
        // Keep this peer alive through admission. A failed admission
        // must terminate the test instead of synthesizing sockets forever.
        let (socket, _peer) = UnixStream::pair().unwrap();
        let mut socket = Some(socket);
        let incoming = connections(
            || {
                ready(match errors.next() {
                    Some(error) => Err(io::Error::from_raw_os_error(error.raw_os_error())),
                    None => Ok(socket.take().expect("healthy connection was not delivered")),
                })
            },
            failure,
        );
        let before = tokio::time::Instant::now();
        let server = async {
            tokio::pin!(incoming);
            assert!(
                incoming
                    .next()
                    .await
                    .is_some_and(|accepted| accepted.is_ok())
            );
            Ok(())
        };
        supervise(server, failed).await.unwrap();
        assert!(before.elapsed() >= Duration::from_millis(100));
    }

    #[tokio::test]
    async fn sustained_accept_failures_surface_even_if_connections_never_drain()
    -> Result<(), BrainError> {
        let (failure, failed) = oneshot::channel();
        let mut calls = 0;
        let incoming = connections(
            || {
                calls += 1;
                ready(Err(io::ErrorKind::ConnectionAborted.into()))
            },
            failure,
        );
        let server = async {
            tokio::pin!(incoming);
            assert!(incoming.next().await.is_none());
            pending().await
        };
        let Err(error) =
            tokio::time::timeout(Duration::from_secs(5), supervise(server, failed)).await?
        else {
            panic!("reported successful shutdown on repeated accept failures");
        };
        assert_eq!(calls, ACCEPT_DELAYS_MS.len() + 1);
        assert_eq!(
            error.downcast_ref::<io::Error>().map(io::Error::kind),
            Some(io::ErrorKind::ConnectionAborted)
        );
        Ok(())
    }

    #[tokio::test]
    async fn normal_shutdown_waits_for_drain_after_the_listener_is_dropped()
    -> Result<(), BrainError> {
        let (failure, failed) = oneshot::channel();
        let mut drained = false;
        let server = async {
            drop(failure);
            tokio::task::yield_now().await;
            drained = true;
            Ok(())
        };
        supervise(server, failed).await?;
        assert!(drained);
        Ok(())
    }
}
