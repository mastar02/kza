use super::*;
use nexa_proto::sockets;
use rustix::fs::{FlockOperation, OFlags, flock};
use std::{ffi::OsStr, os::unix::fs::OpenOptionsExt};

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
        let incoming = async_stream::stream! {
            let uid = rustix::process::geteuid().as_raw();
            loop {
                match listener.accept().await {
                    Ok((stream, _)) if stream.peer_cred().is_ok_and(|peer| peer.uid() == uid) => yield Ok(stream),
                    Ok(_) => tracing::warn!("rejected brain socket peer"),
                    Err(error) => { yield Err(error); break; }
                }
            }
        };
        let stop = brain.shutdown_token();
        Server::builder()
            .add_service(BrainControlServiceServer::new(Control(brain)))
            .serve_with_incoming_shutdown(incoming, stop.cancelled_owned())
            .await?;
        Ok(())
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
