use std::{
    error::Error,
    fs, io,
    os::unix::{fs::PermissionsExt, net::UnixDatagram},
    process::{Child, Command},
    time::{Duration, Instant},
};

use nexa_brain::control::BoundControl;
use nexa_proto::sockets;

struct Daemon(Child);

impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[tokio::test]
async fn control_socket_excludes_another_live_brain() -> Result<(), Box<dyn Error>> {
    use std::os::unix::fs::MetadataExt;
    let tmp = tempfile::tempdir_in("/tmp")?;
    let path = tmp.path().join("runtime").join(sockets::BRAIN);
    let first = BoundControl::bind(&path).await?;
    let before = fs::symlink_metadata(&path)?;
    assert!(BoundControl::bind(&path).await.is_err());
    let after = fs::symlink_metadata(&path)?;
    assert_eq!((before.dev(), before.ino()), (after.dev(), after.ino()));
    tokio::net::UnixStream::connect(&path).await?;
    drop(first);
    assert!(!path.try_exists()?);
    Ok(())
}

#[tokio::test]
async fn control_socket_preserves_a_live_legacy_listener_and_a_replacement()
-> Result<(), Box<dyn Error>> {
    use std::os::unix::{fs::MetadataExt, net::UnixListener};
    let tmp = tempfile::tempdir_in("/tmp")?;
    let runtime = tmp.path().join("r");
    let path = runtime.join(sockets::BRAIN);
    let first = BoundControl::bind(&path).await?;
    fs::rename(&path, runtime.join("moved.sock"))?;
    // Losing the name does not release a living owner's runtime lock.
    assert!(BoundControl::bind(&path).await.is_err());
    assert!(!path.try_exists()?);
    let replacement = UnixListener::bind(&path)?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    let inode = fs::symlink_metadata(&path)?.ino();
    drop(first);
    assert_eq!(fs::symlink_metadata(&path)?.ino(), inode);

    // This listener does not use the new lock. A successful probe still
    // excludes takeover even if the file metadata looks exactly right.
    assert!(BoundControl::bind(&path).await.is_err());
    assert_eq!(fs::symlink_metadata(&path)?.ino(), inode);
    tokio::net::UnixStream::connect(&path).await?;
    drop(replacement);
    let owner = BoundControl::bind(&path).await?;
    tokio::net::UnixStream::connect(&path).await?;
    drop(owner);
    assert!(!path.try_exists()?);
    Ok(())
}

#[tokio::test]
async fn control_socket_refuses_unrelated_paths_and_ambiguous_ownership()
-> Result<(), Box<dyn Error>> {
    use std::os::unix::{
        fs::{FileTypeExt, symlink},
        net::UnixListener,
    };
    let tmp = tempfile::tempdir_in("/tmp")?;
    let dir = tmp.path().join("r");
    let path = dir.join(sockets::BRAIN);
    drop(BoundControl::bind(&path).await?);
    let other = dir.join("other.sock");
    drop(UnixListener::bind(&other)?);
    fs::set_permissions(&other, fs::Permissions::from_mode(0o600))?;
    assert!(BoundControl::bind(&other).await.is_err());
    symlink(&other, &path)?;
    assert!(BoundControl::bind(&path).await.is_err());
    assert_eq!(fs::read_link(&path)?, other);
    assert!(fs::symlink_metadata(&other)?.file_type().is_socket());
    fs::remove_file(&path)?;
    fs::write(&path, b"other owner")?;
    assert!(BoundControl::bind(&path).await.is_err());
    assert_eq!(fs::read(&path)?, b"other owner");
    fs::remove_file(&path)?;
    fs::rename(&other, &path)?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o660))?;
    assert!(BoundControl::bind(&path).await.is_err());
    assert_eq!(
        fs::symlink_metadata(&path)?.permissions().mode() & 0o777,
        0o660
    );

    // Even a recoverable stale socket must stay put if its lock is suspect.
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    let lock = dir.join("brain.sock.lock");
    let unrelated = dir.join("unrelated");
    fs::rename(&lock, &unrelated)?;
    symlink(&unrelated, &lock)?;
    assert!(BoundControl::bind(&path).await.is_err());
    assert_eq!(fs::read_link(&lock)?, unrelated);
    fs::remove_file(&lock)?;
    fs::hard_link(&unrelated, &lock)?;
    assert!(BoundControl::bind(&path).await.is_err());
    assert!(fs::symlink_metadata(&path)?.file_type().is_socket());
    assert_eq!(fs::metadata(unrelated)?.len(), 0);
    Ok(())
}

#[tokio::test]
async fn control_socket_recovers_after_sigkill() -> Result<(), Box<dyn Error>> {
    use std::os::unix::{fs::FileTypeExt, process::ExitStatusExt};
    const CHILD: &str = "NEXA_TEST_SOCKET_HOLDER";
    if matches!(std::env::var(CHILD).as_deref(), Ok("1")) {
        // Run only the socket owner in a child test process. No daemon,
        // configuration, production runtime path or service is involved.
        let dir = tempfile::tempdir_in(".")?;
        let _owner = BoundControl::bind(&dir.path().join("r").join(sockets::BRAIN)).await?;
        fs::write(dir.path().join("ready"), [])?;
        tokio::time::sleep(Duration::from_secs(45)).await;
        return Err("test owner was not stopped".into());
    }
    let root = tempfile::tempdir_in("/tmp")?;
    let mut child = Daemon(
        Command::new(std::env::current_exe()?)
            .current_dir(root.path())
            .args(["--exact", "control_socket_recovers_after_sigkill"])
            .env(CHILD, "1")
            .spawn()?,
    );
    let path = tokio::time::timeout(Duration::from_secs(20), async {
        loop {
            if let Some(status) = child.0.try_wait()? {
                return Err(io::Error::other(format!(
                    "test owner exited early: {status}"
                )));
            }
            for entry in fs::read_dir(root.path())? {
                let dir = entry?.path();
                if dir.join("ready").try_exists()? {
                    return Ok(dir.join("r").join(sockets::BRAIN));
                }
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await??;
    // The second process cannot start while the owner is alive.
    assert!(BoundControl::bind(&path).await.is_err());
    tokio::net::UnixStream::connect(&path).await?;
    child.0.kill()?;
    assert_eq!(child.0.wait()?.signal(), Some(9));
    assert!(fs::symlink_metadata(&path)?.file_type().is_socket());
    let restarted = BoundControl::bind(&path).await?;
    assert_eq!(
        fs::symlink_metadata(&path)?.permissions().mode() & 0o777,
        0o600
    );
    tokio::net::UnixStream::connect(&path).await?;
    drop(restarted);
    assert!(!path.try_exists()?);
    Ok(())
}

fn wait_for_notification(
    receiver: &UnixDatagram,
    daemon: &mut Daemon,
    expected: &str,
    deadline: Instant,
) -> io::Result<()> {
    let mut buffer = [0; 128];
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!("timed out waiting for {expected}"),
            ));
        }
        receiver.set_read_timeout(Some(remaining.min(Duration::from_millis(250))))?;
        match receiver.recv(&mut buffer) {
            Ok(len) if &buffer[..len] == expected.as_bytes() => return Ok(()),
            Ok(_) => {}
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::WouldBlock
                        | io::ErrorKind::TimedOut
                        | io::ErrorKind::Interrupted
                ) =>
            {
                if let Some(status) = daemon.0.try_wait()? {
                    return Err(io::Error::other(format!(
                        "daemon exited with {status} before {expected}"
                    )));
                }
            }
            Err(error) => return Err(io::Error::other(format!("waiting for {expected}: {error}"))),
        }
    }
}

#[test]
fn readiness_watchdog_sigterm_and_socket_cleanup() -> Result<(), Box<dyn Error>> {
    let tmp = tempfile::tempdir_in("/tmp")?;
    let config = tmp.path().join("config");
    fs::create_dir(&config)?;
    let runtime = tmp.path().join("r");
    let secrets = tmp.path().join("secrets");
    let data = tmp.path().join("data");
    let toml = include_str!("../../../config/nexa/nexa.toml")
        .replace("/var/lib/nexa", &data.to_string_lossy())
        .replace(
            "/run/user/nexa/nexa",
            &tmp.path().join("unused").to_string_lossy(),
        )
        .replace("/etc/nexa/secrets", &secrets.to_string_lossy());
    fs::write(config.join("nexa.toml"), toml)?;
    fs::write(
        config.join("rooms.toml"),
        include_str!("../../../config/nexa/rooms.example.toml"),
    )?;

    let path = tmp.path().join("notify");
    let receiver = UnixDatagram::bind(&path)?;
    let startup_deadline = Instant::now() + Duration::from_secs(45);
    let mut daemon = Daemon(
        Command::new(env!("CARGO_BIN_EXE_nexa-brain"))
            .env("RUNTIME_DIRECTORY", &runtime)
            .env("XDG_RUNTIME_DIR", tmp.path().join("unused-xdg"))
            .args(["--standalone-test", "--config"])
            .arg(&config)
            .env("NOTIFY_SOCKET", &path)
            .env("WATCHDOG_USEC", "100000")
            .env_remove("WATCHDOG_PID")
            .env_remove("HOME_ASSISTANT_TOKEN")
            .spawn()?,
    );

    wait_for_notification(&receiver, &mut daemon, "READY=1", startup_deadline)?;
    let brain = runtime.join("brain.sock");
    assert_eq!(fs::metadata(&brain)?.permissions().mode() & 0o777, 0o600);
    assert_eq!(fs::metadata(&runtime)?.permissions().mode() & 0o777, 0o700);
    wait_for_notification(
        &receiver,
        &mut daemon,
        "WATCHDOG=1",
        Instant::now() + Duration::from_secs(8),
    )?;
    let started = Instant::now();
    let pid = rustix::process::Pid::from_raw(i32::try_from(daemon.0.id())?)
        .ok_or("invalid daemon PID")?;
    rustix::process::kill_process(pid, rustix::process::Signal::TERM)?;
    wait_for_notification(
        &receiver,
        &mut daemon,
        "STOPPING=1",
        started + Duration::from_secs(3),
    )?;
    loop {
        if let Some(status) = daemon.0.try_wait()? {
            assert!(status.success(), "{status}");
            break;
        }
        if started.elapsed() >= Duration::from_secs(3) {
            return Err(io::Error::other("daemon shutdown exceeded three seconds").into());
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(started.elapsed() < Duration::from_secs(3));
    assert!(!brain.exists());
    assert!(data.join("household/household.db").is_file());
    Ok(())
}
