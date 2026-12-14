//! Opt-in comparison of commands on KZA. No replay reaches the turn router,
//! household worker, LLM, audio player, event stream or Home Assistant.
mod vault;

use std::{
    fmt, io,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard},
    time::Duration,
};

use nexa_proto::v1::{
    AudioUtterance, CommandReviewStatus, SetCommandReviewRequest, SttMode, TranscribeRequest,
    UtteranceKind,
};
use ring::{
    digest::{SHA256, digest},
    rand::{SecureRandom, SystemRandom},
};
use tokio::{
    sync::{Mutex as AsyncMutex, Notify},
    time::Instant,
};
use tonic::Status;

use self::vault::{Trial, Vault};
use crate::{Brain, BrainClock, unsigned};

const IDLE: Duration = Duration::from_secs(5);
const MIN_GAP: Duration = Duration::from_secs(1);
const MAX_PCM_BYTES: usize = 16_000 * 4 * 7;
const ACTIVE_RPC: Duration = Duration::from_secs(2);

struct State {
    generation: String,
    window: Option<Vault>,
    persistence_failed: bool,
    last_live: Instant,
}

pub(crate) struct Review {
    marker: PathBuf,
    scope: Vec<String>,
    state: Mutex<State>,
    transition: AsyncMutex<()>,
    change: Notify,
}

// Never derive Debug on anything containing a key, ciphertext or speech.
impl fmt::Debug for Review {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Review").finish_non_exhaustive()
    }
}

fn revision() -> Option<String> {
    let mut bytes = [0_u8; 16];
    SystemRandom::new().fill(&mut bytes).ok()?;
    Some(u128::from_le_bytes(bytes).to_string())
}

// The only persistent value is a consent marker scoped to the configured
// rooms. Adding or removing a room requires a new explicit confirmation.
fn consent(scope: &[String]) -> String {
    let mut key = Vec::new();
    for id in scope {
        key.extend_from_slice(&(id.len() as u64).to_be_bytes());
        key.extend_from_slice(id.as_bytes());
    }
    format!("nexa.command-review.v1.{:?}", digest(&SHA256, &key))
}

fn persisted(path: &Path, scope: &[String]) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let meta = match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(false),
        result => result?,
    };
    let parent = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
    if !meta.is_file()
        || meta.mode() & 0o077 != 0
        || meta.uid() != std::fs::metadata(parent)?.uid()
        || meta.len() > 256
        || std::fs::read_to_string(path)? != consent(scope)
    {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(true)
}

fn persist(path: &Path, content: Option<&str>, generation: &str) -> io::Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let parent = std::fs::File::open(path.parent().ok_or(io::ErrorKind::InvalidInput)?)?;
    if let Some(text) = content {
        let tmp = path.with_extension(generation);
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&tmp)?;
        if let Err(error) = file
            .write_all(text.as_bytes())
            .and_then(|()| file.sync_all())
            .and_then(|()| std::fs::rename(&tmp, path))
        {
            let _ = std::fs::remove_file(&tmp);
            return Err(error);
        }
        if let Err(error) = parent.sync_all() {
            let _ = std::fs::remove_file(path);
            return Err(error);
        }
    } else {
        match std::fs::remove_file(path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => (),
            result => result?,
        }
        parent.sync_all()?;
    }
    Ok(())
}

impl Review {
    pub(crate) async fn open(marker: PathBuf, mut scope: Vec<String>, now: u64) -> Arc<Self> {
        scope.sort_unstable();
        let saved = tokio::task::spawn_blocking({
            let marker = marker.clone();
            let scope = scope.clone();
            move || persisted(&marker, &scope)
        })
        .await
        .ok()
        .and_then(Result::ok);
        let generation = revision().unwrap_or_default();
        let window = if saved == Some(true) && !generation.is_empty() && !scope.is_empty() {
            Vault::new(now)
        } else {
            None
        };
        let persistence_failed = saved.is_none() || saved == Some(true) && window.is_none();
        if persistence_failed {
            tracing::warn!(
                "command review paused: cannot verify consent or start encrypted session"
            );
        }
        Arc::new(Self {
            marker,
            scope,
            state: Mutex::new(State {
                generation,
                window,
                persistence_failed,
                last_live: Instant::now(),
            }),
            transition: AsyncMutex::new(()),
            change: Notify::new(),
        })
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|poison| {
            let mut state = poison.into_inner();
            state.window = None;
            state.persistence_failed = true;
            state
        })
    }

    fn snapshot(&self, now: u64) -> CommandReviewStatus {
        let mut state = self.lock();
        let mut result = CommandReviewStatus {
            enabled: state.window.is_some(),
            revision: state.generation.clone(),
            capacity: vault::LIMIT as u32,
            max_hours: vault::MAX_HOURS,
            rooms: self.scope.len() as u32,
            persistence_failed: state.persistence_failed,
            ..Default::default()
        };
        if let Some(window) = state.window.as_mut() {
            window.purge(now);
            window.summarize(&mut result);
        }
        result
    }

    pub(crate) async fn status(&self, now: u64) -> CommandReviewStatus {
        let _gate = self.transition.lock().await;
        self.snapshot(now)
    }

    pub(crate) async fn configure(
        self: &Arc<Self>,
        req: SetCommandReviewRequest,
        clock: Arc<dyn BrainClock>,
    ) -> Result<CommandReviewStatus, Status> {
        let enabled = req
            .enabled
            .ok_or_else(|| Status::invalid_argument("missing review state"))?;
        if enabled && (!req.consent_confirmed || self.scope.is_empty()) {
            return Err(Status::failed_precondition("all occupants must consent"));
        }
        // Finish the transition even on a disconnected dashboard. Pausing is
        // unconditional. Resuming requires the exact current revision.
        let this = Arc::clone(self);
        tokio::spawn(async move {
            let _gate = this.transition.lock().await;
            let current = this.snapshot(unsigned(clock.now()));
            if enabled && (current.revision.is_empty() || req.expected_revision != current.revision)
            {
                return Err(Status::aborted("review control changed"));
            }
            if enabled && current.enabled {
                return Ok(current);
            }
            let generation = revision().unwrap_or_default();
            let mut pending = if enabled {
                if generation.is_empty() {
                    return Err(Status::unavailable("session nonce unavailable"));
                }
                Some(Vault::new(0).ok_or_else(|| Status::unavailable("encryption unavailable"))?)
            } else {
                None
            };
            {
                let mut state = this.lock();
                state.generation = generation.clone();
                state.window = None;
            }
            this.change.notify_one();
            let path = this.marker.clone();
            let content = enabled.then(|| consent(&this.scope));
            let written = tokio::task::spawn_blocking(move || {
                persist(&path, content.as_deref(), &generation)
            })
            .await;
            let now = unsigned(clock.now());
            {
                let mut state = this.lock();
                state.persistence_failed = !matches!(written, Ok(Ok(())));
                if state.persistence_failed {
                    tracing::error!(
                        enabled,
                        "command review paused: cannot persist consent change"
                    );
                } else {
                    if let Some(w) = pending.as_mut() {
                        w.since_ms = now;
                    }
                    state.window = pending;
                }
            }
            this.change.notify_one();
            Ok(this.snapshot(now))
        })
        .await
        .map_err(|_| Status::internal("review transition failed"))?
    }

    pub(crate) fn forget(&self, turn: &str) {
        if let Some(w) = self.lock().window.as_mut() {
            w.forget(turn);
            self.change.notify_one();
        }
    }

    pub(super) fn activity(&self) {
        self.lock().last_live = Instant::now();
        self.change.notify_one();
    }

    fn in_scope(&self, u: &AudioUtterance, now: u64) -> bool {
        u.kind() == UtteranceKind::Command
            && u.sample_rate == 16_000
            && !u.pcm_f32le.is_empty()
            && u.pcm_f32le.len() <= MAX_PCM_BYTES
            && u.pcm_f32le.len().is_multiple_of(4)
            && self.scope.contains(&u.room_id)
            && matches!(now.checked_sub(u.captured_at_unix_ms), Some(0..10_000))
    }

    // The wake can already be nearly 10 s old. Allow up to another 10 s
    // for the prefix, delivery and queues, within the vault's 60 s reserve.
    fn audio_start(u: &AudioUtterance, now: u64) -> Option<u64> {
        let start = u.audio_start_bound_unix_ms;
        (start > 0
            && start <= u.captured_at_unix_ms
            && matches!(now.checked_sub(start), Some(0..20_000)))
        .then_some(start)
    }

    /// A live, unresolved status question is processed transiently. It is
    /// never added to the comparison window or treated as training truth.
    pub(super) fn reread(
        &self,
        u: &AudioUtterance,
        language: &str,
        now: u64,
    ) -> Option<(TranscribeRequest, nexa_llm::CancellationToken, u32)> {
        let mut state = self.lock();
        let window = state.window.as_mut()?;
        if !self.in_scope(u, now)
            || window.since_ms == 0
            || Self::audio_start(u, now)? <= window.since_ms
        {
            return None;
        }
        window.purge(now);
        let mut status = CommandReviewStatus::default();
        window.summarize(&mut status);
        let padding = status.preferred_padding_ms;
        let mut bytes = vec![0; padding as usize * 64];
        bytes.extend_from_slice(&u.pcm_f32le);
        Some((request(bytes, language), window.closed.clone(), padding))
    }

    pub(super) fn retain(&self, u: &AudioUtterance, text: &str, now: u64) {
        let mut state = self.lock();
        let Some(window) = state.window.as_mut() else {
            return;
        };
        if !self.in_scope(u, now) {
            return;
        }
        let Some(start) = Self::audio_start(u, now).filter(|_| window.since_ms != 0) else {
            window.skipped_unverified = window.skipped_unverified.saturating_add(1);
            return;
        };
        if start <= window.since_ms {
            window.skipped_boundary = window.skipped_boundary.saturating_add(1);
            return;
        }
        window.purge(now);
        if window
            .save(&u.utterance_id, &u.pcm_f32le, text, now)
            .is_none()
        {
            tracing::warn!("skipped command review sample: encryption unavailable");
        }
        self.change.notify_one();
    }
}

fn request(pcm_f32le: Vec<u8>, language: &str) -> TranscribeRequest {
    TranscribeRequest {
        pcm_f32le,
        sample_rate: 16_000,
        language: language.to_owned(),
        mode: SttMode::Command.into(),
        beam_size: crate::COMMAND_STT_BEAM_SIZE,
        initial_prompt: crate::COMMAND_STT_INITIAL_PROMPT.to_owned(),
        hotwords: crate::COMMAND_STT_HOTWORDS.to_owned(),
    }
}

impl Review {
    fn schedule(
        &self,
        now: u64,
        language: &str,
        occupied: bool,
        after: Instant,
    ) -> (Duration, Option<(String, Trial)>) {
        let mut state = self.lock();
        let generation = state.generation.clone();
        let ready = (state.last_live + IDLE).max(after);
        let Some(window) = state.window.as_mut() else {
            return (Duration::from_secs(86_400), None);
        };
        window.purge(now);
        let Some(expiry) = window.next_expiry() else {
            return (Duration::from_secs(86_400), None);
        };
        // Recheck the wall-clock ceiling after suspend as well as monotonic time.
        let wait = expiry
            .saturating_duration_since(Instant::now())
            .min(Duration::from_secs(15));
        if occupied {
            return (wait.min(MIN_GAP), None);
        }
        if ready > Instant::now() {
            return (
                wait.min(ready.saturating_duration_since(Instant::now())),
                None,
            );
        }
        if wait <= ACTIVE_RPC {
            return (wait, None);
        }
        (wait, window.next(language).map(|job| (generation, job)))
    }

    fn score(&self, generation: &str, id: u64, profile: usize, matched: bool, now: u64) {
        let mut state = self.lock();
        if generation == state.generation
            && let Some(window) = state.window.as_mut()
        {
            window.purge(now);
            window.score(id, profile, matched);
        }
    }
}

impl Brain {
    /// Single low-priority consumer, woken by real commands and consent changes.
    /// There is no public method for fetching audio or starting playback.
    pub(crate) async fn run_command_review(&self) {
        let mut after = Instant::now();
        loop {
            let changed = self.review.change.notified();
            let busy = self.active.pending_admissions()
                || self.review.scope.iter().any(|room| self.active.busy(room));
            let (wait, trial) =
                self.review
                    .schedule(self.now(), &self.config.core.nlu.language, busy, after);
            let Some((generation, job)) = trial else {
                tokio::select! {
                    biased;
                    _ = self.shutdown.cancelled() => break,
                    _ = changed => continue,
                    _ = tokio::time::sleep(wait) => continue,
                }
            };
            let Trial {
                id,
                profile,
                expected,
                input,
            } = job;
            after = Instant::now() + MIN_GAP;
            let result = tokio::select! {
                biased;
                _ = self.shutdown.cancelled()=>break,
                _ = changed => {
                    let mut state=self.review.lock();
                    if state.generation==generation && let Some(w)=state.window.as_mut() {
                        w.interrupted(id,profile);
                    }
                    continue;
                }
                result = tokio::time::timeout(ACTIVE_RPC,self.ml.transcribe(input))=>result,
            };
            if let Ok(Ok(response)) = result
                && valid_comparison(&response)
            {
                let matched = vault::fingerprint(&response.text) == expected;
                self.review
                    .score(&generation, id, profile, matched, self.now());
            }
        }
    }
}

fn valid_comparison(response: &nexa_proto::v1::TranscribeResponse) -> bool {
    response.text.len() <= 4096
        && response.avg_logprob.is_finite()
        && response.no_speech_prob.is_finite()
        && response.compression_ratio.is_finite()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use nexa_household::Clock;
    use std::os::unix::fs::{PermissionsExt, symlink};
    #[derive(Debug)]
    struct TestClock;
    impl Clock for TestClock {
        fn now(&self) -> i64 {
            10_000
        }
        fn monotonic(&self) -> Duration {
            Duration::from_secs(10)
        }
    }
    fn request_state(on: bool, last: &str) -> SetCommandReviewRequest {
        SetCommandReviewRequest {
            enabled: Some(on),
            consent_confirmed: on,
            expected_revision: last.into(),
            ..Default::default()
        }
    }
    fn command() -> AudioUtterance {
        AudioUtterance {
            room_id: "living".into(),
            kind: UtteranceKind::Command.into(),
            captured_at_unix_ms: 12_000,
            audio_start_bound_unix_ms: 10_320,
            sample_rate: 16_000,
            pcm_f32le: 0.08_f32.to_le_bytes().repeat(1280),
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn consent_is_scoped_pause_is_durable_and_no_audio_or_key_survives_restart() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("consent");
        let rooms = vec!["living".to_owned(), "hall".to_owned()];
        let r = Review::open(marker.clone(), rooms.clone(), 10_000).await;
        let clock: Arc<dyn BrainClock> = Arc::new(TestClock);
        let initial = r.status(10_000).await;
        assert!(!initial.enabled);
        let mut state = request_state(true, &initial.revision);
        state.consent_confirmed = false;
        assert!(r.configure(state, clock.clone()).await.is_err());
        assert!(!marker.exists());
        let active = r
            .configure(request_state(true, &initial.revision), clock.clone())
            .await
            .unwrap();
        assert!(active.enabled && !active.persistence_failed);
        assert_eq!(
            std::fs::metadata(&marker).unwrap().permissions().mode() & 0o777,
            0o600
        );
        let marker_data = std::fs::read(&marker).unwrap();
        let u = command();
        for invalid in [
            AudioUtterance {
                audio_start_bound_unix_ms: 0,
                ..u.clone()
            },
            AudioUtterance {
                audio_start_bound_unix_ms: 9_999,
                ..u.clone()
            },
            AudioUtterance {
                audio_start_bound_unix_ms: 10_000,
                ..u.clone()
            },
            AudioUtterance {
                audio_start_bound_unix_ms: 12_001,
                ..u.clone()
            },
            AudioUtterance {
                room_id: "guest".into(),
                ..u.clone()
            },
            AudioUtterance {
                kind: UtteranceKind::Ambient.into(),
                ..u.clone()
            },
            AudioUtterance {
                kind: UtteranceKind::RecoveredCommand.into(),
                ..u.clone()
            },
            AudioUtterance {
                kind: UtteranceKind::FollowUp.into(),
                ..u.clone()
            },
            AudioUtterance {
                pcm_f32le: vec![0; MAX_PCM_BYTES + 4],
                ..u.clone()
            },
        ] {
            assert!(r.reread(&invalid, "es", 12_000).is_none());
            r.retain(&invalid, "ignored", 12_000);
        }
        let skipped = r.status(12_000).await;
        assert_eq!(skipped.retained, 0);
        assert_eq!(
            (skipped.skipped_unverified, skipped.skipped_boundary),
            (2, 2)
        );
        assert!(r.reread(&u, "es", 12_000).is_some());
        r.retain(&u, "Nexa, apagá la luz", 12_000);
        assert_eq!(r.status(12_000).await.retained, 1);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
        assert_eq!(marker_data, std::fs::read(&marker).unwrap());
        drop(r);
        let other = Review::open(marker.clone(), vec!["hall".into()], 12_000).await;
        assert!(!other.status(12_000).await.enabled);
        let r = Review::open(marker.clone(), rooms.clone(), 12_000).await;
        let reopened = r.status(12_000).await;
        assert!(reopened.enabled);
        assert_eq!(reopened.retained, 0);
        assert_eq!(
            (reopened.skipped_unverified, reopened.skipped_boundary),
            (0, 0)
        );
        assert_ne!(reopened.revision, active.revision);
        r.retain(
            &AudioUtterance {
                captured_at_unix_ms: 14_000,
                audio_start_bound_unix_ms: 12_001,
                ..u.clone()
            },
            "Nexa luz",
            14_000,
        );
        assert_eq!(r.status(14_000).await.retained, 1);
        // Replaying an old envelope across the new consent boundary is ineligible.
        r.retain(&u, "ignored", 14_000);
        assert_eq!(r.status(14_000).await.skipped_boundary, 1);
        let paused = r
            .configure(request_state(false, ""), clock.clone())
            .await
            .unwrap();
        assert!(!paused.enabled && !paused.persistence_failed && paused.retained == 0);
        assert_eq!((paused.skipped_unverified, paused.skipped_boundary), (0, 0));
        assert!(!marker.exists());
        assert!(
            r.configure(request_state(true, &reopened.revision), clock)
                .await
                .is_err()
        );
        assert!(
            !Review::open(marker, rooms, 14_000)
                .await
                .status(14_000)
                .await
                .enabled
        );
    }

    #[test]
    fn the_oldest_sample_has_a_separate_deadline_from_the_wake() {
        let u = AudioUtterance {
            captured_at_unix_ms: 30_000,
            audio_start_bound_unix_ms: 16_000,
            ..command()
        };
        assert_eq!(Review::audio_start(&u, 35_999), Some(16_000));
        assert_eq!(Review::audio_start(&u, 36_000), None);
    }

    #[test]
    fn comparisons_ignore_nonfinite_recognition_scores() {
        use nexa_proto::v1::TranscribeResponse;
        let ok = TranscribeResponse {
            text: "synthetic".into(),
            avg_logprob: -0.1,
            compression_ratio: 1.0,
            no_speech_prob: 0.01,
            ..Default::default()
        };
        assert!(valid_comparison(&ok));
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!valid_comparison(&TranscribeResponse {
                avg_logprob: bad,
                ..ok.clone()
            }));
            assert!(!valid_comparison(&TranscribeResponse {
                compression_ratio: bad,
                ..ok.clone()
            }));
            assert!(!valid_comparison(&TranscribeResponse {
                no_speech_prob: bad,
                ..ok.clone()
            }));
        }
    }

    #[tokio::test]
    async fn damaged_marker_and_durable_write_failure_never_enable_collection() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("policy");
        let target = dir.path().join("other");
        std::fs::write(&target, "other").unwrap();
        symlink(&target, &path).unwrap();
        let r = Review::open(path.clone(), vec!["living".to_owned()], 10_000).await;
        let status = r.status(10_000).await;
        assert!(!status.enabled && status.persistence_failed);
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        let result = r
            .configure(request_state(true, &status.revision), Arc::new(TestClock))
            .await
            .unwrap();
        assert!(result.persistence_failed && !result.enabled);
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "other");
    }
}
