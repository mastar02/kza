//! A bounded, volatile veto over VAD already computed by the room pipeline.
//! No PCM, speaker features, text or new capture. Readers cannot open a window.
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use nexa_proto::v1::{CaptureControlStatus, CommandTailState as State, WaitForCommandTailRequest};
use tokio::sync::watch;
use tokio::time::{Instant, sleep_until};
use uuid::Uuid;

use crate::capture_seal::running_epoch;

#[cfg(test)]
pub(crate) mod probe_tails;

pub(crate) const FRAMES: u8 = 24;
const PENDING: Duration = Duration::from_millis(2500);
const RETAIN: Duration = Duration::from_secs(8);
const PER_ROOM: usize = 32;

#[derive(Clone, Copy, Debug)]
struct Decision {
    state: State,
    expires: Instant,
}

#[derive(Debug)]
struct Observation {
    id: Uuid,
    rejected: bool,
    deadline: Instant,
    frames: u8,
    voiced: bool,
    digital_blank: bool,
    // Exactly one sender. Removing the entry also cancels its pending readers.
    done: watch::Sender<Option<Decision>>,
    #[cfg(test)]
    pending: probe_tails::Ticket,
}

impl Observation {
    fn observe(&mut self, now: Instant, voiced: Option<bool>, digital_blank: bool) -> bool {
        if now >= self.deadline {
            return false;
        }
        if self.done.borrow().is_some() {
            return true;
        }
        let Some(voiced) = voiced else {
            return false;
        };
        self.frames += 1;
        // Even one 80 ms block of exact digital zeros can hide the start
        // of speech or split a pair. A later clear pair can still veto.
        self.digital_blank |= digital_blank;
        let state = if voiced && self.voiced {
            State::Continued
        } else if self.frames < FRAMES {
            self.voiced = voiced;
            return true;
        } else if voiced || self.digital_blank {
            // An onset in the last frame cannot be classified as quiet.
            return false;
        } else {
            State::Quiet
        };
        self.deadline = now + RETAIN;
        self.done.send_replace(Some(Decision {
            state,
            expires: self.deadline,
        }));
        #[cfg(test)]
        self.pending.finish();
        true
    }
}

#[derive(Debug)]
struct Room {
    owner: Arc<()>,
    epoch: u64,
    // Boundary context for a veto, never a counted frame of a new window.
    last_voiced: bool,
    closed: watch::Receiver<bool>,
    shutdown: watch::Receiver<bool>,
    entries: Vec<Observation>,
    #[cfg(test)]
    activity: probe_tails::Owner,
}

#[derive(Debug, Default)]
pub(crate) struct CommandTails(Mutex<HashMap<String, Room>>);

#[derive(Debug)]
pub(crate) struct Monitor<'a> {
    registry: &'a CommandTails,
    room: String,
    owner: Arc<()>,
}

struct Reader {
    deadline: Instant,
    done: watch::Receiver<Option<Decision>>,
    closed: watch::Receiver<bool>,
    shutdown: watch::Receiver<bool>,
}

impl CommandTails {
    /// The epoch can survive a device reopen. Only the current room instance
    /// may advance its windows, even if a previous worker is still unwinding.
    pub(crate) fn open(
        &self,
        room: &str,
        epoch: u64,
        closed: watch::Receiver<bool>,
        shutdown: watch::Receiver<bool>,
    ) -> Monitor<'_> {
        let owner = Arc::new(());
        if let Ok(mut rooms) = self.0.lock() {
            rooms.insert(
                room.to_owned(),
                Room {
                    owner: owner.clone(),
                    epoch,
                    last_voiced: false,
                    closed,
                    shutdown,
                    entries: Vec::new(),
                    #[cfg(test)]
                    activity: probe_tails::Owner::default(),
                },
            );
        }
        Monitor {
            registry: self,
            room: room.to_owned(),
            owner,
        }
    }

    /// Mark only an exact, still pending observation. This never changes
    /// the tail verdict and has no effect on an already completed tail.
    /// The result counts a new mark locally, never a release or an RPC reply.
    pub(crate) fn rejected_wake(
        &self,
        request: &nexa_proto::v1::ReleaseRejectedWakeRequest,
        capture: &watch::Receiver<CaptureControlStatus>,
    ) -> bool {
        let Ok(id) = Uuid::try_parse(&request.utterance_id) else {
            return false;
        };
        if id.is_nil() || id.to_string() != request.utterance_id {
            return false;
        }
        let Ok(mut rooms) = self.0.lock() else {
            return false;
        };
        let Some(room) = rooms.get_mut(&request.room_id) else {
            return false;
        };
        if room.epoch != request.capture_epoch
            || running_epoch(&capture.borrow()) != Some(room.epoch)
            || capture.has_changed().is_err()
            || *room.closed.borrow()
            || *room.shutdown.borrow()
            || room.closed.has_changed().is_err()
            || room.shutdown.has_changed().is_err()
        {
            return false;
        }
        if let Some(entry) = room.entries.iter_mut().find(|entry| entry.id == id)
            && !entry.rejected
            && entry.done.borrow().is_none()
            && Instant::now() < entry.deadline
        {
            entry.rejected = true;
            return true;
        }
        false
    }

    fn find(&self, request: &WaitForCommandTailRequest) -> Option<Reader> {
        let id = Uuid::try_parse(&request.utterance_id).ok()?;
        if id.to_string() != request.utterance_id {
            return None;
        }
        let mut rooms = self.0.lock().ok()?;
        let room = rooms.get_mut(&request.room_id)?;
        if request.capture_epoch != room.epoch {
            return None;
        }
        let now = Instant::now();
        room.entries.retain(|entry| now < entry.deadline);
        let entry = room.entries.iter().find(|entry| entry.id == id)?;
        Some(Reader {
            deadline: entry.deadline,
            done: entry.done.subscribe(),
            closed: room.closed.clone(),
            shutdown: room.shutdown.clone(),
        })
    }

    pub(crate) async fn wait(
        &self,
        request: &WaitForCommandTailRequest,
        mut capture: watch::Receiver<CaptureControlStatus>,
    ) -> State {
        let limit = Instant::now() + PENDING;
        let Some(mut reader) = self.find(request) else {
            return State::Unspecified;
        };
        let epoch = Some(request.capture_epoch);
        let deadline = limit.min(reader.deadline);
        let result = tokio::select! {
            biased;
            _ = capture.wait_for(|s| running_epoch(s) != epoch) => None,
            _ = reader.closed.wait_for(|closed| *closed) => None,
            _ = reader.shutdown.wait_for(|stopping| *stopping) => None,
            _ = sleep_until(deadline) => None,
            result = reader.done.wait_for(Option::is_some) => result.ok().and_then(|r| *r),
        };
        let Some(result) = result else {
            return State::Unspecified;
        };
        // wait_for can still return the final value of a closed watch.
        // A gap, replacement, seal or shutdown must win even in that race.
        let now = Instant::now();
        if now >= deadline
            || now >= result.expires
            || running_epoch(&capture.borrow()) != epoch
            || *reader.closed.borrow()
            || *reader.shutdown.borrow()
            || capture.has_changed().is_err()
            || reader.closed.has_changed().is_err()
            || reader.shutdown.has_changed().is_err()
            || reader.done.has_changed().is_err()
        {
            return State::Unspecified;
        }
        result.state
    }
}

impl Monitor<'_> {
    fn update(&self, apply: impl FnOnce(&mut Room)) {
        if let Ok(mut rooms) = self.registry.0.lock()
            && let Some(room) = rooms.get_mut(&self.room)
            && Arc::ptr_eq(&room.owner, &self.owner)
        {
            apply(room);
        }
    }

    pub(crate) fn begin(&self, id: Uuid) {
        self.update(|room| {
            let entries = &mut room.entries;
            let now = Instant::now();
            entries.retain(|entry| now < entry.deadline);
            if entries.len() < PER_ROOM && !entries.iter().any(|entry| entry.id == id) {
                entries.push(Observation {
                    id,
                    rejected: false,
                    deadline: now + PENDING,
                    frames: 0,
                    // The closing frame and the first subsequent frame can
                    // straddle a word. Only two adjacent positives can veto.
                    // Quiet still requires all 24 subsequent observations.
                    voiced: room.last_voiced,
                    digital_blank: false,
                    done: watch::Sender::default(),
                    #[cfg(test)]
                    pending: room.activity.admit(now + PENDING),
                });
            }
        });
    }

    /// Called once per complete input frame, before routing or begin().
    /// A masked echo cannot prove that no one was speaking.
    pub(crate) fn frame(&self, vad: f32, rms: f32, masked: bool) {
        self.frame_with_parent(vad, rms, masked, None);
    }

    /// Return true once, on the frame that *first* proves a rejected
    /// parent's tail quiet. No release is queued for a future frame.
    pub(crate) fn frame_with_parent(
        &self,
        vad: f32,
        rms: f32,
        masked: bool,
        parent: Option<Uuid>,
    ) -> bool {
        let voiced = (!masked && (0.0..=1.0).contains(&vad) && rms.is_finite() && rms >= 0.0)
            .then_some(vad >= 0.35 && rms >= 0.002);
        let mut release = false;
        self.update(|room| {
            let now = Instant::now();
            room.last_voiced = voiced == Some(true);
            room.entries.retain_mut(|entry| {
                let pending =
                    entry.rejected && parent == Some(entry.id) && entry.done.borrow().is_none();
                let retain = entry.observe(now, voiced, rms == 0.0);
                if pending
                    && retain
                    && entry.done.borrow().is_some_and(|d| d.state == State::Quiet)
                    && !*room.closed.borrow()
                    && !*room.shutdown.borrow()
                    && room.closed.has_changed().is_ok()
                    && room.shutdown.has_changed().is_ok()
                {
                    release = true;
                }
                retain
            });
        });
        release
    }

    pub(crate) fn gap(&self) {
        self.update(|room| {
            room.last_voiced = false;
            #[cfg(test)]
            room.activity.invalidate();
            room.entries.clear();
        });
    }

    /// Inspect an existing terminal verdict without waiting on the capture thread.
    #[cfg(feature = "voice-lab")]
    pub(crate) fn lab_quiet(&self, id: Uuid) -> bool {
        let mut quiet = false;
        self.update(|room| {
            quiet = room.entries.iter().any(|entry| {
                entry.id == id
                    && entry
                        .done
                        .borrow()
                        .is_some_and(|d| d.state == State::Quiet && Instant::now() < d.expires)
            });
        });
        quiet
    }
}

impl Drop for Monitor<'_> {
    fn drop(&mut self) {
        if let Ok(mut rooms) = self.registry.0.lock()
            && rooms
                .get(&self.room)
                .is_some_and(|room| Arc::ptr_eq(&room.owner, &self.owner))
        {
            rooms.remove(&self.room);
        }
    }
}

#[cfg(test)]
mod tests {
    mod pending;
    mod rejected;

    use super::*;
    use nexa_proto::v1::CapturePhase;
    use std::pin::{Pin, pin};
    use std::task::{Context, Waker};
    use tokio::time::advance;

    const ROOM: &str = "living";
    const EPOCH: u64 = 71;

    struct Lab {
        tails: CommandTails,
        status: watch::Sender<CaptureControlStatus>,
        room: watch::Sender<bool>,
        shutdown: watch::Sender<bool>,
    }

    impl Lab {
        fn new() -> Self {
            Self {
                tails: CommandTails::default(),
                status: watch::channel(CaptureControlStatus {
                    phase: CapturePhase::Running as i32,
                    revision: EPOCH,
                    ..Default::default()
                })
                .0,
                room: watch::Sender::default(),
                shutdown: watch::Sender::default(),
            }
        }

        fn open(&self) -> Monitor<'_> {
            self.tails.open(
                ROOM,
                EPOCH,
                self.room.subscribe(),
                self.shutdown.subscribe(),
            )
        }

        async fn wait(&self, request: &WaitForCommandTailRequest) -> State {
            self.tails.wait(request, self.status.subscribe()).await
        }
    }

    fn begin(monitor: &Monitor<'_>) -> WaitForCommandTailRequest {
        let id = Uuid::new_v4();
        monitor.begin(id);
        WaitForCommandTailRequest {
            utterance_id: id.to_string(),
            room_id: ROOM.into(),
            capture_epoch: EPOCH,
        }
    }

    fn quiet(monitor: &Monitor<'_>, frames: usize) {
        for _ in 0..frames {
            monitor.frame(0.0, 0.001, false);
        }
    }

    fn assert_pending(wait: Pin<&mut impl Future<Output = State>>) {
        assert!(
            wait.poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
    }

    #[tokio::test(start_paused = true)]
    async fn exactly_twenty_four_contiguous_frames_without_wall_time_or_double_counting() {
        let lab = Lab::new();
        let capture = lab.open();
        let request = begin(&capture);
        let start = Instant::now();
        quiet(&capture, 23);
        let mut first = pin!(lab.wait(&request));
        assert_pending(first.as_mut());
        {
            let mut cancelled = pin!(lab.wait(&request));
            assert_pending(cancelled.as_mut());
        }
        // A second endpoint does not reuse the first recording's progress.
        let next = begin(&capture);
        quiet(&capture, 1);
        assert_eq!(first.await, State::Quiet);
        let mut later = pin!(lab.wait(&next));
        assert_pending(later.as_mut());
        for _ in 0..2 {
            capture.frame(0.35, 0.002, false);
        }
        assert_eq!(later.await, State::Continued);
        assert_eq!(lab.wait(&request).await, State::Quiet);
        assert_eq!(lab.wait(&next).await, State::Continued);
        assert_eq!(Instant::now(), start);
    }

    #[tokio::test(start_paused = true)]
    async fn crossing_the_endpoint_can_only_veto_and_does_not_shorten_the_window() {
        let lab = Lab::new();
        let capture = lab.open();
        for (vad, rms, masked, pair) in [
            (0.35, 0.002, false, true),
            (1.0, 0.05, false, true),
            (0.3499, 0.04, false, false),
            (0.9, 0.00199, false, false),
            (f32::NAN, 0.02, false, false),
            (1.1, 0.02, false, false),
            (0.9, f32::INFINITY, false, false),
            (0.9, 0.02, true, false),
        ] {
            capture.frame(vad, rms, masked);
            let request = begin(&capture);
            let mut wait = pin!(lab.wait(&request));
            assert_pending(wait.as_mut());
            capture.frame(0.35, 0.002, false);
            if pair {
                assert_eq!(wait.await, State::Continued);
            } else {
                quiet(&capture, 22);
                assert_pending(wait.as_mut());
                quiet(&capture, 1);
                assert_eq!(wait.await, State::Quiet);
            }
        }
        // A single high frame at closure is insufficient on its own.
        capture.frame(0.95, 0.01, false);
        let request = begin(&capture);
        quiet(&capture, 23);
        let mut wait = pin!(lab.wait(&request));
        assert_pending(wait.as_mut());
        quiet(&capture, 1);
        assert_eq!(wait.await, State::Quiet);
    }

    #[tokio::test(start_paused = true)]
    async fn boundary_is_local_to_one_continuous_room_and_the_most_recent_frame() {
        let lab = Lab::new();
        let old = lab.open();
        for interrupt in [false, true] {
            old.frame(0.8, 0.004, false);
            if interrupt {
                old.gap();
            } else {
                quiet(&old, 1);
            }
            let request = begin(&old);
            old.frame(0.8, 0.004, false);
            quiet(&old, 23);
            assert_eq!(lab.wait(&request).await, State::Quiet);
        }
        old.frame(0.8, 0.004, false);
        let new = lab.open();
        old.frame(0.8, 0.004, false);
        let request = begin(&new);
        new.frame(0.8, 0.004, false);
        quiet(&new, 23);
        assert_eq!(lab.wait(&request).await, State::Quiet);
        new.frame(0.8, 0.004, false);
        let lost = begin(&new);
        new.frame(0.8, 0.004, false);
        new.gap();
        assert_eq!(lab.wait(&lost).await, State::Unspecified);
    }

    #[tokio::test(start_paused = true)]
    async fn both_thresholds_two_consecutive_frames_and_an_uncertain_trailing_edge() {
        let lab = Lab::new();
        let capture = lab.open();
        for (vad, rms, expected) in [
            (0.35, 0.002, State::Continued),
            (0.3499, 0.08, State::Quiet),
            (0.9, 0.00199, State::Quiet),
            (1.0, 0.1, State::Continued),
            (0.0, 1.0 / 32768.0, State::Quiet),
            (0.0, 0.0, State::Unspecified),
        ] {
            let request = begin(&capture);
            quiet(&capture, 22);
            capture.frame(vad, rms, false);
            capture.frame(vad, rms, false);
            assert_eq!(lab.wait(&request).await, expected);
        }
        let isolated = begin(&capture);
        for _ in 0..12 {
            capture.frame(0.8, 0.01, false);
            quiet(&capture, 1);
        }
        assert_eq!(lab.wait(&isolated).await, State::Quiet);
        let last = begin(&capture);
        quiet(&capture, 23);
        capture.frame(0.8, 0.01, false);
        quiet(&capture, 24);
        assert_eq!(lab.wait(&last).await, State::Unspecified);
    }

    #[tokio::test(start_paused = true)]
    async fn masked_or_invalid_input_cannot_be_repaired_by_more_quiet_frames() {
        let lab = Lab::new();
        let capture = lab.open();
        for (vad, rms, masked) in [
            (0.0, 0.0, true),
            (f32::NAN, 0.0, false),
            (0.0, f32::INFINITY, false),
            (-0.001, 0.1, false),
            (1.01, 0.1, false),
            (0.0, -0.1, false),
        ] {
            let request = begin(&capture);
            quiet(&capture, 22);
            capture.frame(vad, rms, masked);
            quiet(&capture, 24);
            assert_eq!(lab.wait(&request).await, State::Unspecified);
        }
    }

    #[tokio::test(start_paused = true)]
    async fn pending_and_completed_expire_without_extending_on_read() {
        let lab = Lab::new();
        let capture = lab.open();
        let request = begin(&capture);
        quiet(&capture, 23);
        let start = Instant::now();
        advance(Duration::from_millis(2000)).await;
        assert_eq!(lab.wait(&request).await, State::Unspecified);
        assert_eq!(start.elapsed(), Duration::from_millis(2500));
        quiet(&capture, 24);
        assert_eq!(lab.wait(&request).await, State::Unspecified);

        let on_time = begin(&capture);
        advance(Duration::from_millis(2400)).await;
        quiet(&capture, 24);
        advance(Duration::from_millis(7999)).await;
        assert_eq!(lab.wait(&on_time).await, State::Quiet);
        advance(Duration::from_millis(1)).await;
        assert_eq!(lab.wait(&on_time).await, State::Unspecified);
    }

    #[tokio::test(start_paused = true)]
    async fn mute_shutdown_and_room_loss_cancel_now_and_beat_an_unobserved_completion() {
        for cause in 0..3 {
            for already_ready in [false, true] {
                let lab = Lab::new();
                let capture = lab.open();
                let req = begin(&capture);
                let mut reader = pin!(lab.wait(&req));
                assert_pending(reader.as_mut());
                let start = Instant::now();
                if already_ready {
                    quiet(&capture, 24);
                }
                match cause {
                    0 => lab
                        .status
                        .send_modify(|s| s.phase = CapturePhase::Muting as i32),
                    1 => {
                        lab.shutdown.send_replace(true);
                    }
                    _ => {
                        lab.room.send_replace(true);
                    }
                }
                assert_eq!(reader.await, State::Unspecified);
                assert_eq!(lab.wait(&req).await, State::Unspecified);
                assert_eq!(Instant::now(), start);
            }
        }
    }

    #[tokio::test(start_paused = true)]
    async fn gap_or_reopen_even_in_same_epoch_revokes_all_old_observations() {
        let lab = Lab::new();
        let old = lab.open();
        let first = begin(&old);
        quiet(&old, 24);
        let interrupted = begin(&old);
        let mut pending = pin!(lab.wait(&interrupted));
        assert_pending(pending.as_mut());
        let start = Instant::now();
        old.gap();
        assert_eq!(pending.await, State::Unspecified);
        assert_eq!(lab.wait(&first).await, State::Unspecified);
        let replaced = begin(&old);
        let mut stale = pin!(lab.wait(&replaced));
        assert_pending(stale.as_mut());
        quiet(&old, 24);
        let new = lab.open();
        assert_eq!(stale.await, State::Unspecified);
        let active = begin(&new);
        quiet(&old, 24);
        old.gap();
        drop(old);
        let mut waiting = pin!(lab.wait(&active));
        assert_pending(waiting.as_mut());
        quiet(&new, 24);
        assert_eq!(waiting.await, State::Quiet);
        let stopped = begin(&new);
        let mut waiting = pin!(lab.wait(&stopped));
        assert_pending(waiting.as_mut());
        drop(new);
        assert_eq!(waiting.await, State::Unspecified);
        assert_eq!(Instant::now(), start);
    }

    #[tokio::test(start_paused = true)]
    async fn bounded_capacity_and_exact_capture_identity_never_borrow_a_result() {
        let lab = Lab::new();
        let capture = lab.open();
        let mut request = begin(&capture);
        let mut wrong_room = request.clone();
        wrong_room.room_id = "hall".into();
        let mut wrong_epoch = request.clone();
        wrong_epoch.capture_epoch += 1;
        let mut wrong_id = request.clone();
        wrong_id.utterance_id = wrong_id.utterance_id.replace('-', "");
        let empty = WaitForCommandTailRequest::default();
        for _ in 1..PER_ROOM {
            begin(&capture);
        }
        let overflow = begin(&capture);
        quiet(&capture, 24);
        let start = Instant::now();
        for invalid in [wrong_room, wrong_epoch, wrong_id, empty, overflow] {
            assert_eq!(lab.wait(&invalid).await, State::Unspecified);
        }
        assert_eq!(lab.wait(&request).await, State::Quiet);
        lab.status.send_modify(|s| s.revision += 1);
        assert_eq!(lab.wait(&request).await, State::Unspecified);
        request.capture_epoch += 1;
        assert_eq!(lab.wait(&request).await, State::Unspecified);
        assert_eq!(Instant::now(), start);
    }
}
