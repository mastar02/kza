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

const FRAMES: u8 = 24;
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
    deadline: Instant,
    frames: u8,
    voiced: bool,
    // Exactly one sender. Removing the entry also cancels its pending readers.
    done: watch::Sender<Option<Decision>>,
}

impl Observation {
    fn observe(&mut self, now: Instant, voiced: Option<bool>) -> bool {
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
        let state = if voiced && self.voiced {
            State::Continued
        } else if self.frames < FRAMES {
            self.voiced = voiced;
            return true;
        } else if voiced {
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
        true
    }
}

#[derive(Debug)]
struct Room {
    owner: Arc<()>,
    epoch: u64,
    closed: watch::Receiver<bool>,
    shutdown: watch::Receiver<bool>,
    entries: Vec<Observation>,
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
                    closed,
                    shutdown,
                    entries: Vec::new(),
                },
            );
        }
        Monitor {
            registry: self,
            room: room.to_owned(),
            owner,
        }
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
    fn update(&self, apply: impl FnOnce(&mut Vec<Observation>)) {
        if let Ok(mut rooms) = self.registry.0.lock()
            && let Some(room) = rooms.get_mut(&self.room)
            && Arc::ptr_eq(&room.owner, &self.owner)
        {
            apply(&mut room.entries);
        }
    }

    pub(crate) fn begin(&self, id: Uuid) {
        self.update(|entries| {
            let now = Instant::now();
            entries.retain(|entry| now < entry.deadline);
            if entries.len() < PER_ROOM && !entries.iter().any(|entry| entry.id == id) {
                entries.push(Observation {
                    id,
                    deadline: now + PENDING,
                    frames: 0,
                    voiced: false,
                    done: watch::Sender::default(),
                });
            }
        });
    }

    /// Exactly one call per *subsequent* full frame, before any routing branch.
    /// A masked echo cannot prove that no one was speaking.
    pub(crate) fn frame(&self, vad: f32, rms: f32, masked: bool) {
        let voiced = (!masked && (0.0..=1.0).contains(&vad) && rms.is_finite() && rms >= 0.0)
            .then_some(vad >= 0.35 && rms >= 0.002);
        self.update(|entries| {
            let now = Instant::now();
            entries.retain_mut(|entry| entry.observe(now, voiced));
        });
    }

    pub(crate) fn gap(&self) {
        self.update(Vec::clear);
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
