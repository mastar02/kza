//! Only the authenticated private stream can offer a discarded endpoint.
//! No AudioUtterance is constructed. On revocation the stream and all
//! outstanding decryption capabilities die with the session.
use super::{AmbientControlStatus, Instant, ReviewGrant, Session, TRANSIT};
use nexa_proto::{pair::incomplete, v1::ReviewIncomplete};

struct Batch {
    issued: u64,
    until: Instant,
    keys: incomplete::Keys,
}

impl Batch {
    fn current(&self, now: u64) -> bool {
        now.checked_sub(self.issued)
            .is_some_and(|age| age < TRANSIT.as_millis() as u64)
            && Instant::now() < self.until
    }
}

#[derive(Default)]
pub(super) struct Renewals {
    newest: Option<Batch>,
    previous: Option<Batch>,
    disabled: bool,
}

impl Renewals {
    pub(super) fn issue(&mut self, grant: &mut ReviewGrant) {
        if !self.disabled && self.rotate(grant).is_none() {
            // Expire only this extension until the next authenticated
            // connection. Do not cancel paired reads on a delayed renewal.
            self.newest = None;
            self.previous = None;
            self.disabled = true;
            grant.incomplete_keys.clear();
        }
    }

    fn rotate(&mut self, grant: &mut ReviewGrant) -> Option<()> {
        let issued = grant.issued_at_unix_ms;
        if let Some(latest) = &self.newest
            && (issued <= latest.issued || !latest.current(issued))
        {
            return None;
        }
        let batch = Batch {
            issued,
            until: Instant::now() + TRANSIT,
            keys: incomplete::issue(grant)?,
        };
        self.previous = self.newest.replace(batch);
        Some(())
    }

    fn find(&mut self, issued: u64, now: u64) -> Option<&mut Batch> {
        [&mut self.newest, &mut self.previous]
            .into_iter()
            .flatten()
            .find(|b| b.issued == issued && b.current(now))
    }
}

impl Session {
    pub(crate) fn accept_incomplete(
        &mut self,
        mut msg: ReviewIncomplete,
        control: &AmbientControlStatus,
        clock: impl Fn() -> u64,
    ) -> bool {
        let now = clock();
        if control != &self.control
            || now < self.grant.issued_at_unix_ms
            || !self.current(&self.owner.lock())
        {
            return false;
        }
        let Some(batch) = self.capped.find(msg.issued_at_unix_ms, now) else {
            return false;
        };
        // Authentication consumes the room's slot even on a bad tag.
        // Expand the exact S16 bytes outside the review mutex. Both
        // temporary buffers are wiped regardless of the outcome.
        let Some(opened) = batch.keys.open_with_levels(&mut msg) else {
            return false;
        };
        let Some(pcm) = super::archive::expand_s16(&opened.pcm) else {
            return false;
        };
        drop(opened.pcm);
        let Some(room) = self.owner.scope.iter().position(|r| *r == msg.room_id) else {
            return false;
        };
        let mut state = self.owner.lock();
        let checked = clock();
        if checked < now || !batch.current(checked) || !self.current(&state) {
            return false;
        }
        let Some(archive) = state.window.as_mut().and_then(|w| w.archive.as_mut()) else {
            return false;
        };
        let before = archive.retained_rows();
        let added = archive.insert_capped(
            room,
            self.grant.since_unix_ms,
            &msg,
            &pcm,
            opened.levels.as_deref(),
            checked,
        );
        // Under this lock the insertion purges expired rows and appends
        // at most one. Even a rejected insertion can have purged a row.
        if archive.retained_rows() < before + usize::from(added) {
            self.owner.change.notify_one();
        } else if added {
            self.owner.incomplete_ready.notify_one();
        }
        added
    }
}
