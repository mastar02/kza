//! RW29, opt-in synthetic experiment. The worker sees only A's active
//! rows and F32 reservations. A retired Segment can move once into this
//! archive's passive FIFO. Neither a worker nor a page can requeue it.
//! Account archive reservations, excluding RPC and codec scratch buffers.
use super::*;
use std::sync::Arc;
use tokio::sync::Notify;

const COMMAND_BYTES: usize = 800 * 16 * 2;
const AMBIENT_BYTES: usize = 4000 * 16 * 2;
const BASE: usize = 3 * MAX_TEXT + ROW_OVERHEAD;

// As in RW28, reserve even the full opposite-channel allocation after a
// successful trial has released it. Never borrow A's original free space.
fn unit() -> usize {
    COMMAND_BYTES
        + BASE
        + signal_trials::RESERVATION
        + signal_trials::other_reservation(COMMAND_BYTES)
}

fn saved(row: &Segment) -> usize {
    // Staging below admits exact S16 primary bodies for these fixtures only.
    let bytes = row.duration_ms as usize * 16 * 2;
    assert_eq!(row.audio.reserved_bytes(), bytes + PCM_TRAILER + 16);
    bytes
}

#[derive(Default)]
pub(super) struct Store {
    rows: VecDeque<Segment>,
    changed: Arc<Notify>,
    completed: usize,
    unissued: usize,
    expired: usize,
    forgotten: usize,
    displaced: usize,
    unreadable: usize,
    peak_bytes: usize,
    peak_rows: usize,
}

impl Drop for Store {
    fn drop(&mut self) {
        // The independent test timer owns only this notification.
        self.changed.notify_one();
    }
}

impl Store {
    pub(super) fn contains(&self, key: [u8; 32]) -> bool {
        self.rows.iter().any(|row| row.turn == key)
    }

    pub(super) fn forget(&mut self, key: [u8; 32]) {
        let before = self.rows.len();
        self.rows.retain(|row| row.turn != key);
        self.forgotten += before - self.rows.len();
    }

    pub(super) fn expire(&mut self, now: u64) {
        let before = self.rows.len();
        self.rows.retain(|row| row.on_page(row.room, 0, now));
        self.expired += before - self.rows.len();
    }

    pub(super) fn retire(&mut self, row: Segment, now: u64) {
        let Some(unissued) = finished(&row) else {
            return;
        };
        self.completed += 1;
        self.unissued += usize::from(unissued);
        if !row.on_page(row.room, 0, now) {
            self.expired += 1;
            return;
        }
        // Ownership transfer preserves the sealed bytes, key scope, AAD
        // and deadlines. The old allocation was included in staging. Fit
        // the conservative per-command reservation before releasing the lock.
        assert!(row.bytes - saved(&row) <= unit());
        self.rows.push_back(row);
        self.changed.notify_one();
    }

    fn fit(&mut self, rows: usize, active: usize, credit: usize, limit: usize) -> Option<()> {
        let slots = MAX_ROWS
            .checked_sub(rows)?
            .min(limit.checked_sub(active)?.min(credit) / unit());
        while self.rows.len() > slots {
            self.rows.pop_front();
            self.displaced += 1;
        }
        let n = self.rows.len();
        self.peak_rows = self.peak_rows.max(rows + n);
        self.peak_bytes = self.peak_bytes.max(active + n * unit());
        assert!(self.peak_rows <= MAX_ROWS && self.peak_bytes <= limit);
        Some(())
    }
}

// A terminal failure does not count as completion. A missing offer is not
// a fourth trial. The test accepts only direct, fully annotated requests.
fn finished(row: &Segment) -> Option<bool> {
    if row.kind != Source::Published(UtteranceKind::Command)
        || row.origin != "direct"
        || row.admitted != Some(true)
        || row.primary_status.is_some()
        || row.heard.is_none()
        || row.check != Check::Done
        || row.alternative.is_none()
        || row.comparison.check != Check::Done
        || row.comparison.result.is_none()
    {
        return None;
    }
    row.signals.as_ref()?.rw29_complete()
}

impl Archive {
    pub(in crate::pipeline::review) fn enable_rw29(&mut self) {
        self.enable_compact_audio();
        self.passive = Some(Store::default());
    }

    // Stage before sealing the entrant. Credit no future eviction, no
    // primary savings for this entrant and no future refund. Reserve the
    // possible peer in addition to the compact body. On success A still
    // makes every eviction, attachment and scheduling decision in F32.
    pub(super) fn rw29_stage(
        &mut self,
        u: &AudioUtterance,
        charge: usize,
        bytes: usize,
    ) -> Option<usize> {
        let Some(store) = &mut self.passive else {
            return Some(bytes);
        };
        if charge.checked_mul(2)? != u.pcm_f32le.len() {
            return None;
        }
        let incoming = match u.kind() {
            UtteranceKind::Command
                if charge == COMMAND_BYTES
                    && bytes == BASE + COMMAND_BYTES + signal_trials::RESERVATION =>
            {
                unit()
            }
            UtteranceKind::Ambient if charge == AMBIENT_BYTES && bytes == BASE + AMBIENT_BYTES => {
                bytes
            }
            _ => return None,
        };
        let logical = bytes.checked_add(charge)?;
        if logical > self.max_bytes {
            return None;
        }
        let credit = self.rows.iter().map(saved).sum();
        let staged = self.used.checked_sub(credit)?.checked_add(incoming)?;
        store.fit(self.rows.len() + 1, staged, credit, self.max_bytes)?;
        Some(logical)
    }

    pub(super) fn rw29_reconcile(&mut self) {
        if let Some(store) = &mut self.passive {
            let credit = self.rows.iter().map(saved).sum();
            assert!(self.used <= self.max_bytes && self.used >= credit);
            assert!(
                store
                    .fit(self.rows.len(), self.used - credit, credit, self.max_bytes)
                    .is_some()
            );
        }
    }

    // Passive deadlines never affect next_deadline, selection, interruption
    // or active expiry accounting. Drive this timer only in the RW29 harness.
    pub(in crate::pipeline::review) fn rw29_alarm(
        &mut self,
        now: u64,
        owner: Option<&Arc<Notify>>,
    ) -> Option<(Arc<Notify>, Option<Instant>)> {
        let store = self.passive.as_mut()?;
        if owner.is_some_and(|prior| !Arc::ptr_eq(prior, &store.changed)) {
            return None;
        }
        store.expire(now);
        let tick = Instant::now();
        let next = store
            .rows
            .iter()
            .map(|row| {
                let civil = Duration::from_millis(row.until.saturating_sub(now));
                let left = row.deadline.saturating_duration_since(tick).min(civil);
                tick + left
                    .saturating_sub(PAGE_MARGIN)
                    .min(Duration::from_secs(15))
            })
            .min();
        Some((store.changed.clone(), next))
    }

    // Compare the ordered schedule in place, without exporting a row or
    // identifier. RW28 predicts both absolute limits for each command.
    pub(in crate::pipeline::review) fn rw29_matches(
        &self,
        deadlines: impl Iterator<Item = (u64, Instant)>,
    ) -> bool {
        self.passive.as_ref().is_some_and(|store| {
            store
                .rows
                .iter()
                .map(|r| {
                    (
                        r.until - PAGE_MARGIN.as_millis() as u64,
                        r.deadline - PAGE_MARGIN,
                    )
                })
                .eq(deadlines)
        })
    }

    // Observe removal without triggering a purge in the test.
    pub(in crate::pipeline::review) fn rw29_count(&self) -> usize {
        self.passive.as_ref().map_or(0, |store| store.rows.len())
    }

    // Equivalent of a private read in the closed synthetic fixture. Check
    // integrity here, never on movement. Expose only aggregate counts.
    pub(in crate::pipeline::review) fn rw29_report(&mut self, now: u64) -> Option<Value> {
        let store = self.passive.as_mut()?;
        store.expire(now);
        let before = store.rows.len();
        let mut eligible_only = 0;
        let mut paired = 0;
        store.rows.retain(|row| {
            let Some(unissued) = finished(row) else {
                return false;
            };
            if !authentic(&self.cipher, self.audio_format, row) {
                return false;
            }
            eligible_only += usize::from(unissued);
            paired += usize::from(
                row.signals
                    .as_ref()
                    .is_some_and(|s| s.assigned_checks().count() == 4),
            );
            true
        });
        let n = store.rows.len();
        store.unreadable += before - n;
        assert_eq!(
            store.completed,
            n + store.expired + store.displaced + store.forgotten + store.unreadable
        );
        let credit = self.rows.iter().map(saved).sum::<usize>();
        let active = self.used - credit;
        let extra = store.rows.iter().map(|r| r.bytes - saved(r)).sum::<usize>();
        assert!(extra <= n * unit() && n * unit() <= credit);
        assert!(active + extra <= self.max_bytes && self.rows.len() + n <= MAX_ROWS);
        Some(json!({
            "active_compact_bytes":active,"extra_charge_bytes":extra,
            "total_charge_bytes":active + extra,"extra_reserved_bytes":n * unit(),
            "eligible_complete":store.completed,"eligible_unissued":store.unissued,
            "extra_visible":n,"visible_unissued":eligible_only,"visible_paired":paired,
            "total_rows":self.rows.len()+n,"expired":store.expired,"capacity":store.displaced,
            "forgotten":store.forgotten,"unreadable":store.unreadable,
            "peak_reserved_bytes":store.peak_bytes,"peak_rows":store.peak_rows,
        }))
    }
}

fn authentic(cipher: &Cipher, format: audio::Format, row: &Segment) -> bool {
    let text = |part, field: &Option<Sealed>| {
        field
            .as_ref()
            .and_then(|t| cipher.open(row.index, row.room, part, t))
            .is_some_and(|bytes| bytes.as_slice() == b"ensayo")
    };
    text(Part::Heard, &row.heard)
        && text(Part::Alternative, &row.alternative)
        && text(Part::Comparison, &row.comparison.result)
        && row
            .signals
            .as_ref()
            .is_some_and(|s| s.rw29_verified(cipher, row))
        && format
            .open(cipher, row.index, row.room, &row.audio)
            .is_some_and(|pcm| {
                pcm.len() == 2 * COMMAND_BYTES
                    && pcm
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .all(|s| *s == 0.0625_f32.to_le_bytes())
            })
}

#[allow(clippy::unwrap_used)]
mod tests;
