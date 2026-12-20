//! RW24. A test-only conservative subset of next_work. The previous
//! transcript already reset the padding streak. The caller has ruled out
//! all padding, occupancy and a short expiry on either clock.
use super::*;
use crate::pipeline::review::{COMPARISON_RPC, Purpose, Work};

impl Archive {
    pub(in crate::pipeline::review) fn rw24_comparison(
        &mut self,
        id: u64,
        now: u64,
        expiry: Instant,
    ) -> Option<Work> {
        let finish_by = now.checked_add(COMPARISON_RPC.as_millis() as u64)?;
        let deadline = Instant::now() + COMPARISON_RPC;
        if expiry <= deadline
            || self
                .rows
                .iter()
                .any(|r| matches!(r.check, Check::Ready | Check::Running))
        {
            return None;
        }
        // The named read must have succeeded. Any other pending CPU pass
        // or interrupted read vetoes this offer irrespective of its rank.
        let mut pending = self
            .rows
            .iter()
            .filter(|r| matches!(r.comparison.check, Check::Ready | Check::Running));
        let row = pending.next()?;
        if pending.next().is_some()
            || row.index != id
            || row.check != Check::Done
            || row.interruptions != 0
            || row.incomplete()
            || !row.fresh_comparison()
            || !row.comparison_fits(finish_by, deadline)
        {
            return None;
        }
        // With only this fresh comparison and no short reads, the only
        // alternative winner in next_work is its ordinary signal choice.
        let passes = self.order.passes_since_signal;
        let early = passes == 1 && self.order.transcripts_since_comparison > 0;
        let due = passes >= 4 || ((passes >= 2 || early) && !row.request());
        if due
            && self
                .signal_slot(now, expiry)
                .is_some_and(|s| !early || s.first_retry)
        {
            return None;
        }
        // No fallback on a failed open. In particular it cannot release
        // another ciphertext or a GPU call before the ordinary deadline.
        let (picked, input) = self.comparison(finish_by)?;
        assert_eq!(picked, id);
        self.order.passes_since_signal = streak(passes, true);
        Some(Work {
            id,
            input,
            purpose: Purpose::Comparison,
        })
    }
}

use super::signal_trials as trial;
const NOW: u64 = 14_000;

fn ready(a: &mut Archive, id: u64, kind: K) -> Result<(), &'static str> {
    let u = trial::paired(id, kind);
    let ambient = (kind == K::Ambient).then_some(speech(&[]));
    assert!(a.insert(0, 1000, &u, NOW, ambient));
    let (read, _) = a.next("es").ok_or("transcript")?;
    assert_eq!(read, id);
    a.finish(read, Ok(&trial::result("ensayo")));
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw24_next_work_still_decides_all_signal_turns_and_retry_priority()
-> Result<(), &'static str> {
    for kind in [K::Ambient, K::Command] {
        for retry in [false, true] {
            for passes in 1..=4 {
                let queue = || {
                    let mut a = Archive::new().ok_or("archive")?;
                    trial::insert(&mut a, &trial::paired(1, K::Command));
                    if retry {
                        let (id, t, _) = trial::take(&mut a);
                        a.finish_signal(id, t, Err(Failure::Interrupted));
                    }
                    ready(&mut a, 2, kind)?;
                    a.order.passes_since_signal = passes;
                    Ok::<_, &'static str>(a)
                };
                let mut old = queue()?;
                let mut new = queue()?;
                let expiry = new.rows[0].deadline;
                let normal = old.next_work("es", NOW, expiry).ok_or("ordinary")?;
                let early = new.rw24_comparison(2, NOW, expiry);
                assert_eq!(
                    early.is_some(),
                    matches!(normal.purpose, Purpose::Comparison)
                );
                let picked = early
                    .or_else(|| new.next_work("es", NOW, expiry))
                    .ok_or("candidate")?;
                assert_eq!(
                    (picked.id, picked.input.mode()),
                    (normal.id, normal.input.mode())
                );
                let order = |a: &Archive| {
                    (
                        a.order.passes_since_signal,
                        a.order.foreground_comparisons,
                        a.order.transcripts_since_comparison,
                        a.order.foreground_signals,
                    )
                };
                assert_eq!(order(&new), order(&old));
            }
        }
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw24_no_advance_for_new_work_failed_read_busy_retry_or_wrong_identity()
-> Result<(), &'static str> {
    for veto in ["read", "cpu", "failed", "busy", "interrupted", "identity"] {
        let mut a = Archive::new().ok_or("archive")?;
        ready(&mut a, 1, K::Command)?;
        let expiry = a.rows[0].deadline;
        match veto {
            "read" => assert!(a.insert(1, 1000, &trial::paired(2, K::Command), NOW, None)),
            "cpu" => ready(&mut a, 2, K::Ambient)?,
            "failed" => a.rows[0].check = Check::Failed(Failure::Quality),
            "busy" | "interrupted" => {
                let (id, _) = a.comparison(NOW).ok_or("first comparison")?;
                a.defer_comparison(id, veto == "busy");
            }
            _ => {}
        }
        let id = if veto == "identity" { 2 } else { 1 };
        assert!(a.rw24_comparison(id, NOW, expiry).is_none());
        assert!(a.rows.iter().all(|r| r.comparison.check == Check::Ready));
        assert!(a.next_work("es", NOW, expiry).is_some());
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw24_corrupt_cpu_open_cannot_start_a_signal_in_its_place() -> Result<(), &'static str> {
    let mut a = Archive::new().ok_or("archive")?;
    ready(&mut a, 1, K::Command)?;
    let expiry = a.rows[0].deadline;
    a.rows[0].audio = a
        .cipher
        .seal(1, 0, Part::Alternative, b"wrong domain")
        .ok_or("seal")?;
    assert!(a.rw24_comparison(1, NOW, expiry).is_none());
    assert!(a.rows[0].comparison.check == Check::Failed(Failure::Storage));
    assert_eq!(a.order.foreground_signals, 0);
    // The normal later selection is still the first trial, with the same
    // invalid audio. It alone may charge the failed signal opening.
    assert!(a.next_work("es", NOW, expiry).is_none());
    let row = &a.rows[0];
    let coverage = json!(
        super::super::signal_trials::acoustic_coverage(row)
            .ok_or("views")?
            .0
    );
    assert_eq!(coverage[0]["trial_state"], "unavailable");
    assert_eq!(coverage[2]["trial_state"], "pending");
    Ok(())
}
