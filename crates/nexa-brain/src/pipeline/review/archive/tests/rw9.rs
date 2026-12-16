//! RW9 inspects the queue without opening a ciphertext or reserving a slot.
use super::{incomplete, signal_trials as trials, *};
use crate::pipeline::review::COMPARISON_RPC;

impl Archive {
    pub(in crate::pipeline::review) fn rw9_ambient_only(&self, now: u64, inserted: bool) -> bool {
        let Some(end) = now.checked_add(COMPARISON_RPC.as_millis() as u64) else {
            return false;
        };
        if self.rows.len() >= MAX_ROWS
            || self.used >= self.max_bytes
            || !self.erased.is_empty()
            || self
                .talks
                .values()
                .any(|t| end.saturating_sub(t.last_at) >= MINUTE.as_millis() as u64)
        {
            return false;
        }
        // RW7 checks next_expiry before and after the append, including the
        // monotonic talk deadline. Require exactly one joined ambient row in
        // the CPU slot. No Pending/Ready/Running work in any other class.
        let ambient = |r: &Segment| {
            r.kind == Source::Published(K::Ambient)
                && r.session.is_some()
                && !r.interrupted
                && !r.continuation
        };
        if inserted && !self.rows.back().is_some_and(ambient) {
            return false;
        }
        let mut running = self
            .rows
            .iter()
            .filter(|r| r.comparison.check == Check::Running);
        running.next().is_some_and(ambient)
            && running.next().is_none()
            && self.rw9_commands_terminal()
    }

    fn rw9_commands_terminal(&self) -> bool {
        self.rows.iter().all(|r| {
            r.kind == Source::Published(K::Ambient)
                || (r.admitted.is_some()
                    && r.primary_status != Some(PrimaryStatus::Pending)
                    && matches!(r.check, Check::Done | Check::Failed(_))
                    && matches!(r.comparison.check, Check::Done | Check::Failed(_))
                    && r.signals.as_ref().is_none_or(|s| s.rw9_terminal()))
        })
    }
}

const NOW: u64 = 14_000;

#[tokio::test(start_paused = true)]
async fn rw9_requires_all_views_including_late_partner_or_incomplete() -> Result<(), &'static str> {
    for kind in [Some(K::Command), Some(K::MultiRateWake), None] {
        let mut a = Archive::new().ok_or("archive")?;
        let mut partner = None;
        if let Some(k) = kind {
            let u = trials::paired(1, k);
            trials::insert(&mut a, &u);
            a.annotate(0, &u, "ensayo", true);
            if k == K::Command {
                partner = Some(a.other_request(0, &u, NOW).ok_or("partner")?);
            }
        } else {
            assert!(a.insert_incomplete(1, 1000, &incomplete::meta(1), &incomplete::bytes(), NOW));
            let (id, _) = a.next("es").ok_or("incomplete transcript")?;
            a.finish(id, Err(Failure::Quality));
            let (id, _) = a.comparison(NOW).ok_or("incomplete comparison")?;
            a.finish_comparison(id, Err(Failure::Quality));
        }
        for _ in 0..3 {
            assert!(!a.rw9_commands_terminal());
            let (id, ticket, _) = trials::take(&mut a);
            assert!(!a.rw9_commands_terminal());
            a.finish_signal(id, ticket, Err(Failure::Quality));
        }
        if let Some(request) = partner {
            assert!(!a.rw9_commands_terminal());
            assert!(a.attach_other(
                0,
                request.index,
                &2048_i16.to_le_bytes().repeat(32_000),
                NOW
            ));
            assert!(!a.rw9_commands_terminal());
            let (id, ticket, _) = trials::take(&mut a);
            a.finish_signal(id, ticket, Err(Failure::Quality));
        }
        assert!(a.rw9_commands_terminal());
    }
    Ok(())
}

#[test]
fn rw9_other_room_vetoes_until_every_stage_is_terminal() -> Result<(), &'static str> {
    let mut a = Archive::new().ok_or("archive")?;
    let u = clip(1, 12_000, K::Command);
    assert!(a.insert(3, 1000, &u, NOW, None));
    a.annotate(3, &u, "ensayo", true);
    assert!(!a.rw9_commands_terminal());
    let (id, _) = a.next("es").ok_or("transcript")?;
    a.finish(id, Err(Failure::Quality));
    assert!(!a.rw9_commands_terminal());
    let _cpu = a.comparison(NOW).ok_or("comparison")?;
    assert!(!a.rw9_commands_terminal());
    a.finish_comparison(id, Err(Failure::Quality));
    assert!(a.rw9_commands_terminal());
    // A queued first pass in another room can still be unresolved after
    // both later passes terminate. Exercise that order with the real jobs.
    let v = clip(3, 13_000, K::Command);
    assert!(a.insert(2, 1000, &v, NOW, None));
    let (id, _) = a.next("es").ok_or("queued transcript")?;
    a.finish(id, Err(Failure::Quality));
    let _cpu = a.comparison(NOW).ok_or("queued comparison")?;
    a.finish_comparison(id, Err(Failure::Quality));
    assert!(!a.rw9_commands_terminal());
    let talk = clip(2, 13_000, K::Ambient);
    assert!(a.insert(0, 1000, &talk, NOW, Some(speech(&[]))));
    let (id, _) = a.next("es").ok_or("ambient transcript")?;
    a.finish(id, Err(Failure::Quality));
    let _cpu = a.comparison(NOW).ok_or("ambient comparison")?;
    assert!(!a.rw9_ambient_only(NOW, false));
    a.annotate(2, &v, "ensayo", true);
    assert!(a.rw9_ambient_only(NOW, false));
    let mut tail = clip(5, NOW, K::Ambient);
    tail.continues_segment = true;
    assert!(a.insert(0, 1000, &tail, NOW, Some(speech(&[]))));
    assert!(a.rows.back().is_some_and(|row| row.continuation));
    assert!(a.rw9_ambient_only(NOW, false));
    assert!(!a.rw9_ambient_only(NOW, true));
    let bad = Speech {
        interrupted: true,
        ..speech(&[])
    };
    assert!(a.insert(1, 1000, &clip(4, 13_000, K::Ambient), NOW, Some(bad)));
    assert!(!a.rw9_ambient_only(NOW, true));
    Ok(())
}

#[test]
fn rw9_rejects_quota_and_civil_label_deadline() -> Result<(), &'static str> {
    let mut a = Archive::new().ok_or("archive")?;
    let talk = clip(1, 13_000, K::Ambient);
    assert!(a.insert(0, 1000, &talk, NOW, Some(speech(&[]))));
    let (id, _) = a.next("es").ok_or("transcript")?;
    a.finish(id, Err(Failure::Quality));
    let _cpu = a.comparison(NOW).ok_or("comparison")?;
    let limit = 13_000 + (MINUTE - COMPARISON_RPC).as_millis() as u64;
    assert!(a.rw9_ambient_only(limit - 1, true));
    assert!(!a.rw9_ambient_only(limit, true));
    assert!(a.rw9_ambient_only(NOW, true));
    a.cap_at_current_usage();
    assert!(!a.rw9_ambient_only(NOW, true));
    Ok(())
}
