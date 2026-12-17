//! RW12. Conservative preflight only. Leave reservation and quotas to next_work.
use super::{signal_trials as trials, *};
use crate::pipeline::review::COMPARISON_RPC;

impl Archive {
    pub(in crate::pipeline::review) fn rw12_requeued(&self, id: u64) -> bool {
        self.rows
            .iter()
            .any(|r| r.index == id && r.check == Check::Ready && r.interruptions == 1)
    }

    pub(in crate::pipeline::review) fn rw12_transcript_due(&self, now: u64) -> bool {
        let running = self
            .rows
            .iter()
            .filter(|r| r.comparison.check == Check::Running);
        let finish_by = now.saturating_add(COMPARISON_RPC.as_millis() as u64);
        // If a signal could take precedence, abstain even when the view
        // might turn out to be unavailable. Never try to roll back a pick.
        running.count() == 1
            && self.rows.iter().any(|r| r.check == Check::Ready)
            && !self.prefer_comparison(finish_by, Instant::now() + COMPARISON_RPC)
            && (self.order.passes_since_signal < 2
                || !self.rows.iter().any(|r| {
                    matches!(r.comparison.check, Check::Done | Check::Failed(_))
                        && r.signals.as_ref().is_some_and(|s| !s.rw9_terminal())
                }))
    }
}

#[tokio::test(start_paused = true)]
async fn rw12_preflight_respects_the_current_cpu_and_both_priority_vetoes()
-> Result<(), &'static str> {
    let now = 14_000;
    let mut a = Archive::new().ok_or("archive")?;
    for id in 1..=3 {
        assert!(a.insert(0, 1000, &trials::paired(id, K::Command), now, None));
    }
    for _ in 0..2 {
        let (id, _) = a.next("es").ok_or("transcript")?;
        a.finish(id, Err(Failure::Quality));
    }
    assert!(!a.rw12_transcript_due(now));
    let (cpu, _) = a.comparison(now).ok_or("cpu")?;
    assert!(a.rw12_transcript_due(now));
    a.order.transcripts_since_comparison = 5;
    assert!(!a.rw12_transcript_due(now));
    a.order.transcripts_since_comparison = 0;
    let (other, _) = a.comparison(now).ok_or("other cpu")?;
    assert_ne!(cpu, other);
    assert!(!a.rw12_transcript_due(now));
    a.finish_comparison(other, Err(Failure::Quality));
    a.order.passes_since_signal = 2;
    assert!(!a.rw12_transcript_due(now));
    a.order.passes_since_signal = 1;
    assert!(a.rw12_transcript_due(now));
    let expiry = a.next_deadline(now, Instant::now()).ok_or("deadline")?;
    let work = a.next_work("es", now, expiry).ok_or("next")?;
    assert_eq!(work.input.mode(), SttMode::Ambient);
    assert_ne!(work.id, cpu);
    assert!(!a.rw12_transcript_due(now));
    Ok(())
}
