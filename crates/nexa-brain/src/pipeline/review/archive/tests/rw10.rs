//! Additional pressure test on top of RW9. Only a pending CPU comparison
//! matters, including one not yet schedulable while its transcript is queued.
use super::*;

impl Archive {
    pub(in crate::pipeline::review) fn rw10_no_other_cpu(&self, inserted: bool) -> bool {
        // RW9 has already checked for exactly one running comparison. RW7
        // verifies +1 row under the same lock. Exempt only that new row.
        let mut prior = self.rows.iter().rev();
        if inserted
            && !prior.next().is_some_and(|r| {
                r.index == self.count
                    && r.check == Check::Ready
                    && r.comparison.check == Check::Ready
            })
        {
            return false;
        }
        !prior.any(|r| r.comparison.check == Check::Ready)
    }
}

const NOW: u64 = 14_000;

fn add(a: &mut Archive, room: usize) {
    let u = clip(room as u64 + 1, NOW, K::Ambient);
    assert!(a.insert(room, 1000, &u, NOW, Some(speech(&[]))));
}

#[test]
fn rw10_only_the_newest_insert_may_be_excluded_from_pressure() -> Result<(), &'static str> {
    let mut a = Archive::new().ok_or("archive")?;
    add(&mut a, 0);
    let (id, _) = a.next("es").ok_or("first transcript")?;
    a.finish(id, Err(Failure::Quality));
    let (active, _) = a.comparison(NOW).ok_or("first comparison")?;
    assert_eq!(active, id);
    assert!(a.rw9_ambient_only(NOW, false));
    assert!(a.rw10_no_other_cpu(false));
    // A post-check cannot mistake the active row for the new append.
    assert!(!a.rw10_no_other_cpu(true));
    add(&mut a, 1);
    assert!(a.rw9_ambient_only(NOW, true));
    assert!(a.rw10_no_other_cpu(true));
    // No second append can take this exception until the first one is
    // resolved. The queued transcript has not even started yet.
    assert!(!a.rw10_no_other_cpu(false));
    add(&mut a, 2);
    assert!(a.rw9_ambient_only(NOW, true));
    assert!(!a.rw10_no_other_cpu(true));
    Ok(())
}

#[test]
fn rw10_interrupted_comparison_counts_until_a_terminal_outcome() -> Result<(), &'static str> {
    let mut a = Archive::new().ok_or("archive")?;
    for room in 0..2 {
        add(&mut a, room);
        let (id, _) = a.next("es").ok_or("transcript")?;
        a.finish(id, Err(Failure::Quality));
    }
    let (first, _) = a.comparison(NOW).ok_or("first")?;
    a.defer_comparison(first, false);
    let (second, _) = a.comparison(NOW).ok_or("second")?;
    assert_ne!(first, second);
    assert!(a.rw9_ambient_only(NOW, false));
    assert!(!a.rw10_no_other_cpu(false));
    a.finish_comparison(second, Err(Failure::Quality));
    let (retry, _) = a.comparison(NOW).ok_or("retry")?;
    assert_eq!(retry, first);
    assert!(a.rw9_ambient_only(NOW, false));
    assert!(a.rw10_no_other_cpu(false));
    Ok(())
}
