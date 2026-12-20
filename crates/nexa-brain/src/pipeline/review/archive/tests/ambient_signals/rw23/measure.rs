//! RW23. Count all completed views, their visibility and unserved rows separately.
use super::*;

pub(super) fn report(reference: bool, plan: Plan, rows: &[Row], a: &Archive, now: u64) {
    let first_live = a.rows.front().unwrap().index as usize - 1;
    let stats = [0, 1, 2, 3].map(|room| {
        let in_room = |r: &&Row| r.room == room;
        let totals = [0, 1, 2].map(|slot| {
            let mut waits: Vec<_> = rows
                .iter()
                .filter(in_room)
                .filter_map(|r| r.done[slot].map(|at| (at - r.arrived) / 1000))
                .collect();
            waits.sort_unstable();
            let rank = |p: usize| waits.get((p * waits.len()).div_ceil(100).saturating_sub(1));
            let live = rows[first_live..].iter().filter(in_room);
            let served = live.clone().filter(|r| r.done[slot].is_some()).count();
            let mut pending: Vec<_> = live
                .filter(|r| r.done[slot].is_none())
                .map(|r| (now - r.arrived) / 1000)
                .collect();
            pending.sort_unstable();
            let attempts = rows
                .iter()
                .filter(in_room)
                .map(|r| r.preempted[slot])
                .sum::<usize>();
            let recovered = rows
                .iter()
                .filter(in_room)
                .filter(|r| r.preempted[slot] > 0 && r.done[slot].is_some())
                .count();
            let recent = rows
                .iter()
                .filter(in_room)
                .filter(|r| r.done[slot].is_some_and(|t| now - t < 720 * MIN))
                .count();
            json!({"done":waits.len(),"p50_s":rank(50),"p95_s":rank(95),"live_done":served,
                "oldest_pending_s":pending.last(),"pending_median_s":pending.get(pending.len()/2),
                "preempted":attempts,"recovered":recovered,"done_last_12h":recent})
        });
        let complete = rows
            .iter()
            .filter(in_room)
            .filter(|r| r.done.iter().all(Option::is_some))
            .count();
        json!({"rows":rows.iter().filter(in_room).count(),"complete":complete,
            "live":rows[first_live..].iter().filter(in_room).count(),
            "neutral":totals[0],"peak":totals[1],"hp100":totals[2]})
    });
    let row = json!({"plan":format!("{plan:?}"), "minutes":rows.len(),
        "expired":first_live, "rooms":stats});
    if reference {
        eprintln!("RW23A={row}");
    } else {
        eprintln!("RW23={row}");
    }
}

pub(super) fn compare(plan: Plan, old: &[Row], new: &[Row]) {
    assert_eq!(old.len(), new.len());
    for (a, b) in old.iter().zip(new) {
        assert_eq!(
            (a.room, a.arrived, a.done[0]),
            (b.room, b.arrived, b.done[0])
        );
        if matches!(plan, Plan::Wider) {
            assert_eq!(a.done, b.done);
        }
    }
    let completed = |rows: &[Row]| {
        rows.iter()
            .filter(|r| r.done.iter().all(Option::is_some))
            .count()
    };
    assert!(
        completed(new) >= completed(old),
        "{plan:?} lost complete series"
    );
    for (slot, name) in [(1, "peak"), (2, "hp100")] {
        let by_room = [0, 1, 2, 3].map(|room| {
            let (mut gain, mut loss, mut absent, mut faster, mut same) = (0, 0, 0, 0, 0);
            let (mut old_ms, mut new_ms) = (0, 0);
            let mut delayed = Vec::new();
            for (a, b) in old.iter().zip(new).filter(|(a, _)| a.room == room) {
                match (a.done[slot], b.done[slot]) {
                    (None, None) => absent += 1,
                    (Some(_), None) => loss += 1,
                    (None, Some(_)) => gain += 1,
                    (Some(t), Some(u)) => {
                        old_ms += t - a.arrived;
                        new_ms += u - b.arrived;
                        match u.cmp(&t) {
                            std::cmp::Ordering::Greater => delayed.push((u - t) / 1000),
                            std::cmp::Ordering::Less => faster += 1,
                            std::cmp::Ordering::Equal => same += 1,
                        }
                    }
                }
            }
            delayed.sort_unstable();
            json!({"gained":gain,"lost":loss,"absent":absent,"faster":faster,"same":same,
                "slower":delayed.len(),"max_delay_s":delayed.last(),"old_ms":old_ms,"new_ms":new_ms})
        });
        let row = json!({"plan":format!("{plan:?}"),"profile":name,"rooms":by_room});
        eprintln!("RW23PAIR={row}");
    }
}
