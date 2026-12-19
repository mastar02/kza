//! RW14. An older conversation's label and a new command in another room.
//! Both clocks move together. No clock jumps, status polls or artificial
//! notifications. The live producer is the only source of new work.
use super::*;

pub(super) fn first_pair(due: u64) -> [Clip; 2] {
    [
        Clip {
            ms: 6_400,
            ..Clip::new(0, TALK, 0)
        },
        Clip::new(1, DIRECT, due),
    ]
}

async fn check_start(due: u64) -> Result<(), BrainError> {
    let [talk, direct] = first_pair(due);
    assert_ne!(talk.room, direct.room);
    let run = simulate(vec![talk, direct], 90, 4_300, 290, false).await?;

    // Every attempt must succeed exactly once. There must be no other
    // demand competing for service by the time the direct clip arrives.
    assert!(run.failures.iter().all(Option::is_none));
    assert!(run.calls.iter().all(|c| c.result == "done"));
    let (ambient, command) = run.calls.split_at(5);
    assert!(
        ambient
            .iter()
            .all(|c| c.row == 0 && c.end < run.arrivals[1])
    );
    assert!(command.iter().all(|c| c.row == 1));
    assert_eq!(
        command.iter().map(|c| c.stage).collect::<Vec<_>>(),
        [0, 0, 1, CPU, 3, 3, 3, 3]
    );

    let origin = run.arrivals[0];
    let ready = run.arrivals[1] + IDLE;
    for (i, c) in command[..3].iter().enumerate() {
        assert_eq!(c.start, ready + MIN_GAP * i as u32);
    }
    // admit() stamps capture at ingress - duration + 80 ms. The wall
    // label cutoff in Archive::purge therefore precedes the monotonic
    // one by 6320 ms, long enough to finish the whole CPU pass.
    let monotonic = origin + Duration::from_secs(60);
    let civil = monotonic - Duration::from_millis(talk.ms - 80);
    let slot = command[2].start + MIN_GAP;
    // The in-flight label timer makes the first audio-safe slot usable,
    // even if a center will expire during the reserved CPU interval.
    assert!(slot + COMPARISON_RPC > civil);
    let cpu = &command[3];
    let millis = |at: Instant| (at - origin).as_millis();
    eprintln!(
        "RW14 due_s={due} slot_ms={} civil_ms={} monotonic_ms={} cpu_ms={} done_ms={} first_signal_ms={}",
        millis(slot),
        millis(civil),
        millis(monotonic),
        millis(cpu.start),
        millis(cpu.end),
        millis(command[4].start),
    );
    assert_eq!(cpu.start, slot);
    if slot < civil {
        assert!(cpu.end < monotonic && command[4].start < monotonic);
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw14_eligible_cpu_pass_keeps_its_earlier_slot() -> Result<(), BrainError> {
    // At +40 s the 18 s budget fits before +60 s but not before +53.68 s.
    check_start(32).await
}

#[tokio::test(start_paused = true)]
async fn rw14_command_after_civil_purge_gets_its_first_cpu_slot() -> Result<(), BrainError> {
    // Ordinary padding starts at +54 s. Its purge already retires the
    // expired label, even though the monotonic timer has not fired.
    check_start(49).await
}

#[tokio::test(start_paused = true)]
async fn rw14_command_no_longer_waits_for_an_unrelated_label_cutoff() -> Result<(), BrainError> {
    // CPU first becomes due at +45 s. The 18 s reservation crosses
    // both label deadlines but neither audio deadline.
    check_start(37).await
}

#[tokio::test(start_paused = true)]
async fn rw14_live_before_or_during_the_recovered_slot_still_wins() -> Result<(), BrainError> {
    // Keep the two former arrival times, and also interrupt either side
    // of the earlier CPU start at 45 s.
    for (due, interrupts) in [(44, false), (46, true), (53, false), (55, false)] {
        let mut clips = first_pair(37).to_vec();
        clips.push(Clip::new(2, TALK, due));
        let run = simulate(clips, 100, 4300, 290, true).await?;
        let event = run.arrivals[2];
        let dropped: Vec<_> = run.calls.iter().filter(|c| c.result == "dropped").collect();
        assert_eq!(dropped.len(), usize::from(interrupts));
        if let Some(c) = dropped.first() {
            assert_eq!((c.row, c.stage, c.end), (1, CPU, event));
            assert!(c.start < event && event < c.due);
        }
        assert!(run.failures.iter().all(Option::is_none));
        assert_eq!(run.calls.len(), 5 + 8 + 5 + dropped.len());
        let successful = run.calls.iter().filter(|c| c.result == "done");
        assert_eq!(successful.clone().count(), 5 + 8 + 5);
        let resumed = successful
            .filter(|c| c.row == 1 && c.stage == CPU)
            .collect::<Vec<_>>();
        assert_eq!(resumed.len(), 1);
        if due < 49 {
            assert!(resumed[0].start >= event + IDLE);
        } else {
            assert!(resumed[0].end < event);
            assert_eq!(resumed[0].start, run.arrivals[0] + Duration::from_secs(45));
        }
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw14_rotating_labels_cannot_starve_a_queue_below_capacity() -> Result<(), BrainError> {
    // Rotate at 15, 15, 15, 14 s. A new segment renews each room *before*
    // its old monotonic label deadline. No tie with the incoming voice.
    // From the fourth arrival, the oldest label has 15–16 s left. Every
    // period leaves 9–10 s after IDLE, enough for 1 + 4.3 + 3 s of work.
    let clips = (0..12)
        .map(|i| Clip {
            ms: 5_680 + 80 * i as u64,
            ..Clip::new(i, TALK, (15 * i - i / 4) as u64)
        })
        .collect();
    let run = simulate(clips, 177, 4300, 290, false).await?;
    assert!(run.failures.iter().all(Option::is_none));
    assert_eq!(run.calls.len(), 12 * 5);
    assert!(run.calls.iter().all(|c| c.result == "done"));
    // Count *during* replenishment only. A final drain would mask starvation.
    let mut completed = [0; 4];
    for (i, w) in run.arrivals.windows(2).enumerate().skip(3) {
        assert_eq!(w[1] - run.arrivals[i - 3], Duration::from_secs(59));
        for call in run.calls.iter().filter(|c| c.row == i && c.end < w[1]) {
            assert!(call.start >= w[0] + IDLE);
            completed[call.stage] += 1;
        }
    }
    eprintln!("RW14 rotating 8 intervals [padding, second, cpu, signals]={completed:?}");
    assert_eq!(completed[1], 8);
    assert_eq!(completed[CPU], 8);
    assert!(completed[3] >= 8);
    Ok(())
}
