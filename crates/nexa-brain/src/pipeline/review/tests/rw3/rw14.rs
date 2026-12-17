//! RW14. An older conversation's label and a new command in another room.
//! Both clocks move together. No clock jump, notification, status poll or
//! other traffic follows the command, so only the consumer can wake itself.
use super::*;

async fn check_start(due: u64) -> Result<(), BrainError> {
    let talk = Clip {
        ms: 6_400,
        ..Clip::new(0, TALK, 0)
    };
    let direct = Clip::new(1, DIRECT, due);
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
    assert!(slot + COMPARISON_RPC >= monotonic);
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
    assert_eq!(cpu.start, slot.max(civil));
    if slot < civil {
        assert!(cpu.end < monotonic && command[4].start < monotonic);
    }
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw14_command_after_civil_purge_gets_its_first_cpu_slot() -> Result<(), BrainError> {
    // Ordinary padding starts at +54 s. Its purge already retires the
    // expired label, even though the monotonic timer has not fired.
    check_start(49).await
}

#[tokio::test(start_paused = true)]
async fn rw14_parked_command_rechecks_the_civil_label_cutoff() -> Result<(), BrainError> {
    // CPU first becomes due at +45 s. With only 15 s until the monotonic
    // cutoff the 18 s reservation cannot start yet. Recheck at +53.68 s.
    check_start(37).await
}
