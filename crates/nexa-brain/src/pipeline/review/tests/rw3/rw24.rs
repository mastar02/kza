//! RW24. A synthetic serial handoff between a finished transcript and its
//! own CPU pass. The second live delivery wins a tie with the first CPU.
use super::*;

tokio::task_local! { static TRIAL: (); }

async fn compare(clips: Vec<Clip>) -> Result<(Run, Run), BrainError> {
    let test = || simulate(clips.clone(), 20, CPU_MS, SIGNAL_MS, true);
    let a = test().await?;
    let b = TRIAL.scope((), test()).await?;
    Ok((a, b))
}

fn cpu(run: &Run) -> &Call {
    run.calls.iter().find(|c| c.stage == CPU).unwrap()
}

fn gpu(run: &Run) -> Vec<(usize, usize, Duration)> {
    run.calls
        .iter()
        .filter(|c| c.stage != CPU)
        .map(|c| (c.row, c.stage, c.start - run.arrivals[0]))
        .collect()
}

#[tokio::test(start_paused = true)]
async fn rw24_first_cpu_can_finish_in_a_five_second_window_after_its_own_read()
-> Result<(), BrainError> {
    let (a, b) = compare(vec![Clip::new(0, TALK, 0), Clip::new(1, TALK, 10)]).await?;
    for run in [&a, &b] {
        let read = &run.calls[0];
        let c = cpu(run);
        assert_eq!((read.stage, c.row, c.start >= read.end), (1, 0, true));
        assert_eq!(read.start - run.arrivals[0], IDLE);
        assert_eq!(read.end - read.start, Duration::from_millis(215));
        assert_eq!(c.due - c.start, Duration::from_millis(CPU_MS));
        eprintln!(
            "RW24 first_gap_ms={} outcome={} finish_margin_ms={}",
            (c.start - read.end).as_millis(),
            c.result,
            10_000 - (c.due - run.arrivals[0]).as_millis() as i64
        );
    }
    assert_eq!(cpu(&a).result, "dropped");
    assert_eq!(cpu(&a).end, a.arrivals[1]);
    assert_eq!(cpu(&b).result, "done");
    assert!(cpu(&b).end < b.arrivals[1]);
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw24_isolated_command_advances_only_cpu_and_keeps_every_gpu_start()
-> Result<(), BrainError> {
    let (a, b) = compare(vec![Clip::new(0, DIRECT, 0)]).await?;
    assert_eq!(gpu(&a).len(), 7);
    assert_eq!(gpu(&a), gpu(&b));
    assert_eq!(a.calls.len(), b.calls.len());
    let start = |run: &Run| cpu(run).start - run.arrivals[0];
    assert_eq!(start(&a), IDLE + 3 * MIN_GAP);
    assert!(start(&b) < start(&a));
    Ok(())
}
