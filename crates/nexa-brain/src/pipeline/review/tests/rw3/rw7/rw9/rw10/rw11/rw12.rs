//! RW12. Keep the RW11 schedules, costs and cutoffs. Do not activate SINGLE.
mod controls;
mod score;
use super::*;

fn pressure() -> Vec<Clip> {
    (0..24)
        .map(|i| {
            let cycle = i / 6;
            let (kind, offset) = if i % 6 < 4 { (TALK, 0) } else { (CUT, 4) };
            let mut clip = Clip::new(i, kind, cycle as u64 * 64 + offset);
            clip.room = (i + cycle) % ROOMS.len();
            clip
        })
        .collect()
}

fn reserved(c: &Call) -> Instant {
    if c.result == "dropped" {
        c.end.max(c.due)
    } else {
        c.end
    }
}

fn gpu_remaining(calls: &[Call], at: Instant) -> u64 {
    calls
        .iter()
        // Only review RPCs enter this trace. If a review started in
        // the same tick as a live arrival, count its whole reservation.
        .filter(|c| c.stage != CPU && c.result != "busy" && c.start <= at)
        .map(|c| reserved(c).saturating_duration_since(at).as_millis() as u64)
        .max()
        .unwrap_or(0)
}

#[tokio::test(start_paused = true)]
async fn rw12_cancellation_reaches_both_reads_before_their_normal_end() -> Result<(), BrainError> {
    controls::check().await?;
    Ok(())
}

#[tokio::test(start_paused = true)]
#[ignore = "RW12 paired synthetic comparisons, aggregate JSON only"]
async fn rw12_single_ambient_opportunity() -> Result<(), BrainError> {
    let live = controls::check().await?;
    let mut validation_block = score::Block::default();
    let mut stress = score::Block::default();
    for (shape, period) in SCHEDULES.into_iter().chain([("pressure", 64)]) {
        let (clips, cutoff) = if shape == "pressure" {
            (pressure(), 4 * period)
        } else {
            validation(shape, period)
        };
        for cpu in CPU_MS {
            for signal in SIGNAL_MS {
                let run = || simulate(clips.clone(), cutoff, cpu, signal, true);
                let (a, b) = if signal == SIGNAL_MS[0] {
                    (run().await?, overlap::candidate(run()).await?)
                } else {
                    let b = overlap::candidate(run()).await?;
                    (run().await?, b)
                };
                let block = if shape == "pressure" {
                    &mut stress
                } else {
                    &mut validation_block
                };
                let row = block.compare(&a, &b, (shape, period, cpu, signal));
                eprintln!("RW12={row}");
            }
        }
    }
    let summary = score::summary(&validation_block, &stress, live);
    eprintln!("RW12={summary}");
    Ok(())
}
