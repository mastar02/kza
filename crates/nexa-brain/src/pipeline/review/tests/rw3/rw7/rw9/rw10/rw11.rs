//! RW11-V. New calendars for the unchanged RW10 rule. No extra exception.
mod rw12;
use super::*;

const CPU_MS: [u64; 2] = [4573, 6553];
const SIGNAL_MS: [u64; 2] = [287, 383];
const GAPS: [u64; 24] = [
    8, 13, 0, 11, 7, 14, 10, 9, 12, 0, 14, 8, 9, 7, 11, 12, 13, 10, 0, 9, 14, 8, 11, 7,
];
const SCHEDULES: [(&str, u64); 4] = [
    ("irregular", 0),
    ("uniform", 11),
    ("alternating", 32),
    ("late_room", 43),
];

fn plan() -> Block {
    Block {
        name: "validation",
        schedules: SCHEDULES.to_vec(),
        build: validation,
        pairs: 16,
    }
}

fn validation(shape: &str, period: u64) -> (Vec<Clip>, u64) {
    assert!(SCHEDULES.contains(&(shape, period)));
    let mut due = 0;
    let mut clips = Vec::new();
    for (i, gap) in GAPS.into_iter().enumerate() {
        let cycle = i / 4;
        let slot = i % 4;
        let (kind, interval, length) = match shape {
            "irregular" => ([TALK, TALK, TALK, DIRECT][slot], gap, i),
            "uniform" => (TALK, period, i),
            "alternating" => (
                [DIRECT, TALK, DIRECT, TALK][slot],
                if slot == 3 { period } else { 0 },
                4 * cycle + [0, 2, 1, 3][slot],
            ),
            "late_room" => ([TALK, TALK, CUT, DIRECT][slot], [10, 8, 13, 12][slot], i),
            _ => unreachable!(),
        };
        let mut clip = Clip::new(length, kind, due);
        clip.room = (i + cycle) % ROOMS.len();
        clips.push(clip);
        due += interval;
    }
    verify_grid(&clips);
    (clips, due)
}

fn verify_grid(clips: &[Clip]) {
    assert_eq!(clips.len(), 24);
    for chunk in clips.as_chunks::<4>().0 {
        for room in 0..ROOMS.len() {
            assert_eq!(chunk.iter().filter(|c| c.room == room).count(), 1);
        }
    }
    // Check the double's inverse lookup before sending anything, even
    // for jobs that could be cancelled before reaching the decoder.
    for clip in clips {
        for stage in 0..STAGES.len() {
            if clip.jobs(stage) == 0 {
                continue;
            }
            let padding: &[u64] = match stage {
                0 => &[160, 320],
                1 => &[500],
                _ => &[0],
            };
            for &pad_ms in padding {
                let samples = ((clip.ms + pad_ms) * 16) as usize;
                assert!(clip.matches(stage, samples));
                assert_eq!(
                    clips.iter().filter(|c| c.matches(stage, samples)).count(),
                    1
                );
            }
        }
    }
}

#[test]
fn rw11_distinct_clocks_and_inputs_match_the_registered_design() {
    let targets = [
        (217, [6, 18, 0]),
        (264, [0, 24, 0]),
        (192, [12, 12, 0]),
        (258, [6, 12, 6]),
    ];
    for ((name, period), (cut, counts)) in SCHEDULES.into_iter().zip(targets) {
        let (clips, cutoff) = validation(name, period);
        assert_eq!(cutoff, cut);
        assert_eq!(clips[0].due, 0);
        assert!(clips.last().unwrap().due < cutoff);
        assert_eq!(
            [DIRECT, TALK, CUT].map(|kind| clips.iter().filter(|c| c.kind == kind).count()),
            counts
        );
        for (i, c) in clips.iter().enumerate() {
            let due = match name {
                "uniform" => i as u64 * 11,
                "alternating" => (i / 4) as u64 * 32,
                "late_room" => (i / 4) as u64 * 43 + [0, 10, 18, 31][i % 4],
                "irregular" => GAPS[..i].iter().sum(),
                _ => unreachable!(),
            };
            assert_eq!(c.due, due);
        }
    }
}

#[test]
fn rw11_tie_after_all_56_pairs_still_blocks_rw10() {
    let all = Global {
        pairs: 56,
        vetoed: 0,
        cpu_dropped: [5, 5],
    };
    assert!(all.reject(true, true));
}

#[test]
#[should_panic(expected = "reported pair count")]
fn rw11_reconciles_count_at_aggregation_too() {
    // A valid summary linked to the wrong plan cannot contribute a count.
    let mut empty = report::Totals::default().summary(0, true);
    Global::default().include(&block(false), &mut empty);
}

struct Evidence {
    purge: bool,
    consent: bool,
}

async fn checks() -> Result<Evidence, BrainError> {
    let direct_purge = purge_under_single().await?;
    let mut purge = [false; 2];
    let mut consent = [false; 2];
    for (i, candidate) in [false, true].into_iter().enumerate() {
        for event in [Event::Append, Event::Pause, Event::RejectedAfterPurge] {
            let (dropped, shifted) = run(candidate, witness_for(event, TALK)).await;
            let dropped = dropped?;
            assert_eq!(dropped, !candidate || event != Event::Append);
            match event {
                Event::RejectedAfterPurge => purge[i] = dropped,
                Event::Pause => consent[i] = dropped,
                _ => {}
            }
            assert_eq!(
                shifted,
                usize::from(candidate && event != Event::RejectedAfterPurge)
            );
        }
    }
    // A simultaneous startup in two rooms leaves another comparison
    // pending. An ambient append in a third room must interrupt both arms.
    let replay = |candidate| {
        let clips = [0, 0, 9]
            .into_iter()
            .enumerate()
            .map(|(i, t)| Clip::new(i, TALK, t))
            .collect();
        run(
            candidate,
            simulate(clips, 60, CPU_MS[0], SIGNAL_MS[0], true),
        )
    };
    let (a, base) = replay(false).await;
    let (b, redirects) = replay(true).await;
    assert_eq!((base, redirects), (0, 0));
    let (a, b) = (a?, b?);
    same_work(&a, &b);
    let first = b.calls.iter().find(|c| c.stage == CPU).unwrap();
    assert_eq!((first.result, first.end), ("dropped", b.arrivals[2]));
    let evidence = Evidence {
        purge: direct_purge && purge == [true; 2],
        consent: consent == [true; 2],
    };
    assert!(evidence.purge && evidence.consent);
    Ok(evidence)
}

#[tokio::test(start_paused = true)]
async fn rw11_consent_purge_and_pressure_are_checked_under_single() -> Result<(), BrainError> {
    SINGLE.scope((), checks()).await?;
    Ok(())
}

async fn validation_curve() -> Result<(), BrainError> {
    let evidence = checks().await?;
    let plan = plan();
    let totals = measure_costs(&plan, CPU_MS, SIGNAL_MS, |mut row| {
        let drops = |arm: &str| {
            row[arm]["overall"]["cpu"]["dropped_calls"]
                .as_u64()
                .unwrap()
        };
        let no_gain = drops("b") >= drops("a");
        let opportunity = row["redirected_appends"].as_u64().unwrap() > 0;
        row["schema"] = json!("rw11-pair-v1");
        row["opportunity"] = json!(opportunity);
        row["no_gain"] = json!(no_gain);
        eprintln!("RW11={row}");
    })
    .await?;
    // checks() is mandatory even when the ignored curve runs by itself.
    let mut summary = totals.summary(plan.pairs, evidence.purge);
    summary["schema"] = json!("rw11-summary-v1");
    summary["block"] = json!(plan.name);
    summary["consent_interrupted"] = json!(evidence.consent);
    eprintln!("RW11={summary}");
    Ok(())
}

#[tokio::test(start_paused = true)]
#[ignore = "RW11-V independent synthetic service curve; aggregate JSON only"]
async fn rw11_validate_single_cpu_service_curve() -> Result<(), BrainError> {
    SINGLE.scope((), validation_curve()).await
}
