//! RW19. One paired command amid conversations in four rooms. Use the
//! normal single consumer and its real idle, cancellation and retry rules.
use super::*;

pub(super) const CPU_MS: u64 = 4_360;
pub(super) const SIGNAL_MS: u64 = 290;
pub(super) const COMMAND: usize = 4;
const SIGNAL: usize = 3;

pub(super) fn calendar(period: u64, count: usize) -> Vec<Clip> {
    (0..count)
        .map(|i| Clip {
            // Distinct lengths let Lane attribute every interrupted RPC.
            ms: 800 + 80 * i as u64,
            ..Clip::new(
                i,
                if i == COMMAND { DIRECT } else { TALK },
                period * i as u64,
            )
        })
        .collect()
}

fn command_times(
    calls: &[Call],
    arrival: Instant,
) -> Vec<(&'static str, u128, u128, &'static str)> {
    calls
        .iter()
        .filter(|c| c.row == COMMAND)
        .map(|c| {
            (
                STAGES[c.stage],
                (c.start - arrival).as_millis(),
                (c.end - arrival).as_millis(),
                c.result,
            )
        })
        .collect()
}

// A canceled attempt can still finish on a retry. Keep successful jobs
// before the cutoff, eventual losses and canceled attempts separate.
#[derive(Default, Debug)]
struct Service {
    jobs: [usize; 4],
    before: [usize; 4],
    lost: [usize; 4],
    canceled: [usize; 4],
}

fn service(run: &Run, command: bool) -> Service {
    let mut s = Service::default();
    for (i, clip) in run.clips.iter().enumerate() {
        if (i == COMMAND) == command {
            for (stage, count) in s.jobs.iter_mut().enumerate() {
                *count += clip.jobs(stage);
            }
        }
    }
    s.lost = s.jobs;
    for c in run.calls.iter().filter(|c| (c.row == COMMAND) == command) {
        match c.result {
            "done" => {
                s.before[c.stage] += usize::from(c.end < run.cutoff);
                s.lost[c.stage] -= 1;
            }
            "dropped" => {
                assert!(run.arrivals.contains(&c.end));
                s.canceled[c.stage] += 1;
            }
            _ => panic!("unexpected synthetic result"),
        }
    }
    let failed = run
        .failures
        .iter()
        .enumerate()
        .filter(|(i, failure)| (*i == COMMAND) == command && failure.is_some())
        .count();
    assert_eq!(s.lost[CPU], failed);
    s
}

// Offline feasibility only. If a command retry followed a short ambient
// read, could exactly those two calls have finished in the opposite order
// before the same live interruption? Never feed this answer to the chooser.
fn retry_margins(run: &Run) -> Vec<u128> {
    let command_cpu = |c: &Call| c.row == COMMAND && c.stage == CPU;
    let first = run.calls.iter().find(|c| command_cpu(c)).unwrap();
    run.calls
        .windows(2)
        .filter_map(|pair| {
            let [read, retry] = pair else { unreachable!() };
            if read.row == COMMAND
                || read.stage != 1
                || read.result != "done"
                // Adjacent calls in the trace can span a live arrival
                // and another IDLE. Only swap consecutive idle slots.
                || retry.start != read.start + MIN_GAP
                || first.end > read.start
                || !command_cpu(retry)
                || retry.result != "dropped"
            {
                return None;
            }
            let finish =
                read.start + (retry.due - retry.start).max(MIN_GAP) + (read.end - read.start);
            (finish < retry.end).then(|| (retry.end - finish).as_millis())
        })
        .collect()
}

// A successful comparison never appears in retry_margins. Use its actual
// duration and that of a pending ambient read to test both orders offline.
// Another short job (e.g. a signal) may actually run after the comparison.
fn served_pair_margin_ms(run: &Run) -> u128 {
    let cpu = run
        .calls
        .iter()
        .find(|c| c.row == COMMAND && c.stage == CPU && c.result == "done")
        .unwrap();
    let read = run
        .calls
        .iter()
        .find(|c| {
            run.clips[c.row].kind == TALK
                && c.stage == 1
                && c.result == "done"
                && run.arrivals[c.row] <= cpu.start
                && c.start >= cpu.end
        })
        .unwrap();
    let next = *run.arrivals.iter().find(|&&at| at > cpu.start).unwrap();
    let budget = next - cpu.start;
    let long = cpu.end - cpu.start;
    let short = read.end - read.start;
    let cpu_first = long.max(MIN_GAP) + short;
    let read_first = short.max(MIN_GAP) + long;
    assert!(cpu_first < budget && budget < read_first);
    let spare = (budget - cpu_first).as_millis();
    let last = run
        .calls
        .iter()
        .filter(|c| c.start >= cpu.start && c.start < next)
        .max_by_key(|c| c.end)
        .unwrap();
    eprintln!(
        "RW19 pair_ms cpu_first_spare={spare} read_first_overrun={} observed_last={} observed_spare={}",
        (read_first - budget).as_millis(),
        STAGES[last.stage],
        (next - last.end).as_millis()
    );
    spare
}

#[tokio::test(start_paused = true)]
async fn rw19_one_command_during_fixed_refill_and_after_drain() -> Result<(), BrainError> {
    const ROWS: usize = 44;
    for period in [6, 10, 14] {
        let run = simulate(
            calendar(period, ROWS),
            period * ROWS as u64,
            CPU_MS,
            SIGNAL_MS,
            true,
        )
        .await?;
        let command = service(&run, true);
        let background = service(&run, false);
        let margins = retry_margins(&run);
        let times = command_times(&run.calls, run.arrivals[COMMAND]);
        eprintln!(
            "RW19 period_s={period} command={command:?} background={background:?} swap_margin_ms={margins:?} order_ms={times:?}"
        );
        assert_eq!(command.jobs, [2, 1, 1, 4]);
        assert_eq!(command.before[SIGNAL], 4);
        assert_eq!(&command.before[..2], &[2, 1]);
        assert_eq!(background.lost[SIGNAL], 0);
        assert_eq!(background.lost[1], 0);
        match period {
            // A single short call fits. No long call can finish between
            // live arrivals, irrespective of scheduling order.
            6 => {
                assert!(Duration::from_secs(period) - IDLE < Duration::from_millis(CPU_MS));
                assert_eq!(command.before[CPU] + background.before[CPU], 0);
                assert!(margins.is_empty());
            }
            // Check the capacity for both jobs and the actual service
            // separately. No need to reproduce an unsuccessful retry.
            10 => {
                let headroom =
                    Duration::from_secs(period) - IDLE - Duration::from_millis(CPU_MS + 215);
                let served = served_pair_margin_ms(&run);
                let largest = margins.into_iter().fold(served, u128::max);
                assert!(largest <= headroom.as_millis());
                assert_eq!(background.before[1], background.jobs[1]);
                assert_eq!(command.before, command.jobs);
                assert_eq!(command.lost, [0; 4]);
                assert_eq!(background.lost, [0; 4]);
                assert!(background.before[CPU] > 0);
            }
            _ => {
                assert_eq!(command.before, command.jobs);
                assert_eq!(background.before, background.jobs);
                assert_eq!(command.canceled, [0; 4]);
                assert_eq!(background.canceled, [0; 4]);
            }
        }
    }
    Ok(())
}

// The normal simulate() calendar accepts whole seconds. Move only the
// three deliveries after the command, keeping the grant cadence, the
// remaining arrivals, the payloads and the observation horizon fixed.
async fn burst(last_ms: u64) -> Result<(bool, usize), BrainError> {
    const ROWS: usize = 12;
    const PERIOD: u64 = 14;
    let clips = calendar(PERIOD, ROWS);
    let mut due: Vec<_> = clips.iter().map(|c| Duration::from_secs(c.due)).collect();
    for (i, ms) in [13_500, 24_000, last_ms].into_iter().enumerate() {
        due[COMMAND + i + 1] = due[COMMAND] + Duration::from_millis(ms);
    }
    let lane = Arc::new(Lane {
        clips,
        cost: [215, 215, CPU_MS, SIGNAL_MS],
        residual: true,
        calls: Mutex::default(),
    });
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    let control = AmbientControlStatus::default();
    let mut session = brain.review.pair_session(0, brain.now(), control).unwrap();
    advance(Duration::from_secs(10)).await;
    let start = Instant::now();
    let mut arrivals = Vec::new();
    let feed = async {
        for sec in 0..PERIOD * ROWS as u64 {
            sleep_until(start + Duration::from_secs(sec)).await;
            let grant = session.renew(&control, brain.now()).unwrap();
            assert!(nexa_proto::pair::incomplete::enabled(&grant));
            let i = arrivals.len();
            if let Some(&at) = due.get(i).filter(|d| d.as_secs() == sec) {
                sleep_until(start + at).await;
                admit(&brain, &mut session, &grant, i, lane.clips[i]);
                arrivals.push(Instant::now());
            }
        }
        sleep_until(start + Duration::from_secs(PERIOD * ROWS as u64)).await;
        brain.shutdown();
    };
    // The delivery wins an exact tie with an RPC completion, as in RW3.
    tokio::join!(biased; feed, brain.run_command_review());
    assert_eq!(arrivals.len(), ROWS);
    let calls = std::mem::take(&mut *lane.calls.lock().unwrap());
    let failures = metrics::verify(&brain, &lane.clips, &calls, &arrivals);
    assert!(failures.iter().all(Option::is_none));

    // Verify the actual named view. Counting signal calls alone cannot
    // distinguish a dropped retry from a terminally missing partner.
    let query = json!({
        "view":"private_review", "room_id":ROOMS[lane.clips[COMMAND].room],
        "before":0, "revision":brain.review.lock().generation.clone()
    });
    let page = brain
        .review
        .transcript_page(&query.to_string(), brain.now())
        .unwrap();
    let document: Value = serde_json::from_str(&page).unwrap();
    let direct = document["rows"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["kind"] == DIRECT)
        .unwrap();
    let views = &direct["signal_trials"];
    for view in ["neutral", "peak", "hp100"] {
        assert_eq!(views[view]["status"], "done");
    }
    let other = &views["other_neutral"];
    let complete = other["status"] == "done";
    if !complete {
        assert_eq!(other["status"], "unavailable");
        assert_eq!(other["failure"], "interrupted");
    }
    let done = calls.iter().filter(|c| c.result == "done").count();
    let times = command_times(&calls, arrivals[COMMAND]);
    eprintln!(
        "RW19 burst_last_ms={last_ms} other_done={complete} done={done}/63 calls={} order_ms={times:?}",
        calls.len()
    );
    Ok((complete, done))
}

#[tokio::test(start_paused = true)]
async fn rw19_other_channel_at_a_burst_boundary() -> Result<(), BrainError> {
    let mut outcomes = Vec::new();
    for last_ms in [34_500, 34_649, 34_650, 34_651] {
        outcomes.push(burst(last_ms).await?);
    }
    // One command with eight jobs and eleven conversations with five each.
    // Preserve the opposite channel and every background job. The
    // consumer may change the order or the number of canceled attempts.
    assert_eq!(outcomes, [(true, 63); 4]);
    Ok(())
}
