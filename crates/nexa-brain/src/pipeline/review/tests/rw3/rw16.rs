//! RW16. Measure individual signal waits on the production consumer, not
//! just the first/last RPC of a row. The Tokio clock and ML costs are synthetic.
use super::*;

const SIGNAL: usize = 3;
const GROUPS: u64 = 8;
const COST_MS: [u64; 4] = [215, 215, 4573, 383];

fn calendar(period: u64, spread: bool) -> Vec<Clip> {
    let mut clips = Vec::new();
    for i in 0..GROUPS {
        let due = i * period;
        let k = 3 * i as usize;
        // Three distinct rooms per group. The incomplete arrival never
        // resets IDLE. Move just the conversation, preserving every payload.
        clips.push(Clip::new(k, DIRECT, due));
        clips.push(Clip::new(k + 1, CUT, due + 1));
        clips.push(Clip::new(
            k + 2,
            TALK,
            due + if spread { period / 2 } else { 0 },
        ));
    }
    clips.sort_by_key(|c| c.due);
    clips
}

#[derive(Default)]
struct Class {
    admitted: usize,
    cpu_failed: usize,
    before_last: usize,
    closed: usize,
    drained: usize,
    interrupted: usize,
    ready_ms: u128,
    wait_ms: [u128; 4],
    total_ms: u128,
}

fn measure(run: &Run, kind: &str) -> Class {
    let mut m = Class::default();
    let last = *run.arrivals.last().unwrap();
    for (i, clip) in run.clips.iter().enumerate().filter(|(_, c)| c.kind == kind) {
        m.admitted += 1;
        m.cpu_failed += usize::from(run.failures[i].is_some());
        let arrival = run.arrivals[i];
        let calls = run.calls.iter().filter(|c| c.row == i);
        // Both terminal CPU success and failure make the first view eligible.
        let mut ready = calls.clone().rfind(|c| c.stage == CPU).unwrap().end;
        m.ready_ms = m.ready_ms.max((ready - arrival).as_millis());
        let mut views = 0;
        for c in calls.filter(|c| c.stage == SIGNAL) {
            assert!(c.start >= ready);
            assert_eq!(c.due - c.start, Duration::from_millis(COST_MS[SIGNAL]));
            if c.result == "dropped" {
                m.interrupted += 1;
                continue;
            }
            assert_eq!(c.result, "done");
            // The first ready profile is consumed in series order. Only
            // direct clips have other_neutral. Include aborted work and idle
            // holds in elapsed time to the successful attempt's start.
            let slot = views + usize::from(kind != DIRECT && views > 0);
            m.wait_ms[slot] = m.wait_ms[slot].max((c.start - ready).as_millis());
            views += 1;
            ready = c.end;
        }
        // Never infer a profile by position if an attempt exhausted its
        // retries. simulate() also reconciles done counts with archived views.
        assert_eq!(views, clip.jobs(SIGNAL));
        m.before_last += usize::from(ready < last);
        m.closed += usize::from(ready < run.cutoff);
        m.drained += usize::from(ready < run.cutoff + Duration::from_secs(600));
        m.total_ms = m.total_ms.max((ready - arrival).as_millis());
    }
    m
}

#[tokio::test(start_paused = true)]
#[ignore = "RW16 synthetic service curve; aggregate JSON only"]
async fn rw16_signal_latency_during_refill_and_after_drain() -> Result<(), BrainError> {
    // Same 24 authenticated admissions under three loads and two phases.
    // At 12 s, spreading gives only 1 s after IDLE before each next live
    // arrival, too little for a 4573 ms CPU pass even in an empty queue.
    for period in [48, 24, 12] {
        for spread in [false, true] {
            let run = simulate(
                calendar(period, spread),
                GROUPS * period,
                COST_MS[CPU],
                COST_MS[SIGNAL],
                true,
            )
            .await?;
            for kind in [DIRECT, CUT, TALK] {
                let m = measure(&run, kind);
                let record = json!({
                    "period_s": period, "spread": spread, "kind": kind,
                    "admitted": m.admitted, "cpu_failed": m.cpu_failed,
                    "before_last": m.before_last, "closed": m.closed, "drained": m.drained,
                    "interrupted": m.interrupted, "max_ready_ms": m.ready_ms,
                    "max_wait_ms": {
                        "neutral": m.wait_ms[0],
                        "other_neutral": (kind == DIRECT).then_some(m.wait_ms[1]),
                        "peak": m.wait_ms[2], "hp100": m.wait_ms[3],
                    },
                    "max_total_ms": m.total_ms,
                });
                eprintln!("RW16={record}");
                assert_eq!(m.cpu_failed, 0);
                if period == 48 {
                    assert_eq!(m.closed, m.admitted);
                    assert!(m.before_last >= m.admitted - 1);
                }
                if period == 12 && spread {
                    assert_eq!(m.before_last, 0);
                }
                assert_eq!(m.admitted, GROUPS as usize);
                assert_eq!(m.drained, m.admitted);
                assert_eq!(m.wait_ms[1] > 0, kind == DIRECT);
            }
        }
    }
    Ok(())
}

// Use the private page contract both for the presentation cutoff and
// for completion. An RPC that succeeds out of view is not a visible hit.
fn progress(brain: &Brain, room: usize) -> Option<[bool; 3]> {
    let query = json!({
        "view":"private_review", "room_id":ROOMS[room], "before":0,
        "revision":brain.review.lock().generation.clone()
    });
    let page = brain
        .review
        .transcript_page(&query.to_string(), brain.now())
        .unwrap();
    let doc: Value = serde_json::from_str(&page).unwrap();
    let rows = doc["rows"].as_array().unwrap();
    if rows.is_empty() {
        return None;
    }
    assert_eq!(rows.len(), 1);
    let series = &rows[0]["signal_trials"];
    Some(["neutral", "peak", "hp100"].map(|k| {
        assert!(series[k]["status"] == "done" || series[k]["status"] == "pending");
        series[k]["status"] == "done"
    }))
}

async fn ending(margin_ms: u64) -> Result<(), BrainError> {
    // Two intact conversations in different rooms. Same arrival, different
    // audio bounds: the second remains visible 6160 ms longer.
    let lane = Arc::new(Lane {
        clips: [6960, 800]
            .into_iter()
            .enumerate()
            .map(|(i, ms)| Clip {
                ms,
                ..Clip::new(i, TALK, 0)
            })
            .collect(),
        cost: COST_MS,
        residual: false,
        calls: Mutex::default(),
    });
    let dir = tempfile::tempdir()?;
    let brain = open(dir.path(), lane.clone()).await?;
    let mut session = brain
        .review
        .pair_session(0, brain.now(), AmbientControlStatus::default())
        .unwrap();
    advance(Duration::from_secs(10)).await;
    let start = Instant::now();
    let feed = async {
        for (i, clip) in lane.clips.iter().enumerate() {
            admit(&brain, &mut session, &ReviewGrant::default(), i, *clip);
        }
        sleep_until(start + Duration::from_secs(18)).await;
        for room in 0..2 {
            assert_eq!(progress(&brain, room), Some([true, false, false]));
        }
        let expiry = start + Duration::from_secs(u64::from(vault::MAX_HOURS) * 3600 - 60)
            - Duration::from_millis(lane.clips[0].ms);
        let release = expiry - Duration::from_millis(margin_ms);
        // Worst-case veto: a new activity notice every four virtual seconds.
        // No admission, clock jump, expiry override or access to pending work.
        let last = release - IDLE;
        while Instant::now() < last {
            brain.review.activity();
            sleep_until(last.min(Instant::now() + Duration::from_secs(4))).await;
        }
        assert_eq!(Instant::now(), last);
        brain.review.activity();
        sleep_until(release).await;
        assert_eq!(
            brain
                .review
                .lock()
                .window
                .as_ref()
                .unwrap()
                .next_expiry(brain.now()),
            Some(expiry)
        );
        assert_eq!(lane.calls.lock().unwrap().len(), 6);
        assert_eq!(progress(&brain, 0).is_some(), margin_ms > 5000);
        assert_eq!(progress(&brain, 1), Some([true, false, false]));
        // With 2001 ms left for the first row, the shared deadline prevents
        // a second grant until it expires. Two 383 ms calls still fit while
        // the younger row is visible, provided it gets the first grant.
        sleep_until(release + Duration::from_millis(2550)).await;
        let dispatches = lane.calls.lock().unwrap()[6..]
            .iter()
            .map(|c| {
                assert_eq!((c.stage, c.result), (SIGNAL, "done"));
                (c.row, (c.start - release).as_millis())
            })
            .collect::<Vec<_>>();
        // Query at the very last millisecond of visibility and again
        // exactly on its exclusive cutoff. Both clocks advance together.
        let hide = expiry + Duration::from_millis(6160 - 5000);
        sleep_until(hide - Duration::from_millis(1)).await;
        let visible = progress(&brain, 1);
        sleep_until(hide).await;
        assert_eq!(progress(&brain, 1), None);
        eprintln!("RW16 margin_ms={margin_ms} dispatches={dispatches:?} last_visible={visible:?}");
        assert_eq!(visible, Some([true; 3]));
        if margin_ms <= 5000 {
            assert_eq!(
                dispatches,
                [(1, 0), (1, if margin_ms == 2001 { 2001 } else { 1000 })]
            );
        } else {
            assert_eq!(dispatches, [(0, 0), (0, 1000), (1, 2000)]);
        }
        sleep_until(expiry + Duration::from_secs(7)).await;
        let state = brain.review.lock();
        assert_eq!(
            state
                .window
                .as_ref()
                .unwrap()
                .archive
                .as_ref()
                .unwrap()
                .retained_rows(),
            0
        );
        drop(state);
        brain.shutdown();
    };
    tokio::join!(biased; feed,brain.run_command_review());
    Ok(())
}

#[tokio::test(start_paused = true)]
async fn rw16_visible_older_series_keeps_its_place() -> Result<(), BrainError> {
    ending(7001).await
}

#[tokio::test(start_paused = true)]
async fn rw16_invisible_variant_cannot_cost_a_visible_series_its_last_slot()
-> Result<(), BrainError> {
    ending(2001).await
}

#[tokio::test(start_paused = true)]
async fn rw16_exact_page_cutoff_excludes_the_unpresentable_signal() -> Result<(), BrainError> {
    ending(5000).await
}
