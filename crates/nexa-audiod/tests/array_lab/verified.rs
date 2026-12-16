//! PR2: one fresh four-room array per arm and service order.
use super::*;
use nexa_proto::v1::{AudioUtterance, MicrophoneRoomStatus};
use tracing_subscriber::layer::SubscriberExt;

#[path = "verified/evidence.rs"]
mod evidence;
#[path = "verified/grid.rs"]
mod grid;

use evidence::{Calls, Trace, Verifier};
use grid::{Arm, Bank, Case, FRAMES, Goal, PRIMARY, PULSE, grid};

fn slot(room: &str) -> usize {
    ROOMS.iter().position(|&name| name == room).unwrap()
}

async fn settle(service: &Service, trace: &Trace) -> Vec<MicrophoneRoomStatus> {
    loop {
        let rows = service
            .get_microphones(Request::new(Empty {}))
            .await
            .unwrap()
            .into_inner()
            .microphones;
        assert_eq!(rows.len(), 4);
        let ready = {
            let observed = trace.0.lock().unwrap();
            rows.iter()
                .all(|m| observed.settled(slot(&m.room_id), m.wake.as_ref().unwrap()))
        };
        if ready {
            return rows;
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
}

struct TrialResult {
    first: Option<usize>,
    clear: Option<usize>,
    intact: bool,
    copies: usize,
    secondary: usize,
    primary: Vec<Value>,
    details: Value,
}

struct Evidence {
    trace: Trace,
    calls: Calls,
    inputs: Arc<[Input; 4]>,
}

impl Evidence {
    fn validate(
        &self,
        case: Case,
        arm: Arm,
        snapshot: Vec<MicrophoneRoomStatus>,
        received: &[(AudioUtterance, Instant)],
    ) -> TrialResult {
        let observed = self.trace.0.lock().unwrap();
        let mut calls = self.calls.lock().unwrap().clone();
        calls.sort();
        let mut rooms = BTreeMap::new();
        for m in snapshot {
            let room = slot(&m.room_id);
            assert_eq!(m.frames_captured as usize, FRAMES);
            assert_eq!(m.recoveries, 0);
            let w = m.wake.unwrap();
            assert_eq!(w.guard_blocked_frames + w.playback_blocked_frames, 0);
            assert_eq!(
                w.published as usize,
                received
                    .iter()
                    .filter(|(u, _)| u.room_id == m.room_id)
                    .count()
            );
            let scores = observed.check(case, arm, room, &calls);
            let row = json!({"scores":scores, "pcm":measured::sha(&self.inputs[room].pcm),
                "detected":w.detected,"no_speech":w.no_speech,"incomplete":w.incomplete,
                "yielded":w.yielded,"selected":w.selected,"recovered":w.recovered,
                "published":w.published,"dropped":w.dropped});
            assert!(rooms.insert(m.room_id, row).is_none());
        }
        // Every extra clip corresponds one-to-one to a verified interval
        // unless a later primary invalidated the pending publication.
        let verified = calls.iter().map(|c| c.row()).collect::<Vec<_>>();
        let mut extra = Vec::new();
        let mut primary = Vec::new();
        let mut sent = Vec::new();
        for (u, at) in received {
            let (clip, row) = observed.publication(&self.inputs, case, u, *at);
            if u.kind() == UtteranceKind::MultiRateWake {
                extra.push(clip);
            } else {
                let mut comparable = row.clone();
                comparable.as_object_mut().unwrap().remove("wall_ms");
                primary.push(comparable);
            }
            sent.push(row);
        }
        calls.retain(|clip| case.accepts(clip.room) && !case.delayed);
        extra.sort();
        assert_eq!(extra, calls);
        let first = received.first().map(|(u, _)| slot(&u.room_id));
        let clear = first.filter(|_| !received[0].0.ambiguous_source);
        let intact = sent
            .first()
            .is_some_and(|r| r["complete"] == true && r["cut"] == false);
        let details = json!({"rooms":rooms,"evidence":observed.row(case),"verified_inputs":verified,
            "published":sent,"first":first.map(|room| ROOMS[room])});
        TrialResult {
            first,
            clear,
            intact,
            copies: received.len(),
            secondary: extra.len(),
            primary,
            details,
        }
    }
}

async fn trial(case: Case, inputs: Arc<[Input; 4]>, arm: Arm, order: [usize; 4]) -> TrialResult {
    let service = simulated_service();
    let mut events = service
        .subscribe_utterances(Request::new(SubscribeUtterancesRequest::default()))
        .await
        .unwrap()
        .into_inner();
    let (tx, mut rx) = mpsc::unbounded_channel();
    let reader = tokio::spawn(async move {
        while let Some(event) = events.next().await {
            tx.send((event.unwrap(), Instant::now())).unwrap();
        }
    });
    let arbiter = WakeArbiter::default();
    let witnesses = Evidence {
        trace: Trace::default(),
        calls: Calls::default(),
        inputs,
    };
    // Scoped subscriber on a current-thread runtime. Only model callbacks
    // run off-thread. Counter agreement verifies the observer itself.
    let _scope = tracing::subscriber::set_default(
        tracing_subscriber::registry().with(witnesses.trace.clone()),
    );
    let shadow = Arc::new(SharedShadow::new(Verifier {
        case,
        calls: witnesses.calls.clone(),
        inputs: witnesses.inputs.clone(),
    }));
    let mut drivers: [Driver; 4] = std::array::from_fn(|room| {
        Driver::spawn_with(
            room,
            witnesses.inputs[room].clone(),
            service.clone(),
            arbiter.clone(),
            |primary| Bank::new(primary, case.extra(arm, room)),
            shadow.clone(),
        )
    });
    for driver in &mut drivers {
        assert_eq!(driver.ready.recv().await, Some(0));
    }
    let start = Instant::now();
    for frame in 0..FRAMES {
        // No primary on this trial before the verifier actually saw the
        // desk interval. Waiting on a frame index alone would race dispatch.
        if case.delayed && frame == 60 && arm.enabled(0) {
            tokio::time::timeout(Duration::from_millis(400), async {
                while witnesses.calls.lock().unwrap().is_empty() {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
        }
        witnesses.trace.0.lock().unwrap().frame = frame;
        for room in order {
            drivers[room].advance(frame, false).await;
        }
    }
    assert!(start.elapsed() < Duration::from_millis(1500));
    let (snapshot, received) = tokio::time::timeout(Duration::from_millis(1850), async {
        let snapshot = settle(&service, &witnesses.trace).await;
        let count: u64 = snapshot
            .iter()
            .map(|m| m.wake.as_ref().unwrap().published)
            .sum();
        let mut received = Vec::new();
        for _ in 0..count {
            received.push(rx.recv().await.unwrap());
        }
        (snapshot, received)
    })
    .await
    .unwrap();
    for d in &drivers {
        d.shutdown.send_replace(true);
    }
    for d in drivers {
        d.worker.await.unwrap();
    }
    drop(service);
    reader.await.unwrap();
    assert!(rx.recv().await.is_none());
    witnesses.validate(case, arm, snapshot, &received)
}

#[derive(Default)]
struct Totals {
    waves: usize,
    deliveries: usize,
    extra: usize,
    duplicate_waves: usize,
    controls: usize,
    wrong_clear: usize,
    misses: usize,
    gains: usize,
    losses: usize,
    changed_primary: usize,
    order_changes: usize,
}

impl Totals {
    fn observe(&mut self, case: Case, row: &TrialResult, base: &TrialResult) -> Value {
        let target = match case.goal {
            Goal::Room(i) => Some(i),
            _ => None,
        };
        let control = matches!(case.goal, Goal::Control);
        let duplicate = row.copies > 1;
        let miss = target.is_some() && row.first.is_none();
        let wrong = row.clear.is_some() && !control && row.clear != target;
        let exposure = control && row.copies > 0;
        let success =
            |r: &TrialResult| target.is_some() && r.clear == target && r.intact && r.copies == 1;
        let gain = success(row) && !success(base);
        let loss = success(base) && !success(row);
        let changed = row.primary != base.primary;
        self.waves += 1;
        self.deliveries += row.copies;
        self.extra += row.secondary;
        self.duplicate_waves += usize::from(duplicate);
        self.controls += usize::from(exposure);
        self.wrong_clear += usize::from(wrong);
        self.misses += usize::from(miss);
        self.gains += usize::from(gain);
        self.losses += usize::from(loss);
        self.changed_primary += usize::from(changed);
        json!({"target":target.map(|i|ROOMS[i]),"control":control,
            "deliveries":row.copies,"secondary":row.secondary,"duplicate":duplicate,
            "intact_first":row.intact,"success":success(row),"wrong_clear":wrong,"exposure":exposure,"miss":miss,"gain":gain,"loss":loss,
            "changed_primary":changed})
    }

    fn summary(&self) -> Value {
        assert_eq!(self.waves, 48);
        let blocked = self.duplicate_waves
            + self.controls
            + self.wrong_clear
            + self.losses
            + self.changed_primary
            + self.order_changes
            > 0;
        json!({"waves":self.waves,"deliveries":self.deliveries,"extra":self.extra,
        "duplicate_waves":self.duplicate_waves,"control_exposures":self.controls,
        "wrong_clear":self.wrong_clear,"misses":self.misses,"gains":self.gains,
        "losses":self.losses,"changed_primary":self.changed_primary,
        "order_changes":self.order_changes,"blocked":blocked})
    }
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "PR2. Synthetic only. See tests-v2/voice_lab/ARRAY_VERIFIED.md"]
async fn synthetic_array_verified() {
    const ARMS: [Arm; 3] = [Arm::Primary, Arm::Desk, Arm::All];
    let mut totals = ARMS.map(|_| Totals::default());
    for case in grid() {
        let inputs = Arc::new(case.inputs());
        let mut first_order = [None; 3];
        for (reverse, order) in [(false, [0, 1, 2, 3]), (true, [3, 2, 1, 0])] {
            let mut baseline = None;
            for (i, arm) in ARMS.into_iter().enumerate() {
                let row = tokio::time::timeout(
                    Duration::from_secs(8),
                    trial(case, inputs.clone(), arm, order),
                )
                .await
                .unwrap();
                let changes = totals[i].observe(case, &row, baseline.as_ref().unwrap_or(&row));
                let changed = reverse && first_order[i] != row.clear;
                totals[i].order_changes += usize::from(changed);
                first_order[i] = row.clear;
                println!(
                    "PR2 {}",
                    json!({"case":case.tag,"arm":arm.tag(),"reverse":reverse,
                    "result":row.details,"comparison":changes,"order_change":changed})
                );
                if i == 0 {
                    baseline = Some(row);
                }
            }
        }
    }
    let summary = ARMS
        .map(Arm::tag)
        .into_iter()
        .zip(totals.map(|t| t.summary()))
        .collect::<BTreeMap<_, _>>();
    println!("PR2 {}", json!({"complete":true,"summary":summary}));
}

#[tokio::test(flavor = "current_thread")]
async fn rejected_shadow_leaves_a_counted_drop_and_no_delivery() {
    let case = grid()
        .into_iter()
        .find(|c| c.tag == "control_rejected")
        .unwrap();
    let row = tokio::time::timeout(
        Duration::from_secs(5),
        trial(case, Arc::new(case.inputs()), Arm::Desk, [0, 1, 2, 3]),
    )
    .await
    .unwrap();
    assert_eq!(row.copies, 0);
    assert_eq!(row.details["verified_inputs"].as_array().unwrap().len(), 1);
    assert_eq!(
        row.details["evidence"]["drops"],
        json!([{
            "room":"escritorio","stage":"secondary_verification","cause":"empty_text"
        }])
    );
}

#[test]
fn a_correct_first_room_cannot_hide_duplicates_or_truncated_speech() {
    let case = grid()[0];
    let result = |copies, intact| TrialResult {
        first: Some(0),
        clear: Some(0),
        copies,
        intact,
        secondary: 0,
        primary: vec![],
        details: Value::Null,
    };
    let mut totals = Totals::default();
    let base = result(1, true);
    for bad in [result(2, true), result(1, false)] {
        assert_eq!(totals.observe(case, &bad, &base)["loss"], true);
    }
    assert_eq!(totals.losses, 2);
    assert_eq!(totals.duplicate_waves, 1);
    assert_eq!(totals.gains, 0);
}
