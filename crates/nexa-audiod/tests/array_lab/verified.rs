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

// The dispatchers are thread-local but registration of a tracing callsite is
// shared by the test binary. A first concurrent hit without a subscriber can
// suppress a witness event. Isolate the short fixtures that exercise the
// same callsites. Each fixture still drives its four rooms concurrently.
pub(crate) static PIPELINE_FIXTURE: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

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
    first_secondary: bool,
    clear: Option<usize>,
    intact: bool,
    copies: usize,
    secondary: usize,
    primary: Vec<Value>,
    details: Value,
}

struct Evidence {
    election: bool,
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
            assert!(
                observed.settled(room, &w),
                "inconsistent final evidence in {}",
                m.room_id
            );
            assert_eq!(w.guard_blocked_frames + w.playback_blocked_frames, 0);
            assert_eq!(
                w.published as usize,
                received
                    .iter()
                    .filter(|(u, _)| u.room_id == m.room_id)
                    .count()
            );
            let scores = observed.check(case, arm, room, &calls, self.election);
            let row = json!({"scores":scores, "pcm":measured::sha(&self.inputs[room].pcm),
                "detected":w.detected,"no_speech":w.no_speech,"incomplete":w.incomplete,
                "yielded":w.yielded,"selected":w.selected,"recovered":w.recovered,
                "published":w.published,"dropped":w.dropped});
            assert!(rooms.insert(m.room_id, row).is_none());
        }
        // Every extra clip corresponds one-to-one to a verified interval
        // unless the trace establishes why that room lost delivery.
        let verified = calls.iter().map(|c| c.row()).collect::<Vec<_>>();
        let mut extra = Vec::new();
        let mut primary = Vec::new();
        let mut sent = Vec::new();
        for (u, at) in received {
            let (clip, row) = observed.publication(&self.inputs, case, u, *at, self.election);
            if u.kind() == UtteranceKind::MultiRateWake {
                extra.push(clip);
            } else {
                let mut comparable = row.clone();
                comparable.as_object_mut().unwrap().remove("wall_ms");
                primary.push(comparable);
            }
            sent.push(row);
        }
        observed.reconcile(case, self.election, &calls, &extra);
        let first = received.first().map(|(u, _)| slot(&u.room_id));
        let clear = first.filter(|_| !received[0].0.ambiguous_source);
        let first_secondary = received
            .first()
            .is_some_and(|(u, _)| u.kind() == UtteranceKind::MultiRateWake);
        let intact = sent
            .first()
            .is_some_and(|r| r["complete"] == true && r["cut"] == false);
        let details = json!({"rooms":rooms,"evidence":observed.row(case),"verified_inputs":verified,
            "published":sent,"first":first.map(|room| ROOMS[room])});
        TrialResult {
            first,
            first_secondary,
            clear,
            intact,
            copies: received.len(),
            secondary: extra.len(),
            primary,
            details,
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Selection {
    Ordinary,
    Election,
    RoomVeto,
}

async fn trial(
    case: Case,
    inputs: Arc<[Input; 4]>,
    arm: Arm,
    order: [usize; 4],
    selection: Selection,
) -> TrialResult {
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
    let arbiter = match selection {
        Selection::Ordinary => WakeArbiter::default(),
        Selection::Election => WakeArbiter::synthetic_secondary(),
        Selection::RoomVeto => WakeArbiter::synthetic_room_veto(),
    };
    let witnesses = Evidence {
        election: selection != Selection::Ordinary,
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
    wrong_inherited: usize,
    wrong_new_primary: usize,
    wrong_new_secondary: usize,
    misses: usize,
    gains: usize,
    losses: usize,
    changed_primary: usize,
    order_changes: usize,
    first_order_changes: usize,
}

impl Totals {
    fn compare_orders(
        &mut self,
        forward: (Option<usize>, Option<usize>),
        reverse: &TrialResult,
    ) -> (bool, bool) {
        let changed = forward.0 != reverse.clear;
        let first_changed = forward.1 != reverse.first;
        self.order_changes += usize::from(changed);
        self.first_order_changes += usize::from(first_changed);
        (changed, first_changed)
    }

    fn observe(&mut self, case: Case, row: &TrialResult, base: &TrialResult) -> Value {
        let target = match case.goal {
            Goal::Room(i) => Some(i),
            _ => None,
        };
        let control = matches!(case.goal, Goal::Control);
        let duplicate = row.copies > 1;
        let miss = target.is_some() && row.first.is_none();
        let wrong = row.clear.is_some() && !control && row.clear != target;
        // Same reference case AND service order. A second publication
        // cannot determine the origin of the first, even if it is tempo.
        let inherited = wrong && row.clear == base.clear;
        let new_primary = wrong && !inherited && !row.first_secondary;
        let new_secondary = wrong && !inherited && row.first_secondary;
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
        self.wrong_inherited += usize::from(inherited);
        self.wrong_new_primary += usize::from(new_primary);
        self.wrong_new_secondary += usize::from(new_secondary);
        self.misses += usize::from(miss);
        self.gains += usize::from(gain);
        self.losses += usize::from(loss);
        self.changed_primary += usize::from(changed);
        json!({"target":target.map(|i|ROOMS[i]),"control":control,
            "deliveries":row.copies,"secondary":row.secondary,"duplicate":duplicate,
            "intact_first":row.intact,"success":success(row),"first_secondary":row.first_secondary,
            "wrong_clear":wrong,"wrong_inherited":inherited,"wrong_new_primary":new_primary,
            "wrong_new_secondary":new_secondary,"exposure":exposure,"miss":miss,"gain":gain,"loss":loss,
            "changed_primary":changed})
    }

    fn summary(&self) -> Value {
        assert_eq!(self.waves, 48);
        assert_eq!(
            self.wrong_clear,
            self.wrong_inherited + self.wrong_new_primary + self.wrong_new_secondary
        );
        let blocked = self.duplicate_waves
            + self.controls
            + self.wrong_clear
            + self.losses
            + self.changed_primary
            + self.order_changes
            > 0;
        json!({"waves":self.waves,"deliveries":self.deliveries,"extra":self.extra,
        "duplicate_waves":self.duplicate_waves,"control_exposures":self.controls,
        "wrong_clear":self.wrong_clear,"wrong_inherited":self.wrong_inherited,
        "wrong_new_primary":self.wrong_new_primary,"wrong_new_secondary":self.wrong_new_secondary,
        "misses":self.misses,"gains":self.gains,
        "losses":self.losses,"changed_primary":self.changed_primary,
        "order_changes":self.order_changes,"first_order_changes":self.first_order_changes,
        "blocked":blocked})
    }
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "PR2. Synthetic only. See tests-v2/voice_lab/ARRAY_VERIFIED.md"]
async fn synthetic_array_verified() {
    matrix(Selection::Ordinary).await;
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "PR3. Opt-in secondary selection on deterministic synthetic inputs"]
async fn synthetic_array_election() {
    matrix(Selection::Election).await;
}

#[tokio::test(flavor = "current_thread")]
#[ignore = "PR4. Synthetic veto, no new source or authorization"]
async fn synthetic_array_veto() {
    matrix(Selection::RoomVeto).await;
}

async fn matrix(selection: Selection) {
    let suite = match selection {
        Selection::Ordinary => "PR2",
        Selection::Election => "PR3",
        Selection::RoomVeto => "PR4",
    };
    const ARMS: [Arm; 3] = [Arm::Primary, Arm::Desk, Arm::All];
    let mut totals = ARMS.map(|_| Totals::default());
    for case in grid() {
        let inputs = Arc::new(case.inputs());
        let mut first_order = [(None, None); 3];
        for (reverse, order) in [(false, [0, 1, 2, 3]), (true, [3, 2, 1, 0])] {
            let mut baseline = None;
            for (i, arm) in ARMS.into_iter().enumerate() {
                let row = tokio::time::timeout(
                    Duration::from_secs(8),
                    trial(case, inputs.clone(), arm, order, selection),
                )
                .await
                .unwrap();
                let changes = totals[i].observe(case, &row, baseline.as_ref().unwrap_or(&row));
                let (changed, first_changed) = if reverse {
                    totals[i].compare_orders(first_order[i], &row)
                } else {
                    first_order[i] = (row.clear, row.first);
                    (false, false)
                };
                println!(
                    "{suite} {}",
                    json!({"case":case.tag,"arm":arm.tag(),"reverse":reverse,
                    "result":row.details,"comparison":changes,"order_change":changed,
                    "first_order_change":first_changed})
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
    println!("{suite} {}", json!({"complete":true,"summary":summary}));
}

#[tokio::test(flavor = "current_thread")]
async fn two_verified_rooms_share_one_delivery_in_either_service_order() {
    let _fixture = PIPELINE_FIXTURE.lock().await;
    let case = grid().into_iter().find(|c| c.tag == "pair_desk").unwrap();
    let inputs = Arc::new(case.inputs());
    for order in [[0, 1, 2, 3], [3, 2, 1, 0]] {
        let row = tokio::time::timeout(
            Duration::from_secs(5),
            trial(case, inputs.clone(), Arm::All, order, Selection::Ordinary),
        )
        .await
        .unwrap();
        assert_eq!(row.details["verified_inputs"].as_array().unwrap().len(), 2);
        assert_eq!((row.copies, row.secondary), (1, 1));
        let other = match row.first {
            Some(0) => "hall",
            Some(3) => "escritorio",
            _ => panic!("winner outside the verified pair"),
        };
        assert_eq!(
            row.details["evidence"]["drops"],
            json!([{
                "room":other,"stage":"secondary_publication","cause":"quiet_proof_invalid"
            }])
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn rejected_shadow_leaves_a_counted_drop_and_no_delivery() {
    let _fixture = PIPELINE_FIXTURE.lock().await;
    let case = grid()
        .into_iter()
        .find(|c| c.tag == "control_rejected")
        .unwrap();
    let row = tokio::time::timeout(
        Duration::from_secs(5),
        trial(
            case,
            Arc::new(case.inputs()),
            Arm::Desk,
            [0, 1, 2, 3],
            Selection::Ordinary,
        ),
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
        first_secondary: false,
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

#[test]
fn ambiguous_first_room_change_is_not_a_wrong_clear_or_a_clear_order_change() {
    let mut totals = Totals::default();
    let ambiguous = TrialResult {
        first: Some(3),
        clear: None,
        first_secondary: false,
        copies: 1,
        secondary: 0,
        intact: true,
        primary: vec![],
        details: Value::Null,
    };
    let case = grid()
        .into_iter()
        .find(|c| c.tag == "equal_primary")
        .unwrap();
    totals.observe(case, &ambiguous, &ambiguous);
    assert_eq!(
        totals.compare_orders((None, Some(0)), &ambiguous),
        (false, true)
    );
    assert_eq!(totals.wrong_clear, 0);
    assert_eq!(totals.order_changes, 0);
    assert_eq!(totals.first_order_changes, 1);
    // Same first room, distinct clarity. These metrics are independent.
    assert_eq!(
        totals.compare_orders((Some(3), Some(3)), &ambiguous),
        (true, false)
    );
}

#[test]
fn wrong_attribution_uses_the_first_kind_and_the_same_primary_room() {
    let mut totals = Totals::default();
    let case = grid()[0];
    let result = |room, first_secondary, secondary| TrialResult {
        first: Some(room),
        clear: Some(room),
        first_secondary,
        copies: if secondary == 0 { 1 } else { 2 },
        secondary,
        intact: true,
        primary: vec![],
        details: Value::Null,
    };
    let base = result(3, false, 0);
    // Already wrong with the very same primary. Adding a second, tempo
    // delivery must not move this error into the new-secondary bucket.
    totals.observe(case, &result(3, false, 1), &base);
    assert_eq!((totals.wrong_inherited, totals.wrong_new_secondary), (1, 0));
    totals.observe(case, &result(2, false, 1), &base);
    assert_eq!(
        (totals.wrong_new_primary, totals.wrong_new_secondary),
        (1, 0)
    );
    totals.observe(case, &result(2, true, 1), &base);
    assert_eq!((totals.wrong_clear, totals.wrong_new_secondary), (3, 1));
    totals.observe(case, &result(3, true, 1), &base);
    assert_eq!((totals.wrong_inherited, totals.wrong_new_secondary), (2, 1));
}
