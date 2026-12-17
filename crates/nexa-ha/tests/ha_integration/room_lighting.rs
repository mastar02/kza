//! F52. Exercise the real snapshot, WS, service and point-read paths behind
//! one synthetic origin. All scheduling boundaries are observed explicitly.
use super::*;
use nexa_ha::{ActionReceipt, MembershipSource, PendingReceipt, ReviewedGroup};
use std::sync::atomic::AtomicUsize;
use tokio::net::TcpStream;
use tokio::sync::oneshot;
use tokio_tungstenite::WebSocketStream;

const ROOM: &str = "nexa_room.taller";
const GROUP: &str = "light.grupo_taller";
const A: &str = "light.a";
const B: &str = "light.b";
const COSMOS: &str = "switch.taller_cosmos";
const LIMIT: Duration = Duration::from_secs(4);

fn policy() -> ControlPolicy {
    policy_with(|_| {})
}

fn policy_with(restrict: impl FnOnce(&mut HaControlPolicyConfig)) -> ControlPolicy {
    let mut rules = HaControlPolicyConfig::default();
    for id in [A, B, GROUP, COSMOS] {
        rules
            .entities
            .insert(id.into(), vec!["turn_on".into(), "turn_off".into()]);
    }
    restrict(&mut rules);
    let members = vec![A.to_owned(), B.to_owned()];
    rules.groups.insert(GROUP.into(), members.clone());
    rules.room_lighting.insert(
        "taller".into(),
        nexa_config::RoomLightingConfig {
            light_group: GROUP.into(),
            cosmos_switch: COSMOS.into(),
        },
    );
    ControlPolicy::new(rules).with_effects(
        HashMap::new(),
        HashMap::from([(
            GROUP.into(),
            ReviewedGroup {
                members,
                source: MembershipSource::HaState,
            },
        )]),
    )
}

struct House {
    origin: HaOrigin,
    sync: Option<StateSync>,
    ws: WebSocketStream<TcpStream>,
    ha: HaClient,
    control: ControlService,
    deny: Arc<AtomicBool>,
    omit_group: Arc<AtomicBool>,
    tick: u64,
}

impl House {
    async fn start(point_precheck: bool, refresh_s: u64) -> Self {
        Self::with_status(point_precheck, refresh_s, 200).await
    }

    async fn with_status(point_precheck: bool, refresh_s: u64, service_status: u16) -> Self {
        let mut origin = HaOrigin::start().await;
        let deny = Arc::new(AtomicBool::new(false));
        let blocked = deny.clone();
        let omit_group = Arc::new(AtomicBool::new(false));
        let omit = omit_group.clone();
        let revision = AtomicUsize::new(0);
        let group = json!({"entity_id":[A,B]});
        // All start OFF. Even an already-satisfied stop needs a NEW
        // observation. Only the test's deltas can change these initial rows.
        for id in [A, B, COSMOS, GROUP] {
            mount_state(
                &origin.http,
                id,
                "off",
                if id == GROUP {
                    group.clone()
                } else {
                    json!({})
                },
            )
            .await;
        }
        authenticated("GET", "/api/states")
            .respond_with(move |_: &wiremock::Request| {
                if blocked.load(Ordering::SeqCst) {
                    return response(403);
                }
                let mut attrs = group.clone();
                attrs["revision"] = json!(revision.fetch_add(1, Ordering::SeqCst) + 1);
                let mut rows = Vec::with_capacity(4);
                if !omit.load(Ordering::SeqCst) {
                    rows.push(entity(GROUP, "off", attrs));
                }
                rows.extend([A, B, COSMOS].map(|id| entity(id, "off", json!({}))));
                response(200).set_body_json(rows)
            })
            .mount(&origin.http)
            .await;
        for (id, domain) in [(A, "light"), (B, "light"), (COSMOS, "switch")] {
            for action in ["turn_on", "turn_off"] {
                authenticated("POST", &format!("/api/services/{domain}/{action}"))
                    .and(body_json(json!({"entity_id":id})))
                    .respond_with(response(service_status))
                    .mount(&origin.http)
                    .await;
            }
        }
        let mut settings = config(origin.url.clone());
        settings.timeout_ms = 10_000;
        settings.full_refresh_interval_s = refresh_s;
        settings.unavailable_precheck_enabled = !point_precheck;
        let ha = HaClient::new(&settings, TOKEN).expect("client");
        let sync = Some(StateSync::start(&ha));
        let ws = origin.sessions.recv().await.expect("WS");
        wait_for(|| {
            ha.frame()
                .entity(GROUP, Instant::now())
                .is_ok_and(|e| e.attributes()["revision"] == 2)
        })
        .await;
        let control = ControlService::with_confirmation(ha.clone(), policy(), LIMIT);
        Self {
            origin,
            sync,
            ws,
            ha,
            control,
            deny,
            omit_group,
            tick: 0,
        }
    }

    fn submit(&self, op: Operation) -> PendingReceipt {
        self.control
            .submit_with_clock(req("desk", ROOM, op), || 1)
            .expect("submit")
    }

    async fn sent(&self, action: &str, ids: &[&str]) {
        // Inspect every POST, including attempts that missed a registered
        // mock. A correct entity alone does not establish the requested action.
        // Tokio is frozen even while this future keeps yielding.
        let deadline = std::time::Instant::now() + Duration::from_secs(6);
        loop {
            let trace = self.origin.http.received_requests().await.expect("trace");
            let posts = trace
                .iter()
                .filter(|r| r.method == "POST")
                .collect::<Vec<_>>();
            if posts.len() >= ids.len() {
                assert_eq!(posts.len(), ids.len());
                for (request, &id) in posts.into_iter().zip(ids) {
                    let domain = if id == COSMOS { "switch" } else { "light" };
                    assert_eq!(
                        request.url.path(),
                        format!("/api/services/{domain}/{action}")
                    );
                    assert_eq!(request.url.query(), None);
                    assert_eq!(
                        request.body_json::<Value>().expect("service body"),
                        json!({"entity_id":id})
                    );
                }
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "waiting for {action} POSTs: saw {} of {}",
                posts.len(),
                ids.len()
            );
            tokio::task::yield_now().await;
        }
    }

    async fn only_snapshots(&self, expected: usize) {
        let trace = self.origin.http.received_requests().await.expect("trace");
        let mut count = 0;
        for request in trace.iter().filter(|r| r.method == "GET") {
            assert_eq!(request.url.path(), "/api/states");
            assert_eq!(request.url.query(), None);
            count += 1;
        }
        assert_eq!(count, expected);
    }

    async fn publish(&mut self, id: &str, state: &str, tag: u64) {
        time::advance(Duration::from_millis(1)).await;
        let mut attrs = json!({"tag":tag});
        if id == GROUP {
            attrs["entity_id"] = json!([A, "light.foreign"]);
        }
        delta(&mut self.ws, id, entity(id, state, attrs)).await;
        wait_for(|| {
            self.ha
                .frame()
                .entity(id, Instant::now())
                .is_ok_and(|e| e.state() == state && e.attributes().get("tag") == Some(&json!(tag)))
        })
        .await;
    }

    // The POST can reach wiremock before its response reaches the caller
    // and starts the WS grace timer. Advance only with acknowledged WS
    // traffic unrelated to this room, then freeze on the actual GET gate.
    async fn await_read(&mut self, mut arrived: oneshot::Receiver<()>) {
        let limit = Instant::now() + Duration::from_millis(500);
        loop {
            match arrived.try_recv() {
                Ok(()) => return,
                Err(oneshot::error::TryRecvError::Closed) => panic!("GET gate closed"),
                Err(oneshot::error::TryRecvError::Empty) => {}
            }
            assert!(
                Instant::now() < limit,
                "expected a pending confirmation GET"
            );
            self.tick += 1;
            self.publish("sensor.f52_clock", "ok", self.tick).await;
            time::advance(Duration::from_millis(9)).await;
        }
    }
}

fn effects(receipt: &ActionReceipt, action: &str, expected: [ActionStatus; 3]) {
    assert_eq!(receipt.entity_id, ROOM);
    assert_eq!(receipt.operation, action);
    let order = match action {
        "turn_on" => [A, B, COSMOS],
        "turn_off" => [COSMOS, A, B],
        _ => panic!("unexpected action"),
    };
    assert_eq!(receipt.effects.len(), order.len());
    for ((effect, id), status) in receipt.effects.iter().zip(order).zip(expected) {
        assert_eq!(effect.entity_id, id);
        assert_eq!(effect.operation, action);
        assert_eq!(effect.status, status, "{id}");
    }
}

#[tokio::test]
async fn unavailable_observation_stops_only_the_explicit_room_before_dispatch() {
    paused(async {
        let mut house = House::start(false, 60).await;
        let plain = ControlService::new(house.ha.clone(), policy());
        let zero = ControlService::with_confirmation(house.ha.clone(), policy(), Duration::ZERO);
        for service in [&plain, &zero] {
            assert_eq!(
                status(service, "disabled", ROOM, Operation::TurnOn).await,
                ActionStatus::NotSent(NotSentReason::StateUnverified)
            );
        }
        house.sync.take().expect("running").stop().await;
        assert_eq!(
            status(&house.control, "stopped", ROOM, Operation::TurnOff).await,
            ActionStatus::NotSent(NotSentReason::StateUnverified)
        );
        house.sent("turn_on", &[]).await;
        assert_eq!(
            status(&plain, "group", GROUP, Operation::TurnOn).await,
            ActionStatus::Accepted
        );
        house.sent("turn_on", &[A, B]).await;
    })
    .await;
}

#[tokio::test]
async fn missing_any_grant_blocks_the_entire_room_in_either_direction() {
    // Direct construction exercises the policy even for inputs the config
    // loader rejects, e.g. an explicit empty list or unsupported operation.
    const RESTRICTED: [Option<&[&str]>; 7] = [
        None,
        Some(&[]),
        Some(&["turn_on"]),
        Some(&["turn_off"]),
        Some(&["turn_on", "turn_on"]),
        Some(&["turn_off", "turn_off"]),
        Some(&["turn_on", "toggle"]),
    ];
    paused(async {
        let house = House::start(false, 60).await;
        for id in [A, B, GROUP, COSMOS] {
            for allowed in RESTRICTED {
                let restricted = policy_with(|rules| {
                    assert!(rules.entities.remove(id).is_some(), "unknown fixture {id}");
                    if let Some(actions) = allowed {
                        rules
                            .entities
                            .insert(id.into(), actions.iter().map(|&op| op.into()).collect());
                    }
                });
                let service =
                    ControlService::with_confirmation(house.ha.clone(), restricted, LIMIT);
                // The room requires a complete pair of grants on every
                // entity, even on the side that still has the requested grant.
                for op in [Operation::TurnOn, Operation::TurnOff] {
                    let request = req(op.name(), ROOM, op);
                    let receipt = service.execute(request).await.expect("receipt");
                    assert_eq!(
                        receipt.status,
                        ActionStatus::NotSent(NotSentReason::Policy(PlanError::Denied)),
                        "{id} {allowed:?} {}",
                        receipt.operation
                    );
                    assert!(receipt.effects.is_empty());
                }
            }
        }
        house.sent("turn_off", &[]).await;
        house.only_snapshots(2).await;
    })
    .await;
}

#[tokio::test]
async fn both_ws_updates_release_cosmos_once_without_timer_or_point_reads() {
    paused(async {
        let mut house = House::start(false, 60).await;
        let pending = house.submit(Operation::TurnOn);
        let retry = house.submit(Operation::TurnOn);
        house.sent("turn_on", &[A, B]).await;
        house.publish(B, "on", 1).await;
        house.publish(A, "on", 2).await;
        house.sent("turn_on", &[A, B, COSMOS]).await;
        house.publish(COSMOS, "on", 3).await;
        let receipt = pending.wait().await.expect("receipt");
        assert_eq!(receipt.status, ActionStatus::Confirmed);
        effects(&receipt, "turn_on", [ActionStatus::Confirmed; 3]);
        assert_eq!(retry.wait().await.expect("joined"), receipt);
        assert_eq!(
            house
                .submit(Operation::TurnOn)
                .wait()
                .await
                .expect("replay"),
            receipt
        );
        house.sent("turn_on", &[A, B, COSMOS]).await;
        house.only_snapshots(2).await;
    })
    .await;
}

#[tokio::test]
async fn b_alone_never_starts_cosmos_even_at_the_deadline() {
    paused(async {
        let mut house = House::start(false, 60).await;
        let (pending_a, _hold) = house.origin.hold_next(&format!("/api/states/{A}"));
        let start = Instant::now();
        let request = house.submit(Operation::TurnOn);
        house.sent("turn_on", &[A, B]).await;
        house.publish(B, "on", 1).await;
        // Processing has reached the point-read stage with A unresolved.
        house.await_read(pending_a).await;
        assert!(frame_has(&house.ha, B, "on"));
        assert!(frame_has(&house.ha, A, "off"));
        let mut receipt = Box::pin(request.wait());
        time::advance(LIMIT - start.elapsed() - Duration::from_millis(1)).await;
        assert!(poll!(&mut receipt).is_pending());
        house.sent("turn_on", &[A, B]).await;
        time::advance(Duration::from_millis(2)).await;
        let receipt = receipt.await.expect("deadline");
        assert_eq!(receipt.status, ActionStatus::Partial);
        effects(
            &receipt,
            "turn_on",
            [
                ActionStatus::Accepted,
                ActionStatus::Confirmed,
                ActionStatus::NotSent(NotSentReason::StateUnverified),
            ],
        );
        // Even resolving A later cannot reopen this request or replay it.
        house.publish(A, "on", 2).await;
        assert_eq!(
            house
                .submit(Operation::TurnOn)
                .wait()
                .await
                .expect("replay"),
            receipt
        );
        house.sent("turn_on", &[A, B]).await;
    })
    .await;
}

// Hold the final reply of phase one until the chosen group frame and all
// matching prefix observations are visible together to Confirmation.
async fn hold_prefix(house: &House, op: &Operation) -> (PendingReceipt, oneshot::Sender<()>) {
    let start = Instant::now();
    let on = *op == Operation::TurnOn;
    let route = if on {
        "/api/services/light/turn_on"
    } else {
        "/api/services/switch/turn_off"
    };
    // A and B share a route. Register both gates before either can run.
    let first = on.then(|| house.origin.hold_next(route));
    let (arrived, release) = house.origin.hold_next(route);
    let pending = house.submit(op.clone());
    if let Some((seen, resume)) = first {
        seen.await.expect("first light POST");
        house.sent(op.name(), &[A]).await;
        resume.send(()).expect("first light reply");
    }
    arrived.await.expect("last prefix POST");
    house
        .sent(op.name(), if on { &[A, B] } else { &[COSMOS] })
        .await;
    assert_eq!(Instant::now(), start);
    (pending, release)
}

// Every leaf must be newer than its dispatch, even when its state was
// already correct. The positive control uses the same ticks and gates.
async fn matching_prefix(house: &mut House, op: &Operation) -> &'static [&'static str] {
    if *op == Operation::TurnOn {
        house.publish(A, "on", 1).await;
        house.publish(B, "on", 2).await;
        &[A, B]
    } else {
        house.publish(COSMOS, "off", 1).await;
        &[COSMOS]
    }
}

async fn assert_blocked(
    mut house: House,
    op: Operation,
    (pending, release): (PendingReceipt, oneshot::Sender<()>),
    reason: NotSentReason,
    snapshots: usize,
) {
    let accepted = ActionStatus::Accepted;
    let blocked = ActionStatus::NotSent(reason);
    let dispatch_tick = Instant::now();
    house.only_snapshots(snapshots).await;
    let ids = matching_prefix(&mut house, &op).await;
    let expected = if op == Operation::TurnOn {
        [accepted, accepted, blocked]
    } else {
        // The room sequence propagates StateUnverified to every skipped
        // effect. A membership or availability failure applies to the next
        // effect only, with PriorFailure on the remaining lamp.
        let skipped = if reason == NotSentReason::StateUnverified {
            blocked
        } else {
            ActionStatus::NotSent(NotSentReason::PriorFailure)
        };
        [accepted, blocked, skipped]
    };
    let elapsed = Duration::from_millis(ids.len() as u64);
    assert_eq!(dispatch_tick.elapsed(), elapsed);
    release.send(()).expect("held service reply");
    let receipt = pending.wait().await.expect("partial");
    assert_eq!(dispatch_tick.elapsed(), elapsed);
    assert_eq!(receipt.status, ActionStatus::Partial);
    // refresh_partial rechecks the prefix after a failed preflight. Assert
    // that its matching leaves are still Accepted, never Confirmed.
    effects(&receipt, op.name(), expected);
    house.sent(op.name(), ids).await;
    assert_eq!(
        house.submit(op.clone()).wait().await.expect("replay"),
        receipt
    );
    house.sent(op.name(), ids).await;
    house.only_snapshots(snapshots).await;
    assert_eq!(dispatch_tick.elapsed(), elapsed);
}

async fn same_tick_group(house: &mut House, state: &str, members: [&str; 2]) {
    // Tag the frame so an unchanged group cannot satisfy the barrier with
    // its startup snapshot. Keep Tokio frozen until the WS delta is visible.
    delta(
        &mut house.ws,
        GROUP,
        entity(GROUP, state, json!({"entity_id":members, "tag":7})),
    )
    .await;
    wait_for(|| {
        house
            .ha
            .frame()
            .entity(GROUP, Instant::now())
            .is_ok_and(|e| {
                e.state() == state
                    && e.attributes()["entity_id"] == json!(members)
                    && e.attributes().get("tag") == Some(&json!(7))
            })
    })
    .await;
}

async fn group_delta_at_dispatch(state: &str, members: [&str; 2], reason: NotSentReason) {
    for op in [Operation::TurnOn, Operation::TurnOff] {
        let mut house = House::start(false, 60).await;
        let start = Instant::now();
        let held = hold_prefix(&house, &op).await;
        same_tick_group(&mut house, state, members).await;
        assert_eq!(Instant::now(), start);
        assert_blocked(house, op, held, reason, 2).await;
    }
}

#[tokio::test]
async fn valid_group_at_the_dispatch_tick_confirms_the_same_prefix() {
    paused(async {
        for op in [Operation::TurnOn, Operation::TurnOff] {
            let mut house = House::start(false, 60).await;
            let start = Instant::now();
            let (pending, release) = hold_prefix(&house, &op).await;
            same_tick_group(&mut house, "off", [A, B]).await;
            assert_eq!(Instant::now(), start);
            let ids = matching_prefix(&mut house, &op).await;
            assert_eq!(start.elapsed(), Duration::from_millis(ids.len() as u64));
            house.sent(op.name(), ids).await;
            release.send(()).expect("held service reply");
            let on = op == Operation::TurnOn;
            let order = if on { [A, B, COSMOS] } else { [COSMOS, A, B] };
            house.sent(op.name(), &order).await;
            if on {
                house.publish(COSMOS, "on", 3).await;
            } else {
                house.publish(A, "off", 2).await;
                house.publish(B, "off", 3).await;
            }
            let receipt = pending.wait().await.expect("receipt");
            assert_eq!(start.elapsed(), Duration::from_millis(3));
            assert_eq!(receipt.status, ActionStatus::Confirmed);
            effects(&receipt, op.name(), [ActionStatus::Confirmed; 3]);
            house.sent(op.name(), &order).await;
            house.only_snapshots(2).await;
        }
    })
    .await;
}

#[tokio::test]
async fn changed_group_at_the_dispatch_tick_cannot_confirm_the_prefix() {
    paused(group_delta_at_dispatch(
        "off",
        [A, "light.foreign"],
        NotSentReason::Policy(PlanError::MembershipChanged),
    ))
    .await;
}

#[tokio::test]
async fn unavailable_group_at_the_dispatch_tick_cannot_confirm_the_prefix() {
    paused(group_delta_at_dispatch(
        "unavailable",
        [A, B],
        NotSentReason::Unavailable,
    ))
    .await;
}

#[tokio::test]
async fn group_missing_from_an_earlier_snapshot_cannot_confirm_the_prefix() {
    paused(async {
        for op in [Operation::TurnOn, Operation::TurnOff] {
            let house = House::start(false, 1).await;
            // No WS deletion and no post-dispatch snapshot: removed() is
            // false. Exercise the missing reference itself in observable().
            house.omit_group.store(true, Ordering::SeqCst);
            let (arrived, resume) = house.origin.hold_next("/api/states");
            time::advance(Duration::from_millis(1001)).await;
            arrived.await.expect("refresh in flight");
            let snapshot = Instant::now();
            time::advance(Duration::from_millis(1)).await;
            let start = Instant::now();
            assert!(frame_has(&house.ha, GROUP, "off"));
            let held = hold_prefix(&house, &op).await;
            resume.send(()).expect("snapshot still in flight");
            wait_for(|| {
                matches!(
                    house.ha.frame().entity(GROUP, Instant::now()),
                    Err(StateReadError::Missing)
                )
            })
            .await;
            assert_eq!(Instant::now(), start);
            assert!(snapshot < start);
            assert_eq!(house.ha.frame().snapshot_age(start), Some(start - snapshot));
            house.omit_group.store(false, Ordering::SeqCst);
            // Exactly the two startup snapshots and the held refresh.
            assert_blocked(house, op, held, NotSentReason::StateUnverified, 3).await;
        }
    })
    .await;
}

#[tokio::test]
async fn uncertain_cosmos_stop_cannot_dispatch_either_lamp_or_repeat_the_stop() {
    paused(async {
        for status in [400, 503, 200] {
            let house = House::with_status(false, 60, status).await;
            // In the 200 case the fake accepted the POST but the reply never
            // reached the caller. Keep the connection held past its HTTP timeout.
            let lost =
                (status == 200).then(|| house.origin.hold_next("/api/services/switch/turn_off"));
            let pending = house.submit(Operation::TurnOff);
            let _held = if let Some((arrived, release)) = lost {
                arrived.await.expect("stop in flight");
                house.sent("turn_off", &[COSMOS]).await;
                time::advance(Duration::from_millis(10_001)).await;
                Some(release)
            } else {
                None
            };
            let receipt = pending.wait().await.expect("receipt");
            let failure = if status == 400 {
                ActionStatus::Rejected(400)
            } else {
                ActionStatus::Uncertain
            };
            assert_eq!(receipt.status, failure);
            let skipped = ActionStatus::NotSent(NotSentReason::PriorFailure);
            effects(&receipt, "turn_off", [failure, skipped, skipped]);
            assert_eq!(
                house
                    .submit(Operation::TurnOff)
                    .wait()
                    .await
                    .expect("retry"),
                receipt
            );
            house.sent("turn_off", &[COSMOS]).await;
        }
    })
    .await;
}

#[tokio::test]
async fn late_dependent_post_cannot_extend_the_budget_or_be_replayed() {
    paused(async {
        for op in [Operation::TurnOn, Operation::TurnOff] {
            let mut house = House::start(false, 60).await;
            let on = op == Operation::TurnOn;
            let route = if on {
                "/api/services/switch/turn_on"
            } else {
                "/api/services/light/turn_off"
            };
            let (arrived, release) = house.origin.hold_next(route);
            let start = Instant::now();
            let pending = house.submit(op.clone());
            let sent: &[&str] = if on {
                house.sent("turn_on", &[A, B]).await;
                house.publish(A, "on", 1).await;
                house.publish(B, "on", 2).await;
                &[A, B, COSMOS]
            } else {
                house.sent("turn_off", &[COSMOS]).await;
                house.publish(COSMOS, "off", 1).await;
                &[COSMOS, A]
            };
            arrived.await.expect("dependent POST");
            house.sent(op.name(), sent).await;
            // The server has received the mutation. Crossing the shared
            // deadline must not cancel it, or start a fresh observation window.
            time::advance(LIMIT - start.elapsed() + Duration::from_millis(1)).await;
            let mut result = Box::pin(pending.wait());
            assert!(poll!(&mut result).is_pending());
            if on {
                house.publish(COSMOS, "on", 3).await;
            } else {
                house.publish(A, "off", 3).await;
            }
            release.send(()).expect("POST still in flight");
            let receipt = result.await.expect("receipt");
            let confirmed = ActionStatus::Confirmed;
            let accepted = ActionStatus::Accepted;
            if on {
                assert_eq!(receipt.status, accepted);
                effects(&receipt, "turn_on", [confirmed, confirmed, accepted]);
            } else {
                assert_eq!(receipt.status, ActionStatus::Partial);
                let blocked = ActionStatus::NotSent(NotSentReason::StateUnverified);
                effects(&receipt, "turn_off", [confirmed, accepted, blocked]);
            }
            assert_eq!(
                house.submit(op.clone()).wait().await.expect("replay"),
                receipt
            );
            house.sent(op.name(), sent).await;
            house.only_snapshots(2).await;
        }
    })
    .await;
}

#[tokio::test]
async fn late_ws_during_point_reads_can_release_cosmos_but_cannot_freeze_the_first_phase() {
    paused(async {
        let mut house = House::start(false, 60).await;
        let budget = Duration::from_millis(1_500);
        house.control = ControlService::with_confirmation(house.ha.clone(), policy(), budget);
        let hold = |id| house.origin.hold_next(&format!("/api/states/{id}"));
        let (first, _a) = hold(A);
        let (second, _b) = hold(B);
        let (last, _switch) = hold(COSMOS);
        let start = Instant::now();
        let pending = house.submit(Operation::TurnOn);
        house.sent("turn_on", &[A, B]).await;
        house.await_read(first).await;
        second.await.expect("B point");
        house.publish(A, "on", 1).await;
        house.publish(B, "on", 2).await;
        house.sent("turn_on", &[A, B, COSMOS]).await;
        house.await_read(last).await;
        // Lose A after the second phase was sent. The final frame cannot
        // contain a stale confirmation for A or a success for the room.
        house.publish(A, "off", 3).await;
        house.publish(COSMOS, "on", 4).await;
        house.publish("sensor.f52_end", "ok", 5).await;
        let mut receipt = Box::pin(pending.wait());
        time::advance(budget - start.elapsed() - Duration::from_millis(1)).await;
        assert!(poll!(&mut receipt).is_pending());
        time::advance(Duration::from_millis(2)).await;
        let receipt = receipt.await.expect("receipt");
        assert_eq!(receipt.status, ActionStatus::Accepted);
        effects(
            &receipt,
            "turn_on",
            [
                ActionStatus::Accepted,
                ActionStatus::Confirmed,
                ActionStatus::Confirmed,
            ],
        );
        house.sent("turn_on", &[A, B, COSMOS]).await;
        let trace = house.origin.http.received_requests().await.expect("trace");
        for id in [A, B, COSMOS] {
            let target = format!("/api/states/{id}");
            assert!(
                trace.iter().filter(|r| r.url.path() == target).count() <= 1,
                "repeated point read: {id}"
            );
        }
    })
    .await;
}

#[tokio::test]
async fn each_dependent_preflight_rechecks_the_stop_membership_deadline_and_epoch() {
    paused(async {
        for case in ["resumed", "second", "membership", "timeout", "epoch"] {
            let mut house = House::start(true, if case == "epoch" { 1 } else { 60 }).await;
            let start = Instant::now();
            let pending = house.submit(Operation::TurnOff);
            house.sent("turn_off", &[COSMOS]).await;
            // Initial preflight is over. Hold only the dependent's last GET.
            let dependent = if case == "second" { B } else { A };
            let (arrived, release) = house.origin.hold_next(&format!("/api/states/{dependent}"));
            // Spend part of the same budget on the prerequisite. A fresh
            // four seconds for stage two would incorrectly admit the GET.
            let _hold = if case == "timeout" {
                let (arrived, gate) = house.origin.hold_next(&format!("/api/states/{COSMOS}"));
                house.await_read(arrived).await;
                time::advance(Duration::from_millis(1_100) - start.elapsed()).await;
                Some(gate)
            } else {
                None
            };
            house.publish(COSMOS, "off", 1).await;
            arrived.await.expect("dependent preflight");
            let sent: &[&str] = if case == "second" {
                &[COSMOS, A]
            } else {
                &[COSMOS]
            };
            house.sent("turn_off", sent).await;
            let reason = match case {
                "epoch" => {
                    house.deny.store(true, Ordering::SeqCst);
                    time::advance(Duration::from_millis(1001)).await;
                    wait_for(|| house.ha.frame().access_denied()).await;
                    house.deny.store(false, Ordering::SeqCst);
                    time::advance(Duration::from_millis(1001)).await;
                    wait_for(|| {
                        let frame = house.ha.frame();
                        !frame.access_denied()
                            && frame
                                .entity(GROUP, Instant::now())
                                .is_ok_and(|e| e.attributes()["revision"] == 3)
                    })
                    .await;
                    assert!(frame_has(&house.ha, COSMOS, "off"));
                    NotSentReason::AccessDenied
                }
                "membership" => {
                    house.publish(GROUP, "off", 2).await;
                    NotSentReason::Policy(PlanError::MembershipChanged)
                }
                "timeout" => {
                    time::advance(Duration::from_secs(3)).await;
                    NotSentReason::StateUnverified
                }
                _ => {
                    house.publish(COSMOS, "on", 2).await;
                    NotSentReason::StateUnverified
                }
            };
            let _ = release.send(());
            let receipt = pending.wait().await.expect("partial");
            assert_eq!(receipt.status, ActionStatus::Partial, "{case}");
            let blocked = ActionStatus::NotSent(reason);
            let accepted = ActionStatus::Accepted;
            let expected = match case {
                "second" => [accepted, accepted, blocked],
                "membership" => [
                    accepted,
                    blocked,
                    ActionStatus::NotSent(NotSentReason::PriorFailure),
                ],
                "timeout" => [ActionStatus::Confirmed, blocked, blocked],
                _ => [accepted, blocked, blocked],
            };
            effects(&receipt, "turn_off", expected);
            assert_eq!(
                house
                    .submit(Operation::TurnOff)
                    .wait()
                    .await
                    .expect("retry"),
                receipt
            );
            house.sent("turn_off", sent).await;
        }
    })
    .await;
}
