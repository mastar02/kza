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
    policy_except(None)
}

fn policy_except(omit: Option<&str>) -> ControlPolicy {
    let mut rules = HaControlPolicyConfig::default();
    for id in [A, B, GROUP, COSMOS] {
        if omit == Some(id) {
            continue;
        }
        rules
            .entities
            .insert(id.into(), vec!["turn_on".into(), "turn_off".into()]);
    }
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
                response(200).set_body_json([
                    entity(GROUP, "off", attrs),
                    entity(A, "off", json!({})),
                    entity(B, "off", json!({})),
                    entity(COSMOS, "off", json!({})),
                ])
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
            tokio::task::yield_now().await;
        }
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
                .is_ok_and(|e| e.attributes().get("tag") == Some(&json!(tag)))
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
    paused(async {
        let house = House::start(false, 60).await;
        for omit in [A, B, GROUP, COSMOS] {
            let service = ControlService::with_confirmation(
                house.ha.clone(),
                policy_except(Some(omit)),
                LIMIT,
            );
            for op in [Operation::TurnOn, Operation::TurnOff] {
                let request = req(op.name(), ROOM, op);
                let receipt = service.execute(request).await.expect("receipt");
                assert_eq!(
                    receipt.status,
                    ActionStatus::NotSent(NotSentReason::Policy(PlanError::Denied)),
                    "{omit}"
                );
                assert!(receipt.effects.is_empty());
            }
        }
        house.sent("turn_off", &[]).await;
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
        let trace = house.origin.http.received_requests().await.expect("trace");
        assert!(
            trace
                .iter()
                .all(|r| r.method.as_str() != "GET" || r.url.path() == "/api/states")
        );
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

#[tokio::test]
async fn changed_group_at_the_dispatch_tick_cannot_confirm_the_prefix() {
    paused(async {
        let mut house = House::start(false, 60).await;
        let pending = house.submit(Operation::TurnOn);
        house.sent("turn_on", &[A, B]).await;
        // A WS change can be published after dispatch yet carry the same
        // monotonic instant. Keep Tokio frozen until the new frame is visible.
        delta(
            &mut house.ws,
            GROUP,
            entity(GROUP, "off", json!({"entity_id":[A,"light.foreign"]})),
        )
        .await;
        wait_for(|| {
            house
                .ha
                .frame()
                .entity(GROUP, Instant::now())
                .is_ok_and(|e| e.attributes()["entity_id"][1] == "light.foreign")
        })
        .await;
        // Matching lamp reports do not repair a revoked group membership.
        house.publish(A, "on", 1).await;
        house.publish(B, "on", 2).await;
        let receipt = pending.wait().await.expect("partial");
        assert_eq!(receipt.status, ActionStatus::Partial);
        house.sent("turn_on", &[A, B]).await;
        effects(
            &receipt,
            "turn_on",
            [
                ActionStatus::Accepted,
                ActionStatus::Accepted,
                ActionStatus::NotSent(NotSentReason::Policy(PlanError::MembershipChanged)),
            ],
        );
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
