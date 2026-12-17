//! F52. Exercise the real snapshot, WS, service and point-read paths behind
//! one synthetic origin. All scheduling boundaries are observed explicitly.
use super::*;
use nexa_ha::{MembershipSource, PendingReceipt, ReviewedGroup};
use std::sync::{Mutex, atomic::AtomicUsize};
use tokio::net::TcpStream;
use tokio_tungstenite::WebSocketStream;

const ROOM: &str = "nexa_room.taller";
const GROUP: &str = "light.grupo_taller";
const A: &str = "light.a";
const B: &str = "light.b";
const COSMOS: &str = "switch.taller_cosmos";
const LIMIT: Duration = Duration::from_secs(4);

fn policy() -> ControlPolicy {
    let mut rules = HaControlPolicyConfig::default();
    for id in [A, B, GROUP, COSMOS] {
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
    posts: Arc<Mutex<Vec<&'static str>>>,
}

impl House {
    async fn start(point_precheck: bool, refresh_s: u64) -> Self {
        Self::with_status(point_precheck, refresh_s, 200).await
    }

    async fn with_status(point_precheck: bool, refresh_s: u64, service_status: u16) -> Self {
        let mut origin = HaOrigin::start().await;
        let posts = Arc::new(Mutex::new(Vec::new()));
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
                let sent = posts.clone();
                authenticated("POST", &format!("/api/services/{domain}/{action}"))
                    .and(body_json(json!({"entity_id":id})))
                    .respond_with(move |_: &wiremock::Request| {
                        sent.lock().expect("posts").push(id);
                        response(service_status)
                    })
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
            posts,
        }
    }

    fn submit(&self, op: Operation) -> PendingReceipt {
        self.control
            .submit_with_clock(req("desk", ROOM, op), || 1)
            .expect("submit")
    }

    async fn sent(&self, ids: &[&str]) {
        wait_for(|| self.posts.lock().expect("posts").len() >= ids.len()).await;
        assert_eq!(self.posts.lock().expect("posts").as_slice(), ids);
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
        drop(house.sync.take());
        tokio::task::yield_now().await;
        assert_eq!(
            status(&house.control, "stopped", ROOM, Operation::TurnOff).await,
            ActionStatus::NotSent(NotSentReason::StateUnverified)
        );
        assert!(house.posts.lock().expect("posts").is_empty());
        assert_eq!(
            status(&plain, "group", GROUP, Operation::TurnOn).await,
            ActionStatus::Accepted
        );
        house.sent(&[A, B]).await;
    })
    .await;
}

#[tokio::test]
async fn both_ws_updates_release_cosmos_once_without_timer_or_point_reads() {
    paused(async {
        let mut house = House::start(false, 60).await;
        let pending = house.submit(Operation::TurnOn);
        let retry = house.submit(Operation::TurnOn);
        house.sent(&[A, B]).await;
        house.publish(B, "on", 1).await;
        house.sent(&[A, B]).await;
        house.publish(A, "on", 2).await;
        house.sent(&[A, B, COSMOS]).await;
        house.publish(COSMOS, "on", 3).await;
        let receipt = pending.wait().await.expect("receipt");
        assert_eq!(receipt.status, ActionStatus::Confirmed);
        assert!(
            receipt
                .effects
                .iter()
                .all(|e| e.status == ActionStatus::Confirmed)
        );
        assert_eq!(retry.wait().await.expect("joined"), receipt);
        assert_eq!(
            house
                .submit(Operation::TurnOn)
                .wait()
                .await
                .expect("replay"),
            receipt
        );
        house.sent(&[A, B, COSMOS]).await;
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
async fn changed_group_at_the_dispatch_tick_cannot_confirm_the_prefix() {
    paused(async {
        let mut house = House::start(false, 60).await;
        let pending = house.submit(Operation::TurnOn);
        house.sent(&[A, B]).await;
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
        house.sent(&[A, B]).await;
        assert_eq!(
            receipt
                .effects
                .iter()
                .map(|e| (e.entity_id.as_str(), e.status))
                .collect::<Vec<_>>(),
            [
                (A, ActionStatus::Accepted),
                (B, ActionStatus::Accepted),
                (
                    COSMOS,
                    ActionStatus::NotSent(NotSentReason::Policy(PlanError::MembershipChanged))
                ),
            ]
        );
    })
    .await;
}

#[tokio::test]
async fn uncertain_cosmos_stop_cannot_dispatch_either_lamp_or_repeat_the_stop() {
    paused(async {
        for status in [503, 200] {
            let house = House::with_status(false, 60, status).await;
            // In the 200 case the fake accepted the POST but the reply never
            // reached the caller. Keep the connection held past its HTTP timeout.
            let lost =
                (status == 200).then(|| house.origin.hold_next("/api/services/switch/turn_off"));
            let pending = house.submit(Operation::TurnOff);
            let _held = if let Some((arrived, release)) = lost {
                arrived.await.expect("stop in flight");
                house.sent(&[COSMOS]).await;
                time::advance(Duration::from_millis(10_001)).await;
                Some(release)
            } else {
                None
            };
            let receipt = pending.wait().await.expect("receipt");
            assert_eq!(receipt.status, ActionStatus::Uncertain);
            assert_eq!(receipt.effects.len(), 3);
            assert_eq!(receipt.effects[0].status, ActionStatus::Uncertain);
            assert!(
                receipt.effects[1..]
                    .iter()
                    .all(|e| e.status == ActionStatus::NotSent(NotSentReason::PriorFailure))
            );
            assert_eq!(
                house
                    .submit(Operation::TurnOff)
                    .wait()
                    .await
                    .expect("retry"),
                receipt
            );
            house.sent(&[COSMOS]).await;
        }
    })
    .await;
}

#[tokio::test]
async fn late_ws_during_point_reads_can_release_cosmos_but_cannot_freeze_the_first_phase() {
    time::timeout(LIMIT, async {
        let mut house = House::start(false, 60).await;
        house.control = ControlService::with_confirmation(
            house.ha.clone(),
            policy(),
            Duration::from_millis(1_500),
        );
        let hold = |id| house.origin.hold_next(&format!("/api/states/{id}"));
        let (first, _a) = hold(A);
        let (second, _b) = hold(B);
        let (last, _switch) = hold(COSMOS);
        let pending = house.submit(Operation::TurnOn);
        first.await.expect("A point");
        second.await.expect("B point");
        house.sent(&[A, B]).await;
        for id in [A, B] {
            delta(&mut house.ws, id, entity(id, "on", json!({}))).await;
        }
        last.await.expect("Cosmos point");
        house.sent(&[A, B, COSMOS]).await;
        // Lose A after the second phase was sent. The final frame cannot
        // contain a stale confirmation for A or a success for the room.
        delta(&mut house.ws, A, entity(A, "off", json!({}))).await;
        wait_for(|| frame_has(&house.ha, A, "off")).await;
        delta(&mut house.ws, COSMOS, entity(COSMOS, "on", json!({}))).await;
        wait_for(|| frame_has(&house.ha, COSMOS, "on")).await;
        let receipt = pending.wait().await.expect("receipt");
        assert_eq!(receipt.status, ActionStatus::Accepted);
        assert_eq!(
            receipt.effects.iter().map(|e| e.status).collect::<Vec<_>>(),
            [
                ActionStatus::Accepted,
                ActionStatus::Confirmed,
                ActionStatus::Confirmed
            ]
        );
        house.sent(&[A, B, COSMOS]).await;
        let trace = house.origin.http.received_requests().await.expect("trace");
        for id in [A, B, COSMOS] {
            let target = format!("/api/states/{id}");
            assert!(
                trace.iter().filter(|r| r.url.path() == target).count() <= 1,
                "repeated point read: {id}"
            );
        }
    })
    .await
    .expect("observation deadline");
}

#[tokio::test]
async fn each_dependent_preflight_rechecks_the_stop_membership_deadline_and_epoch() {
    paused(async {
        for case in ["resumed", "second", "membership", "timeout", "epoch"] {
            let mut house = House::start(true, if case == "epoch" { 1 } else { 60 }).await;
            let pending = house.submit(Operation::TurnOff);
            house.sent(&[COSMOS]).await;
            // Initial preflight is over. Hold only the dependent's last GET.
            let dependent = if case == "second" { B } else { A };
            let (arrived, release) = house.origin.hold_next(&format!("/api/states/{dependent}"));
            // Spend part of the same budget on the prerequisite. A fresh
            // four seconds for stage two would incorrectly admit the GET.
            let _hold = if case == "timeout" {
                let hold = house.origin.hold_next(&format!("/api/states/{COSMOS}"));
                time::advance(Duration::from_millis(1_100)).await;
                Some(hold)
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
            house.sent(sent).await;
            let reason = match case {
                "epoch" => {
                    house.deny.store(true, Ordering::SeqCst);
                    time::advance(Duration::from_millis(1001)).await;
                    wait_for(|| house.ha.frame().access_denied()).await;
                    house.deny.store(false, Ordering::SeqCst);
                    time::advance(Duration::from_millis(1001)).await;
                    wait_for(|| frame_has(&house.ha, COSMOS, "off")).await;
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
            assert_eq!(
                receipt.effects[sent.len()].status,
                ActionStatus::NotSent(reason),
                "{case}"
            );
            assert!(
                receipt.effects[sent.len()..]
                    .iter()
                    .all(|e| matches!(e.status, ActionStatus::NotSent(_)))
            );
            assert_eq!(
                house
                    .submit(Operation::TurnOff)
                    .wait()
                    .await
                    .expect("retry"),
                receipt
            );
            house.sent(sent).await;
        }
    })
    .await;
}
