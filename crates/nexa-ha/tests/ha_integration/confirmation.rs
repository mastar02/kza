//! Real loopback HTTP and WebSocket transports, synthetic states and a
//! deliberately long refresh interval. No HA connection outside the fake.
use super::*;
use futures_util::{StreamExt, stream::FuturesUnordered};
use nexa_ha::{ActionReceipt, PendingReceipt};
use std::sync::atomic::AtomicUsize;
use tokio::net::TcpStream;
use tokio_tungstenite::WebSocketStream;
use wiremock::ResponseTemplate;

const A: &str = "light.a";
const B: &str = "light.b";
const SCENE: &str = "scene.reading";
const LIMIT: Duration = Duration::from_secs(4);

struct House {
    origin: HaOrigin,
    sync: Option<StateSync>,
    ws: WebSocketStream<TcpStream>,
    ha: HaClient,
    control: ControlService,
    posts: Arc<AtomicUsize>,
}

fn on(id: &str) -> ResponseTemplate {
    response(200).set_body_json(entity(id, "on", json!({})))
}

impl House {
    async fn start(
        ids: &[&str],
        ttl: u64,
        timeout_ms: u64,
        point: impl Fn(&str) -> ResponseTemplate,
    ) -> Self {
        Self::with_refresh(ids, ttl, timeout_ms, point, 60, None).await
    }

    async fn with_refresh(
        ids: &[&str],
        ttl: u64,
        timeout_ms: u64,
        point: impl Fn(&str) -> ResponseTemplate,
        refresh_s: u64,
        preflight_version: Option<&str>,
    ) -> Self {
        let mut origin = HaOrigin::start().await;
        let scene = entity(SCENE, "unknown", json!({"entity_id":ids}));
        let mut initial = vec![scene.clone()];
        let mut policy = grants(&[(SCENE, &["activate_scene"])]);
        let mut members = Vec::new();
        let posts = Arc::new(AtomicUsize::new(0));
        authenticated("GET", &format!("/api/states/{SCENE}"))
            .respond_with(response(200).set_body_json(scene))
            .mount(&origin.http)
            .await;
        for &id in ids {
            // A is already in the desired state. Other lights start off.
            let mut row = entity(id, if id == A { "on" } else { "off" }, json!({}));
            initial.push(row.clone());
            if let Some(version) = preflight_version {
                row["last_reported"] = json!(version);
            }
            let after = point(id);
            let before = response(200).set_body_json(row);
            let sent = posts.clone();
            let count = ids.len();
            authenticated("GET", &format!("/api/states/{id}"))
                .respond_with(move |_: &wiremock::Request| {
                    if sent.load(Ordering::SeqCst) < count {
                        before.clone()
                    } else {
                        after.clone()
                    }
                })
                .mount(&origin.http)
                .await;
            policy.entities.insert(id.into(), vec!["turn_on".into()]);
            members.push(intent(id, Operation::TurnOn));
        }
        let snapshots = AtomicUsize::new(0);
        authenticated("GET", "/api/states")
            .respond_with(move |_: &wiremock::Request| {
                let mut rows = initial.clone();
                rows[0]["attributes"]["revision"] =
                    json!(snapshots.fetch_add(1, Ordering::SeqCst) + 1);
                response(200).set_body_json(rows)
            })
            .mount(&origin.http)
            .await;
        let calls = posts.clone();
        authenticated("POST", "/api/services/light/turn_on")
            .respond_with(move |_: &wiremock::Request| {
                calls.fetch_add(1, Ordering::SeqCst);
                response(200)
            })
            .expect(ids.len() as u64)
            .mount(&origin.http)
            .await;
        let mut settings = config(origin.url.clone());
        settings.full_refresh_interval_s = refresh_s;
        settings.cache_max_staleness_s = ttl;
        settings.unavailable_precheck_enabled = preflight_version.is_none();
        let ha = HaClient::new(&settings, TOKEN).expect("client");
        let sync = Some(StateSync::start(&ha));
        let ws = time::timeout(LIMIT, origin.sessions.recv())
            .await
            .expect("socket")
            .expect("session");
        // Wait for both initial snapshots, including the reconciliation
        // after subscribing. Neither can be mistaken for a post-action read.
        time::timeout(
            LIMIT,
            wait_for(|| {
                ha.frame()
                    .entity(SCENE, Instant::now())
                    .is_ok_and(|s| s.attributes()["revision"] == 2)
            }),
        )
        .await
        .expect("initial sync");
        let policy = ControlPolicy::new(policy)
            .with_effects(HashMap::from([(SCENE.into(), members)]), HashMap::new());
        let control = ControlService::with_confirmation(
            ha.clone(),
            policy,
            Duration::from_millis(timeout_ms),
        );
        Self {
            origin,
            sync,
            ws,
            ha,
            control,
            posts,
        }
    }

    fn submit(&self, id: &str) -> PendingReceipt {
        let op = if id == SCENE {
            Operation::ActivateScene
        } else {
            Operation::TurnOn
        };
        self.control
            .submit_with_clock(req(id, id, op), || 1)
            .expect("submit")
    }

    async fn finish(&self, id: &str, pending: PendingReceipt) -> Arc<ActionReceipt> {
        let receipt = time::timeout(LIMIT, pending.wait())
            .await
            .expect("deadline")
            .expect("receipt");
        assert_eq!(self.submit(id).wait().await.expect("retry"), receipt);
        receipt
    }

    async fn reads_after_last_post(&self) -> Vec<String> {
        let trace = self.origin.http.received_requests().await.expect("trace");
        let last = trace
            .iter()
            .rposition(|r| r.method.as_str() == "POST")
            .expect("POST");
        trace[last + 1..]
            .iter()
            .map(|r| {
                assert_eq!(r.method.as_str(), "GET");
                r.url.path().to_owned()
            })
            .collect()
    }
}

#[tokio::test]
async fn only_unobserved_scene_leaves_get_a_single_confirmation_read() {
    for stale in [false, true] {
        for both_deltas in [false, true] {
            let mut house = House::start(&[A, B], if stale { 1 } else { 60 }, 2_000, on).await;
            if stale {
                time::sleep(Duration::from_millis(1_050)).await;
            }
            assert_eq!(house.ha.frame().snapshot_is_fresh(Instant::now()), !stale);
            let started = Instant::now();
            let pending = house.submit(SCENE);
            time::timeout(LIMIT, wait_for(|| house.posts.load(Ordering::SeqCst) == 2))
                .await
                .expect("both dispatches");
            delta(&mut house.ws, B, entity(B, "on", json!({}))).await;
            if both_deltas {
                delta(&mut house.ws, A, entity(A, "on", json!({}))).await;
            }
            let receipt = house.finish(SCENE, pending).await;
            let elapsed = started.elapsed();
            let reads = house.reads_after_last_post().await;
            println!("stale={stale} both_deltas={both_deltas} elapsed={elapsed:?} reads={reads:?}");
            assert_eq!(receipt.status, ActionStatus::Confirmed);
            assert!(frame_has(&house.ha, A, "on"));
            assert!(frame_has(&house.ha, B, "on"));
            assert_eq!(house.ha.frame().snapshot_is_fresh(Instant::now()), !stale);
            if stale {
                assert!(matches!(
                    house.ha.frame().entity(SCENE, Instant::now()),
                    Err(StateReadError::Stale)
                ));
            }
            assert!(
                receipt
                    .effects
                    .iter()
                    .all(|e| e.status == ActionStatus::Confirmed)
            );
            if both_deltas {
                assert!(reads.is_empty());
            } else {
                assert_eq!(reads, ["/api/states/light.a"]);
            }
        }
    }
}

#[tokio::test]
async fn a_point_read_cannot_overwrite_another_existing_leaf_with_a_crossed_id() {
    let house = House::start(&[A, B], 60, 600, |id| {
        if id == A {
            on(A)
        } else {
            // The B endpoint returns a valid, different state for A.
            response(200).set_body_json(entity(A, "off", json!({"crossed": true})))
        }
    })
    .await;
    let receipt = house.finish(SCENE, house.submit(SCENE)).await;
    assert_eq!(receipt.status, ActionStatus::Accepted);
    assert_eq!(receipt.effects[0].status, ActionStatus::Confirmed);
    assert_eq!(receipt.effects[1].status, ActionStatus::Accepted);
    assert!(frame_has(&house.ha, A, "on"));
    assert!(frame_has(&house.ha, B, "off"));
    let mut reads = house.reads_after_last_post().await;
    reads.sort();
    assert_eq!(reads, ["/api/states/light.a", "/api/states/light.b"]);
    assert_eq!(house.posts.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn point_failures_cannot_confirm_or_extend_the_deadline_or_refresh_unrelated_entities() {
    let mut older = entity(B, "on", json!({}));
    older["last_updated"] = json!("2025-01-01T00:00:00Z");
    for (case, read) in [
        ("wrong", on(A)),
        ("invalid", response(200).set_body_string("{")),
        (
            "oversized",
            response(200).set_body_json(entity(B, "on", json!({"notes": "x".repeat(40 * 1024)}))),
        ),
        ("old", response(200).set_body_json(older)),
        (
            "off",
            response(200).set_body_json(entity(B, "off", json!({}))),
        ),
        (
            "unavailable",
            response(200).set_body_json(entity(B, "unavailable", json!({}))),
        ),
        ("gone", response(404)),
        ("forbidden", response(403)),
        ("revoked", response(401)),
        ("outage", response(503)),
        ("late", on(B).set_delay(Duration::from_secs(3))),
        ("ok", on(B)),
    ] {
        let house = House::start(&[B], 60, 450, |_| read.clone()).await;
        let prior = house.ha.frame();
        let started = Instant::now();
        let receipt = house.finish(B, house.submit(B)).await;
        let expected = if case == "ok" {
            ActionStatus::Confirmed
        } else {
            ActionStatus::Accepted
        };
        assert_eq!(receipt.status, expected, "{case}");
        assert_eq!(receipt.effects[0].status, expected, "{case}");
        assert!(started.elapsed() < Duration::from_millis(1_500), "{case}");
        assert_eq!(
            house.reads_after_last_post().await,
            ["/api/states/light.b"],
            "{case}"
        );
        if case == "revoked" {
            assert!(house.ha.frame().access_denied());
            assert_eq!(
                status(&house.control, "new", B, Operation::TurnOn).await,
                ActionStatus::NotSent(NotSentReason::AccessDenied)
            );
        } else if case == "ok" {
            assert!(frame_has(&house.ha, B, "on"));
        } else if case == "unavailable" {
            assert!(frame_has(&house.ha, B, "unavailable"));
            assert_eq!(
                status(&house.control, "new", B, Operation::TurnOn).await,
                ActionStatus::NotSent(NotSentReason::Unavailable)
            );
        } else {
            assert!(frame_has(&house.ha, B, "off"), "{case}");
        }
        let now = Instant::now();
        assert_eq!(house.ha.frame().snapshot_age(now), prior.snapshot_age(now));
        assert_eq!(prior.entity(B, now).expect("old frame").state(), "off");
    }
}

#[tokio::test]
async fn disconnection_after_dispatch_cannot_confirm_a_previously_matching_state() {
    let mut house = House::start(&[A], 60, 700, on).await;
    let (arrived, release) = house.origin.hold_next("/api/services/light/turn_on");
    let pending = house.submit(A);
    time::timeout(LIMIT, arrived)
        .await
        .expect("POST")
        .expect("held");
    time::timeout(LIMIT, wait_for(|| house.posts.load(Ordering::SeqCst) == 1))
        .await
        .expect("dispatched");
    house.origin.stop_accepting();
    house.ws.close(None).await.expect("stop WS");
    release.send(()).expect("finish POST");
    let receipt = house.finish(A, pending).await;
    assert_eq!(receipt.status, ActionStatus::Accepted);
    assert_eq!(receipt.effects[0].status, ActionStatus::Accepted);
    time::timeout(
        LIMIT,
        wait_for(|| house.ha.frame().refresh_failure() == Some(RefreshFailure::Transport)),
    )
    .await
    .expect("lost HA");
    assert!(house.reads_after_last_post().await.is_empty());
}

#[tokio::test]
async fn new_observations_must_not_regress_the_version_seen_in_a_point_preflight() {
    const PRIOR: &str = "2026-11-25T00:02:00Z";
    const HISTORY: &str = "2026-11-25T00:01:00Z";
    const NEW: &str = "2026-11-25T00:03:00Z";
    // Compare only versions from the same HA entity. The test machine's
    // wall clock need not be aligned with HA at all.
    for (id, value, version, expected) in [
        (A, "on", PRIOR, ActionStatus::Confirmed),
        (B, "off", PRIOR, ActionStatus::Accepted),
        (B, "off", NEW, ActionStatus::Accepted),
        (B, "on", HISTORY, ActionStatus::Accepted),
        (A, "on", HISTORY, ActionStatus::Accepted),
        (B, "on", NEW, ActionStatus::Confirmed),
    ] {
        let point = |id: &str| {
            let mut row = entity(id, value, json!({}));
            row["last_reported"] = json!(version);
            response(200).set_body_json(row)
        };
        let house = House::with_refresh(&[id], 60, 600, point, 60, Some(PRIOR)).await;
        let receipt = house.finish(id, house.submit(id)).await;
        assert_eq!(receipt.status, expected, "{id} {value} {version}");
        assert_eq!(receipt.effects[0].status, expected);
        assert_eq!(
            house.reads_after_last_post().await,
            [format!("/api/states/{id}")]
        );
        if expected == ActionStatus::Accepted && id == B {
            assert!(frame_has(&house.ha, B, "off"));
        }
    }
}

#[tokio::test]
async fn a_late_stream_update_cannot_regress_the_point_preflight_either() {
    let mut house = House::with_refresh(&[B], 60, 650, on, 60, Some("2026-11-25T00:02:00Z")).await;
    let (posted, finish) = house.origin.hold_next("/api/services/light/turn_on");
    let pending = house.submit(B);
    time::timeout(LIMIT, posted)
        .await
        .expect("POST")
        .expect("held");
    let mut stale = entity(B, "on", json!({}));
    stale["last_reported"] = json!("2026-11-25T00:01:00Z");
    delta(&mut house.ws, B, stale).await;
    time::timeout(LIMIT, wait_for(|| frame_has(&house.ha, B, "on")))
        .await
        .expect("event");
    finish.send(()).expect("acknowledge");
    let receipt = house.finish(B, pending).await;
    assert_eq!(receipt.status, ActionStatus::Accepted);
    assert_eq!(receipt.effects[0].status, ActionStatus::Accepted);
    assert!(house.reads_after_last_post().await.is_empty());
}

#[tokio::test]
async fn a_delayed_ws_version_cannot_rewind_a_newer_read_after_confirmation() {
    // No last_updated. last_reported is the only available version.
    let row = |state: &str, version: &str| {
        json!({
            "entity_id": B, "state": state, "attributes": {}, "last_reported":version
        })
    };
    let mut house = House::start(&[B], 60, 600, |_| {
        response(200).set_body_json(row("on", "2026-11-25T00:02:00Z"))
    })
    .await;
    let receipt = house.finish(B, house.submit(B)).await;
    assert_eq!(receipt.status, ActionStatus::Confirmed);
    assert!(frame_has(&house.ha, B, "on"));
    delta(&mut house.ws, B, row("off", "2026-11-25T00:01:00Z")).await;
    // An unrelated marker on the same WS proves the delayed update was processed.
    delta(
        &mut house.ws,
        SCENE,
        entity(SCENE, "seen", json!({"entity_id":[B]})),
    )
    .await;
    time::timeout(LIMIT, wait_for(|| frame_has(&house.ha, SCENE, "seen")))
        .await
        .expect("WS barrier");
    assert!(
        frame_has(&house.ha, B, "on"),
        "regressed to an older version"
    );
    delta(&mut house.ws, B, row("off", "2026-11-25T00:03:00Z")).await;
    time::timeout(LIMIT, wait_for(|| frame_has(&house.ha, B, "off")))
        .await
        .expect("genuinely newer state");
    assert_eq!(house.control.get_receipt(B).expect("sealed"), receipt);
    assert_eq!(house.posts.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_later_snapshot_with_an_older_entity_version_cannot_rewind_a_confirmed_leaf() {
    let house = House::with_refresh(
        &[B],
        60,
        1_000,
        |id| {
            let mut current = entity(id, "on", json!({}));
            current["last_updated"] = json!("2026-11-25T00:02:00Z");
            response(200).set_body_json(current)
        },
        1,
        None,
    )
    .await;
    let receipt = house.finish(B, house.submit(B)).await;
    assert_eq!(receipt.status, ActionStatus::Confirmed);
    assert!(frame_has(&house.ha, B, "on"));
    time::timeout(
        LIMIT,
        wait_for(|| {
            house
                .ha
                .frame()
                .entity(SCENE, Instant::now())
                .is_ok_and(|s| s.attributes()["revision"] == 3)
        }),
    )
    .await
    .expect("later refresh");
    assert!(
        frame_has(&house.ha, B, "on"),
        "snapshot regressed the entity"
    );
    assert_eq!(house.posts.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn stale_brightness_and_color_mode_cannot_rejuvenate_a_later_off_observation() {
    // The initial and periodic snapshots say "on" at T1. The WS changes
    // the light to "off" at T2 and clears its dynamic attributes.
    let mut house = House::with_refresh(&[A], 60, 1_000, on, 1, None).await;
    let mut latest = entity(A, "off", json!({"brightness":null,"color_mode":null}));
    latest["last_updated"] = json!("2026-11-25T00:02:00Z");
    delta(&mut house.ws, A, latest).await;
    time::timeout(LIMIT, wait_for(|| frame_has(&house.ha, A, "off")))
        .await
        .expect("initial WS");
    let expires = Instant::now() + Duration::from_secs(60);
    time::timeout(
        LIMIT,
        wait_for(|| {
            house
                .ha
                .frame()
                .entity(SCENE, Instant::now())
                .is_ok_and(|s| s.attributes()["revision"] == 3)
        }),
    )
    .await
    .expect("snapshot");
    let frame = house.ha.frame();
    let row = frame.entity(A, Instant::now()).expect("light");
    assert_eq!(row.state(), "off");
    assert!(
        row.attributes()
            .get("brightness")
            .is_some_and(Value::is_null)
    );
    assert!(matches!(
        frame.entity(A, expires),
        Err(StateReadError::Stale)
    ));
    let receipt = house.finish(A, house.submit(A)).await;
    // The fake's point GET is also old, so service acceptance is all we know.
    assert_eq!(receipt.status, ActionStatus::Accepted);
    assert_eq!(house.posts.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn older_in_flight_snapshot_cannot_rewind_a_confirmed_leaf() {
    let house = House::with_refresh(&[B], 60, 1_000, on, 1, None).await;
    let (arrived, release) = house.origin.hold_next("/api/states");
    time::timeout(LIMIT, arrived)
        .await
        .expect("next snapshot")
        .expect("held");
    let receipt = house.finish(B, house.submit(B)).await;
    assert_eq!(receipt.status, ActionStatus::Confirmed);
    assert!(frame_has(&house.ha, B, "on"));
    release.send(()).expect("resume");
    time::timeout(
        LIMIT,
        wait_for(|| {
            house
                .ha
                .frame()
                .entity(SCENE, Instant::now())
                .is_ok_and(|s| s.attributes()["revision"] == 3)
        }),
    )
    .await
    .expect("old refresh published");
    assert!(frame_has(&house.ha, B, "on"));
    // A genuinely later snapshot is authoritative, even on disagreement.
    time::timeout(LIMIT, wait_for(|| frame_has(&house.ha, B, "off")))
        .await
        .expect("later refresh");
    assert_eq!(house.control.get_receipt(B).expect("sealed"), receipt);
}

#[tokio::test]
async fn late_events_override_a_blocked_read_and_lost_sync_disables_confirmation() {
    for event in ["on", "off", "unavailable", "removed", "stopped"] {
        let mut house = House::start(&[B], 60, 600, on).await;
        let (arrived, release) = house.origin.hold_next("/api/states/light.b");
        let pending = house.submit(B);
        time::timeout(LIMIT, arrived)
            .await
            .expect("GET")
            .expect("held");
        if event == "stopped" {
            drop(house.sync.take());
            tokio::task::yield_now().await;
        } else {
            let update = if event == "removed" {
                Value::Null
            } else {
                entity(B, event, json!({"delta":true}))
            };
            delta(&mut house.ws, B, update).await;
            time::timeout(
                LIMIT,
                wait_for(|| {
                    let frame = house.ha.frame();
                    let current = frame.entity(B, Instant::now());
                    if event == "removed" {
                        matches!(current, Err(StateReadError::Missing))
                    } else {
                        current.is_ok_and(|s| s.attributes().contains_key("delta"))
                    }
                }),
            )
            .await
            .expect("published");
        }
        if event == "on" {
            // A valid WS change should finish even while HTTP is suspended.
            assert_eq!(
                house.finish(B, pending).await.status,
                ActionStatus::Confirmed
            );
        } else {
            let _ = release.send(());
            assert_eq!(
                house.finish(B, pending).await.status,
                ActionStatus::Accepted,
                "{event}"
            );
            if event != "stopped" {
                delta(&mut house.ws, B, entity(B, "on", json!({}))).await;
                time::timeout(LIMIT, wait_for(|| frame_has(&house.ha, B, "on")))
                    .await
                    .expect("published after receipt");
            }
            assert_eq!(
                house.control.get_receipt(B).expect("stored").status,
                ActionStatus::Accepted
            );
        }
    }
}

#[tokio::test]
async fn a_multi_member_receipt_rechecks_each_match_and_the_group_while_waiting() {
    for case in ["leaf", "membership", "disabled", "removed", "denied"] {
        let mut house = House::start(&[A, B], 60, 1_200, |id| {
            if case == "denied" && id == B {
                response(401)
            } else {
                response(200).set_body_json(entity(id, "on", json!({"point":true})))
            }
        })
        .await;
        let (arrived, release) = house.origin.hold_next("/api/states/light.b");
        let pending = house.submit(SCENE);
        time::timeout(LIMIT, arrived)
            .await
            .expect("GET")
            .expect("held");
        // A's newer matching observation must already be available while
        // B's GET is still suspended. A subsequent revocation undoes A too.
        time::timeout(
            LIMIT,
            wait_for(|| {
                house
                    .ha
                    .frame()
                    .entity(A, Instant::now())
                    .is_ok_and(|s| s.attributes().contains_key("point"))
            }),
        )
        .await
        .expect("first point published independently");
        if case != "denied" {
            let (id, updated) = match case {
                "membership" => (
                    SCENE,
                    entity(
                        SCENE,
                        "unknown",
                        json!({"entity_id":[A,"light.foreign"],"delta":true}),
                    ),
                ),
                "disabled" => (
                    SCENE,
                    entity(
                        SCENE,
                        "unavailable",
                        json!({"entity_id":[A,B],"delta":true}),
                    ),
                ),
                "removed" => (SCENE, Value::Null),
                _ => (A, entity(A, "off", json!({"delta":true}))),
            };
            delta(&mut house.ws, id, updated).await;
            time::timeout(
                LIMIT,
                wait_for(|| {
                    let frame = house.ha.frame();
                    let current = frame.entity(id, Instant::now());
                    if case == "removed" {
                        matches!(current, Err(StateReadError::Missing))
                    } else {
                        current.is_ok_and(|s| s.attributes().contains_key("delta"))
                    }
                }),
            )
            .await
            .expect("new evidence");
        }
        let _ = release.send(());
        let receipt = house.finish(SCENE, pending).await;
        assert_eq!(receipt.status, ActionStatus::Accepted);
        assert_eq!(receipt.effects[0].status, ActionStatus::Accepted);
        if case == "leaf" {
            assert_eq!(receipt.effects[1].status, ActionStatus::Confirmed);
        } else {
            assert_eq!(receipt.effects[1].status, ActionStatus::Accepted, "{case}");
        }
        assert_eq!(house.ha.frame().access_denied(), case == "denied");
        assert_eq!(house.reads_after_last_post().await.len(), 2);
    }
}

#[tokio::test]
async fn no_stale_partial_confirmation_while_a_sibling_remains_unobservable() {
    let house = House::start(&[A, B], 1, 1_600, |id| {
        if id == A { on(id) } else { response(503) }
    })
    .await;
    let receipt = house.finish(SCENE, house.submit(SCENE)).await;
    assert_eq!(receipt.status, ActionStatus::Accepted);
    assert!(
        receipt
            .effects
            .iter()
            .all(|leaf| leaf.status == ActionStatus::Accepted)
    );
}

#[tokio::test]
async fn expired_in_flight_evidence_cannot_confirm() {
    let house = House::start(&[B], 1, 1_800, |id| {
        on(id).set_delay(Duration::from_millis(1_100))
    })
    .await;
    let receipt = house.finish(B, house.submit(B)).await;
    assert_eq!(receipt.status, ActionStatus::Accepted);
    assert_eq!(house.reads_after_last_post().await, ["/api/states/light.b"]);
}

#[tokio::test]
async fn large_and_concurrent_controls_share_bounded_point_reads() {
    let ids = [A, B, "light.c", "light.d", "light.e", "light.f"];
    for (single_plan, bound) in [(true, 2), (false, 4)] {
        let house = House::start(&ids, 60, 2_000, on).await;
        let mut requests = FuturesUnordered::new();
        for id in ids {
            let (arrived, release) = house.origin.hold_next(&format!("/api/states/{id}"));
            requests.push(async move {
                arrived.await.expect("GET");
                release
            });
        }
        let actions = if single_plan {
            vec![SCENE]
        } else {
            ids.to_vec()
        };
        let pending: Vec<_> = actions
            .into_iter()
            .map(|id| (id, house.submit(id)))
            .collect();
        let mut held = Vec::new();
        for _ in 0..bound {
            held.push(
                time::timeout(LIMIT, requests.next())
                    .await
                    .expect("point read")
                    .expect("held"),
            );
        }
        // Every downstream GET is blocked. No further request can begin
        // until a permit is returned, even across independent plans.
        assert!(
            time::timeout(Duration::from_millis(80), requests.next())
                .await
                .is_err()
        );
        for release in held {
            release.send(()).expect("resume");
        }
        while let Some(release) = time::timeout(LIMIT, requests.next())
            .await
            .expect("next GET")
        {
            release.send(()).expect("resume");
        }
        for (id, request) in pending {
            let receipt = house.finish(id, request).await;
            assert_eq!(receipt.status, ActionStatus::Confirmed);
        }
        let mut paths = house.reads_after_last_post().await;
        paths.sort();
        assert_eq!(paths, ids.map(|id| format!("/api/states/{id}")));
    }
}

#[tokio::test]
async fn waiting_for_a_read_permit_cannot_outlive_the_confirmation_deadline() {
    let ids = [A, B, "light.c", "light.d", "light.last"];
    let mut house = House::start(&ids, 60, 3_000, on).await;
    let mut held = Vec::new();
    let mut pending = Vec::new();
    for &id in &ids[..4] {
        held.push(house.origin.hold_next(&format!("/api/states/{id}")));
        pending.push((id, house.submit(id)));
    }
    let mut releases = Vec::new();
    for (arrived, release) in held {
        time::timeout(LIMIT, arrived)
            .await
            .expect("GET")
            .expect("held");
        releases.push(release);
    }
    let last = ids[4];
    let waiting = ControlService::with_confirmation(
        house.ha.clone(),
        ControlPolicy::new(grants(&[(last, &["turn_on"])])),
        Duration::from_millis(450),
    );
    let started = Instant::now();
    assert_eq!(
        status(&waiting, last, last, Operation::TurnOn).await,
        ActionStatus::Accepted
    );
    assert!(started.elapsed() < Duration::from_millis(1_500));
    for (id, _) in &pending {
        delta(&mut house.ws, id, entity(id, "on", json!({}))).await;
    }
    for (id, action) in pending {
        assert_eq!(
            house.finish(id, action).await.status,
            ActionStatus::Confirmed
        );
    }
    drop(releases);
    assert_eq!(
        status(&waiting, last, last, Operation::TurnOn).await,
        ActionStatus::Accepted
    );
    assert!(
        house
            .origin
            .http
            .received_requests()
            .await
            .expect("trace")
            .iter()
            .all(|r| r.url.path() != "/api/states/light.last")
    );
}

#[tokio::test]
async fn stop_cover_never_confirms_from_a_position_or_requests_a_point_read() {
    const ID: &str = "cover.window";
    let server = MockServer::start().await;
    authenticated("GET", "/api/states")
        .respond_with(response(200).set_body_json([entity(
            ID,
            "opening",
            json!({"device_class":"blind","supported_features":8}),
        )]))
        .mount(&server)
        .await;
    authenticated("GET", "/api/states/cover.window")
        .respond_with(response(200))
        .expect(0)
        .mount(&server)
        .await;
    authenticated("POST", "/api/services/cover/stop_cover")
        .respond_with(response(200))
        .expect(1)
        .mount(&server)
        .await;
    let ha = client(server.uri());
    let _sync = StateSync::start(&ha);
    time::timeout(LIMIT, wait_for(|| frame_has(&ha, ID, "opening")))
        .await
        .expect("initial snapshot");
    let service = ControlService::with_confirmation(
        ha,
        ControlPolicy::new(grants(&[(ID, &["stop_cover"])])),
        Duration::from_secs(2),
    );
    for _ in 0..2 {
        assert_eq!(
            status(&service, ID, ID, Operation::StopCover).await,
            ActionStatus::Accepted
        );
    }
}
