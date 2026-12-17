#![allow(clippy::expect_used)]

#[path = "ha_integration/confirmation.rs"]
mod confirmation;
#[path = "ha_integration/room_lighting.rs"]
mod room_lighting;
mod support;

use std::{
    collections::HashMap,
    num::{NonZeroU32, NonZeroU64},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, SystemTime},
};

use futures_util::poll;
use nexa_config::HaControlPolicyConfig;
use nexa_ha::{
    ActionRequest, ActionStatus, Brightness, CircuitBreakerConfig, ControlError, ControlPolicy,
    ControlService, EffectIntent, HaClient, HaError, NotSentReason, Operation, OperationError,
    PlanError, RefreshFailure, StateReadError, authorize_action,
    readers::{
        self, CameraHealth, DiagnosticHealth, DiagnosticKind, EnergyKind, MediaState, ReadError,
    },
};
use serde_json::{Value, json};
use support::{
    HaOrigin, StateSync, TOKEN, authenticated, config, delta, entity, paused, recv, response,
    wait_for,
};
use tokio::time::{self, Instant};
use wiremock::{
    Mock, MockServer,
    matchers::{body_json, method, path},
};

fn client(url: String) -> HaClient {
    HaClient::new(&config(url), TOKEN).expect("client")
}

fn grants(entries: &[(&str, &[&str])]) -> HaControlPolicyConfig {
    HaControlPolicyConfig {
        entities: entries
            .iter()
            .map(|(id, ops)| ((*id).into(), ops.iter().map(|op| (*op).into()).collect()))
            .collect(),
        ..HaControlPolicyConfig::default()
    }
}

fn intent(entity_id: &str, operation: Operation) -> EffectIntent {
    EffectIntent {
        entity_id: entity_id.into(),
        operation,
    }
}

fn req(request_id: &str, entity_id: &str, operation: Operation) -> ActionRequest {
    ActionRequest {
        request_id: request_id.into(),
        action: intent(entity_id, operation),
    }
}

async fn status(
    service: &ControlService,
    id: &str,
    entity_id: &str,
    operation: Operation,
) -> ActionStatus {
    service
        .execute(req(id, entity_id, operation))
        .await
        .expect("receipt")
        .status
}

async fn mount_state(server: &MockServer, id: &str, state: &str, attributes: Value) {
    authenticated("GET", &format!("/api/states/{id}"))
        .respond_with(response(200).set_body_json(entity(id, state, attributes)))
        .mount(server)
        .await;
}

fn frame_has(ha: &HaClient, entity_id: &str, expected: &str) -> bool {
    ha.frame()
        .entity(entity_id, Instant::now())
        .is_ok_and(|state| state.state() == expected)
}

#[tokio::test]
async fn websocket_reconnect_reconciles_and_projects_updates() {
    paused(async {
        let mut origin = HaOrigin::start().await;
        let recovered = Arc::new(AtomicBool::new(false));
        let snapshot_recovered = Arc::clone(&recovered);
        authenticated("GET", "/api/states")
            .respond_with(move |_: &wiremock::Request| {
                let state = if snapshot_recovered.load(Ordering::SeqCst) {
                    "on"
                } else {
                    "off"
                };
                response(200).set_body_json([entity("light.main", state, json!({}))])
            })
            .mount(&origin.http)
            .await;
        let ha = client(origin.url.clone());
        let _sync = StateSync::start(&ha);
        let mut first = origin.sessions.recv().await.expect("first subscription");
        wait_for(|| frame_has(&ha, "light.main", "off")).await;
        assert!(ha.run_state_sync().await.is_err());
        let before_event = ha.frame();
        delta(
            &mut first,
            "light.event",
            entity("light.event", "on", json!({})),
        )
        .await;
        wait_for(|| frame_has(&ha, "light.event", "on")).await;
        assert!(matches!(
            before_event.entity("light.event", Instant::now()),
            Err(StateReadError::Missing)
        ));
        recovered.store(true, Ordering::SeqCst);
        first.close(None).await.expect("disconnect");
        use futures_util::StreamExt;
        assert!(first.next().await.is_none_or(|message| message.is_err()));
        wait_for(|| frame_has(&ha, "light.main", "on")).await;
        // The reconciliation starts before the reconnect timer is armed.
        time::advance(Duration::from_millis(1001)).await;
        let mut second = origin
            .sessions
            .recv()
            .await
            .expect("reconnected subscription");
        delta(
            &mut second,
            "light.main",
            entity("light.main", "unknown", json!({})),
        )
        .await;
        wait_for(|| frame_has(&ha, "light.main", "unknown")).await;
    })
    .await;
}

#[tokio::test]
async fn silent_websocket_requires_pong_and_reconnects() {
    paused(async {
        let mut origin = HaOrigin::start().await;
        authenticated("GET", "/api/states")
            .respond_with(response(200).set_body_json(Vec::<Value>::new()))
            .mount(&origin.http)
            .await;
        let ha = client(origin.url.clone());
        let _sync = StateSync::start(&ha);
        let mut peer = origin.sessions.recv().await.expect("first subscription");
        delta(
            &mut peer,
            "light.marker",
            entity("light.marker", "on", json!({})),
        )
        .await;
        wait_for(|| frame_has(&ha, "light.marker", "on")).await;
        time::advance(Duration::from_millis(30001)).await;
        let ping = recv(&mut peer).await;
        assert_eq!(ping["type"], "ping");
        time::advance(Duration::from_millis(2001)).await;
        // The closed transport establishes the timeout before advancing backoff.
        use futures_util::StreamExt;
        assert!(peer.next().await.is_none_or(|message| message.is_err()));
        time::advance(Duration::from_millis(1001)).await;
        let _second = origin.sessions.recv().await.expect("heartbeat reconnect");
    })
    .await;
}

#[tokio::test]
async fn in_flight_snapshot_preserves_newer_delta_and_removal() {
    paused(async {
        let mut origin = HaOrigin::start().await;
        let ha = client(origin.url.clone());
        authenticated("GET", "/api/states")
            .respond_with(response(200).set_body_json([
                entity("light.a", "off", json!({})),
                entity("light.b", "off", json!({})),
                entity("light.snapshot", "off", json!({})),
            ]))
            .mount(&origin.http)
            .await;
        let (arrived, release) = origin.hold_next("/api/states");
        let _sync = StateSync::start(&ha);
        arrived.await.expect("snapshot request in flight");
        // Keep any immediate follow-up snapshot from masking the first publication.
        let (_follow_up, _continue) = origin.hold_next("/api/states");
        let mut peer = origin.sessions.recv().await.expect("subscription");
        let mut changed = entity("light.a", "on", json!({}));
        changed["last_updated"] = json!("2026-11-25T00:00:01Z");
        delta(&mut peer, "light.a", changed).await;
        delta(&mut peer, "light.b", Value::Null).await;
        delta(
            &mut peer,
            "light.marker",
            entity("light.marker", "on", json!({})),
        )
        .await;
        wait_for(|| frame_has(&ha, "light.marker", "on")).await;
        release.send(()).expect("release REST");
        wait_for(|| frame_has(&ha, "light.snapshot", "off")).await;
        assert!(frame_has(&ha, "light.a", "on"));
        assert!(matches!(
            ha.frame().entity("light.b", Instant::now()),
            Err(StateReadError::Missing)
        ));
    })
    .await;
}

#[tokio::test]
async fn periodic_rest_refreshes_even_when_websocket_is_unavailable() {
    paused(async {
        let server = MockServer::start().await;
        let mut settings = config(server.uri());
        settings.full_refresh_interval_s = 3;
        let ha = HaClient::new(&settings, TOKEN).expect("client");
        let updated = Arc::new(AtomicBool::new(false));
        let snapshot_updated = Arc::clone(&updated);
        authenticated("GET", "/api/states")
            .respond_with(move |_: &wiremock::Request| {
                let state = if snapshot_updated.load(Ordering::SeqCst) {
                    "on"
                } else {
                    "off"
                };
                response(200).set_body_json([entity("light.main", state, json!({}))])
            })
            .expect(2)
            .mount(&server)
            .await;
        let _sync = StateSync::start(&ha);
        wait_for(|| frame_has(&ha, "light.main", "off")).await;
        updated.store(true, Ordering::SeqCst);
        time::advance(Duration::from_millis(3001)).await;
        wait_for(|| frame_has(&ha, "light.main", "on")).await;
    })
    .await;
}

#[tokio::test]
async fn fresh_unavailable_blocks_unknown_scene_runs_and_expired_unavailable_rechecks() {
    paused(async {
        let server = MockServer::start().await;
        authenticated("GET", "/api/states")
            .respond_with(response(200).set_body_json([
                entity("light.recovered", "unavailable", json!({})),
                entity("light.outage", "unavailable", json!({})),
                entity(
                    "scene.first",
                    "unknown",
                    json!({"entity_id": ["light.scene_leaf"]}),
                ),
                entity("light.scene_leaf", "off", json!({})),
            ]))
            .mount(&server)
            .await;
        authenticated("GET", "/api/states/light.recovered")
            .respond_with(response(200).set_body_json(entity(
                "light.recovered",
                "unknown",
                json!({}),
            )))
            .expect(1)
            .mount(&server)
            .await;
        authenticated("GET", "/api/states/light.outage")
            .respond_with(response(503))
            .expect(1)
            .mount(&server)
            .await;
        for id in ["light.recovered", "light.scene_leaf"] {
            authenticated("POST", "/api/services/light/turn_on")
                .and(body_json(json!({"entity_id": id})))
                .respond_with(response(200))
                .expect(1)
                .mount(&server)
                .await;
        }
        Mock::given(method("POST"))
            .and(path("/api/services/scene/turn_on"))
            .respond_with(response(500))
            .expect(0)
            .mount(&server)
            .await;
        let ha = client(server.uri());
        let _sync = StateSync::start(&ha);
        wait_for(|| frame_has(&ha, "light.recovered", "unavailable")).await;
        let policy = ControlPolicy::new(grants(&[
            ("light.recovered", &["turn_on"]),
            ("light.outage", &["turn_on"]),
            ("scene.first", &["activate_scene"]),
            ("light.scene_leaf", &["turn_on"]),
        ]))
        .with_effects(
            HashMap::from([(
                "scene.first".into(),
                vec![intent("light.scene_leaf", Operation::TurnOn)],
            )]),
            HashMap::new(),
        );
        let service = ControlService::new(ha.clone(), policy);
        assert_eq!(
            status(&service, "blocked", "light.recovered", Operation::TurnOn).await,
            ActionStatus::NotSent(NotSentReason::Unavailable)
        );
        assert_eq!(
            status(&service, "scene", "scene.first", Operation::ActivateScene).await,
            ActionStatus::Accepted
        );
        time::advance(Duration::from_secs(5)).await;
        assert!(matches!(
            ha.frame().entity("light.recovered", Instant::now()),
            Err(StateReadError::Stale)
        ));
        assert_eq!(
            status(&service, "recovered", "light.recovered", Operation::TurnOn).await,
            ActionStatus::Accepted
        );
        assert_eq!(
            status(
                &service,
                "still-uncertain",
                "light.outage",
                Operation::TurnOn
            )
            .await,
            ActionStatus::NotSent(NotSentReason::StateUnverified)
        );
    })
    .await;
}

#[tokio::test]
async fn fail_closed_denies_ungranted_restricted_and_unreviewed_effects() {
    paused(async {
        let server = MockServer::start().await;
        mock_no_traffic(&server).await;
        let ha = client(server.uri());
        let policy = grants(&[
            ("lock.front", &["unlock", "turn_on"]),
            ("alarm_control_panel.home", &["alarm_disarm", "turn_off"]),
            ("scene.missing", &["activate_scene"]),
            ("scene.hidden", &["activate_scene"]),
            ("light.dim", &["brightness"]),
            ("light.patio", &["color_temp_kelvin"]),
        ]);
        assert!(authorize_action(&policy, "lock.front", "unlock").is_err());
        assert!(authorize_action(&policy, "alarm_control_panel.home", "alarm_disarm").is_err());
        let service = ControlService::new(
            ha,
            ControlPolicy::new(policy).with_effects(
                HashMap::from([(
                    "scene.hidden".into(),
                    vec![intent("lock.front", Operation::TurnOn)],
                )]),
                HashMap::new(),
            ),
        );
        for (id, entity_id, op, reason) in [
            ("one", "lock.front", Operation::TurnOn, PlanError::Denied),
            (
                "two",
                "alarm_control_panel.home",
                Operation::TurnOff,
                PlanError::Denied,
            ),
            (
                "three",
                "light.unselected",
                Operation::TurnOn,
                PlanError::Denied,
            ),
            (
                "four",
                "scene.missing",
                Operation::ActivateScene,
                PlanError::Unreviewed,
            ),
            (
                "five",
                "scene.hidden",
                Operation::ActivateScene,
                PlanError::Denied,
            ),
            (
                "six",
                "light.dim",
                Operation::Brightness {
                    brightness: Brightness::Percent(101),
                },
                PlanError::InvalidParameters,
            ),
            (
                "seven",
                "light.patio",
                Operation::ColorTempKelvin {
                    color_temp_kelvin: 2700,
                    brightness: Some(Brightness::Percent(50)),
                },
                PlanError::Denied,
            ),
        ] {
            assert_eq!(
                status(&service, id, entity_id, op).await,
                ActionStatus::NotSent(NotSentReason::Policy(reason))
            );
        }
        assert!(
            serde_json::from_value::<Operation>(
                json!({"type": "turn_on", "entity_id": "lock.front"})
            )
            .is_err()
        );
    })
    .await;
}

async fn mock_no_traffic(server: &MockServer) {
    for verb in ["GET", "POST"] {
        Mock::given(method(verb))
            .respond_with(response(500))
            .expect(0)
            .mount(server)
            .await;
    }
}

#[tokio::test]
async fn receipts_survive_cancellation_and_fifo_is_per_entity() {
    paused(async {
        let origin = HaOrigin::start().await;
        let ha = client(origin.url.clone());
        let service = ControlService::new(
            ha,
            ControlPolicy::new(grants(&[
                ("light.same", &["turn_on", "turn_off"]),
                ("light.other", &["turn_on"]),
            ])),
        );
        mount_state(&origin.http, "light.same", "off", json!({})).await;
        mount_state(&origin.http, "light.other", "off", json!({})).await;
        for (verb, entity_id) in [
            ("turn_on", "light.same"),
            ("turn_off", "light.same"),
            ("turn_on", "light.other"),
        ] {
            authenticated("POST", &format!("/api/services/light/{verb}"))
                .and(body_json(json!({"entity_id": entity_id})))
                .respond_with(response(200))
                .expect(1)
                .mount(&origin.http)
                .await;
        }
        let (arrived, release) = origin.hold_next("/api/services/light/turn_on");
        let request = req("idempotent", "light.same", Operation::TurnOn);
        let mut first = Box::pin(service.execute_with_clock(request.clone(), || 1_800_000_000_123));
        assert!(poll!(&mut first).is_pending());
        arrived.await.expect("first POST");
        drop(first);
        let pending = service.lookup("idempotent").expect("pending");
        assert_eq!(pending.status, ActionStatus::InProgress);
        assert_eq!(pending.completed_at_unix_ms, 0);
        assert!(service.recent(128).is_empty());
        let conflict = service
            .execute(req("idempotent", "light.same", Operation::TurnOff))
            .await
            .expect_err("body conflict");
        assert_eq!(conflict, ControlError::IdempotencyConflict);
        assert_eq!(conflict.http_status_code(), 409);
        let mut second = Box::pin(service.execute(req("next", "light.same", Operation::TurnOff)));
        assert!(poll!(&mut second).is_pending());
        // Fill the completed FIFO while the first POST and its same-lane successor are pending.
        for index in 0..1025 {
            assert_eq!(
                status(
                    &service,
                    &format!("denied-{index}"),
                    "switch.denied",
                    Operation::TurnOn
                )
                .await,
                ActionStatus::NotSent(NotSentReason::Policy(PlanError::Denied))
            );
        }
        assert!(service.get_receipt("denied-0").is_none());
        assert!(service.get_receipt("denied-1").is_some());
        let recent = req("denied-1024", "switch.denied", Operation::TurnOn);
        assert!(Arc::ptr_eq(
            &service
                .get_receipt(&recent.request_id)
                .expect("recent receipt"),
            &service.execute(recent).await.expect("recent replay")
        ));
        for id in ["next", "idempotent"] {
            assert_eq!(
                service
                    .execute(req(id, "switch.denied", Operation::TurnOn))
                    .await
                    .unwrap_err(),
                ControlError::IdempotencyConflict
            );
        }
        let mut replay = Box::pin(service.execute(request.clone()));
        assert!(poll!(&mut replay).is_pending());
        assert_eq!(
            status(&service, "other", "light.other", Operation::TurnOn).await,
            ActionStatus::Accepted
        );
        assert!(service.get_receipt("denied-1").is_none());
        let requests = origin.http.received_requests().await.expect("request log");
        assert!(
            !requests
                .iter()
                .any(|request| request.url.path() == "/api/services/light/turn_off")
        );
        assert!(service.get_receipt("idempotent").is_none());
        release.send(()).expect("release original POST");
        let original = replay.await.expect("original receipt");
        assert_eq!(
            second.await.expect("queued receipt").status,
            ActionStatus::Accepted
        );
        assert_eq!(original.status, ActionStatus::Accepted);
        assert_eq!(original.completed_at_unix_ms, 1_800_000_000_123);
        let recent = service.recent(2);
        assert_eq!(recent[0].request_id, "next");
        assert_eq!(recent[1].request_id, "idempotent");
        assert!(Arc::ptr_eq(&original, &recent[1]));
        assert!(Arc::ptr_eq(
            &original,
            &service.get_receipt("idempotent").expect("stored receipt")
        ));
        assert!(Arc::ptr_eq(
            &original,
            &service.execute(request).await.expect("later replay")
        ));
    })
    .await;
}

#[tokio::test]
async fn breaker_opens_after_failures_and_allows_only_one_half_open_probe() {
    paused(async {
        let origin = HaOrigin::start().await;
        let service = ControlService::with_breaker(
            client(origin.url.clone()),
            ControlPolicy::new(grants(&[
                ("light.first", &["turn_on"]),
                ("light.second", &["turn_on"]),
            ])),
            CircuitBreakerConfig {
                failure_threshold: NonZeroU32::new(2).expect("positive threshold"),
                cooldown_s: NonZeroU64::new(10).expect("positive duration"),
            },
        );
        for id in ["light.first", "light.second"] {
            mount_state(&origin.http, id, "off", json!({})).await;
        }
        let healthy = Arc::new(AtomicBool::new(false));
        let response_healthy = Arc::clone(&healthy);
        authenticated("POST", "/api/services/light/turn_on")
            .respond_with(move |_: &wiremock::Request| {
                response(if response_healthy.load(Ordering::SeqCst) {
                    200
                } else {
                    503
                })
            })
            .expect(5)
            .mount(&origin.http)
            .await;
        for id in ["first-failure", "second-failure"] {
            assert_eq!(
                status(&service, id, "light.first", Operation::TurnOn).await,
                ActionStatus::Uncertain
            );
        }
        assert_eq!(
            status(&service, "blocked", "light.second", Operation::TurnOn).await,
            ActionStatus::NotSent(NotSentReason::CircuitOpen)
        );
        time::advance(Duration::from_secs(10)).await;
        let (arrived, release) = origin.hold_next("/api/services/light/turn_on");
        let mut probe =
            Box::pin(service.execute(req("probe-fails", "light.first", Operation::TurnOn)));
        assert!(poll!(&mut probe).is_pending());
        arrived.await.expect("half-open probe started");
        assert_eq!(
            status(
                &service,
                "other-during-probe",
                "light.second",
                Operation::TurnOn
            )
            .await,
            ActionStatus::NotSent(NotSentReason::CircuitOpen)
        );
        release.send(()).expect("let probe fail");
        assert_eq!(
            probe.await.expect("probe receipt").status,
            ActionStatus::Uncertain
        );
        healthy.store(true, Ordering::SeqCst);
        assert_eq!(
            status(&service, "still-open", "light.second", Operation::TurnOn).await,
            ActionStatus::NotSent(NotSentReason::CircuitOpen)
        );
        time::advance(Duration::from_secs(10)).await;
        assert_eq!(
            status(&service, "probe-recovers", "light.first", Operation::TurnOn).await,
            ActionStatus::Accepted
        );
        assert_eq!(
            status(&service, "closed", "light.second", Operation::TurnOn).await,
            ActionStatus::Accepted
        );
    })
    .await;
}

#[tokio::test]
async fn timeout_after_dispatch_is_recorded_without_replay() {
    paused(async {
        let origin = HaOrigin::start().await;
        let service = ControlService::new(
            client(origin.url.clone()),
            ControlPolicy::new(grants(&[("light.target", &["turn_on"])])),
        );
        mount_state(&origin.http, "light.target", "off", json!({})).await;
        let post = authenticated("POST", "/api/services/light/turn_on")
            .respond_with(response(200))
            .expect(1)
            .mount_as_scoped(&origin.http)
            .await;
        let (_arrived, _release) = origin.hold_next("/api/services/light/turn_on");
        let action = req("timeout", "light.target", Operation::TurnOn);
        let mut pending = Box::pin(service.execute(action.clone()));
        assert!(poll!(&mut pending).is_pending());
        post.wait_until_satisfied().await;
        time::advance(Duration::from_millis(2001)).await;
        assert_eq!(
            pending.await.expect("timeout receipt").status,
            ActionStatus::Uncertain
        );
        assert_eq!(
            service
                .execute(action)
                .await
                .expect("original timeout")
                .status,
            ActionStatus::Uncertain
        );
    })
    .await;
}

#[tokio::test]
async fn typed_operations_apply_observed_bounds_and_emit_exact_service_data() {
    paused(async {
        let server = MockServer::start().await;
        let service = ControlService::new(client(server.uri()), ControlPolicy::new(grants(&[
            ("light.test", &["brightness", "color_temp_kelvin"]),
            ("light.unreviewed_group", &["turn_on"]),
            ("cover.window", &["set_cover_position"]),
            ("climate.test", &["set_temperature"]),
        ])));
        mount_state(&server, "light.test", "off", json!({
            "supported_color_modes": ["color_temp"], "min_color_temp_kelvin": 2500, "max_color_temp_kelvin": 5000,
        })).await;
        mount_state(&server, "light.unreviewed_group", "on", json!({"entity_id": ["light.test"]})).await;
        mount_state(&server, "cover.window", "open", json!({"device_class": "blind", "supported_features": 4})).await;
        mount_state(&server, "climate.test", "cool", json!({
            "supported_features": 1, "hvac_modes": ["off", "cool"], "min_temp": 17.0, "max_temp": 29.0, "target_temp_step": 0.5,
        })).await;
        authenticated("GET", "/api/config").respond_with(response(200).set_body_json(json!({"unit_system":{"temperature":"°C"}}))).expect(2).mount(&server).await;
        for (route, data) in [
            ("/api/services/light/turn_on", json!({"entity_id": "light.test", "color_temp_kelvin": 2700, "brightness": 127})),
            ("/api/services/light/turn_off", json!({"entity_id": "light.test"})),
            ("/api/services/cover/set_cover_position", json!({"entity_id": "cover.window", "position": 55})),
            ("/api/services/climate/set_temperature", json!({"entity_id": "climate.test", "temperature": 22.5})),
        ] {
            authenticated("POST", route).and(body_json(data)).respond_with(response(200)).expect(1).mount(&server).await;
        }
        for (id, entity_id, operation, expected) in [
            ("good-color", "light.test", Operation::ColorTempKelvin { color_temp_kelvin: 2700, brightness: Some(Brightness::Raw(127)) }, ActionStatus::Accepted),
            ("off-by-dim", "light.test", Operation::Brightness { brightness: Brightness::Percent(0) }, ActionStatus::Accepted),
            ("bad-color", "light.test", Operation::ColorTempKelvin { color_temp_kelvin: 2000, brightness: None }, ActionStatus::NotSent(NotSentReason::Capability(OperationError::Unsupported))),
            ("cover-pos", "cover.window", Operation::SetCoverPosition { position: 55 }, ActionStatus::Accepted),
            ("good-temp", "climate.test", Operation::SetTemperature { temperature: 22.5 }, ActionStatus::Accepted),
            ("bad-step", "climate.test", Operation::SetTemperature { temperature: 22.2 }, ActionStatus::NotSent(NotSentReason::Capability(OperationError::Unsupported))),
            ("native-group", "light.unreviewed_group", Operation::TurnOn, ActionStatus::NotSent(NotSentReason::Capability(OperationError::UnreviewedGroup))),
        ] {
            assert_eq!(status(&service, id, entity_id, operation).await, expected);
        }
        assert_eq!(server.received_requests().await.expect("request log").iter().filter(|request| request.method == wiremock::http::Method::POST).count(), 4);
    }).await;
}

#[tokio::test]
async fn readers_project_only_current_state_and_expire_at_the_same_bound() {
    paused(async {
        let server = MockServer::start().await;
        authenticated("GET", "/api/states").respond_with(response(200).set_body_json([
            entity("sensor.power", "1.5", json!({"device_class": "power", "unit_of_measurement": "kW"})),
            entity("calendar.work", "off", json!({
                "message": "Synthetic event", "start_time": "2026-11-25 09:00:00", "end_time": "2026-11-25 10:00:00",
            })),
            entity("media_player.music", "playing", json!({"volume_level": 0.25, "is_volume_muted": false, "media_title": "Test song"})),
            entity("camera.safe", "recording", json!({"access_token": "synthetic-private-data"})),
            entity("binary_sensor.camera_net", "off", json!({"device_class": "connectivity"})),
        ])).mount(&server).await;
        let ha = client(server.uri());
        let _sync = StateSync::start(&ha);
        wait_for(|| frame_has(&ha, "sensor.power", "1.5")).await;
        let frame = ha.frame();
        let reported = chrono::DateTime::parse_from_rfc3339(support::UPDATED).expect("fixture timestamp");
        let wall = SystemTime::from(reported) + Duration::from_secs(4);
        let max_age = Duration::from_secs(5);
        let now = Instant::now();
        let energy = readers::energy(&frame, "sensor.power", EnergyKind::Power, now, wall, max_age).expect("energy");
        assert_eq!((energy.value, energy.unit), (1500.0, "W"));
        assert_eq!(
            readers::energy(&frame, "sensor.power", EnergyKind::Power, now, wall + Duration::from_secs(1), max_age),
            Err(ReadError::StaleMeasurement)
        );
        let calendar = readers::calendar(&frame, "calendar.work", now).expect("calendar");
        assert!(!calendar.active);
        assert_eq!(calendar.current_or_next.expect("upcoming event").summary, "Synthetic event");
        let media = readers::media(&frame, "media_player.music", now).expect("media");
        assert_eq!((media.state, media.volume), (MediaState::Playing, Some(0.25)));
        assert_eq!(readers::camera_health(&frame, "camera.safe", now), Ok(CameraHealth::Online));
        assert_eq!(readers::camera_diagnostic(&frame, "binary_sensor.camera_net", DiagnosticKind::Connectivity, now), Ok(DiagnosticHealth::Issue));

        time::advance(max_age).await;
        let now = Instant::now();
        let stale = ReadError::Observation(StateReadError::Stale);
        assert_eq!(readers::energy(&frame, "sensor.power", EnergyKind::Power, now, wall, max_age), Err(stale));
        assert_eq!(readers::calendar(&frame, "calendar.work", now), Err(stale));
        assert_eq!(readers::media(&frame, "media_player.music", now), Err(stale));
        assert_eq!(readers::camera_health(&frame, "camera.safe", now), Err(stale));
        assert_eq!(readers::camera_diagnostic(&frame, "binary_sensor.camera_net", DiagnosticKind::Connectivity, now), Err(stale));
    }).await;
}

#[tokio::test]
async fn point_lookup_cannot_resurrect_an_entity_removed_while_it_was_in_flight() {
    paused(async {
        let mut origin = HaOrigin::start().await;
        authenticated("GET", "/api/states")
            .respond_with(response(200).set_body_json([entity("light.marker", "off", json!({}))]))
            .mount(&origin.http)
            .await;
        let stale = authenticated("GET", "/api/states/light.removed")
            .respond_with(response(200).set_body_json(entity("light.removed", "off", json!({}))))
            .expect(1)
            .mount_as_scoped(&origin.http)
            .await;
        Mock::given(method("POST"))
            .respond_with(response(200))
            .expect(0)
            .mount(&origin.http)
            .await;
        let ha = client(origin.url.clone());
        let _sync = StateSync::start(&ha);
        let mut peer = origin.sessions.recv().await.expect("subscription");
        wait_for(|| frame_has(&ha, "light.marker", "off")).await;
        // Ensure a follow-up snapshot cannot erase the tombstone during this test.
        let (_follow_up, _continue) = origin.hold_next("/api/states");
        let (_arrived, release) = origin.hold_next("/api/states/light.removed");
        let service = ControlService::new(
            ha.clone(),
            ControlPolicy::new(grants(&[("light.removed", &["turn_on"])])),
        );
        let mut pending =
            Box::pin(service.execute(req("remove-race", "light.removed", Operation::TurnOn)));
        assert!(poll!(&mut pending).is_pending());
        stale.wait_until_satisfied().await;
        delta(&mut peer, "light.removed", Value::Null).await;
        delta(
            &mut peer,
            "light.marker",
            entity("light.marker", "on", json!({})),
        )
        .await;
        wait_for(|| frame_has(&ha, "light.marker", "on")).await;
        release.send(()).expect("release point lookup");
        assert_eq!(
            pending.await.expect("removal receipt").status,
            ActionStatus::NotSent(NotSentReason::StateUnverified)
        );
    })
    .await;
}

#[tokio::test]
async fn scene_preflight_verifies_membership_and_every_leaf_before_dispatch() {
    paused(async {
        let server = MockServer::start().await;
        for (entity_id, state, attrs) in [
            (
                "scene.drift",
                "unknown",
                json!({"entity_id": ["light.first", "lock.hidden"]}),
            ),
            (
                "scene.correct",
                "unknown",
                json!({"entity_id": ["light.second", "light.first"]}),
            ),
            ("light.first", "off", json!({})),
            ("light.second", "unavailable", json!({})),
        ] {
            mount_state(&server, entity_id, state, attrs).await;
        }
        Mock::given(method("POST"))
            .respond_with(response(200))
            .expect(0)
            .mount(&server)
            .await;
        let leaves = vec![
            intent("light.first", Operation::TurnOn),
            intent("light.second", Operation::TurnOn),
        ];
        let policy = ControlPolicy::new(grants(&[
            ("scene.drift", &["activate_scene"]),
            ("scene.correct", &["activate_scene"]),
            ("light.first", &["turn_on"]),
            ("light.second", &["turn_on"]),
        ]))
        .with_effects(
            HashMap::from([
                ("scene.drift".into(), leaves.clone()),
                ("scene.correct".into(), leaves),
            ]),
            HashMap::new(),
        );
        let service = ControlService::new(client(server.uri()), policy);
        assert_eq!(
            status(
                &service,
                "membership-changed",
                "scene.drift",
                Operation::ActivateScene
            )
            .await,
            ActionStatus::NotSent(NotSentReason::Policy(PlanError::MembershipChanged))
        );
        assert_eq!(
            status(
                &service,
                "leaf-unavailable",
                "scene.correct",
                Operation::ActivateScene
            )
            .await,
            ActionStatus::NotSent(NotSentReason::Unavailable)
        );
    })
    .await;
}

#[tokio::test]
async fn snapshot_accepts_entities_with_empty_state() {
    paused(async {
        let mut origin = HaOrigin::start().await;
        authenticated("GET", "/api/states")
            .respond_with(response(200).set_body_json([
                entity("light.main", "off", json!({})),
                entity("sensor.kza_focus_name", "", json!({})),
            ]))
            .mount(&origin.http)
            .await;
        let ha = client(origin.url.clone());
        let _sync = StateSync::start(&ha);
        let _peer = origin.sessions.recv().await.expect("subscription");
        wait_for(|| frame_has(&ha, "light.main", "off")).await;
        assert!(frame_has(&ha, "sensor.kza_focus_name", ""));
    })
    .await;
}

#[tokio::test]
async fn access_denial_blocks_cached_commands_until_full_recovery_and_never_replays() {
    paused(async {
        let server = MockServer::start().await;
        let mut settings = config(server.uri());
        settings.full_refresh_interval_s = 1;
        let ha = HaClient::new(&settings, TOKEN).expect("client");
        let code = Arc::new(std::sync::atomic::AtomicU16::new(200));
        let outcome = code.clone();
        authenticated("GET", "/api/states")
            .respond_with(move |_: &wiremock::Request| {
                response(outcome.load(Ordering::SeqCst)).set_body_json([entity(
                    "light.main",
                    "off",
                    json!({}),
                )])
            })
            .mount(&server)
            .await;
        authenticated("POST", "/api/services/light/turn_on")
            .respond_with(response(200))
            .expect(1)
            .mount(&server)
            .await;
        let _sync = StateSync::start(&ha);
        let service = ControlService::new(
            ha.clone(),
            ControlPolicy::new(grants(&[("light.main", &["turn_on"])])),
        );
        wait_for(|| frame_has(&ha, "light.main", "off")).await;
        let denied = ActionStatus::NotSent(NotSentReason::AccessDenied);
        for (i, http_status) in [403, 503, 401].into_iter().enumerate() {
            code.store(http_status, Ordering::SeqCst);
            time::advance(Duration::from_millis(1001)).await;
            wait_for(|| ha.frame().consecutive_failures() == i as u64 + 1).await;
            let frame = ha.frame();
            assert!(frame.access_denied());
            assert!(!frame.snapshot_is_fresh(Instant::now()));
            assert!(frame.entity("light.main", Instant::now()).is_err());
            assert_eq!(
                frame.refresh_failure().expect("reason").code(),
                if http_status == 401 {
                    "unauthorized"
                } else {
                    "forbidden"
                }
            );
            assert_eq!(
                status(
                    &service,
                    &format!("denied-{i}"),
                    "light.main",
                    Operation::TurnOn
                )
                .await,
                denied
            );
        }
        assert!(
            server
                .received_requests()
                .await
                .expect("log")
                .iter()
                .all(|r| r.method == wiremock::http::Method::GET
                    && matches!(r.url.path(), "/api/states" | "/api/websocket"))
        );
        code.store(200, Ordering::SeqCst);
        time::advance(Duration::from_millis(1001)).await;
        wait_for(|| frame_has(&ha, "light.main", "off")).await;
        assert_eq!(ha.frame().consecutive_failures(), 0);
        assert_eq!(ha.frame().refresh_failure(), None);
        assert_eq!(
            status(&service, "denied-0", "light.main", Operation::TurnOn).await,
            denied
        );
        assert_eq!(
            status(&service, "new", "light.main", Operation::TurnOn).await,
            ActionStatus::Accepted
        );
    })
    .await;
}

#[tokio::test]
async fn brief_denial_invalidates_pending_lanes_and_remaining_scene_effects() {
    paused(async {
        let mut origin = HaOrigin::start().await;
        let mut settings = config(origin.url.clone());
        settings.full_refresh_interval_s = 1;
        settings.timeout_ms = 10_000;
        let ha = HaClient::new(&settings, TOKEN).expect("client");
        let denied = Arc::new(AtomicBool::new(false));
        let blocked = denied.clone();
        authenticated("GET", "/api/states")
            .respond_with(move |_: &wiremock::Request| {
                if blocked.load(Ordering::SeqCst) {
                    return response(403);
                }
                response(200).set_body_json([
                    entity(
                        "scene.reading",
                        "unknown",
                        json!({"entity_id":["light.a","light.b"]}),
                    ),
                    entity("light.a", "on", json!({})),
                    entity("light.b", "off", json!({})),
                ])
            })
            .mount(&origin.http)
            .await;
        for (verb, id) in [("turn_on", "light.a"), ("turn_off", "light.a")] {
            authenticated("POST", &format!("/api/services/light/{verb}"))
                .and(body_json(json!({"entity_id": id})))
                .respond_with(response(200))
                .expect(1)
                .mount(&origin.http)
                .await;
        }
        let _sync = StateSync::start(&ha);
        let _peer = origin.sessions.recv().await.expect("subscription");
        wait_for(|| frame_has(&ha, "light.a", "on")).await;
        let policy = ControlPolicy::new(grants(&[
            ("scene.reading", &["activate_scene"]),
            ("light.a", &["turn_on", "turn_off"]),
            ("light.b", &["turn_on"]),
        ]))
        .with_effects(
            HashMap::from([(
                "scene.reading".into(),
                vec![
                    intent("light.a", Operation::TurnOn),
                    intent("light.b", Operation::TurnOn),
                ],
            )]),
            HashMap::new(),
        );
        let service = ControlService::with_confirmation(ha.clone(), policy, Duration::ZERO);
        let (arrived, release) = origin.hold_next("/api/services/light/turn_on");
        let scene = service
            .submit_with_clock(
                req("scene", "scene.reading", Operation::ActivateScene),
                || 1,
            )
            .expect("scene");
        arrived.await.expect("first effect in flight");
        let queued = service
            .submit_with_clock(req("queued", "light.a", Operation::TurnOff), || 2)
            .expect("queued");
        denied.store(true, Ordering::SeqCst);
        time::advance(Duration::from_millis(1001)).await;
        wait_for(|| ha.frame().access_denied()).await;
        denied.store(false, Ordering::SeqCst);
        time::advance(Duration::from_millis(1001)).await;
        wait_for(|| frame_has(&ha, "light.a", "on")).await;
        release.send(()).expect("restore first response");
        let receipt = scene.wait().await.expect("scene result");
        let stopped = ActionStatus::NotSent(NotSentReason::AccessDenied);
        assert_eq!(queued.wait().await.expect("queued result").status, stopped);
        assert_eq!(receipt.status, ActionStatus::Partial);
        assert_eq!(receipt.effects[0].status, ActionStatus::Accepted);
        assert_eq!(receipt.effects[1].status, stopped);
        assert_eq!(
            status(&service, "queued", "light.a", Operation::TurnOff).await,
            stopped
        );
        assert_eq!(
            status(&service, "new", "light.a", Operation::TurnOff).await,
            ActionStatus::Accepted
        );
        let calls = origin.http.received_requests().await.expect("requests");
        assert_eq!(
            calls
                .iter()
                .filter(|r| r.method == wiremock::http::Method::POST)
                .count(),
            2
        );
    })
    .await;
}

#[tokio::test]
async fn repeated_unauthorized_snapshots_pause_the_immutable_token() {
    paused(async {
        let server = MockServer::start().await;
        let mut settings = config(server.uri());
        settings.full_refresh_interval_s = 1;
        let ha = HaClient::new(&settings, TOKEN).expect("client");
        authenticated("GET", "/api/states")
            .respond_with(response(401))
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .respond_with(response(401))
            .expect(0)
            .mount(&server)
            .await;
        let _sync = StateSync::start(&ha);
        wait_for(|| ha.frame().refresh_failure() == Some(RefreshFailure::Unauthorized)).await;
        time::advance(Duration::from_millis(1001)).await;
        wait_for(|| ha.frame().refresh_failure() == Some(RefreshFailure::CredentialsPaused)).await;
        for _ in 0..12 {
            time::advance(Duration::from_secs(2)).await;
            tokio::task::yield_now().await;
            assert!(matches!(
                ha.daily_forecast().await,
                Err(HaError::AccessDenied)
            ));
        }
        assert!(ha.frame().access_denied());
        assert_eq!(ha.frame().consecutive_failures(), 2);
    })
    .await;
}

#[tokio::test]
async fn websocket_auth_invalid_waits_for_rest_and_never_spins_on_503() {
    paused(async {
        let mut origin = HaOrigin::with_websocket_auth(false).await;
        let mut settings = config(origin.url.clone());
        settings.full_refresh_interval_s = 10;
        let ha = HaClient::new(&settings, TOKEN).expect("client");
        authenticated("GET", "/api/states")
            .respond_with(response(503))
            .expect(2)
            .mount(&origin.http)
            .await;
        let _sync = StateSync::start(&ha);
        let _peer = origin
            .sessions
            .recv()
            .await
            .expect("authentication attempt");
        wait_for(|| ha.frame().access_denied() && ha.frame().consecutive_failures() == 1).await;
        for _ in 0..11 {
            time::advance(Duration::from_secs(1)).await;
            tokio::task::yield_now().await;
        }
        wait_for(|| ha.frame().consecutive_failures() == 2).await;
        assert_eq!(
            ha.frame().refresh_failure(),
            Some(RefreshFailure::Unauthorized)
        );
        assert!(origin.sessions.try_recv().is_err());
    })
    .await;
}

#[tokio::test]
async fn a_service_401_closes_access_even_if_an_older_snapshot_then_succeeds() {
    paused(async {
        let mut origin = HaOrigin::start().await;
        let mut settings = config(origin.url.clone());
        settings.full_refresh_interval_s = 1;
        let ha = HaClient::new(&settings, TOKEN).expect("client");
        let seen = AtomicBool::new(false);
        authenticated("GET", "/api/states")
            .respond_with(move |_: &wiremock::Request| {
                if seen.swap(true, Ordering::SeqCst) {
                    response(503)
                } else {
                    response(200).set_body_json([entity("light.main", "off", json!({}))])
                }
            })
            .expect(2)
            .mount(&origin.http)
            .await;
        mount_state(&origin.http, "light.main", "off", json!({})).await;
        authenticated("POST", "/api/services/light/turn_on")
            .respond_with(response(401))
            .expect(1)
            .mount(&origin.http)
            .await;
        let (arrived, release) = origin.hold_next("/api/states");
        let _sync = StateSync::start(&ha);
        let _peer = origin.sessions.recv().await.expect("subscription");
        arrived.await.expect("older snapshot in flight");
        let service = ControlService::new(
            ha.clone(),
            ControlPolicy::new(grants(&[("light.main", &["turn_on"])])),
        );
        assert_eq!(
            status(&service, "one", "light.main", Operation::TurnOn).await,
            ActionStatus::Rejected(401)
        );
        assert!(ha.frame().access_denied());
        release.send(()).expect("release 200");
        time::advance(Duration::from_millis(1001)).await;
        wait_for(|| ha.frame().consecutive_failures() == 1).await;
        assert_eq!(
            ha.frame().refresh_failure(),
            Some(RefreshFailure::Unauthorized)
        );
        assert_eq!(ha.frame().snapshot_age(Instant::now()), None);
        assert_eq!(
            status(&service, "two", "light.main", Operation::TurnOn).await,
            ActionStatus::NotSent(NotSentReason::AccessDenied)
        );
    })
    .await;
}

#[tokio::test]
async fn configured_forecast_uses_shared_denial_and_a_service_403_is_scoped() {
    let server = MockServer::start().await;
    let ha = client(server.uri());
    let index = std::sync::atomic::AtomicUsize::new(0);
    authenticated("POST", "/api/services/weather/get_forecasts")
        .and(wiremock::matchers::query_param("return_response", "true"))
        .and(body_json(
            json!({"entity_id": "weather.test", "type": "daily"}),
        ))
        .respond_with(
            move |_: &wiremock::Request| match index.fetch_add(1, Ordering::SeqCst) {
                0 => response(403),
                1 => response(200).set_body_json(json!({"service_response": {
                    "weather.test": {"forecast": [{"temperature": 24}]}
                }})),
                _ => response(401),
            },
        )
        .expect(3)
        .mount(&server)
        .await;
    assert!(matches!(ha.daily_forecast().await, Err(HaError::Http(_))));
    assert!(!ha.frame().access_denied());
    assert_eq!(
        ha.daily_forecast().await.expect("forecast"),
        json!([{"temperature":24}])
    );
    assert!(matches!(ha.daily_forecast().await, Err(HaError::Http(_))));
    assert!(ha.frame().access_denied());
    assert!(matches!(
        ha.daily_forecast().await,
        Err(HaError::AccessDenied)
    ));
}

#[tokio::test]
async fn preview_expands_reviewed_leaves_without_issuing_or_granting_actions() {
    let server = MockServer::start().await;
    let mut policy = grants(&[
        ("light.group", &["turn_on", "turn_off"]),
        ("light.a", &["turn_on", "turn_off"]),
        ("light.b", &["turn_on"]),
        ("scene.reading", &["activate_scene"]),
    ]);
    policy.groups.insert(
        "light.group".into(),
        vec!["light.a".into(), "light.b".into()],
    );
    let groups = ControlPolicy::reviewed_groups(&policy);
    let scenes = HashMap::from([(
        "scene.reading".into(),
        vec![intent("light.group", Operation::TurnOn)],
    )]);
    let service = ControlService::new(
        client(server.uri()),
        ControlPolicy::new(policy).with_effects(scenes, groups),
    );
    let scene = intent("scene.reading", Operation::ActivateScene);
    let expected = vec![
        intent("light.a", Operation::TurnOn),
        intent("light.b", Operation::TurnOn),
    ];
    assert_eq!(service.preview_effects(&scene), Ok(expected));
    let denied = intent("light.group", Operation::TurnOff);
    assert_eq!(service.preview_effects(&denied), Err(PlanError::Denied));
    assert!(service.recent(10).is_empty());
    assert!(
        server
            .received_requests()
            .await
            .expect("recording")
            .is_empty()
    );
    assert_eq!(
        status(&service, "denied", "light.group", Operation::TurnOff).await,
        ActionStatus::NotSent(NotSentReason::Policy(PlanError::Denied)),
    );
    assert!(
        server
            .received_requests()
            .await
            .expect("recording")
            .is_empty()
    );

    // A successful preview cannot substitute for the later live membership check.
    mount_state(
        &server,
        "scene.reading",
        "unknown",
        json!({"entity_id": ["light.forbidden"]}),
    )
    .await;
    mount_state(
        &server,
        "light.group",
        "off",
        json!({"entity_id": ["light.a", "light.b"]}),
    )
    .await;
    assert_eq!(
        status(&service, "live", "scene.reading", Operation::ActivateScene).await,
        ActionStatus::NotSent(NotSentReason::Policy(PlanError::MembershipChanged)),
    );
    let requests = server.received_requests().await.expect("recording");
    assert!(!requests.is_empty() && requests.iter().all(|r| r.method.as_str() == "GET"));
}

#[tokio::test]
async fn confirmed_scene_requires_new_matching_state_for_every_reviewed_leaf() {
    paused(async {
        let mut origin = HaOrigin::start().await;
        authenticated("GET", "/api/states")
            .respond_with(response(200).set_body_json([
                entity(
                    "scene.reading",
                    "unknown",
                    json!({"entity_id":["light.a","light.b"]}),
                ),
                entity("light.a", "on", json!({})),
                entity(
                    "light.b",
                    "off",
                    json!({"supported_color_modes":["brightness"]}),
                ),
            ]))
            .mount(&origin.http)
            .await;
        let posts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let calls = posts.clone();
        authenticated("POST", "/api/services/light/turn_on")
            .respond_with(move |_: &wiremock::Request| {
                calls.fetch_add(1, Ordering::SeqCst);
                response(200)
            })
            .expect(2)
            .mount(&origin.http)
            .await;
        let ha = client(origin.url.clone());
        let _sync = StateSync::start(&ha);
        let mut ws = origin.sessions.recv().await.expect("subscription");
        wait_for(|| frame_has(&ha, "light.a", "on")).await;
        let policy = ControlPolicy::new(grants(&[
            ("scene.reading", &["activate_scene"]),
            ("light.a", &["turn_on"]),
            ("light.b", &["brightness"]),
        ]))
        .with_effects(
            HashMap::from([(
                "scene.reading".into(),
                vec![
                    intent("light.a", Operation::TurnOn),
                    intent(
                        "light.b",
                        Operation::Brightness {
                            brightness: Brightness::Percent(50),
                        },
                    ),
                ],
            )]),
            HashMap::new(),
        );
        let service = ControlService::with_confirmation(ha.clone(), policy, Duration::from_secs(2));
        let worker = service.clone();
        time::advance(Duration::from_millis(10)).await;
        let task = tokio::spawn(async move {
            worker
                .execute(req("scene", "scene.reading", Operation::ActivateScene))
                .await
                .expect("receipt")
        });
        wait_for(|| posts.load(Ordering::SeqCst) == 2).await;
        time::advance(Duration::from_millis(10)).await;
        delta(
            &mut ws,
            "light.b",
            entity("light.b", "on", json!({"brightness":128})),
        )
        .await;
        wait_for(|| frame_has(&ha, "light.b", "on")).await;
        // The matching value of light.a in the old snapshot does not count.
        assert!(service.get_receipt("scene").is_none());
        delta(
            &mut ws,
            "light.b",
            entity("light.b", "on", json!({"brightness":64})),
        )
        .await;
        delta(&mut ws, "light.a", entity("light.a", "off", json!({}))).await;
        wait_for(|| frame_has(&ha, "light.a", "off")).await;
        delta(&mut ws, "light.a", entity("light.a", "on", json!({}))).await;
        wait_for(|| frame_has(&ha, "light.a", "on")).await;
        assert!(service.get_receipt("scene").is_none());
        delta(
            &mut ws,
            "light.b",
            entity("light.b", "on", json!({"brightness":127})),
        )
        .await;
        let receipt = task.await.expect("task");
        assert_eq!(receipt.status, ActionStatus::Confirmed);
        assert!(
            receipt
                .effects
                .iter()
                .all(|effect| effect.status == ActionStatus::Confirmed)
        );
        assert_eq!(
            status(&service, "scene", "scene.reading", Operation::ActivateScene).await,
            ActionStatus::Confirmed
        );
    })
    .await;
}

#[tokio::test]
async fn accepted_but_unobserved_does_not_confirm_or_repeat_after_deadline() {
    let server = MockServer::start().await;
    authenticated("GET", "/api/states")
        .respond_with(response(200).set_body_json([entity("light.main", "on", json!({}))]))
        .mount(&server)
        .await;
    authenticated("POST", "/api/services/light/turn_on")
        .respond_with(response(200))
        .expect(1)
        .mount(&server)
        .await;
    let ha = client(server.uri());
    let _sync = StateSync::start(&ha);
    time::timeout(
        Duration::from_secs(2),
        wait_for(|| frame_has(&ha, "light.main", "on")),
    )
    .await
    .expect("snapshot");
    let service = ControlService::with_confirmation(
        ha,
        ControlPolicy::new(grants(&[("light.main", &["turn_on"])])),
        Duration::from_millis(50),
    );
    let started = Instant::now();
    for _ in 0..2 {
        assert_eq!(
            status(&service, "same", "light.main", Operation::TurnOn).await,
            ActionStatus::Accepted
        );
    }
    assert!(started.elapsed() >= Duration::from_millis(50));
}

#[tokio::test]
async fn interrupted_scene_distinguishes_observed_rejected_and_untouched_members() {
    paused(async {
        let mut origin = HaOrigin::start().await;
        authenticated("GET", "/api/states")
            .respond_with(response(200).set_body_json([
                entity(
                    "scene.evening",
                    "unknown",
                    json!({"entity_id":["light.a","light.b","light.c"]}),
                ),
                entity("light.a", "off", json!({})),
                entity("light.b", "on", json!({})),
                entity("light.c", "off", json!({})),
            ]))
            .mount(&origin.http)
            .await;
        authenticated("POST", "/api/services/light/turn_on")
            .respond_with(response(200))
            .expect(1)
            .mount(&origin.http)
            .await;
        authenticated("POST", "/api/services/light/turn_off")
            .respond_with(response(400))
            .expect(1)
            .mount(&origin.http)
            .await;
        let ha = client(origin.url.clone());
        let _sync = StateSync::start(&ha);
        let mut ws = origin.sessions.recv().await.expect("subscription");
        wait_for(|| frame_has(&ha, "light.a", "off")).await;
        let policy = ControlPolicy::new(grants(&[
            ("scene.evening", &["activate_scene"]),
            ("light.a", &["turn_on"]),
            ("light.b", &["turn_off"]),
            ("light.c", &["turn_on"]),
        ]))
        .with_effects(
            HashMap::from([(
                "scene.evening".into(),
                vec![
                    intent("light.a", Operation::TurnOn),
                    intent("light.b", Operation::TurnOff),
                    intent("light.c", Operation::TurnOn),
                ],
            )]),
            HashMap::new(),
        );
        let service = ControlService::with_confirmation(ha.clone(), policy, Duration::from_secs(2));
        let (arrived, release) = origin.hold_next("/api/services/light/turn_off");
        let worker = service.clone();
        let request = req("evening", "scene.evening", Operation::ActivateScene);
        let retry = request.clone();
        let task = tokio::spawn(async move { worker.execute(request).await.expect("receipt") });
        arrived.await.expect("second service call");
        time::advance(Duration::from_millis(25)).await;
        delta(&mut ws, "light.a", entity("light.a", "on", json!({}))).await;
        wait_for(|| frame_has(&ha, "light.a", "on")).await;
        release.send(()).expect("release failure");
        let receipt = task.await.expect("worker");
        assert_eq!(receipt.status, ActionStatus::Partial);
        let effects: Vec<_> = receipt
            .effects
            .iter()
            .map(|e| (e.entity_id.as_str(), e.status))
            .collect();
        assert_eq!(
            effects,
            [
                ("light.a", ActionStatus::Confirmed),
                ("light.b", ActionStatus::Rejected(400)),
                (
                    "light.c",
                    ActionStatus::NotSent(NotSentReason::PriorFailure)
                ),
            ]
        );
        assert_eq!(service.execute(retry).await.expect("original"), receipt);
    })
    .await;
}

#[tokio::test]
async fn rgb_preflight_checks_every_grant_group_and_leaf_before_the_first_post() {
    paused(async {
        for (variant, expected) in [
            ("mixed", false), ("missing-mode",false), ("missing-grant",false),
            ("missing-brightness",false), ("member-changed",false), ("ok",true),
        ] {
            let server = MockServer::start().await;
            let mut policy = grants(&[
                ("light.group", &["rgb_color","brightness"]),
                ("light.first", &["rgb_color","brightness"]),
                ("light.second", &["rgb_color","brightness"]),
            ]);
            if variant == "missing-grant" {policy.entities.remove("light.second");}
            if variant == "missing-brightness" {
                policy.entities.insert("light.second".into(),vec!["rgb_color".into()]);
            }
            policy.groups.insert("light.group".into(),vec!["light.first".into(),"light.second".into()]);
            let groups = ControlPolicy::reviewed_groups(&policy);
            let policy = ControlPolicy::new(policy).with_effects(HashMap::new(),groups);
            let members = if variant=="member-changed" {
                json!(["light.first","light.other"])
            } else { json!(["light.first","light.second"]) };
            let states = [
                entity("light.group","off",json!({"entity_id":members, "supported_color_modes":
                    [if variant=="missing-mode" {"color_temp"} else {"xy"}]})),
                entity("light.first","off",json!({"supported_color_modes":["rgb"]})),
                entity("light.second","off",json!({"supported_color_modes":[if variant=="mixed" {"color_temp"} else {"hs"}]})),
            ];
            authenticated("GET","/api/states").respond_with(response(200).set_body_json(states)).mount(&server).await;
            for id in ["light.first","light.second"] {
                authenticated("POST","/api/services/light/turn_on")
                    .and(body_json(json!({"entity_id":id,"rgb_color":[255,255,0],"brightness_pct":35})))
                    .respond_with(response(200)).expect(u64::from(expected)).mount(&server).await;
            }
            let ha=client(server.uri());
            let _sync=StateSync::start(&ha);
            wait_for(|| frame_has(&ha,"light.first","off")).await;
            assert_eq!(policy.offers_rgb("light.group",&ha.frame(),Instant::now()),expected || variant=="missing-brightness","{variant}");
            assert!(!policy.offers_rgb("light.group",&ha.frame(),Instant::now()+Duration::from_secs(300)));
            let service=ControlService::new(ha,policy);
            let result=service.execute(req(variant,"light.group",Operation::RgbColor{
                rgb_color:[255,255,0], brightness:Some(Brightness::Percent(35))
            })).await;
            let expected_status = match variant {
                "ok" => ActionStatus::Accepted,
                "missing-grant" | "missing-brightness" => ActionStatus::NotSent(NotSentReason::Policy(PlanError::Denied)),
                "member-changed" => ActionStatus::NotSent(NotSentReason::Policy(PlanError::MembershipChanged)),
                _ => ActionStatus::NotSent(NotSentReason::Capability(OperationError::Unsupported)),
            };
            assert_eq!(result.expect("color receipt").status,expected_status,"{variant}");
            assert_eq!(server.received_requests().await.expect("request log").iter()
                .filter(|r| r.method.as_str()=="POST").count(),if expected {2} else {0},"{variant}");
        }
    }).await;
}
