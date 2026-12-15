#![allow(clippy::unwrap_used)]

mod support;

use std::{
    convert::Infallible,
    fs,
    os::unix::fs::{PermissionsExt, symlink},
    sync::Arc,
};

use axum::{
    body::{Body, Bytes, to_bytes},
    http::{Request, StatusCode, header},
};
use nexa_web::{
    EVALUATOR_TOKEN, HOME_ID, HOME_TOKEN, OPERATOR_TOKEN, TestMode,
    auth::{AuthStore, Origin, sha256},
};
use rusqlite::Connection;
use serde_json::json;
use tokio::sync::{Notify, oneshot};
use tower::ServiceExt;

use support::{ORIGIN, call, document};

#[tokio::test]
async fn login_hashes_secrets_and_cookies_default_to_secure() {
    let fixture = TestMode::new().await.unwrap();
    let app = fixture
        .app(Origin::parse(ORIGIN).unwrap(), false, None)
        .unwrap();
    let path = fixture.database_path();
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert!(AuthStore::open(&path).is_err());
    let db = Connection::open(&path).unwrap();
    let mode: String = db
        .query_row("PRAGMA journal_mode", [], |row| row.get(0))
        .unwrap();
    assert_eq!(mode, "wal");
    let stored: String = db
        .query_row(
            "SELECT digest FROM credentials WHERE subject='home'",
            [],
            |row| row.get(0),
        )
        .unwrap();
    assert_eq!(stored, sha256(HOME_TOKEN));
    let response = call(
        &app,
        "POST",
        "/api/admin/auth/login",
        None,
        Some(ORIGIN),
        Body::from(json!({"token":HOME_TOKEN}).to_string()),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let cookie = response.headers()[header::SET_COOKIE].to_str().unwrap();
    for flag in ["HttpOnly", "SameSite=Strict", "Path=/", "Secure"] {
        assert!(cookie.split("; ").any(|actual| actual == flag), "{cookie}");
    }
    let pair = cookie.split(';').next().unwrap();
    let (_, secret) = pair.split_once('=').unwrap();
    let stored: String = db
        .query_row("SELECT digest FROM sessions", [], |row| row.get(0))
        .unwrap();
    assert_eq!(stored, sha256(secret));
    let who = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/admin/auth/whoami")
                .header(header::COOKIE, pair)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let body = document(who).await;
    assert_eq!(body["role"], "home");
    assert_eq!(body["personal_scope"], true);
    assert!(!body.to_string().contains(HOME_ID));
    let denied = app
        .clone()
        .oneshot(
            Request::builder()
                .uri("/api/admin/auth/whoami")
                .header(header::COOKIE, pair)
                .header(header::AUTHORIZATION, "Bearer bad")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(denied.status(), StatusCode::UNAUTHORIZED);
    let logout = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/api/admin/auth/logout")
                .header(header::COOKIE, pair)
                .header(header::ORIGIN, ORIGIN)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(logout.status(), StatusCode::OK);
    assert!(
        logout.headers()[header::SET_COOKIE]
            .to_str()
            .unwrap()
            .contains("Max-Age=0")
    );
    let response = call(
        &app,
        "GET",
        "/api/admin/auth/whoami",
        Some(secret),
        None,
        Body::empty(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

    let insecure = fixture
        .app(Origin::parse(ORIGIN).unwrap(), true, None)
        .unwrap();
    let response = call(
        &insecure,
        "POST",
        "/api/admin/auth/login",
        None,
        Some(ORIGIN),
        Body::from(json!({"token":OPERATOR_TOKEN}).to_string()),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        !response.headers()[header::SET_COOKIE]
            .to_str()
            .unwrap()
            .contains("Secure")
    );
}

#[tokio::test]
async fn private_asset_permissions_symlinks_and_dead_route_inventory() {
    let fixture = TestMode::new().await.unwrap();
    let public = tempfile::tempdir().unwrap();
    fs::create_dir(public.path().join("assets")).unwrap();
    fs::write(public.path().join("index.html"), "<html>fixture SPA</html>").unwrap();
    fs::write(public.path().join("assets/fixture.js"), "export {};").unwrap();
    symlink(
        fixture.private_dir().join("house-plan.js"),
        public.path().join("assets/leaked.js"),
    )
    .unwrap();
    let app = fixture
        .app(
            Origin::parse(ORIGIN).unwrap(),
            false,
            Some(public.path().to_path_buf()),
        )
        .unwrap();
    for (path, media_type) in [
        ("/api/home/model", "model/gltf-binary"),
        ("/api/home/plan", "text/javascript; charset=utf-8"),
    ] {
        for (token, status) in [
            (None, StatusCode::UNAUTHORIZED),
            (Some(EVALUATOR_TOKEN), StatusCode::FORBIDDEN),
            (Some(HOME_TOKEN), StatusCode::OK),
        ] {
            let response = call(&app, "GET", path, token, None, Body::empty()).await;
            assert_eq!(response.status(), status);
            assert_eq!(response.headers()[header::CACHE_CONTROL], "no-store");
            if status == StatusCode::OK {
                assert_eq!(response.headers()[header::CONTENT_TYPE], media_type);
            }
        }
    }
    for path in ["/", "/obs", "/assets/fixture.js"] {
        assert_eq!(
            call(&app, "GET", path, None, None, Body::empty())
                .await
                .status(),
            StatusCode::OK
        );
    }
    for path in [
        "/ws",
        "/api/metrics",
        "/api/subsystems",
        "/api/failures",
        "/api/presence",
        "/api/entities",
        "/api/services",
        "/api/templates",
        "/api/integrations",
        "/api/integrations/energy",
        "/openapi.json",
        "/docs",
        "/redoc",
        "/api/auth/login",
        "/api/auth/logout",
        "/api/auth/whoami",
        "/api/credentials",
        "/api/home/model/../plan",
        "/api/home/plan/%2e%2e%2f",
        "/api/home/model%2f../plan",
        "/api/home/model?path=../../auth.db",
        "/assets/%2e%2e/auth.db",
        "/assets/leaked.js",
    ] {
        let response = call(&app, "GET", path, Some(OPERATOR_TOKEN), None, Body::empty()).await;
        assert_eq!(response.status(), StatusCode::NOT_FOUND, "{path}");
    }
    for path in ["/api/auth/login", "/api/auth/logout"] {
        assert_eq!(
            call(
                &app,
                "POST",
                path,
                Some(OPERATOR_TOKEN),
                Some(ORIGIN),
                Body::empty()
            )
            .await
            .status(),
            StatusCode::NOT_FOUND,
        );
    }
    let plan = fixture.private_dir().join("house-plan.js");
    fs::remove_file(&plan).unwrap();
    fs::write(
        fixture.private_dir().join("house-plan.json"),
        "{\"rooms\":[]}",
    )
    .unwrap();
    let response = call(
        &app,
        "GET",
        "/api/home/plan",
        Some(HOME_TOKEN),
        None,
        Body::empty(),
    )
    .await;
    assert_eq!(response.headers()[header::CONTENT_TYPE], "application/json");
    assert_eq!(document(response).await, json!({"rooms":[]}));
    fs::remove_file(fixture.private_dir().join("house-plan.json")).unwrap();
    symlink(public.path().join("assets/fixture.js"), &plan).unwrap();
    let response = call(
        &app,
        "GET",
        "/api/home/plan",
        Some(HOME_TOKEN),
        None,
        Body::empty(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::NOT_FOUND);
    assert_eq!(response.headers()[header::CACHE_CONTROL], "no-store");

    let model = call(
        &app,
        "GET",
        "/api/home/model",
        Some(HOME_TOKEN),
        None,
        Body::empty(),
    )
    .await;
    assert_eq!(
        &to_bytes(model.into_body(), 1024).await.unwrap()[..4],
        b"glTF"
    );
}

#[tokio::test]
async fn revocation_during_http_body_read_prevents_dispatch() {
    let fixture = TestMode::new().await.unwrap();
    let app = fixture
        .app(Origin::parse(ORIGIN).unwrap(), false, None)
        .unwrap();
    let reading = Arc::new(Notify::new());
    let (send, recv) = oneshot::channel();
    let body = Body::from_stream(futures_util::stream::once({
        let reading = reading.clone();
        async move {
            reading.notify_one();
            let bytes = recv.await.unwrap();
            Ok::<Bytes, Infallible>(bytes)
        }
    }));
    let pending = tokio::spawn({
        let app = app.clone();
        async move {
            call(
                &app,
                "POST",
                "/api/home/actions",
                Some(HOME_TOKEN),
                Some(ORIGIN),
                body,
            )
            .await
        }
    });
    tokio::time::timeout(std::time::Duration::from_secs(2), reading.notified())
        .await
        .unwrap();
    let retired = call(
        &app,
        "DELETE",
        &format!("/api/admin/users/{HOME_ID}"),
        Some(OPERATOR_TOKEN),
        Some(ORIGIN),
        Body::empty(),
    )
    .await;
    assert_eq!(retired.status(), StatusCode::OK);
    send.send(Bytes::from_static(
        br#"{"entity_id":"light.fixture","operation":"turn_on","request_id":"action"}"#,
    ))
    .unwrap();
    assert_eq!(pending.await.unwrap().status(), StatusCode::UNAUTHORIZED);
    let response = call(
        &app,
        "GET",
        "/api/home/catalog",
        Some(HOME_TOKEN),
        None,
        Body::empty(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn credential_issue_replay_revision_and_revocation() {
    let fixture = TestMode::new().await.unwrap();
    let app = fixture
        .app(Origin::parse(ORIGIN).unwrap(), false, None)
        .unwrap();
    let expires_at = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
        + 3600;
    let request_id = uuid::Uuid::new_v4().to_string();
    let command = json!({"request_id":request_id,"subject":"household","role":"home","expires_at":expires_at});
    let mutate = |method: &'static str, route: String, body: serde_json::Value| {
        let app = app.clone();
        async move {
            call(
                &app,
                method,
                &route,
                Some(OPERATOR_TOKEN),
                Some(ORIGIN),
                Body::from(body.to_string()),
            )
            .await
        }
    };
    let issue = mutate(
        "POST",
        "/api/admin/auth/credentials".into(),
        command.clone(),
    )
    .await;
    assert_eq!(issue.status(), StatusCode::OK);
    let issued = document(issue).await;
    assert_eq!(issued["receipt"]["credential_id"], request_id);
    let token = issued["token"].as_str().unwrap();
    let replay =
        document(mutate("POST", "/api/admin/auth/credentials".into(), command).await).await;
    assert_eq!(replay["receipt"], issued["receipt"]);
    assert_eq!(replay["applied"], false);
    assert!(replay.get("token").is_none());
    let attempt = call(
        &app,
        "GET",
        &format!("/api/admin/auth/credential-attempts/{request_id}"),
        Some(OPERATOR_TOKEN),
        None,
        Body::empty(),
    )
    .await;
    assert_eq!(document(attempt).await, issued["receipt"]);

    let session = call(
        &app,
        "POST",
        "/api/admin/auth/login",
        None,
        Some(ORIGIN),
        Body::from(json!({"token":token}).to_string()),
    )
    .await;
    let cookie = session.headers()[header::SET_COOKIE]
        .to_str()
        .unwrap()
        .split(';')
        .next()
        .unwrap();
    let path = format!("/api/admin/auth/credentials/{request_id}");
    let revised = mutate(
        "PUT",
        path.clone(),
        json!({
            "request_id":uuid::Uuid::new_v4().to_string(),"expected_revision":1,
            "role":"home","expires_at":expires_at,"user_id":HOME_ID
        }),
    )
    .await;
    assert_eq!(revised.status(), StatusCode::OK);
    assert_eq!(document(revised).await["receipt"]["result_revision"], 2);
    let old_session = app
        .clone()
        .oneshot(
            Request::get("/api/admin/auth/whoami")
                .header(header::COOKIE, cookie)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(old_session.status(), StatusCode::UNAUTHORIZED);
    let current = call(
        &app,
        "GET",
        "/api/admin/auth/whoami",
        Some(token),
        None,
        Body::empty(),
    )
    .await;
    assert_eq!(document(current).await["personal_scope"], true);

    let stale = mutate(
        "DELETE",
        path.clone(),
        json!({
            "request_id":uuid::Uuid::new_v4().to_string(),"expected_revision":1
        }),
    )
    .await;
    assert_eq!(stale.status(), StatusCode::CONFLICT);
    let revoked = mutate(
        "DELETE",
        path,
        json!({
            "request_id":uuid::Uuid::new_v4().to_string(),"expected_revision":2
        }),
    )
    .await;
    assert_eq!(document(revoked).await["receipt"]["result_revision"], 2);
    assert_eq!(
        call(
            &app,
            "GET",
            "/api/admin/auth/whoami",
            Some(token),
            None,
            Body::empty()
        )
        .await
        .status(),
        StatusCode::UNAUTHORIZED
    );
}

#[tokio::test]
async fn reminder_routes_validate_scope_revision_and_completed_filter() {
    let fixture = TestMode::new().await.unwrap();
    let app = fixture
        .app(Origin::parse(ORIGIN).unwrap(), false, None)
        .unwrap();
    let send = |method, path, token, payload: serde_json::Value| {
        call(
            &app,
            method,
            path,
            Some(token),
            Some(ORIGIN),
            Body::from(payload.to_string()),
        )
    };
    let update = "/api/reminders/test-reminder";
    for (token, payload, status) in [
        (
            OPERATOR_TOKEN,
            json!({"text":"Cambio privado","expected_revision":1}),
            StatusCode::FORBIDDEN,
        ),
        (
            HOME_TOKEN,
            json!({"text":"Cambio privado"}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            HOME_TOKEN,
            json!({"trigger_at":-1,"expected_revision":1}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
        (
            HOME_TOKEN,
            json!({"scope":"private","unexpected":true,"expected_revision":1}),
            StatusCode::UNPROCESSABLE_ENTITY,
        ),
    ] {
        let response = send("PUT", update, token, payload).await;
        assert_eq!(response.status(), status);
    }
    let updated = send(
        "PUT",
        update,
        HOME_TOKEN,
        json!({"text":"Cambio privado","expected_revision":1}),
    )
    .await;
    assert_eq!(updated.status(), StatusCode::OK);
    let updated = document(updated).await;
    assert_eq!(updated["text"], "Cambio privado");
    assert_eq!(updated["scope"], "private");
    assert_eq!(updated["revision"], 2);
    let stale = send(
        "PUT",
        update,
        HOME_TOKEN,
        json!({"text":"Obsoleto","expected_revision":1}),
    )
    .await;
    assert_eq!(stale.status(), StatusCode::CONFLICT);
    let shared = send(
        "PUT",
        update,
        OPERATOR_TOKEN,
        json!({"text":"Cambio compartido","scope":"shared","expected_revision":2}),
    )
    .await;
    assert_eq!(document(shared).await["scope"], "shared");
    for (path, rows) in [
        ("/api/reminders", 1),
        ("/api/reminders?include_completed=false", 1),
        ("/api/reminders?include_completed=true", 2),
    ] {
        let response = send("GET", path, HOME_TOKEN, json!({})).await;
        assert_eq!(document(response).await.as_array().unwrap().len(), rows);
    }
    let malformed = send(
        "GET",
        "/api/reminders?include_completed=1",
        HOME_TOKEN,
        json!({}),
    )
    .await;
    assert_eq!(malformed.status(), StatusCode::UNPROCESSABLE_ENTITY);
}

#[tokio::test]
async fn memory_pagination_keeps_facts_and_proposals_independent() {
    let fixture = TestMode::new().await.unwrap();
    let app = fixture
        .app(Origin::parse(ORIGIN).unwrap(), false, None)
        .unwrap();
    let read = |path, token| call(&app, "GET", path, Some(token), None, Body::empty());
    let summary = document(read("/api/memory", OPERATOR_TOKEN).await).await;
    assert_eq!(summary["facts_next"], "facts-a");
    assert_eq!(summary["proposals_next"], "proposals-a");
    let facts = document(read("/api/memory?facts_after=facts-a", OPERATOR_TOKEN).await).await;
    assert_eq!(facts["facts"][0]["id"], "facts-b");
    assert!(facts["facts_next"].is_null());
    assert_eq!(facts["proposals"][0]["id"], "proposals-a");
    let proposals =
        document(read("/api/memory?proposals_after=proposals-a", OPERATOR_TOKEN).await).await;
    assert_eq!(proposals["proposals"][0]["id"], "proposals-b");
    assert_eq!(proposals["facts"][0]["id"], "facts-a");
    let mine = document(read("/api/memory/mine?after=mine-a", HOME_TOKEN).await).await;
    assert_eq!(mine["facts"][0]["id"], "mine-b");
    let facts = document(read("/api/memory/facts?cursor=facts-a", OPERATOR_TOKEN).await).await;
    assert_eq!(facts["facts"][0]["id"], "facts-b");
    let too_long = format!("/api/memory/facts?cursor={}", "x".repeat(257));
    for path in [
        "/api/memory/facts?cursor=%00",
        "/api/memory/facts?cursor=facts-a&after=facts-a",
        too_long.as_str(),
    ] {
        assert_eq!(
            read(path, OPERATOR_TOKEN).await.status(),
            StatusCode::UNPROCESSABLE_ENTITY
        );
    }
}

#[tokio::test]
async fn voice_switch_compare_and_set_and_personal_voice_stay_role_scoped() {
    let fixture = TestMode::new().await.unwrap();
    let app = fixture
        .app(Origin::parse(ORIGIN).unwrap(), false, None)
        .unwrap();
    let send = |method, path, token, payload: serde_json::Value| {
        call(
            &app,
            method,
            path,
            Some(token),
            Some(ORIGIN),
            Body::from(payload.to_string()),
        )
    };
    let switch = "/api/memory/voice/switch";
    let get = send("GET", switch, OPERATOR_TOKEN, json!({})).await;
    assert_eq!(document(get).await["revision"], 0);
    let command = json!({"enabled":true,"expected_revision":0});
    assert_eq!(
        send("POST", switch, HOME_TOKEN, command.clone())
            .await
            .status(),
        StatusCode::FORBIDDEN
    );
    let malformed = send(
        "POST",
        switch,
        OPERATOR_TOKEN,
        json!({"enabled":true,"expected_revision":0,"extra":true}),
    )
    .await;
    assert_eq!(malformed.status(), StatusCode::UNPROCESSABLE_ENTITY);
    let enabled = document(send("POST", switch, OPERATOR_TOKEN, command.clone()).await).await;
    assert_eq!(enabled["enabled"], true);
    assert_eq!(enabled["revision"], 1);
    assert_eq!(
        send("POST", switch, OPERATOR_TOKEN, command).await.status(),
        StatusCode::CONFLICT
    );
    let after = document(send("GET", switch, OPERATOR_TOKEN, json!({})).await).await;
    assert_eq!(after, enabled);

    for (method, path, payload, field, expected) in [
        (
            "GET",
            "/api/memory/mine/voice",
            json!({}),
            "user_id",
            json!(HOME_ID),
        ),
        (
            "POST",
            "/api/memory/mine/voice/consent",
            json!({"expected_revision":0}),
            "granted",
            json!(true),
        ),
        (
            "POST",
            "/api/memory/mine/voice/verification",
            json!({"expected_revision":1,"outcome":"failed"}),
            "recorded",
            json!(true),
        ),
        (
            "DELETE",
            "/api/memory/mine/voice/consent",
            json!({"expected_revision":1}),
            "granted",
            json!(false),
        ),
    ] {
        let denied = send(method, path, OPERATOR_TOKEN, payload.clone()).await;
        assert_eq!(denied.status(), StatusCode::FORBIDDEN, "{method} {path}");
        let allowed = send(method, path, HOME_TOKEN, payload).await;
        assert_eq!(allowed.status(), StatusCode::OK, "{method} {path}");
        assert_eq!(document(allowed).await[field], expected);
    }
    let path = "/api/memory/voice/consents";
    assert_eq!(
        send("GET", path, HOME_TOKEN, json!({})).await.status(),
        StatusCode::FORBIDDEN
    );
    let consents = send("GET", path, OPERATOR_TOKEN, json!({})).await;
    let rows = document(consents).await;
    assert_eq!(rows["consents"][0]["user_id"], HOME_ID);
    assert_eq!(rows["consents"][0]["revision"], 2);
}

#[tokio::test]
async fn system_daemons_ml_reload_and_zone_volume_enforce_permissions_and_bounds() {
    let fixture = TestMode::new().await.unwrap();
    let app = fixture
        .app(Origin::parse(ORIGIN).unwrap(), false, None)
        .unwrap();

    assert_eq!(
        call(
            &app,
            "GET",
            "/api/system/daemons",
            Some(HOME_TOKEN),
            None,
            Body::empty(),
        )
        .await
        .status(),
        StatusCode::FORBIDDEN
    );
    let daemons = call(
        &app,
        "GET",
        "/api/system/daemons",
        Some(OPERATOR_TOKEN),
        None,
        Body::empty(),
    )
    .await;
    assert_eq!(daemons.status(), StatusCode::OK);
    let daemons_doc = document(daemons).await;
    assert_eq!(daemons_doc["daemons"]["audio"]["available"], true);
    assert_eq!(daemons_doc["daemons"]["brain"]["available"], true);
    assert_eq!(daemons_doc["daemons"]["memory"]["available"], true);
    assert_eq!(daemons_doc["daemons"]["ml"]["available"], true);
    assert_eq!(
        daemons_doc["daemons"]["ml"]["slots"][0]["slot_id"],
        "stt-command"
    );

    assert_eq!(
        call(
            &app,
            "POST",
            "/api/admin/ml/slots/stt-command/reload",
            Some(HOME_TOKEN),
            Some(ORIGIN),
            Body::from("{}"),
        )
        .await
        .status(),
        StatusCode::FORBIDDEN
    );
    let reloaded = call(
        &app,
        "POST",
        "/api/admin/ml/slots/stt-command/reload",
        Some(OPERATOR_TOKEN),
        Some(ORIGIN),
        Body::from("{}"),
    )
    .await;
    assert_eq!(reloaded.status(), StatusCode::OK);
    assert_eq!(document(reloaded).await["ok"], true);

    assert_eq!(
        call(
            &app,
            "PUT",
            "/api/zones/test-room/volume",
            Some(HOME_TOKEN),
            Some(ORIGIN),
            Body::from(r#"{"volume_pct":150}"#),
        )
        .await
        .status(),
        StatusCode::UNPROCESSABLE_ENTITY
    );
    let vol = call(
        &app,
        "PUT",
        "/api/zones/test-room/volume",
        Some(HOME_TOKEN),
        Some(ORIGIN),
        Body::from(r#"{"volume_pct":65}"#),
    )
    .await;
    assert_eq!(vol.status(), StatusCode::OK);
    assert_eq!(document(vol).await["volume"], 65);
}

#[tokio::test]
async fn inconsistent_diagnostics_cannot_block_get_or_mask_a_confirmed_pause() {
    use nexa_proto::v1::{ActorRequest, CommandReviewStatus, SetCommandReviewRequest};
    use nexa_web::clients::Brain;

    struct BrokenCounts(Arc<dyn Brain>);
    fn corrupt(mut v: CommandReviewStatus) -> CommandReviewStatus {
        v.comparison_changed = u32::MAX;
        v
    }
    #[tonic::async_trait]
    impl Brain for BrokenCounts {
        async fn get_command_review(
            &self,
            req: ActorRequest,
        ) -> Result<CommandReviewStatus, tonic::Status> {
            self.0.get_command_review(req).await.map(corrupt)
        }
        async fn set_command_review(
            &self,
            req: SetCommandReviewRequest,
        ) -> Result<CommandReviewStatus, tonic::Status> {
            self.0.set_command_review(req).await.map(corrupt)
        }
    }

    let mut fixture = TestMode::new().await.unwrap();
    fixture.clients.brain = Arc::new(BrokenCounts(fixture.clients.brain));
    let app = fixture
        .app(Origin::parse(ORIGIN).unwrap(), false, None)
        .unwrap();
    let request = async |method: &str, body: Body| {
        let response = call(
            &app,
            method,
            "/api/admin/command-review",
            Some(OPERATOR_TOKEN),
            Some(ORIGIN),
            body,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let doc = document(response).await;
        for key in [
            "comparison_completed",
            "comparison_failed",
            "comparison_changed",
            "possible_wake_misses",
            "rows",
            "text",
            "voice",
            "room_id",
        ] {
            assert!(doc.get(key).is_none());
        }
        doc
    };
    let initial = request("GET", Body::empty()).await;
    let active = request(
        "POST",
        Body::from(
            json!({
                "enabled": true, "expected_revision":initial["revision"], "consent_confirmed":true,
                "conversation_consent_confirmed":true
            })
            .to_string(),
        ),
    )
    .await;
    assert_eq!(active["enabled"], true);
    assert_eq!(request("GET", Body::empty()).await, active);
    let paused = request("POST", Body::from(r#"{"enabled":false}"#)).await;
    assert_eq!(paused["enabled"], false);
    assert_eq!(paused["private_mode"], true);
    assert_ne!(paused["revision"], active["revision"]);
    for key in ["retained", "saved_requests", "saved_segments"] {
        assert_eq!(paused[key], 0);
    }
    assert_eq!(request("GET", Body::empty()).await, paused);
}

#[tokio::test]
async fn command_review_is_operator_only_and_never_projects_samples() {
    let fixture = TestMode::new().await.unwrap();
    let app = fixture
        .app(Origin::parse(ORIGIN).unwrap(), false, None)
        .unwrap();
    let path = "/api/admin/command-review";
    for (token, expected) in [
        (None, StatusCode::UNAUTHORIZED),
        (Some(HOME_TOKEN), StatusCode::FORBIDDEN),
        (Some(EVALUATOR_TOKEN), StatusCode::FORBIDDEN),
    ] {
        for method in ["GET", "POST"] {
            let response = call(
                &app,
                method,
                path,
                token,
                Some(ORIGIN),
                Body::from(r#"{"enabled":false}"#),
            )
            .await;
            assert_eq!(response.status(), expected);
        }
    }
    let op = Some(OPERATOR_TOKEN);
    let state = document(call(&app, "GET", path, op, None, Body::empty()).await).await;
    assert_eq!(state["enabled"], false);
    let valid =
        json!({"enabled":true,"expected_revision":state["revision"],"consent_confirmed":true});
    let write = |body: serde_json::Value| {
        call(
            &app,
            "POST",
            path,
            op,
            Some(ORIGIN),
            Body::from(body.to_string()),
        )
    };
    for invalid in [
        json!({"enabled":true}),
        json!({"enabled":false,"audio":"x"}),
        json!({"enabled":true,"expected_revision":state["revision"],"consent_confirmed":false}),
        json!({"enabled":1}),
    ] {
        assert!(!write(invalid).await.status().is_success());
    }
    let result = call(
        &app,
        "POST",
        path,
        op,
        Some("https://untrusted.invalid"),
        Body::from(valid.to_string()),
    )
    .await;
    assert!(!result.status().is_success());
    let enabled = document(write(valid.clone()).await).await;
    assert_eq!(enabled["enabled"], true);
    let paused = document(write(json!({"enabled":false})).await).await;
    assert_eq!(paused["enabled"], false);
    assert_eq!(paused["retained"], 0);
    assert!(!write(valid).await.status().is_success());
    let private = document(
        write(
            json!({"enabled":true,"expected_revision":paused["revision"],
            "consent_confirmed":true,"conversation_consent_confirmed":true}),
        )
        .await,
    )
    .await;
    let snapshot = document(call(&app, "GET", path, op, None, Body::empty()).await).await;
    assert_eq!(private, snapshot);
    assert_eq!(private["private_mode"], true);
    let cleared = document(write(json!({"enabled":false})).await).await;
    assert_eq!(
        private["channel_totals"],
        json!({
            "segments":3, "frames":48, "voice_frames":32, "background_frames":16,
            "power_ratio_db":[20.0,10.0], "clipped_samples":[1,0], "zero_frames":[0,1]
        })
    );
    assert!(cleared.get("channel_totals").is_none());
    for (key, expected) in [
        ("comparison_completed", 2),
        ("comparison_changed", 1),
        ("comparison_failed", 1),
        ("possible_wake_misses", 1),
    ] {
        assert_eq!(private[key], expected);
        assert_eq!(cleared[key], 0);
    }
    for key in ["text", "room_id", "rows", "evaluation", "voice", "target"] {
        assert!(private.get(key).is_none());
    }
    for row in [state, enabled, paused] {
        assert_eq!(row["skipped_unverified"].as_u64(), Some(0));
        assert_eq!(row["skipped_boundary"].as_u64(), Some(0));
        assert_eq!(row.as_object().unwrap().len(), 14);
        assert!(row.as_object().unwrap().keys().all(|k| matches!(
            k.as_str(),
            "enabled"
                | "rooms"
                | "capacity"
                | "max_hours"
                | "revision"
                | "retained"
                | "compared"
                | "matches_160"
                | "matches_320"
                | "errors"
                | "preferred_padding_ms"
                | "persistence_failed"
                | "skipped_unverified"
                | "skipped_boundary"
        )));
    }
}
