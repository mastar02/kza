//! HF25 through the actual HTTP router, private lease and v3 receipt registration.
use super::*;
use nexa_web::clients::{Brain, LiveEvents};

enum Read {
    Page(VoiceCaptureQueryRequest),
    Consent(ActorRequest),
}

struct Review {
    row: Value,
    revision: Mutex<&'static str>,
    reads: Mutex<Vec<Read>>,
}

#[tonic::async_trait]
impl Brain for Review {
    async fn subscribe_live_events(
        &self,
        _: SubscribeLiveEventsRequest,
    ) -> Result<LiveEvents, Status> {
        Ok(Box::pin(futures_util::stream::pending()))
    }

    async fn query_voice_captures(
        &self,
        request: VoiceCaptureQueryRequest,
    ) -> Result<VoiceCaptureQueryResponse, Status> {
        self.reads.lock().unwrap().push(Read::Page(request));
        // Deliberately supply the same private row even to a down-level request.
        Ok(VoiceCaptureQueryResponse {
            payload_json: json!({"rows":[self.row]}).to_string(),
        })
    }

    async fn get_command_review(
        &self,
        request: ActorRequest,
    ) -> Result<CommandReviewStatus, Status> {
        self.reads.lock().unwrap().push(Read::Consent(request));
        Ok(CommandReviewStatus {
            enabled: true,
            private_mode: true,
            revision: (*self.revision.lock().unwrap()).into(),
            ..Default::default()
        })
    }
}

impl Review {
    fn assert_reads(&self, rpc: &Value) {
        let calls = std::mem::take(&mut *self.reads.lock().unwrap());
        let [Read::Page(page), Read::Consent(consent)] = calls.as_slice() else {
            panic!("expected a single private read followed by a consent check")
        };
        assert_eq!(
            &serde_json::from_str::<Value>(&page.query_json).unwrap(),
            rpc
        );
        let actor = page.actor.as_ref().unwrap();
        assert_eq!(consent.actor.as_ref(), Some(actor));
        assert_eq!(actor.role, Role::Operator as i32);
        assert!(!actor.lease_id.is_empty());
        for grant in [
            Permission::VoicesReview,
            Permission::VoicesRead,
            Permission::AdminManage,
            Permission::ConversationsRead,
        ] {
            assert!(actor.permissions.contains(&(grant as i32)));
        }
    }
}

async fn post(
    app: &Router,
    token: &str,
    connection: &str,
    body: &Value,
    expected: StatusCode,
) -> Value {
    let request = axum::http::Request::post("/api/voices/captures/query")
        .header("origin", ORIGIN)
        .header("authorization", format!("Bearer {token}"))
        .header("x-kza-live-connection", connection)
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let response = app.clone().oneshot(request).await.unwrap();
    assert_eq!(response.status(), expected);
    assert_eq!(response.headers()["cache-control"], "no-store");
    document(response).await
}

#[tokio::test]
async fn private_capture_levels_require_a_live_operator_and_current_consent() {
    let mut fixture = TestMode::new().await.unwrap();
    let mut row: Value = serde_json::from_str(include_str!(
        "../../../../frontend/tests/privateIncomplete.json"
    ))
    .unwrap();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    row["at_ms"] = json!(now * 1000);
    row["expires_at"] = json!(now + 300);
    row["evaluation"]["cap_levels"] = json!({"live":1,"ch0_dbfs":null,"ch1_dbfs":-36});
    let review = Arc::new(Review {
        row,
        revision: Mutex::new("rev"),
        reads: Mutex::default(),
    });
    fixture.clients.brain = review.clone();
    let app = fixture
        .app(Origin::parse(ORIGIN).unwrap(), false, None)
        .unwrap();
    let (addr, server) = serve(app.clone()).await;
    let mut voices = connect(addr, "/ws/voices", OPERATOR_TOKEN).await.unwrap();
    let conn = v3(&mut voices).await;

    let mut rpc = json!({
        "view":"private_review","revision":"rev","room_id":"fixture","before":0,
        "quality_reasons":true,"channel_timing":true,"trial_voice":true,
        "turn_signals":true,"voice_bounds":true,"signal_bands":true,
        "literal_probe":true,"cap_levels":true
    });
    let mut query = rpc.clone();
    for flag in [
        "ambient_signals",
        "signal_windows",
        "paired_windows",
        "rate_replay",
    ] {
        query[flag] = json!(true);
    }
    let denied = json!({"detail":"dashboard_permission_denied"});
    for token in [HOME_TOKEN, EVALUATOR_TOKEN] {
        assert_eq!(
            post(&app, token, &conn, &query, StatusCode::FORBIDDEN).await,
            denied
        );
    }
    let stale = Uuid::new_v4().to_string();
    assert_eq!(
        post(
            &app,
            OPERATOR_TOKEN,
            &stale,
            &query,
            StatusCode::PRECONDITION_REQUIRED
        )
        .await,
        json!({"detail":"live_receipts_required"})
    );
    let mut gap = query.clone();
    gap.as_object_mut().unwrap().remove("literal_probe");
    assert_eq!(
        post(
            &app,
            OPERATOR_TOKEN,
            &conn,
            &gap,
            StatusCode::UNPROCESSABLE_ENTITY
        )
        .await,
        json!({"detail":"invalid_request"})
    );
    assert!(review.reads.lock().unwrap().is_empty());

    let response = post(&app, OPERATOR_TOKEN, &conn, &query, StatusCode::OK).await;
    review.assert_reads(&rpc);
    assert_eq!(response["connection_id"], conn);
    let snapshot = &response["snapshot"];
    assert_eq!(snapshot["channel"], "voices:captures");
    assert_eq!(snapshot["rows"], json!([review.row]));
    for field in ["ticket", "nonce"] {
        assert!(Uuid::parse_str(snapshot["receipt"][field].as_str().unwrap()).is_ok());
    }

    // A valid page already fetched from Brain cannot outlive the consent revision.
    *review.revision.lock().unwrap() = "retired";
    assert_eq!(
        post(&app, OPERATOR_TOKEN, &conn, &query, StatusCode::FORBIDDEN).await,
        denied
    );
    review.assert_reads(&rpc);

    *review.revision.lock().unwrap() = "rev";
    query.as_object_mut().unwrap().remove("cap_levels");
    rpc.as_object_mut().unwrap().remove("cap_levels");
    assert_eq!(
        post(
            &app,
            OPERATOR_TOKEN,
            &conn,
            &query,
            StatusCode::SERVICE_UNAVAILABLE
        )
        .await,
        json!({"detail":"upstream_projection_unavailable"})
    );
    review.assert_reads(&rpc);
    server.abort();
}
