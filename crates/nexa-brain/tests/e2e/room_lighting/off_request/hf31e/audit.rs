//! Observe the fixture independently of Brain's decision. Never serialize
//! a request body from a model, an utterance, a reply or a receipt detail.
use super::*;

async fn state(ha: &MockServer) -> Result<Value> {
    let rows = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()?
        .get(format!("{}/api/states", ha.uri()))
        .send()
        .await?
        .error_for_status()?
        .json::<Vec<Value>>()
        .await?;
    let get = |id: &str| {
        rows.iter()
            .find(|r| r["entity_id"] == id)
            .and_then(|r| r["state"].as_str())
            .ok_or("missing fixture observation")
    };
    Ok(json!({"light":get(LAMP)?, "group":get(LIGHT)?, "cosmos":get(EFFECT)?}))
}

pub(super) async fn history(h: &mut Harness) -> Result<Vec<v1::HomeActionReceipt>> {
    let req = v1::ListHaActionsRequest {
        actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
        limit: 128,
    };
    let mut history = h.client.list_ha_actions(req).await?.into_inner().receipts;
    if history.len() == 128
        || history
            .iter()
            .filter(|r| r.request_id == "seed" && r.status == "confirmed" && r.entity_id == LIGHT)
            .count()
            != 1
    {
        return Err("missing panel seed or incomplete history".into());
    }
    history.retain(|r| r.request_id != "seed");
    Ok(history)
}

pub(super) async fn initial(h: &mut Harness, ha: &MockServer) -> Result<Value> {
    let before = state(ha).await?;
    if before != json!({"light":"on","group":"on","cosmos":"off"})
        || !history(h).await?.is_empty()
        || sent(ha).await != ["light/turn_on"]
    {
        return Err("unexpected effect from cropped command".into());
    }
    Ok(before)
}

// Preserve exactly the submitted settings, including when the double refused
// the request. This fixture exposes on/off states only, never setting values.
#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct ServiceBody {
    entity_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    rgb_color: Option<[u8; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    brightness_pct: Option<u8>,
}

impl ServiceBody {
    fn has_settings(&self) -> bool {
        self.rgb_color.is_some() || self.brightness_pct.is_some()
    }

    fn checked(service: &str, raw: &[u8]) -> Result<Self> {
        // Serde's struct decoder rejects repeated fields in the original bytes.
        // The round trip rejects positional arrays and explicit nulls that
        // would otherwise look like absent options. Never echo the raw input.
        let body: Self = serde_json::from_slice(raw).map_err(|_| "invalid HF31 service body")?;
        let valid = match (service, body.entity_id.as_str()) {
            ("light/turn_on", LAMP) => {
                // Match nexa-ha's Operation::validate for RGB commands.
                body.rgb_color != Some([0; 3])
                    && body
                        .brightness_pct
                        .is_none_or(|pct| (1..=100).contains(&pct))
            }
            ("light/turn_off", LAMP) | ("switch/turn_on" | "switch/turn_off", EFFECT) => {
                !body.has_settings()
            }
            _ => false,
        };
        if !valid || serde_json::to_value(&body)? != serde_json::from_slice::<Value>(raw)? {
            return Err("unexpected HF31 service or body".into());
        }
        Ok(body)
    }
}

pub(super) async fn finish(
    ha: &MockServer,
    history: Vec<v1::HomeActionReceipt>,
    out: &mut Value,
) -> Result {
    let after = state(ha).await?;
    let mut seed = false;
    let mut models = [0_usize; 2];
    let mut other = 0;
    let mut posts = Vec::new();
    let mut submitted = Vec::new();
    let mut settings = false;
    for req in ha.received_requests().await.ok_or("missing fixture log")? {
        if req.method != "POST" {
            continue;
        }
        let path = req.url.path();
        if !seed {
            if path != "/api/services/light/turn_on"
                || ServiceBody::checked("light/turn_on", &req.body)?.has_settings()
            {
                return Err("invalid panel seed POST".into());
            }
            seed = true;
        } else if let Some(service) = path.strip_prefix("/api/services/") {
            let body = ServiceBody::checked(service, &req.body)?;
            let (_, op) = service.split_once('/').ok_or("unknown HA service")?;
            settings |= body.has_settings();
            submitted.push((body.entity_id.clone(), op.to_owned()));
            posts.push(json!({"path":service,"body":body}));
        } else if path.starts_with("/fast/") {
            models[0] += 1;
        } else if path.starts_with("/cloud/") {
            models[1] += 1;
        } else {
            other += 1;
        }
    }
    if !seed {
        return Err("missing seed POST".into());
    }
    let mut receipts = Vec::new();
    let mut observed = Vec::new();
    let mut confirmed = out["admitted"] == true && !posts.is_empty() && !history.is_empty();
    for r in history {
        confirmed &= r.status == "confirmed" && !r.effects.is_empty();
        let mut effects = Vec::new();
        for e in r.effects {
            let key = if e.entity_id == LAMP {
                "light"
            } else if e.entity_id == EFFECT {
                "cosmos"
            } else {
                "unknown"
            };
            let expected = match e.operation.as_str() {
                "turn_on" => "on",
                "turn_off" => "off",
                _ => "unsupported",
            };
            confirmed &= e.status == "confirmed" && after[key] == expected;
            effects
                .push(json!({"entity_id":e.entity_id,"operation":e.operation,"status":e.status}));
            observed.push((e.entity_id, e.operation));
        }
        receipts.push(json!({"entity_id":r.entity_id,"operation":r.operation,"status":r.status,"effects":effects}));
    }
    submitted.sort_unstable();
    observed.sort_unstable();
    out["confirmed"] = json!(confirmed && !settings && submitted == observed);
    out["changed"] = json!(out["before"] != after);
    out["after"] = after;
    out["posts"] = json!(posts);
    out["receipts"] = json!(receipts);
    out["llm_calls"] = json!(models.iter().sum::<usize>());
    out["model_posts"] = json!({"fast":models[0],"cloud":models[1]});
    out["other_posts"] = json!(other);
    Ok(())
}

pub(super) fn audio(h: &mut Harness, c: &Clip, out: &mut Value) {
    let mut replies = Vec::new();
    while let Ok(text) = h.spoken.try_recv() {
        replies.push(match text.as_str() {
            "Luz apagada en el escritorio." => "light_off",
            "Luz encendida en el escritorio." => "light_on",
            "Luces encendidas y Cosmos activado en el escritorio." => "room_on",
            "Cosmos detenido y luces apagadas en el escritorio." => "room_off",
            s if s.starts_with("No hice cambios.") => "no_change",
            _ => "other",
        });
    }
    let (mut frames, mut finished, mut foreign) = (0, 0, 0);
    while let Ok(chunk) = h.played.try_recv() {
        frames += 1;
        finished += usize::from(chunk.is_final);
        foreign += usize::from(chunk.zone_id != "zone_escritorio");
    }
    let mut cancelled = 0;
    while h.cancelled.try_recv().is_ok() {
        cancelled += 1;
    }
    let mut requested = 0;
    let mut other = 0;
    while let Ok(mode) = h.modes.try_recv() {
        if mode == SttMode::Command {
            requested += 1;
        } else {
            other += 1;
        }
    }
    out["reads_requested"] = json!(requested);
    out["reads_used"] = json!(requested.min(c.reads.len()));
    out["reads_provided"] = json!(c.reads.len());
    out["missing_read"] = json!(requested > c.reads.len());
    out["other_reads"] = json!(other);
    out["tts"] = json!({
        "replies": replies, "frames": frames, "completed_streams": finished,
        "foreign_frames": foreign, "cancel_calls": cancelled
    });
}

#[test]
fn hf31e_rejects_ambiguous_bodies_and_wrong_targets() {
    for body in [
        json!({}),
        json!([LAMP, null, 40]),
        json!({"entity_id":[LAMP]}),
        json!({"entity_id":LIGHT}),
        json!({"entity_id":EFFECT}),
        json!({"entity_id":LAMP,"brightness":102}),
        json!({"entity_id":LAMP,"rgb_color":[255,255,0],"extra":"unexpected"}),
        json!({"entity_id":LAMP,"rgb_color":null}),
        json!({"entity_id":LAMP,"rgb_color":"yellow"}),
        json!({"entity_id":LAMP,"rgb_color":[255,255]}),
        json!({"entity_id":LAMP,"rgb_color":[255,255,0,0]}),
        json!({"entity_id":LAMP,"rgb_color":[255,255,false]}),
        json!({"entity_id":LAMP,"rgb_color":[0,0,0]}),
        json!({"entity_id":LAMP,"rgb_color":[256,255,0]}),
        json!({"entity_id":LAMP,"brightness_pct":null}),
        json!({"entity_id":LAMP,"brightness_pct":true}),
        json!({"entity_id":LAMP,"brightness_pct":"40"}),
        json!({"entity_id":LAMP,"brightness_pct":40.0}),
        json!({"entity_id":LAMP,"brightness_pct":0}),
        json!({"entity_id":LAMP,"brightness_pct":101}),
    ] {
        assert!(ServiceBody::checked("light/turn_on", body.to_string().as_bytes()).is_err());
    }
    let repeated = br#"{"entity_id":"light.fixture","brightness_pct":40,"brightness_pct":90}"#;
    assert!(ServiceBody::checked("light/turn_on", repeated).is_err());
    for (service, body) in [
        ("light/toggle", json!({"entity_id":LAMP})),
        ("light/turn_on/", json!({"entity_id":LAMP})),
        (
            "light/turn_off",
            json!({"entity_id":LAMP,"brightness_pct":40}),
        ),
        ("switch/turn_on", json!({"entity_id":LAMP})),
        (
            "switch/turn_on",
            json!({"entity_id":EFFECT,"rgb_color":[255,255,0]}),
        ),
        (
            "switch/turn_off",
            json!({"entity_id":EFFECT,"brightness_pct":40}),
        ),
    ] {
        assert!(ServiceBody::checked(service, body.to_string().as_bytes()).is_err());
    }
}

#[tokio::test]
async fn hf31e_observes_exact_settings_even_when_the_fixture_refuses_them() -> Result {
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()?;
    // Every trial pairs exactly one submitted turn_on with the same confirmed
    // turn_on receipt and the same lit fixture. Only a plain on/off request is
    // verifiable. Separate trials keep RGB and brightness from masking each other.
    let receipt = v1::HomeActionReceipt {
        entity_id: LIGHT.into(),
        operation: "turn_on".into(),
        status: "confirmed".into(),
        effects: vec![v1::HomeEffectReceipt {
            entity_id: LAMP.into(),
            operation: "turn_on".into(),
            status: "confirmed".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    for (body, can_confirm) in [
        (json!({"entity_id":LAMP}), true),
        (json!({"entity_id":LAMP,"rgb_color":[255,255,0]}), false),
        (json!({"entity_id":LAMP,"brightness_pct":40}), false),
        (
            json!({"entity_id":LAMP,"rgb_color":[255,255,0],"brightness_pct":40}),
            false,
        ),
        (
            json!({"entity_id":LAMP,"rgb_color":[19,61,207],"brightness_pct":1}),
            false,
        ),
        (json!({"entity_id":LAMP,"brightness_pct":100}), false),
    ] {
        // Exercise only the recorder after Brain stops. Keep the room's grants.
        let (h, ha, events) = lit_desk().await?;
        drop(events);
        h.stop().await?;
        let url = format!("{}/api/services/light/turn_on", ha.uri());
        let mut out = json!({"admitted":true,"before":state(&ha).await?});
        let response = client.post(&url).json(&body).send().await?;
        let status = if can_confirm {
            reqwest::StatusCode::OK
        } else {
            reqwest::StatusCode::NOT_FOUND
        };
        assert_eq!(response.status(), status);
        finish(&ha, vec![receipt.clone()], &mut out).await?;
        assert_eq!(out["posts"], json!([{"path":"light/turn_on","body":body}]));
        assert_eq!(
            out["after"],
            json!({"light":"on","group":"on","cosmos":"off"})
        );
        assert_eq!(out["changed"], false);
        assert_eq!(out["confirmed"], can_confirm);

        if can_confirm {
            client
                .post(&url)
                .json(&json!({"entity_id":LAMP,"extra":1}))
                .send()
                .await?;
            let mut rejected = json!({});
            assert!(finish(&ha, vec![], &mut rejected).await.is_err());
            assert_eq!(rejected, json!({}));
        }
    }
    Ok(())
}
