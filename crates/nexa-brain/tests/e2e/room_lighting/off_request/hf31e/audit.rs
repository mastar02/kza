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
    for req in ha.received_requests().await.ok_or("missing fixture log")? {
        if req.method != "POST" {
            continue;
        }
        let path = req.url.path();
        if !seed {
            if path != "/api/services/light/turn_on"
                || req.body_json::<Value>()? != json!({"entity_id":LAMP})
            {
                return Err("invalid panel seed POST".into());
            }
            seed = true;
        } else if let Some(service) = path.strip_prefix("/api/services/") {
            let body = req.body_json::<Value>()?;
            let entity = body["entity_id"].as_str().ok_or("unknown fixture POST")?;
            let (_, op) = service.split_once('/').ok_or("unknown HA service")?;
            submitted.push((entity.to_owned(), op.to_owned()));
            posts.push(json!({"path":service,"body":{"entity_id":entity}}));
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
    out["confirmed"] = json!(confirmed && submitted == observed);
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
