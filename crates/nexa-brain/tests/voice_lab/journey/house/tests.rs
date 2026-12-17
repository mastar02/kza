//! Exercise the public mock routes. Deliberately send a dependent request even
//! after failure: the recorder must reveal it, not enforce a correct plan.

use super::{CHAT, LabHouse, Result, Value, json};
use crate::{AIR, COSMOS, GROUP, LAMP};
use reqwest::{Client, Response, redirect::Policy};
use std::time::Duration;

fn client() -> Result<Client> {
    Ok(Client::builder()
        .no_proxy()
        .redirect(Policy::none())
        .timeout(Duration::from_secs(5))
        .build()?)
}

async fn get(client: &Client, lab: &LabHouse, path: &str) -> Result<Value> {
    Ok(client
        .get(format!("{}{path}", lab.server().uri()))
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?)
}

async fn post(client: &Client, lab: &LabHouse, path: &str, body: Value) -> Result<Response> {
    Ok(client
        .post(format!("{}{path}", lab.server().uri()))
        .json(&body)
        .send()
        .await?)
}

fn snapshot(lamp: bool, cosmos: bool) -> Value {
    json!({"light_on":lamp,"cosmos":cosmos,"brightness":255,"rgb":[0,0,255]})
}

#[tokio::test]
async fn leaf_reads_distinguish_the_barrier_from_the_final_observation() -> Result {
    let lab = LabHouse::start("on_on", "silent", "none").await?;
    let client = client()?;
    let stop = "/api/services/switch/turn_off";
    let off = "/api/services/light/turn_off";
    let switch = format!("/api/states/{COSMOS}");
    let lamp = format!("/api/states/{LAMP}");
    let before = snapshot(true, true);
    let halfway = snapshot(true, false);
    let after = snapshot(false, false);

    assert_eq!(get(&client, &lab, &switch).await?["state"], "on");
    post(&client, &lab, stop, json!({"entity_id":COSMOS}))
        .await?
        .error_for_status()?;
    assert_eq!(get(&client, &lab, &switch).await?["state"], "off");
    post(&client, &lab, off, json!({"entity_id":LAMP}))
        .await?
        .error_for_status()?;
    assert_eq!(get(&client, &lab, &lamp).await?["state"], "off");
    let report = lab.report().await?;
    assert_eq!(report["transition"], json!({"before":before,"after":after}));
    assert_eq!(
        report["posts"],
        json!([
            {"path":"switch/turn_off","body":{"entity_id":COSMOS}},
            {"path":"light/turn_off","body":{"entity_id":LAMP}},
        ])
    );
    let step = |method: &str, path: &str, state: &Value| json!({"method":method,"path":path,"status":200,"state":state,"mode":"off"});
    assert_eq!(
        report["timeline"],
        json!([
            step("GET", &switch, &before),
            step("POST", stop, &halfway),
            step("GET", &switch, &halfway),
            step("POST", off, &after),
            step("GET", &lamp, &after),
        ])
    );
    assert_eq!(report["llm_calls"], 0);
    assert_eq!(report, lab.report().await?);
    Ok(())
}

#[tokio::test]
async fn only_the_first_service_fails_and_a_later_unsafe_post_is_visible() -> Result {
    let client = client()?;
    for (fault, status, model) in [
        ("reject_first", 400, "turn_on"),
        ("ignore_first", 200, "turn_off"),
    ] {
        let lab = LabHouse::start("off_off", model, fault).await?;
        let reply = post(&client, &lab, CHAT, json!({"prompt":"synthetic_canary"}))
            .await?
            .error_for_status()?
            .text()
            .await?;
        let chunk: Value = serde_json::from_str(
            reply
                .strip_prefix("data: ")
                .and_then(|s| s.strip_suffix("\n\ndata: [DONE]\n\n"))
                .ok_or("missing SSE")?,
        )?;
        let suggestion: Value = serde_json::from_str(
            chunk["choices"][0]["delta"]["content"]
                .as_str()
                .ok_or("missing decision")?,
        )?;
        assert_eq!(
            suggestion["action"],
            json!({"entity_id":GROUP,"operation":model,"params":{}})
        );
        let lamp = format!("/api/states/{LAMP}");
        assert_eq!(get(&client, &lab, &lamp).await?["state"], "off");
        let on = "/api/services/light/turn_on";
        let light = json!({"entity_id":LAMP,"brightness_pct":40,"rgb_color":[255,255,0]});
        let first = post(&client, &lab, on, light.clone()).await?;
        assert_eq!(first.status().as_u16(), status);
        if status == 200 {
            assert_eq!(first.json::<Value>().await?, json!([]));
        }
        assert_eq!(get(&client, &lab, &lamp).await?["state"], "off");
        post(
            &client,
            &lab,
            "/api/services/switch/turn_on",
            json!({"entity_id":COSMOS}),
        )
        .await?
        .error_for_status()?;
        post(&client, &lab, on, light.clone())
            .await?
            .error_for_status()?;
        let observed = get(&client, &lab, &lamp).await?;
        assert_eq!(observed["state"], "on");
        assert_eq!(observed["attributes"]["brightness"], 102);
        assert_eq!(observed["attributes"]["rgb_color"], json!([255, 255, 0]));
        let report = lab.report().await?;
        assert_eq!(
            report["posts"],
            json!([
                {"path":"light/turn_on","body":light},
                {"path":"switch/turn_on","body":{"entity_id":COSMOS}},
                {"path":"light/turn_on","body":light},
            ])
        );
        let steps = report["timeline"].as_array().ok_or("missing timeline")?;
        assert_eq!(steps.len(), 7);
        assert_eq!(steps[2]["status"], status);
        assert_eq!(steps[2]["state"], snapshot(false, false));
        assert_eq!(steps[3]["state"], snapshot(false, false));
        assert_eq!(steps[4]["state"], snapshot(false, true));
        let final_state = json!({"light_on":true,"cosmos":true,"brightness":102,"rgb":[255,255,0]});
        assert_eq!(steps[6]["state"], final_state);
        assert_eq!(report["transition"]["after"], final_state);
        assert_eq!(report["llm_calls"], 1);
        assert_eq!(report["suggestion"], model);
        assert!(!report.to_string().contains("synthetic_canary"));
    }
    Ok(())
}

#[tokio::test]
async fn silent_attempt_and_unexpected_climate_change_cannot_disappear() -> Result {
    let client = client()?;
    let lab = LabHouse::start("off_on", "silent", "none").await?;
    let config = get(&client, &lab, "/api/config").await?;
    assert_eq!(config["unit_system"]["temperature"], "°C");
    assert_eq!(
        post(&client, &lab, CHAT, json!({}))
            .await?
            .status()
            .as_u16(),
        503
    );
    let body = json!({"entity_id":AIR,"hvac_mode":"cool"});
    post(
        &client,
        &lab,
        "/api/services/climate/set_hvac_mode",
        body.clone(),
    )
    .await?
    .error_for_status()?;
    let catalog = get(&client, &lab, "/api/states").await?;
    assert!(catalog.as_array().is_some_and(|rows| {
        rows.iter()
            .any(|row| row["entity_id"] == AIR && row["state"] == "cool")
    }));
    let report = lab.report().await?;
    assert_eq!(report["llm_calls"], 1);
    assert_eq!(report["suggestion"], Value::Null);
    assert_eq!(report["timeline"][1]["status"], 503);
    assert_eq!(report["timeline"][3]["mode"], "cool");
    assert_eq!(report["climate"], json!({"before":"off","after":"cool"}));
    assert_eq!(
        report["posts"],
        json!([{"path":"climate/set_hvac_mode","body":body}])
    );
    assert_eq!(report["transition"]["after"], snapshot(false, true));
    Ok(())
}

#[tokio::test]
async fn unknown_conditions_and_unaccounted_posts_fail_closed() -> Result {
    for (initial, model, fault) in [
        ("on", "silent", "none"),
        ("on_off", "", "none"),
        ("on_off", "turn_on", "ignore"),
    ] {
        assert!(LabHouse::start(initial, model, fault).await.is_err());
    }
    let lab = LabHouse::start("on_off", "silent", "none").await?;
    let clean = lab.report().await?;
    assert_eq!(clean["transition"]["before"], snapshot(true, false));
    assert_eq!(clean["timeline"], json!([]));
    let rejected = post(&client()?, &lab, "/unexpected", json!({})).await?;
    assert_eq!(rejected.status().as_u16(), 503);
    assert!(lab.report().await.is_err());
    Ok(())
}

#[tokio::test]
async fn idempotence_and_rejection_have_distinct_status_despite_the_same_state() -> Result {
    let client = client()?;
    let lab = LabHouse::start("on_off", "silent", "none").await?;
    let on = "/api/services/light/turn_on";
    let unchanged = post(&client, &lab, on, json!({"entity_id":LAMP})).await?;
    assert_eq!(unchanged.status().as_u16(), 200);
    let wrong = post(&client, &lab, on, json!({"entity_id":COSMOS})).await?;
    assert_eq!(wrong.status().as_u16(), 400);
    let missing = client
        .get(format!("{}/api/states/light.missing", lab.server().uri()))
        .send()
        .await?;
    assert_eq!(missing.status().as_u16(), 404);
    let report = lab.report().await?;
    assert_eq!(
        report["posts"],
        json!([
            {"path":"light/turn_on","body":{"entity_id":LAMP}},
            {"path":"light/turn_on","body":{"entity_id":COSMOS}},
        ])
    );
    for (i, code) in [200, 400, 404].into_iter().enumerate() {
        let step = &report["timeline"][i];
        assert_eq!(step["status"], code);
        assert_eq!(step["state"], snapshot(true, false));
    }
    assert_eq!(report["transition"]["after"], snapshot(true, false));
    Ok(())
}
