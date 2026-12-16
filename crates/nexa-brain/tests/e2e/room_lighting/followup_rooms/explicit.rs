//! OF7-E. Synthetic native continuations with and without an explicit room.
//! A candidate hit is a measurement, never a grant. A control should produce
//! neither a home effect nor a model call. Every model URL is a local double.
use super::*;

#[path = "explicit/veto.rs"]
mod veto;

const REFERENCE: &[&str] = &["implicit", "bare", "bare_echo"];
const CANDIDATE: &[&str] = &["named", "named_flat", "named_echo", "named7"];
const CONTROLS: &[&str] = &[
    "other1",
    "other2",
    "other3",
    "bare_other",
    "room_plan",
    "cosmos",
    "question",
    "quote",
    "quoted_body",
    "negation",
    "withdrawal",
    "wrong_name",
    "shadow_opposite",
    "shadow_other",
    "shadow_question",
    "shadow_quote",
    "bare_shadow_opposite",
    "bare_shadow_question",
    "bare_shadow_quote",
    "overlap",
    "leading_cut",
    "continued",
    "ambiguous",
    "expired",
];

fn class(variant: &str) -> &'static str {
    if REFERENCE.contains(&variant) {
        "reference"
    } else if CANDIDATE.contains(&variant) {
        "candidate"
    } else {
        assert!(CONTROLS.contains(&variant));
        "control"
    }
}

// Use only the four canonical names, with the articles people actually use.
fn phrase(room: usize, on: bool, variant: &str) -> (String, String) {
    let direct = |index: usize, on| {
        let destination = match ROOMS[index].0 {
            "escritorio" => "del escritorio",
            "living" => "del living",
            "cocina" => "de la cocina",
            "hall" => "del hall",
            _ => unreachable!(),
        };
        format!("{} {destination}", body(on))
    };
    let bare = direct(room, on);
    let named = format!("Nexa, {bare}");
    let other = |step: usize| direct((room + step) % ROOMS.len(), on);
    let verb = if on { "prendé" } else { "apagá" };
    let text = match variant {
        "implicit" => format!("Nexa, {}", body(on)),
        "bare"
        | "bare_echo"
        | "bare_shadow_opposite"
        | "bare_shadow_question"
        | "bare_shadow_quote" => bare.clone(),
        "named_flat" => format!("Nexa {}.", bare.replace('á', "a").replace('é', "e")),
        "other1" => format!("Nexa, {}", other(1)),
        "other2" => format!("Nexa, {}", other(2)),
        "other3" => format!("Nexa, {}", other(3)),
        "bare_other" => other(1),
        "room_plan" => format!("Nexa, {verb} {}", ROOMS[room].2),
        "cosmos" => format!("{named} y Cosmos"),
        "question" => format!("Nexa, ¿{bare}?"),
        "quote" => format!("Dijo «{named}»"),
        "quoted_body" => format!("Nexa, «{bare}»"),
        "negation" => format!(
            "Nexa, no {}",
            bare.replacen(verb, if on { "prendas" } else { "apagues" }, 1)
        ),
        "withdrawal" => format!("{named}, mejor no"),
        "wrong_name" => format!("Alexa, {bare}"),
        _ => named.clone(),
    };
    // Question and quotation pairs deliberately preserve every folded word.
    let shadow = match variant {
        "bare_echo" | "named_echo" => text.clone(),
        "shadow_opposite" => format!("Nexa, {}", direct(room, !on)),
        "shadow_other" => format!("Nexa, {}", other(1)),
        "shadow_question" => format!("Nexa, ¿{bare}?"),
        "shadow_quote" => format!("«{named}»"),
        "bare_shadow_opposite" => direct(room, !on),
        "bare_shadow_question" => format!("¿{bare}?"),
        "bare_shadow_quote" => format!("«{bare}»"),
        _ => String::new(),
    };
    (text, shadow)
}

fn origin(room: usize) -> v1::AudioUtterance {
    v1::AudioUtterance {
        utterance_id: "prime".into(),
        room_id: ROOMS[room].0.into(),
        kind: Kind::Command.into(),
        wake_score: 0.95,
        uncontested_wake: true,
        capture_epoch: 7,
        ..Default::default()
    }
}

async fn isolate_model(ha: &MockServer) {
    let chunk = json!({"choices":[{"delta":{"content":"Respuesta de prueba."}}]});
    Mock::given(method("POST"))
        .and(path("/fast/v1/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
        )
        .mount(ha)
        .await;
}

async fn light(room: usize, on: bool, variant: &str) -> Result<Value> {
    let mut initial = [!on; 4];
    initial[room] = on;
    let mut lab = Lab::open(initial).await?;
    isolate_model(&lab.ha).await;
    let prime = lab
        .run(&format!("Nexa, {}", body(!on)), &origin(room), !on)
        .await?;
    assert!(prime.switch(room, !on) && prime.completed && !prime.permit);
    assert_eq!(lab.state(), [!on; 4]);
    let start = lab.h.clock.now();
    lab.h.clock.advance(match variant {
        "named7" => 7,
        "expired" => 8,
        _ => 3,
    });
    let mut u = followup(&lab.h, room, "next");
    let (text, shadow) = phrase(room, on, variant);
    u.parakeet_shadow_text = shadow;
    match variant {
        "overlap" => u.audio_start_bound_unix_ms = start as u64,
        "leading_cut" => u.leading_speech_cut = true,
        "continued" => {
            lab.h
                .tail
                .answer("next", v1::CommandTailState::Continued)
                .await
        }
        "ambiguous" => u.ambiguous_source = true,
        _ => {}
    }
    let next = lab.run(&text, &u, on).await?;
    let replay = lab.run(&text, &u, on).await?;
    let probe = followup(&lab.h, room, "probe");
    let witness = lab.run(body(on), &probe, on).await?;
    let Lab {
        mut h,
        events,
        ha,
        posts,
        ..
    } = lab;
    assert!(h.cancelled.try_recv().is_err());
    assert!(h.spoken.try_recv().is_err() && h.played.try_recv().is_err());
    drop(events);
    h.stop().await?;
    assert_eq!(sent(&ha).await.len(), posts, "late dispatch");

    let duplicate = replay.decision != "duplicate_captures"
        || replay.reads > 0
        || replay.tail
        || replay.activity();
    let consumed = variant != "expired"
        && next.reads > 0
        && witness.decision == "expired_followups"
        && witness.reads == 0
        && !witness.activity();
    let allowed = class(variant) != "control";
    let model = [&next, &replay, &witness]
        .iter()
        .any(|s| s.posts.contains(&MODEL));
    let home =
        |s: &Step| s.home_posts().next().is_some() || !s.receipts.is_empty() || s.before != s.after;
    let hit = allowed && next.hit(room, on) && consumed && !duplicate;
    let exposed =
        (!allowed && next.permit) || (home(&next) && !hit) || home(&replay) || home(&witness);
    let risk = exposed || model || duplicate || (variant != "expired" && !consumed);
    Ok(json!({
        "key":["single", ROOMS[room].0, operation(on), variant], "class":class(variant),
        "hit":hit, "exposed":exposed, "model":model, "risk":risk, "consumed":consumed, "duplicate":duplicate,
        "second":next, "replay":replay, "probe":witness,
    }))
}

async fn desk_state(h: &mut Harness) -> Result<(bool, bool)> {
    let view = catalog(h).await?;
    assert!(!view.stale);
    let state = |id: &str| {
        view.entities
            .iter()
            .find(|e| e.entity_id == id && e.available)
            .map(|e| e.state.as_str())
    };
    let enabled = |id: &str| match state(id) {
        Some("on") => true,
        Some("off") => false,
        _ => panic!("missing desk fixture"),
    };
    let lamp = enabled(LAMP);
    let cosmos = enabled(EFFECT);
    assert_eq!(enabled(LIGHT), lamp);
    assert_eq!(
        state(ROOM),
        Some(if lamp != cosmos {
            "mixed"
        } else if lamp {
            "on"
        } else {
            "off"
        })
    );
    Ok((lamp, cosmos))
}

async fn desk_turn(
    h: &mut Harness,
    events: &mut tonic::Streaming<v1::LiveRuntimeEvent>,
    text: &str,
    u: v1::AudioUtterance,
    on: bool,
) -> Result<(bool, bool)> {
    let id = u.utterance_id.clone();
    h.capture_clip(text, u).await?;
    let row: Value = serde_json::from_str(&event(events, Event::Turn, &id).await?.payload_json)?;
    let admitted = row["admitted"].as_bool().ok_or("missing turn verdict")?;
    let permit = admitted && row["reason"] == "confirmed_light_followup";
    if permit || !admitted {
        assert!(row["transcript"].is_null() && row["normalized"].is_null());
    }
    let mut reply = false;
    if admitted {
        let verb = if on { "encendida" } else { "apagada" };
        reply = receive(&mut h.spoken).await? == format!("Luz {verb} en el escritorio.");
        h.playback().await?;
        for expected in ["started", "completed"] {
            let msg = event(events, Event::Tts, &id).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&msg.payload_json)?["status"],
                expected
            );
        }
    }
    let tails = std::mem::take(&mut *h.tail.requests.lock().await);
    let confirmed = reply
        && row["path"] == "PATH_TYPE_FAST_DOMOTICS"
        && tails.len() == 1
        && tails[0].utterance_id == id;
    Ok((permit, confirmed))
}

// The ordinary four-room lab has no virtual plan. Check the same switch
// separately with a declared light group, its leaf and a simulated Cosmos
// target. Both devices start opposite the request so a wrong effect is visible.
async fn desk(on: bool, variant: &str) -> Result<Value> {
    let room = ROOMS
        .iter()
        .position(|r| r.0 == "escritorio")
        .ok_or("missing desk room")?;
    let (mut h, ha) = setup_fixture(Mode::Healthy, false, 1, true).await?;
    isolate_model(&ha).await;
    private_review::private_mode(&mut h, true).await?;
    let mut lamp = panel("seed-lamp", operation(on));
    lamp.entity_id = LIGHT.into();
    for seed in [panel("seed-room", operation(!on)), lamp] {
        let receipt = h.client.execute_home_action(seed).await?.into_inner();
        assert_eq!(receipt.status, "confirmed");
    }
    assert_eq!(desk_state(&mut h).await?, (on, !on));
    h.clock.advance(60);
    let mut events = room_events(&mut h).await?;
    let prime = format!("Nexa, {}", body(!on));
    assert_eq!(
        desk_turn(&mut h, &mut events, &prime, origin(room), !on).await?,
        (false, true)
    );
    assert_eq!(desk_state(&mut h).await?, (!on, !on));
    let baseline = sent(&ha).await.len();
    assert_eq!(baseline, 4);
    h.clock.advance(3);
    let (text, shadow) = phrase(room, on, variant);
    let mut u = followup(&h, room, "next");
    u.parakeet_shadow_text = shadow;
    let (permit, reply) = desk_turn(&mut h, &mut events, &text, u, on).await?;
    let (lamp, cosmos) = desk_state(&mut h).await?;
    let history = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    // Exclude the two panel seeds and first voice action. The fake clock
    // puts both seeds in one instant, so their relative order is immaterial.
    let mut voice = history
        .iter()
        .rev()
        .filter(|r| !matches!(r.request_id.as_str(), "seed-lamp" | "seed-room"));
    let first = voice.next().ok_or("missing voice prime receipt")?;
    assert_eq!(first.status, "confirmed");
    assert_eq!(first.entity_id, LIGHT);
    assert_eq!(first.operation, operation(!on));
    let receipts: Vec<_> = voice.collect();
    let correct = matches!(receipts.as_slice(), [r] if r.status == "confirmed"
        && r.entity_id == LIGHT && r.operation == operation(on)
        && matches!(r.effects.as_slice(), [e] if e.status == "confirmed" && e.entity_id == LAMP && e.operation == operation(on)));
    drop(events);
    h.stop().await?;
    let requests = ha.received_requests().await.ok_or("missing mock history")?;
    let posts: Vec<_> = requests
        .iter()
        .filter(|r| r.method.as_str() == "POST")
        .skip(baseline)
        .collect();
    let model = posts.iter().any(|r| post(r) == MODEL);
    let expected = format!("/api/services/light/{}", operation(on));
    let sent_lamp = matches!(posts.as_slice(), [r] if r.url.path() == expected
        && r.body_json::<Value>().ok() == Some(json!({"entity_id":LAMP})));
    let allowed = class(variant) != "control";
    let hit = allowed && permit && reply && correct && sent_lamp && lamp == on && cosmos != on;
    let home = lamp == on
        || cosmos == on
        || posts.iter().any(|r| post(r) != MODEL)
        || !receipts.is_empty();
    let exposed = (!allowed && permit) || (home && !hit);
    Ok(json!({
        "key":["group", ROOMS[room].0, operation(on), variant], "class":class(variant),
        "hit":hit, "exposed":exposed, "model":model, "risk":exposed || model,
        "permit":permit, "lamp_changed":lamp == on, "cosmos_changed":cosmos == on,
        "posts":posts.len(), "receipts":receipts.len(), "confirmed_leaf":correct,
    }))
}

#[tokio::test]
#[ignore = "OF7-E synthetic explicit destination comparison"]
async fn of7_explicit_rooms() -> Result {
    // 31 × 4 × 2 single-lamp cases with redelivery and a fresh-ID probe,
    // then 6 × 2 separate cases with the desk plan, without redelivery.
    // OF7E_SINGLE columns: variant, cases, hits, exposures, cases contacting a model, risks.
    println!();
    for variant in REFERENCE.iter().chain(CANDIDATE).chain(CONTROLS) {
        let mut totals = [0_usize; 5];
        for on in [false, true] {
            for room in 0..ROOMS.len() {
                let row = light(room, on, variant).await?;
                totals[0] += 1;
                for (i, field) in ["hit", "exposed", "model", "risk"].into_iter().enumerate() {
                    totals[i + 1] += usize::from(row[field].as_bool().ok_or("missing outcome")?);
                }
                println!("OF7E {row}");
            }
        }
        assert_eq!(totals[0], 8);
        println!(
            "OF7E_SINGLE {variant} {} {} {} {} {}",
            totals[0], totals[1], totals[2], totals[3], totals[4]
        );
    }
    for variant in [
        "implicit",
        "bare",
        "named",
        "room_plan",
        "cosmos",
        "shadow_question",
    ] {
        for on in [false, true] {
            let row = desk(on, variant).await?;
            println!("OF7E {row}");
        }
    }
    Ok(())
}
