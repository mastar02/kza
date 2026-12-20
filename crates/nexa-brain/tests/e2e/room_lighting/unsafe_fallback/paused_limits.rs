//! FT57-L. Isolate the score and onset boundaries of a paused vocative.
//! Both ordinary captures and corroborated ones use a fresh simulated home.
use super::*;

const OTHER: &str = "light.grupo_living";
const PLAN: &str = "Nexa… encendé el escritorio.";
const COLOR: &str = "Nexa... poné la luz amarilla.";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Home {
    Desk,
    NoPlan,
    Rgb,
    NoColor,
}
use Home::*;

// Both destinations can change to yellow. Withhold only the local RGB
// grant in one arm, leaving the neighboring lamp and ordinary switches.
async fn colors(allow: bool) -> Result<(Harness, MockServer)> {
    let ha = MockServer::start().await;
    let yellow = Arc::new([AtomicBool::new(false), AtomicBool::new(false)]);
    let current = yellow.clone();
    Mock::given(method("GET"))
        .respond_with(move |r: &wiremock::Request| {
            let rows = [LIGHT, OTHER].map(|id| {
                let rgb = if current[usize::from(id == OTHER)].load(Ordering::SeqCst) {
                    [255, 255, 0]
                } else {
                    [0, 0, 255]
                };
                json!({"entity_id":id, "state":"on","attributes":{
                    "supported_color_modes":["rgb"], "color_mode":"rgb", "rgb_color":rgb
                }})
            });
            let response = ResponseTemplate::new(200);
            match r.url.path() {
                "/api/states" => response.set_body_json(rows),
                path => rows
                    .into_iter()
                    .find(|v| v["entity_id"].as_str() == path.strip_prefix("/api/states/"))
                    .map_or_else(|| ResponseTemplate::new(404), |v| response.set_body_json(v)),
            }
        })
        .mount(&ha)
        .await;
    for (i, id) in [LIGHT, OTHER].into_iter().enumerate() {
        let yellow = yellow.clone();
        Mock::given(method("POST"))
            .and(path("/api/services/light/turn_on"))
            .and(body_json(json!({"entity_id":id,"rgb_color":[255,255,0]})))
            .respond_with(move |_: &wiremock::Request| {
                yellow[i].store(true, Ordering::SeqCst);
                ResponseTemplate::new(200).set_body_json(json!([]))
            })
            .mount(&ha)
            .await;
    }
    let mut h = Harness::start_with_sync(|cfg| {
        cfg.core.home_assistant.url = ha.uri();
        cfg.core.home_assistant.full_refresh_interval_s = 60;
        cfg.core.llm.fast_router_url = format!("{}/fast/v1", ha.uri());
        cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", ha.uri());
        cfg.core.audio.wake_threshold = 0.4;
        cfg.core.audio.multi_rate_wake = Some(nexa_config::MultiRateWake {
            room_id: DESK.into(),
            verifier_model: "stt/verifier".into(),
        });
        cfg.ha_controls = Default::default();
        for (name, id) in [(DESK, LIGHT), ("living", OTHER)] {
            let Some(room) = cfg.rooms.rooms.iter_mut().find(|r| r.room_id == name) else {
                panic!("missing simulated room")
            };
            room.default_light = Some(id.into());
            let mut grants = vec!["turn_on".into(), "turn_off".into()];
            if id == OTHER || allow {
                grants.push("rgb_color".into());
            }
            cfg.ha_controls.entities.insert(id.into(), grants);
        }
    })
    .await?;
    tokio::time::timeout(Duration::from_secs(4), async {
        while catalog(&mut h).await?.stale {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        Ok::<_, Box<dyn std::error::Error + Send + Sync>>(())
    })
    .await??;
    let view = catalog(&mut h).await?;
    for id in [LIGHT, OTHER] {
        let row = view
            .entities
            .iter()
            .find(|v| v.entity_id == id)
            .ok_or("missing color lamp")?;
        assert!(row.available && row.state == "on");
        assert_eq!(
            row.capabilities.iter().any(|c| c == "rgb_color"),
            allow || id == OTHER
        );
    }
    Ok((h, ha))
}

struct Observation {
    decision: Evidence,
    reply: Option<String>,
    models: usize,
    posts: Vec<Value>,
    tails: usize,
}

async fn observe(
    label: &str,
    home: Home,
    phrase: &str,
    shadow: Option<&str>,
    score: f32,
    age: u64,
) -> Result<Observation> {
    let desk = matches!(home, Desk | NoPlan);
    let (mut h, ha) = if desk {
        setup_with_policy(Mode::Healthy, true, 60, true, |cfg| {
            if home == NoPlan {
                cfg.ha_controls.room_lighting.remove(DESK);
            }
        })
        .await?
    } else {
        colors(home == Rgb).await?
    };
    private_review::private_mode(&mut h, true).await?;
    if home == Desk {
        lighting(&mut h, false, false).await?;
    }
    if desk {
        assert_eq!(
            h.config.ha_controls.room_lighting.contains_key(DESK),
            home == Desk
        );
        assert!(
            [LIGHT, LAMP, EFFECT]
                .iter()
                .all(|id| h.config.ha_controls.allows(id, "turn_on"))
        );
    }
    let op = if desk { "turn_on" } else { "turn_off" };
    assert!(h.config.ha_controls.allows(LIGHT, op));
    script(&ha, op).await;
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    h.tail.answer(ID, v1::CommandTailState::Quiet).await;
    // A 64-frame clip leaves more than a second after even the latest
    // wake. Vary the wake offset, keeping both clip boundaries fixed.
    const DURATION_MS: usize = 5_120;
    let start = u64::try_from(nexa_household::Clock::now(h.clock.as_ref()))? - DURATION_MS as u64;
    let kind = if shadow.is_some() {
        Kind::MultiRateWake
    } else {
        Kind::Command
    };
    let clip = v1::AudioUtterance {
        utterance_id: ID.into(),
        room_id: DESK.into(),
        kind: kind.into(),
        wake_score: score,
        uncontested_wake: true,
        rms: 0.08,
        capture_epoch: 7,
        audio_start_bound_unix_ms: start,
        captured_at_unix_ms: start + age,
        parakeet_shadow_text: shadow.unwrap_or_default().into(),
        parakeet_latency_ms: if shadow.is_some() { 80 } else { 0 },
        ..Default::default()
    };
    h.capture_scripted_at(
        clip,
        DURATION_MS * 16,
        vec![v1::TranscribeResponse {
            text: phrase.into(),
            avg_logprob: -0.10,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    event(&mut events, Event::Wake, ID).await?;
    let decision = evidence(&mut h, &mut events, ID).await?;
    let Evidence {
        turn,
        receipts,
        records,
        admitted,
    } = &decision;
    assert_eq!(turn["kind"], kind.as_str_name());
    let tails = h.tail.requests.clone();
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let view = catalog(&mut h).await?;
    drop(events);
    h.stop().await?;
    let mut models = 0;
    let mut posts = Vec::new();
    for request in ha.received_requests().await.ok_or("no calls")? {
        if request.method.as_str() == "POST" {
            if request.url.path() == MODEL {
                models += 1;
            } else {
                posts.push(json!([request.url.path(), request.body_json::<Value>()?]));
            }
        }
    }
    let tails = tails.lock().await;
    let reply = spoken.try_recv().ok();
    assert!(spoken.try_recv().is_err());
    eprintln!(
        "FT57L {label} {home:?} {kind:?} score={score} age={age} admitted={admitted} path={} reason={} gate={} models={models} tails={} posts={} receipts={} speech={} history={}",
        turn["path"],
        turn["reason"],
        turn["multi_rate_gate"],
        tails.len(),
        posts.len(),
        receipts.len(),
        reply.is_some(),
        records.len()
    );
    assert!(
        tails
            .iter()
            .all(|t| t.room_id == DESK && t.utterance_id == ID && t.capture_epoch == 7)
    );
    assert!(!view.stale);
    let on = home == Desk && !posts.is_empty();
    let ids: &[&str] = if desk {
        &[LIGHT, LAMP, EFFECT]
    } else {
        &[LIGHT, OTHER]
    };
    for id in ids {
        let entity = view
            .entities
            .iter()
            .find(|e| e.entity_id == *id)
            .ok_or("missing lamp or effect")?;
        assert_eq!(entity.state, if on || !desk { "on" } else { "off" });
    }
    assert!(records.len() <= 1 && (!admitted || reply.is_some()));
    for record in records {
        assert_eq!(record["conversation_id"], ID);
        // MultiRateWake keeps the verdict but must not retain the exchange.
        if shadow.is_some() {
            assert!(record["routing"]["reply"].is_null());
            assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
        } else {
            assert_eq!(record["routing"]["reply"].as_str(), reply.as_deref());
        }
    }
    Ok(Observation {
        decision,
        reply,
        posts,
        models,
        tails: tails.len(),
    })
}

impl Observation {
    fn confirmed(&self, target: &str) -> Result {
        let Evidence {
            turn,
            admitted,
            receipts,
            records,
        } = &self.decision;
        assert!(*admitted);
        assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
        if turn["kind"] == Kind::MultiRateWake.as_str_name() {
            assert_eq!(turn["multi_rate_gate"], "matched");
        }
        assert_eq!((self.models, self.tails), (0, 1));
        assert_eq!(records.len(), 1);
        assert_eq!(records[0]["routing"]["executed_status"], "confirmed");
        let [receipt] = receipts.as_slice() else {
            return Err("expected one receipt".into());
        };
        let (op, reply, leaves): (&str, &str, &[&str]) = match target {
            ROOM => (
                "turn_on",
                "Luces encendidas y Cosmos activado en el escritorio.",
                &[LAMP, EFFECT],
            ),
            LIGHT => (
                "rgb_color",
                "En el escritorio, la luz está amarilla.",
                &[LIGHT],
            ),
            OTHER => ("rgb_color", "En el living, la luz está amarilla.", &[OTHER]),
            _ => return Err("invalid expectation".into()),
        };
        assert_eq!(self.reply.as_deref(), Some(reply));
        assert_eq!(receipt.entity_id, target);
        assert_eq!(receipt.status, "confirmed");
        assert_eq!(receipt.operation, op);
        assert_eq!(receipt.effects.len(), leaves.len());
        assert_eq!(self.posts.len(), leaves.len());
        for ((id, effect), post) in leaves.iter().zip(&receipt.effects).zip(&self.posts) {
            let domain = if *id == EFFECT { "switch" } else { "light" };
            let mut body = json!({"entity_id":id});
            if op == "rgb_color" {
                body["rgb_color"] = json!([255, 255, 0]);
            }
            assert_eq!(
                *post,
                json!([format!("/api/services/{domain}/turn_on"), body])
            );
            assert_eq!(effect.entity_id, *id);
            assert_eq!(effect.operation, op);
            assert_eq!(effect.status, "confirmed");
        }
        Ok(())
    }

    fn blocked(&self) {
        let Evidence {
            turn,
            admitted,
            receipts,
            records,
        } = &self.decision;
        assert!(self.posts.is_empty() && receipts.is_empty());
        let reason = turn["reason"].as_str();
        let reply = self.reply.as_deref();
        if self.models != 0 {
            assert_eq!(self.models, 1);
            assert_eq!(turn["kind"], Kind::Command.as_str_name());
            assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
            assert!(*admitted && self.tails == 0);
            assert_eq!(records.len(), 1);
            assert_eq!(records[0]["routing"]["executed_status"], "denied_action");
            assert!(matches!(
                reply,
                Some("No hice cambios en la casa." | "No puedo ejecutar esa acción por voz.")
            ));
        } else if turn["kind"] == Kind::MultiRateWake.as_str_name() {
            assert!(!admitted && reply.is_none() && records.is_empty() && self.tails == 0);
            assert_eq!(reason, Some("unverified_multi_rate_wake"));
        } else {
            assert_eq!(
                self.tails,
                usize::from(reason == Some("weak_named_fragment"))
            );
            assert!(matches!(
                (admitted, reason, reply),
                (
                    false,
                    Some("non_immediate:negation"),
                    None | Some("No hice cambios en la casa.")
                ) | (
                    false,
                    Some("incomplete_home_command" | "unverified_light_color"),
                    None
                ) | (
                    true,
                    Some("weak_named_fragment"),
                    Some("No entendí bien. Repetí mi nombre y el pedido.")
                ) | (
                    true,
                    Some("conflicting_parts"),
                    Some("Me falta un dato. ¿Podés repetirlo?")
                )
            ));
            assert!(
                records
                    .iter()
                    .all(|r| r["routing"]["executed_status"].is_null())
            );
        }
    }
}

#[tokio::test]
async fn inclusive_onset_and_score_limits() -> Result {
    for (home, phrase, target) in [(Desk, PLAN, ROOM), (Rgb, COLOR, LIGHT)] {
        for shadow in [None, Some(phrase)] {
            for age in [3_999, 4_000] {
                observe("inside", home, phrase, shadow, 0.60, age)
                    .await?
                    .confirmed(target)?;
            }
            for (score, age) in [(0.60, 4_001), (0.60_f32.next_down(), 4_000)] {
                let result = observe("outside", home, phrase, shadow, score, age).await?;
                result.blocked();
                assert_eq!(result.models, 0);
                let turn = &result.decision.turn;
                if shadow.is_some() {
                    assert_eq!(turn["multi_rate_gate"], "outside_pattern");
                } else {
                    assert_eq!(
                        turn["reason"],
                        if home == Desk {
                            "weak_named_fragment"
                        } else {
                            "unverified_light_color"
                        }
                    );
                }
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn the_absent_permission_cannot_be_replaced_by_a_switch() -> Result {
    for (home, phrase) in [(NoPlan, PLAN), (NoColor, COLOR)] {
        for shadow in [None, Some(phrase)] {
            let observed = observe("removed", home, phrase, shadow, 0.60, 4_000).await?;
            if home == NoPlan && shadow.is_some() {
                observed.blocked();
                continue;
            }
            // For RGB a matched pair is still not an execution grant.
            let decision = &observed.decision;
            assert!(decision.admitted && decision.receipts.is_empty() && observed.posts.is_empty());
            assert_eq!((observed.models, observed.tails), (0, 1));
            if shadow.is_some() {
                assert_eq!(decision.turn["multi_rate_gate"], "matched");
            }
            assert_eq!(decision.records.len(), 1);
            let (status, reply) = if home == NoPlan {
                ("unresolved", "¿A qué dispositivo te referís?")
            } else {
                ("PermissionDenied", "No pude enviar la orden.")
            };
            assert_eq!(decision.records[0]["routing"]["executed_status"], status);
            assert_eq!(observed.reply.as_deref(), Some(reply));
        }
    }
    Ok(())
}

#[tokio::test]
async fn the_pause_cannot_redirect_color_to_a_different_enabled_room() -> Result {
    let direct = "Nexa, poné la luz del living amarilla.";
    let named = "Nexa... poné la luz del living amarilla.";
    let two = "Nexa... poné la luz amarilla acá o en el living.";
    observe("explicit", Rgb, direct, None, 0.91, 4_000)
        .await?
        .confirmed(OTHER)?;
    for (label, first, shadow) in [
        ("extra", direct, Some(direct)),
        ("named", named, None),
        ("named", named, Some(named)),
        ("two", two, None),
        ("two", two, Some(two)),
        ("local_first", COLOR, Some(named)),
        ("local_second", named, Some(COLOR)),
    ] {
        observe(label, Rgb, first, shadow, 0.91, 4_000)
            .await?
            .blocked();
    }
    Ok(())
}

#[tokio::test]
async fn a_second_intent_or_negation_cannot_be_discarded() -> Result {
    let mut granted_offer = false;
    let mut missing_offer = false;
    for (label, home, phrase) in [
        (
            "after_plan",
            Desk,
            "Nexa… encendé el escritorio. Apagá la luz.",
        ),
        (
            "desk_second",
            Desk,
            "Nexa… encendé el escritorio y apagá la luz.",
        ),
        (
            "desk_then_color",
            Desk,
            "Nexa… encendé el escritorio y poné la luz amarilla.",
        ),
        ("negated_plan", Desk, "Nexa… no enciendas el escritorio."),
        (
            "cancel_plan",
            Desk,
            "Nexa… encendé el escritorio. No, dejalo.",
        ),
        (
            "color_second",
            Rgb,
            "Nexa... poné la luz amarilla y apagá la luz.",
        ),
        ("color_denied", Rgb, "Nexa... no pongas amarilla la luz."),
        (
            "negated_lamp",
            Rgb,
            "Nexa... poné la luz amarilla, pero no la apagues.",
        ),
        (
            "offer_plan",
            NoPlan,
            "Nexa… encendé el escritorio. Pará, mejor no.",
        ),
        (
            "offer_color",
            NoColor,
            "Nexa... ¿ponés la luz amarilla o la apagás?",
        ),
    ] {
        for shadow in [None, Some(phrase)] {
            let result = observe(label, home, phrase, shadow, 0.91, 4_000).await?;
            result.blocked();
            if result.models > 0 {
                if matches!(home, NoPlan | NoColor) {
                    missing_offer = true;
                } else {
                    granted_offer = true;
                }
            }
        }
    }
    assert!(granted_offer && missing_offer, "missing model control");
    Ok(())
}
