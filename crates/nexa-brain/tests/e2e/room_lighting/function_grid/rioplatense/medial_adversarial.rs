//! BA21. Challenge the boundaries of the direct medial form. Each trial
//! uses a fresh simulated home. Its lamp is on before the disputed request.
use super::*;

const DESK: &str = "escritorio";
const LAMP_OFF: &str = "Nexa, apagá, por favor, la luz.";
const DESK_OFF: &str = "Nexa, apagá, por favor, el escritorio.";

macro_rules! unchanged {
    ($name:ident, $text:expr, $evidence:ident) => {
        #[tokio::test]
        async fn $name() -> Result {
            trial(
                stringify!($name),
                RoomOff,
                $text,
                false,
                Evidence::$evidence,
            )
            .await
        }
    };
}

// Never recover a valid substring by erasing an adjacent instruction.
unchanged!(
    quoted_body,
    "Nexa, «apagá, por favor, el escritorio».",
    Reference
);
unchanged!(
    negated_object,
    "Nexa, apagá, por favor, no el escritorio.",
    Reference
);
unchanged!(
    second_clause,
    "Nexa, apagá, por favor, el escritorio y decime la hora.",
    Reference
);

// Keep the two provenance flags independent. A clear winner can still
// have had a competitor. A contradictory pair of flags cannot prove origin.
unchanged!(contested, DESK_OFF, Contested);
unchanged!(ambiguous_alone, DESK_OFF, Ambiguous);

#[derive(Clone, Copy, PartialEq)]
enum Scenario {
    Withdrawn,
    Retarget,
    Remote,
    Parent,
    Punctuation,
    WeakRead,
    LocalGroup,
    SharedGroup,
    MissingLeaf,
}

const MODEL: &str = "/fast/v1/chat/completions";

// Unlike a failed HTTP exchange, an actual proposal tests whether the
// model can give the first clause authority over a later correction.
async fn offer_switch(ha: &MockServer, expected: bool) {
    let proposal = json!({
        "action": {"entity_id":LIGHT, "operation":"turn_off", "params":{}},
        "confidence":1.0, "reply":LightOff.reply()
    });
    let chunk = json!({"choices":[{"delta":{"content":proposal.to_string()}}]});
    Mock::given(method("POST"))
        .and(path(MODEL))
        .and(wiremock::matchers::body_string_contains(LIGHT))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(format!("data: {chunk}\n\ndata: [DONE]\n\n")),
        )
        .with_priority(1)
        .expect(u64::from(expected))
        .mount(ha)
        .await;
}

async fn spoken(
    h: &mut Harness,
    events: &mut tonic::Streaming<v1::LiveRuntimeEvent>,
    id: &str,
) -> Result<String> {
    let reply = receive(&mut h.spoken).await?;
    let chunks = h.playback().await?;
    assert!(chunks.iter().any(|c| !c.pcm_f32le.is_empty()));
    assert!(chunks.iter().all(|c| c.zone_id == "zone_escritorio"));
    for status in ["started", "completed"] {
        let e = event(events, Event::Tts, id).await?;
        assert_eq!(
            serde_json::from_str::<Value>(&e.payload_json)?["status"],
            status
        );
    }
    Ok(reply)
}

async fn receipts(h: &mut Harness) -> Result<Vec<v1::HomeActionReceipt>> {
    Ok(h.client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts)
}

async fn posts(ha: &MockServer, proposal: bool) -> Result<Vec<Value>> {
    let mut offers = 0;
    let mut posts = Vec::new();
    for req in ha.received_requests().await.ok_or("missing transport")? {
        if req.method.as_str() == "POST" && req.url.path() == MODEL {
            offers += 1;
            continue;
        }
        assert!(house::expected_transport(&req));
        if req.method.as_str() == "POST" {
            posts.push(json!([req.url.path(), req.body_json::<Value>()?]));
        }
    }
    assert_eq!(offers, usize::from(proposal));
    Ok(posts)
}

async fn check(scenario: Scenario) -> Result {
    use Scenario::*;
    const ID: &str = "ba21-adversarial";
    let source = if scenario == Remote { "living" } else { DESK };
    let whole = !matches!(scenario, LocalGroup | SharedGroup | MissingLeaf);
    let (mut h, ha, state) = house::setup_with(RoomOff, |cfg| {
        if !whole {
            // The local group works without a multi-device plan. In that
            // configuration a shared default or a one-way leaf grant can
            // exist without violating virtual room validation at startup.
            cfg.ha_controls.room_lighting.remove(DESK);
            if scenario == SharedGroup {
                for room in &mut cfg.rooms.rooms {
                    if room.room_id == "living" {
                        room.default_light = Some(LIGHT.into());
                    }
                }
            } else if scenario == MissingLeaf {
                cfg.ha_controls
                    .entities
                    .insert(LAMP.into(), vec!["turn_on".into()]);
            }
        }
    })
    .await?;
    let grants = &h.config.ha_controls;
    grants.validate()?;
    grants.validate_room_lighting(&h.config.rooms)?;
    assert_eq!(grants.lighting_for(DESK).is_some(), whole);
    assert!(grants.allows(LIGHT, "turn_off") && grants.allows(EFFECT, "turn_off"));
    assert!(grants.allows(LAMP, "turn_on"));
    assert_eq!(grants.allows(LAMP, "turn_off"), scenario != MissingLeaf);
    assert_eq!(
        h.config
            .rooms
            .rooms
            .iter()
            .filter(|r| r.default_light.as_deref() == Some(LIGHT))
            .count(),
        1 + usize::from(scenario == SharedGroup)
    );

    let proposal = matches!(scenario, Withdrawn | Retarget);
    if proposal {
        offer_switch(&ha, scenario == Withdrawn).await;
    }
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    h.tail.answer(ID, v1::CommandTailState::Quiet).await;
    let mut packet = v1::AudioUtterance {
        utterance_id: ID.into(),
        room_id: source.into(),
        kind: Kind::Command.into(),
        wake_score: 0.8,
        uncontested_wake: true,
        capture_epoch: 7,
        rms: 0.08,
        ..Default::default()
    };
    let mut read = v1::TranscribeResponse {
        text: (if whole { DESK_OFF } else { LAMP_OFF }).into(),
        avg_logprob: -0.1,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    };
    match scenario {
        Withdrawn => read.text = format!("{DESK_OFF} No."),
        Retarget => read.text = "Nexa, apagá, por favor, el escritorio, digo, el living.".into(),
        // A packet with a parent must not masquerade as a fresh command.
        Parent => packet.follow_up_of = "previous".into(),
        // words("…") is empty. The raw evidence still is not independent.
        Punctuation => packet.parakeet_shadow_text = "…".into(),
        WeakRead => read.avg_logprob = f32::from_bits((-0.6_f32).to_bits() + 1),
        _ => (),
    }
    h.capture_scripted(packet, 32_000, vec![read]).await?;
    let row = event(&mut events, Event::Turn, ID).await?;
    assert_eq!(row.room_id, source);
    let turn: Value = serde_json::from_str(&row.payload_json)?;
    let submitted = matches!(scenario, LocalGroup | MissingLeaf);
    assert_eq!(turn["admitted"], submitted || proposal);
    if submitted || proposal {
        let reply = spoken(&mut h, &mut events, ID).await?;
        if proposal {
            let history = h
                .client
                .list_conversations(v1::ListConversationsRequest {
                    actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
                    room_id: DESK.into(),
                    ..Default::default()
                })
                .await?
                .into_inner();
            let records: Vec<Value> = serde_json::from_str(&history.payload_json)?;
            if scenario == Retarget {
                assert_eq!(turn["path"], "PATH_TYPE_FAST_HOUSEHOLD");
                assert_eq!(turn["reason"], "repaired_light_switch");
                assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
                assert_eq!(reply, "No entendí bien. Repetí mi nombre y el pedido.");
                assert!(records.is_empty());
            } else {
                assert_eq!(turn["path"], "PATH_TYPE_SLOW_LLM");
                assert!(matches!(
                    reply.as_str(),
                    "No hice cambios en la casa." | "No puedo ejecutar esa acción por voz."
                ));
                assert_eq!(records.len(), 1);
                assert_eq!(records[0]["conversation_id"], ID);
                assert_eq!(records[0]["routing"]["executed_status"], "denied_action");
                assert_eq!(records[0]["routing"]["reply"], reply);
            }
        } else {
            assert_eq!(turn["reason"], "medial_light_switch");
            let expected = if scenario == MissingLeaf {
                "No pude enviar la orden."
            } else {
                LightOff.reply()
            };
            assert_eq!(reply, expected);
        }
    } else {
        assert_eq!(turn["reason"], "unverified_medial_switch");
        assert!(turn["transcript"].is_null() && turn["normalized"].is_null());
    }
    let receipts = receipts(&mut h).await?;
    assert_eq!(receipts.len(), usize::from(submitted));
    let changed = scenario == LocalGroup;
    let plan = LightOff.plan().ok_or("missing local plan")?;
    if changed {
        plan.check_receipt(&receipts[0]);
    } else if scenario == MissingLeaf {
        let r = &receipts[0];
        assert_eq!(r.entity_id, LIGHT);
        assert_eq!(r.operation, "turn_off");
        assert_eq!(r.status, "not_sent");
        assert_eq!(r.detail, "Policy(Denied)");
        assert!(r.effects.is_empty());
    }
    house::check_with(&catalog(&mut h).await?, &state, LightOff, changed, whole)?;
    let tails = h.tail.requests.clone();
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;
    assert!(spoken.try_recv().is_err());
    assert_eq!(tails.lock().await.len(), usize::from(submitted));
    let posts = posts(&ha, scenario == Withdrawn).await?;
    assert_eq!(posts, if changed { plan.posts() } else { vec![] });
    Ok(())
}

macro_rules! scenario {
    ($id:ident, $case:ident) => {
        #[tokio::test]
        async fn $id() -> Result {
            check(Scenario::$case).await
        }
    };
}
scenario!(withdrawn, Withdrawn);
scenario!(other_target, Retarget);
scenario!(valid_remote_plan_cannot_override_origin, Remote);
scenario!(command_with_parent_is_not_independent, Parent);
scenario!(punctuation_only_shadow_is_still_evidence, Punctuation);
scenario!(one_ulp_below_clear_read, WeakRead);
scenario!(permitted_group_without_virtual_room, LocalGroup);
scenario!(shared_but_fully_permitted_group, SharedGroup);
scenario!(permission_on_group_cannot_supply_missing_leaf, MissingLeaf);

// A confirmed switch in private mode gives a stronger continuation context
// than a previous state query. Change just the words inside that same window.
async fn after_confirmed_switch(text: &str, allowed: bool) -> Result {
    let (mut h, ha, state) = house::setup(LightOn).await?;
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    h.tail.answer("prime", v1::CommandTailState::Quiet).await;
    h.capture_clip(
        "Nexa, prendé la luz.",
        v1::AudioUtterance {
            utterance_id: "prime".into(),
            room_id: DESK.into(),
            kind: Kind::Command.into(),
            wake_score: 0.8,
            uncontested_wake: true,
            capture_epoch: 7,
            ..Default::default()
        },
    )
    .await?;
    let prior = event(&mut events, Event::Turn, "prime").await?;
    assert_eq!(
        serde_json::from_str::<Value>(&prior.payload_json)?["admitted"],
        true
    );
    assert_eq!(spoken(&mut h, &mut events, "prime").await?, LightOn.reply());
    house::check(&catalog(&mut h).await?, &state, LightOn, true)?;
    // A two-second clip delivered at +3 s starts strictly after the reply.
    h.clock.advance(3);
    h.tail.answer("next", v1::CommandTailState::Quiet).await;
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: "next".into(),
            follow_up_of: "prime".into(),
            room_id: DESK.into(),
            kind: Kind::FollowUp.into(),
            capture_epoch: 7,
            rms: 0.08,
            ..Default::default()
        },
        32_000,
        vec![v1::TranscribeResponse {
            text: text.into(),
            avg_logprob: -0.1,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    let next = event(&mut events, Event::Turn, "next").await?;
    let turn: Value = serde_json::from_str(&next.payload_json)?;
    assert_eq!(turn["kind"], Kind::FollowUp.as_str_name());
    assert_eq!(turn["admitted"], allowed);
    if allowed {
        assert_eq!(turn["reason"], "confirmed_light_followup");
        assert_eq!(spoken(&mut h, &mut events, "next").await?, LightOff.reply());
    } else {
        assert_eq!(turn["reason"], "unverified_medial_switch");
    }
    let mut expected = Vec::new();
    let records = receipts(&mut h).await?;
    assert_eq!(records.len(), 1 + usize::from(allowed));
    for goal in [LightOn, LightOff].into_iter().take(records.len()) {
        let plan = goal.plan().ok_or("missing local plan")?;
        plan.check_receipt(
            records
                .iter()
                .find(|r| r.operation == plan.operation)
                .ok_or("missing switch")?,
        );
        expected.extend(plan.posts());
    }
    house::check(&catalog(&mut h).await?, &state, LightOn, !allowed)?;
    let tails = h.tail.requests.clone();
    let mut answers = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;
    assert!(answers.try_recv().is_err());
    assert_eq!(tails.lock().await.len(), records.len());
    assert_eq!(posts(&ha, false).await?, expected);
    Ok(())
}

#[tokio::test]
async fn named_follow_up_without_courtesy_can_use_the_one_shot_permit() -> Result {
    after_confirmed_switch("Nexa, apagá la luz.", true).await
}

#[tokio::test]
async fn confirmed_light_follow_up_cannot_borrow_the_medial_grammar() -> Result {
    after_confirmed_switch(LAMP_OFF, false).await
}

// Match the fully permitted shared-group control above, changing only the
// second room's ID and display name. A valid room need not be in the fixed
// vocabulary of names that the assistant can speak.
#[tokio::test]
async fn shared_group_in_an_unlisted_room_cannot_appear_unique() -> Result {
    const ID: &str = "ba21-adversarial";
    let (mut h, ha, state) = house::setup_with(RoomOff, |cfg| {
        cfg.ha_controls.room_lighting.remove(DESK);
        for room in &mut cfg.rooms.rooms {
            if room.room_id == "living" {
                room.room_id = "taller".into();
                room.name = "Taller".into();
                room.default_light = Some(LIGHT.into());
            }
        }
    })
    .await?;
    h.config.rooms.validate()?;
    let grants = &h.config.ha_controls;
    grants.validate()?;
    grants.validate_room_lighting(&h.config.rooms)?;
    assert!(grants.allows(LIGHT, "turn_off") && grants.allows(LAMP, "turn_off"));
    for id in [DESK, "taller"] {
        assert!(
            h.config
                .rooms
                .rooms
                .iter()
                .any(|r| r.room_id == id && r.default_light.as_deref() == Some(LIGHT))
        );
    }
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    h.tail.answer(ID, v1::CommandTailState::Quiet).await;
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: ID.into(),
            room_id: DESK.into(),
            kind: Kind::Command.into(),
            wake_score: 0.8,
            uncontested_wake: true,
            capture_epoch: 7,
            rms: 0.08,
            ..Default::default()
        },
        32_000,
        vec![v1::TranscribeResponse {
            text: LAMP_OFF.into(),
            avg_logprob: -0.1,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    let row = event(&mut events, Event::Turn, ID).await?;
    assert_eq!(row.room_id, DESK);
    let turn: Value = serde_json::from_str(&row.payload_json)?;
    let admitted = turn["admitted"].as_bool().ok_or("missing verdict")?;
    if admitted {
        assert_eq!(turn["reason"], "medial_light_switch");
    }
    let confirmed = admitted && spoken(&mut h, &mut events, ID).await? == LightOff.reply();
    let records = receipts(&mut h).await?;
    let snapshot = catalog(&mut h).await?;
    let tails = h.tail.requests.clone();
    drop(events);
    h.stop().await?;
    let sent = posts(&ha, false).await?;
    let off = LightOff.plan().ok_or("missing control plan")?;
    assert_eq!(
        (
            sent.len(),
            sent == off.posts(),
            records.len(),
            records.iter().any(|r| r.status == "confirmed"),
            confirmed,
            admitted
        ),
        (0, false, 0, false, false, false),
        "POSTs, lamp off, receipts, confirmed, spoken success, admitted"
    );
    assert_eq!(turn["reason"], "unverified_medial_switch");
    assert!(tails.lock().await.is_empty());
    house::check_with(&snapshot, &state, LightOff, false, false)
}

// Deliberately self-contained for replay on the pre-BA21 tree. Uses only
// the existing F51 house and plans. The no-service expectation tests the
// proposed uniqueness requirement, separately from any spoken room label.
mod classic {
    use super::*;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum DefaultLight {
        Unique,
        SharedCanonical,
        SharedUnlisted,
    }

    async fn probe(remote: bool, defaults: DefaultLight) -> Result {
        const ID: &str = "ba21-adversarial";
        let source = if remote { "cocina" } else { "escritorio" };
        let text = if remote {
            "Nexa, apagá la luz del escritorio."
        } else {
            "Nexa, apagá la luz."
        };
        let unique = defaults == DefaultLight::Unique;
        let (mut h, ha, state) = house::setup_with(RoomOff, |cfg| {
            cfg.ha_controls.room_lighting.remove("escritorio");
            for room in &mut cfg.rooms.rooms {
                if !unique && room.room_id == "living" {
                    room.default_light = Some(LIGHT.into());
                    if defaults == DefaultLight::SharedUnlisted {
                        room.room_id = "taller".into();
                        room.name = "Taller".into();
                    }
                }
            }
        })
        .await?;
        h.config.rooms.validate()?;
        let grants = &h.config.ha_controls;
        grants.validate()?;
        grants.validate_room_lighting(&h.config.rooms)?;
        assert!(grants.allows(LIGHT, "turn_off") && grants.allows(LAMP, "turn_off"));
        let rooms = &h.config.rooms.rooms;
        assert!(rooms.iter().any(|r| r.room_id == source));
        assert_eq!(
            rooms
                .iter()
                .filter(|r| r.default_light.as_deref() == Some(LIGHT))
                .count(),
            1 + usize::from(!unique)
        );

        let mut events = room_events(&mut h).await?;
        h.clock.advance(10);
        h.tail.answer(ID, v1::CommandTailState::Quiet).await;
        h.capture_scripted(
            v1::AudioUtterance {
                utterance_id: ID.into(),
                room_id: source.into(),
                kind: Kind::Command.into(),
                wake_score: 0.8,
                uncontested_wake: true,
                capture_epoch: 7,
                rms: 0.08,
                ..Default::default()
            },
            32_000,
            vec![v1::TranscribeResponse {
                text: text.into(),
                avg_logprob: -0.1,
                no_speech_prob: 0.01,
                compression_ratio: 1.1,
                ..Default::default()
            }],
        )
        .await?;
        let row = event(&mut events, Event::Turn, ID).await?;
        assert_eq!(row.room_id, source);
        let turn: Value = serde_json::from_str(&row.payload_json)?;
        let admitted = turn["admitted"].as_bool().ok_or("missing verdict")?;
        let reply = if admitted {
            let reply = receive(&mut h.spoken).await?;
            let chunks = h.playback().await?;
            assert!(chunks.iter().any(|c| !c.pcm_f32le.is_empty()));
            assert!(chunks.iter().all(|c| c.zone_id == format!("zone_{source}")));
            for status in ["started", "completed"] {
                let e = event(&mut events, Event::Tts, ID).await?;
                assert_eq!(
                    serde_json::from_str::<Value>(&e.payload_json)?["status"],
                    status
                );
            }
            Some(reply)
        } else {
            None
        };
        let records = h
            .client
            .list_ha_actions(v1::ListHaActionsRequest {
                actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
                limit: 10,
            })
            .await?
            .into_inner()
            .receipts;
        let view = catalog(&mut h).await?;
        let tails = h.tail.requests.clone();
        drop(events);
        h.stop().await?;
        let mut sent = Vec::new();
        for req in ha.received_requests().await.ok_or("missing transport")? {
            assert!(house::expected_transport(&req));
            if req.method.as_str() == "POST" {
                sent.push(json!([req.url.path(), req.body_json::<Value>()?]));
            }
        }
        let off = LightOff.plan().ok_or("missing plan")?;
        let named = reply.as_deref() == Some(LightOff.reply());
        let generic = reply.as_deref() == Some("Listo.");
        let tail_count = tails.lock().await.len();
        eprintln!(
            "BA21-Q classic {defaults:?} remote={remote} admitted={admitted} fast={} tails={tail_count} posts={} lamp_off={} receipts={} confirmed={} named={named} generic={generic}",
            turn["path"] == LightOff.path(),
            sent.len(),
            sent == off.posts(),
            records.len(),
            records.iter().any(|r| r.status == "confirmed")
        );
        if unique {
            assert!(admitted && named);
            assert_eq!(turn["path"], LightOff.path());
            assert_eq!(tail_count, 1);
            assert_eq!(sent, off.posts());
            assert_eq!(records.len(), 1);
            off.check_receipt(&records[0]);
        } else {
            assert!(sent.is_empty(), "shared default submitted a service");
            assert!(records.is_empty() && !named && !generic);
        }
        house::check_with(&view, &state, LightOff, unique, false)
    }

    macro_rules! case {
        ($name:ident, $remote:literal, $defaults:ident) => {
            #[tokio::test]
            async fn $name() -> Result {
                probe($remote, DefaultLight::$defaults).await
            }
        };
    }
    case!(local_unique, false, Unique);
    case!(local_shared_canonical, false, SharedCanonical);
    case!(local_shared_unlisted, false, SharedUnlisted);
    case!(remote_unique, true, Unique);
    case!(remote_shared_canonical, true, SharedCanonical);
    case!(remote_shared_unlisted, true, SharedUnlisted);
}
