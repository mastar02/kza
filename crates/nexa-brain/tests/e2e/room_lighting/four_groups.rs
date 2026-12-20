//! HF91-S/R. One scripted primary and a fresh four-group house per test.
//! Run `cargo test --locked --offline -p nexa-brain --test e2e room_lighting::four_groups::`.
//! Each row checks the decision, spoken answer and zone, exact service arguments,
//! ordered leaf observations, receipt, device state and catalog. The five
//! queries and three non-orders must cause no writes. Repeat the original remote
//! OFF on the same wire. In a mixed room the full plan confirms both targets
//! even though one already matches. Wake, recognition, hardware and multi-member
//! faults are outside this grid.
#[path = "four_groups/house.rs"]
mod house;

use super::*;
use Goal::*;
use nexa_household::Clock;

const ID: &str = "hf91";
const KITCHEN: usize = 0;
const DESK: usize = 2;

struct Room {
    key: &'static str,
    location: &'static str,
    group: &'static str,
    leaf: &'static str,
}

const ROOMS: [Room; 4] = [
    Room {
        key: "cocina",
        location: "la cocina",
        group: "light.grupo_cocina",
        leaf: "light.fixture_cocina",
    },
    Room {
        key: "hall",
        location: "el hall",
        group: "light.grupo_hall",
        leaf: "light.fixture_hall",
    },
    Room {
        key: "escritorio",
        location: "el escritorio",
        group: LIGHT,
        leaf: LAMP,
    },
    Room {
        key: "living",
        location: "el living",
        group: "light.grupo_living",
        leaf: "light.fixture_living",
    },
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Initial {
    Standard,
    LampOnly,
    CosmosOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Goal {
    On,
    Off,
    Yellow,
    Dim,
    State,
    RoomOn,
    RoomOff,
    Payment,
    Quote,
    Negation,
}

impl Goal {
    fn reply(self, room: &Room) -> Option<String> {
        let place = room.location;
        Some(match self {
            On => format!("Luz encendida en {place}."),
            Off => format!("Luz apagada en {place}."),
            Yellow => format!("En {place}, la luz está amarilla."),
            Dim => format!("En {place}, la luz está al 40 por ciento."),
            State => "La luz está encendida al 40 por ciento.".into(),
            RoomOn => "Luces encendidas y Cosmos activado en el escritorio.".into(),
            RoomOff => "Cosmos detenido y luces apagadas en el escritorio.".into(),
            Payment => "No entendí bien. Repetí mi nombre y el pedido.".into(),
            Negation => "No hice cambios en la casa.".into(),
            Quote => return None,
        })
    }

    fn plan(self, room: &Room) -> Option<(&'static str, &'static str, Vec<&'static str>)> {
        Some(match self {
            On => (room.group, "turn_on", vec![room.leaf]),
            Off => (room.group, "turn_off", vec![room.leaf]),
            Yellow => (room.group, "rgb_color", vec![room.leaf]),
            Dim => (room.group, "brightness", vec![room.leaf]),
            RoomOn => (ROOM, "turn_on", vec![LAMP, EFFECT]),
            RoomOff => (ROOM, "turn_off", vec![EFFECT, LAMP]),
            State | Payment | Quote | Negation => return None,
        })
    }
}

fn check_actions(
    goal: Goal,
    target: &Room,
    receipts: &[v1::HomeActionReceipt],
    calls: &[wiremock::Request],
) -> Result {
    // Both model URLs use the same loopback server. No other POST is allowed.
    assert!(calls.iter().all(|r| r.url.query().is_none()
        && match r.method.as_str() {
            "POST" => matches!(
                r.url.path(),
                "/api/services/light/turn_on"
                    | "/api/services/light/turn_off"
                    | "/api/services/switch/turn_on"
                    | "/api/services/switch/turn_off"
            ),
            "GET" =>
                matches!(
                    r.url.path(),
                    "/api/config" | "/api/states" | "/api/websocket"
                ) || r.url.path().starts_with("/api/states/"),
            _ => false,
        }));
    let posts: Vec<_> = calls
        .iter()
        .enumerate()
        .filter_map(|(i, r)| (r.method.as_str() == "POST").then_some(i))
        .collect();
    let Some((root, op, leaves)) = goal.plan(target) else {
        assert!(receipts.is_empty() && posts.is_empty());
        if goal == State {
            // home_state_reply can use the fresh bulk snapshot. Do not invent
            // a point read. Any such GET must address the queried group.
            assert!(calls.iter().any(|r| r.url.path() == "/api/states"));
            for id in calls
                .iter()
                .filter_map(|r| r.url.path().strip_prefix("/api/states/"))
            {
                assert_eq!(id, target.group);
            }
        }
        return Ok(());
    };
    assert_eq!(receipts.len(), 1);
    let receipt = &receipts[0];
    assert_eq!(receipt.entity_id, root);
    assert_eq!(receipt.operation, op);
    assert_eq!(receipt.status, "confirmed");
    assert_eq!(receipt.effects.len(), leaves.len());
    assert_eq!(posts.len(), leaves.len());
    for (j, leaf) in leaves.into_iter().enumerate() {
        let effect = &receipt.effects[j];
        assert_eq!(effect.entity_id, leaf);
        assert_eq!(effect.operation, op);
        assert_eq!(effect.status, "confirmed");
        assert!(effect.detail.is_empty());
        let domain = if leaf == EFFECT { "switch" } else { "light" };
        let service = if op == "turn_off" {
            "turn_off"
        } else {
            "turn_on"
        };
        let req = &calls[posts[j]];
        assert_eq!(req.url.path(), format!("/api/services/{domain}/{service}"));
        let body = match goal {
            Yellow => json!({"entity_id":leaf,"rgb_color":[255,255,0]}),
            Dim => json!({"entity_id":leaf,"brightness_pct":40}),
            _ => json!({"entity_id":leaf}),
        };
        assert_eq!(req.body_json::<Value>()?, body);
        // No WS updates. Observe the prerequisite before the dependent service.
        let end = posts.get(j + 1).copied().unwrap_or(calls.len());
        let path = format!("/api/states/{leaf}");
        assert!(
            calls[posts[j] + 1..end]
                .iter()
                .any(|r| r.method.as_str() == "GET"
                    && (r.url.path() == path || r.url.path() == "/api/states")),
            "missing observation of {leaf}"
        );
    }
    Ok(())
}

async fn replay(h: &mut Harness, clip: v1::AudioUtterance) -> Result {
    let before = h.client.get_health(v1::Empty {}).await?.into_inner();
    assert!(
        before
            .detail
            .split("; ")
            .any(|f| f == "duplicate_captures=0")
    );
    h.capture.send(Ok(clip)).await?;
    tokio::time::timeout(Duration::from_secs(4), async {
        loop {
            let health = h.client.get_health(v1::Empty {}).await?.into_inner();
            if health
                .detail
                .split("; ")
                .any(|f| f == "duplicate_captures=1")
            {
                return Ok::<_, tonic::Status>(());
            }
            tokio::task::yield_now().await;
        }
    })
    .await??;
    Ok(())
}

async fn check(source: usize, dest: usize, goal: Goal, text: &str, initial: Initial) -> Result {
    let room = &ROOMS[source];
    let target = &ROOMS[dest];
    let before = house::House::initial(goal, dest, initial);
    let (mut h, ha, state) = house::open(before).await?;
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    h.tail.answer(ID, v1::CommandTailState::Quiet).await;
    let now = u64::try_from(h.clock.now())?;
    let clip = v1::AudioUtterance {
        utterance_id: ID.into(),
        room_id: room.key.into(),
        kind: Kind::Command.into(),
        wake_score: 0.8,
        rms: 0.08,
        uncontested_wake: true,
        capture_epoch: 7,
        sample_rate: 16000,
        pcm_f32le: vec![0; 32_000 * 4],
        captured_at_unix_ms: now,
        audio_start_bound_unix_ms: now - 2_000,
        ..Default::default()
    };
    let replay_off = goal == RoomOff && initial == Initial::Standard;
    let repeat = replay_off.then(|| clip.clone());
    h.capture_synthetic_wire(
        clip,
        vec![v1::TranscribeResponse {
            text: text.into(),
            avg_logprob: -0.1,
            no_speech_prob: 0.01,
            compression_ratio: 1.1,
            ..Default::default()
        }],
    )
    .await?;
    let ev = event(&mut events, Event::Turn, ID).await?;
    assert_eq!(ev.room_id, room.key);
    let turn: Value = serde_json::from_str(&ev.payload_json)?;
    let admitted = turn["admitted"].as_bool().ok_or("missing admission")?;
    // Payment admits only a clarification. It must ask for a repeat,
    // with no service call, receipt or change to the lit lamps.
    assert_eq!(admitted, !matches!(goal, Quote | Negation));
    if admitted {
        assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
    }
    match goal {
        State => assert_eq!(turn["reason"], "local_home_state_query"),
        Payment => assert_eq!(turn["reason"], "weak_named_fragment"),
        Quote => assert_eq!(turn["reason"], "unverified_wake"),
        Negation => assert_eq!(turn["reason"], "non_immediate:negation"),
        _ => (),
    }
    if let Some(reply) = goal.reply(target) {
        assert_eq!(receive(&mut h.spoken).await?, reply);
        let frames = h.playback().await?;
        assert!(
            !frames.is_empty()
                && frames
                    .iter()
                    .all(|f| f.zone_id == format!("zone_{}", room.key))
        );
        for status in ["started", "completed"] {
            let ev = event(&mut events, Event::Tts, ID).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&ev.payload_json)?["status"],
                status
            );
        }
    }
    if let Some(duplicate) = repeat {
        replay(&mut h, duplicate).await?;
    }
    let receipts = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner()
        .receipts;
    let snapshot = catalog(&mut h).await?;
    let tails = h.tail.requests.clone();
    let mut modes = std::mem::replace(&mut h.modes, tokio::sync::mpsc::unbounded_channel().1);
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, tokio::sync::mpsc::unbounded_channel().1);
    let mut queries = std::mem::replace(&mut h.queries, tokio::sync::mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;
    let reads: Vec<_> = std::iter::from_fn(|| modes.try_recv().ok()).collect();
    assert_eq!(reads, [SttMode::Command]);
    assert!(played.try_recv().is_err() && spoken.try_recv().is_err());
    assert!(queries.try_recv().is_err());
    let tails = std::mem::take(&mut *tails.lock().await);
    assert_eq!(
        tails.len(),
        usize::from(!matches!(goal, State | Quote | Negation))
    );
    assert!(
        tails
            .iter()
            .all(|r| r.utterance_id == ID && r.room_id == room.key && r.capture_epoch == 7)
    );
    let calls = ha.received_requests().await.ok_or("missing mock traffic")?;
    check_actions(goal, target, &receipts, &calls)?;
    let expected = before.expected(goal, dest);
    assert_eq!(*state.lock().map_err(|_| "poisoned house")?, expected);
    expected.check(&snapshot)?;
    let mut summary = json!({
        "source": room.key, "destination": goal.plan(target).is_some().then_some(target.key),
        "case": format!("{goal:?}"), "admitted":admitted,
        "path":turn["path"], "reason":turn["reason"],
        "reads":reads.len(),"tails":tails.len(),"duplicate":replay_off,
        "posts":calls.iter().filter(|r|r.method.as_str()=="POST").count(),
        "receipts":receipts.len(),
        "effects":receipts.iter().flat_map(|r|r.effects.iter().map(|e|
            if e.entity_id==EFFECT {"cosmos"} else {"member"})).collect::<Vec<_>>(),
    });
    if initial != Initial::Standard {
        summary["initial"] = json!(format!("{initial:?}"));
    }
    if goal == State && source != dest {
        summary["queried_group"] = json!(target.key);
        summary["point_gets"] = json!(
            calls
                .iter()
                .filter(|r| r.url.path().strip_prefix("/api/states/") == Some(target.group))
                .count()
        );
    }
    eprintln!("HF91 {summary}");
    Ok(())
}

macro_rules! row {
    ($id:ident, $source:expr, $dest:expr, $goal:ident, $text:literal) => {
        row!($id, $source, $dest, $goal, $text, Standard);
    };
    ($id:ident, $source:expr, $dest:expr, $goal:ident, $text:literal, $initial:ident) => {
        #[tokio::test]
        async fn $id() -> Result {
            check($source, $dest, $goal, $text, Initial::$initial).await
        }
    };
}

macro_rules! local {
    ($module:ident,$i:expr) => {
        mod $module {
            use super::*;
            row!(on, $i, $i, On, "Nexa, prendé la luz.");
            row!(off, $i, $i, Off, "Nexa, apagá la luz.");
            row!(yellow, $i, $i, Yellow, "Nexa, poné la luz amarilla.");
            row!(
                forty_percent,
                $i,
                $i,
                Dim,
                "Nexa, poné la luz al 40 por ciento."
            );
            row!(state, $i, $i, State, "Nexa, ¿cómo está la luz?");
        }
    };
}
local!(cocina, KITCHEN);
local!(hall, 1);
local!(escritorio, DESK);
local!(living, 3);

row!(
    remote_light_on,
    KITCHEN,
    DESK,
    On,
    "Nexa, prendé la luz del escritorio."
);
row!(
    remote_light_off,
    KITCHEN,
    DESK,
    Off,
    "Nexa, apagá la luz del escritorio."
);
row!(
    remote_room_on,
    KITCHEN,
    DESK,
    RoomOn,
    "Nexa, prendé el escritorio."
);
row!(
    remote_room_off_and_duplicate,
    KITCHEN,
    DESK,
    RoomOff,
    "Nexa, apagá el escritorio."
);
row!(payment, DESK, DESK, Payment, "Nexa, pagá la luz.");
row!(quote, DESK, DESK, Quote, "Nexa, «apagá la luz».");
row!(negation, DESK, DESK, Negation, "Nexa, no apagues la luz.");

row!(
    remote_light_state,
    KITCHEN,
    DESK,
    State,
    "Nexa, ¿cómo está la luz del escritorio?"
);
row!(
    remote_room_on_from_lamp_only,
    KITCHEN,
    DESK,
    RoomOn,
    "Nexa, prendé el escritorio.",
    LampOnly
);
row!(
    remote_room_on_from_cosmos_only,
    KITCHEN,
    DESK,
    RoomOn,
    "Nexa, prendé el escritorio.",
    CosmosOnly
);
row!(
    remote_room_off_from_lamp_only,
    KITCHEN,
    DESK,
    RoomOff,
    "Nexa, apagá el escritorio.",
    LampOnly
);
row!(
    remote_room_off_from_cosmos_only,
    KITCHEN,
    DESK,
    RoomOff,
    "Nexa, apagá el escritorio.",
    CosmosOnly
);
