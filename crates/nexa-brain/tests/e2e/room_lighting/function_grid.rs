//! F51. One isolated primary capture per phrase, after synthetic consent.
//! Tests the path from recognition to playback, not acoustic detection.
//! No panel command, priming utterance or cross-case follow-up can help.
#[path = "function_grid/house.rs"]
mod house;

use super::*;
use Goal::*;
use house::{AIR, LIVING, SCENE, SECOND};

const ID: &str = "f51";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Goal {
    LightOn,
    LightOff,
    RoomOn,
    RoomOff,
    Yellow,
    Dim,
    State,
    Time,
    Weather,
    AskMode,
    AskScene,
    // Controls keep a denied grant, missing capability or HTTP success
    // alone from being mistaken for a correct outcome.
    Cool,
    Reading,
    Unobserved,
    RejectSecond,
    RejectStop,
    UnobservedSecond,
    UnobservedStop,
}

// Keep the original 12 and their variants independently runnable, including
// after a failed case. All labels are test names, never input to the router.
macro_rules! row {
    ($id:ident, $goal:ident, $literal:literal, $variant:literal) => {
        mod $id {
            use super::*;

            #[tokio::test]
            async fn literal() -> Result {
                check(concat!(stringify!($id), ".literal"), $goal, $literal).await
            }

            #[tokio::test]
            async fn variant() -> Result {
                check(concat!(stringify!($id), ".variant"), $goal, $variant).await
            }
        }
    };
}

row!(
    f01,
    LightOn,
    "Nexa, prendé la luz.",
    "Nexa, prendeme la luz, por favor."
);
row!(
    f02,
    LightOff,
    "Nexa, apagá la luz.",
    "Nexa, apagame la luz, porfa."
);
row!(
    f03,
    RoomOn,
    "Nexa, prendé el escritorio.",
    "Nexa, prendeme el escritorio, porfa."
);
row!(
    f04,
    RoomOff,
    "Nexa, apagá el escritorio.",
    "Nexa, apagame el escritorio, por favor."
);
row!(
    f05,
    RoomOn,
    "Nexa, encendé el escritorio.",
    "Nexa, encendeme el escritorio."
);
row!(
    f06,
    Yellow,
    "Nexa, poné la luz amarilla.",
    "Nexa, poneme amarilla la luz."
);
row!(
    f07,
    Dim,
    "Nexa, poné la luz al 40 por ciento.",
    "Nexa, poné la luz al cuarenta por ciento."
);
row!(
    f08,
    State,
    "Nexa, ¿cómo está la luz del escritorio?",
    "Nexa, ¿está prendida la luz del escritorio?"
);
row!(f09, Time, "Nexa, ¿qué hora es?", "Nexa, decime la hora.");
row!(
    f10,
    Weather,
    "Nexa, ¿qué temperatura hace?",
    "Nexa, ¿cuántos grados hace?"
);
row!(
    f11,
    AskMode,
    "Nexa, prendé el aire.",
    "Nexa, encendé el aire."
);
row!(
    f12,
    AskScene,
    "Nexa, activá una escena.",
    "Nexa, activá la escena."
);

#[tokio::test]
async fn named_mode_is_actually_available() -> Result {
    check("control.cool", Cool, "Nexa, prendé el aire en frío.").await
}

#[tokio::test]
async fn named_scene_is_actually_available() -> Result {
    check(
        "control.reading",
        Reading,
        "Nexa, activá la escena lectura.",
    )
    .await
}

#[tokio::test]
async fn successful_post_without_observed_effect_is_never_confirmation() -> Result {
    check("control.unobserved", Unobserved, "Nexa, prendé la luz.").await
}

// Two lamps behind the same group in these controls. No retries: the
// first 400 must stop the remaining service calls in the ordered plan.
#[tokio::test]
async fn f13_second_lamp_rejection_stops_before_cosmos() -> Result {
    check(
        "f13.reject_second",
        RejectSecond,
        "Nexa, prendé el escritorio.",
    )
    .await
}

#[tokio::test]
async fn f14_cosmos_rejection_leaves_both_lamps_on() -> Result {
    check("f14.reject_stop", RejectStop, "Nexa, apagá el escritorio.").await
}

// Characterize the current ordering hazard separately from the two 400s.
// The second lamp accepts the POST but stays OFF. HA service acceptance
// allows Cosmos to start before either lamp has been confirmed. Even when
// Cosmos and one lamp are observed ON, the reply must not claim full success.
#[tokio::test]
async fn f15_cosmos_can_start_before_both_lamps_are_confirmed() -> Result {
    check(
        "f15.unobserved_second",
        UnobservedSecond,
        "Nexa, prendé el escritorio.",
    )
    .await
}

// "Apagá el escritorio" requires stopping Cosmos before turning off the
// group. Characterize an accepted but ineffective stop. Either the current
// hazard or withholding the lamps must be visible in the report. A pass
// checks accounting and the reply, never endorses the hazardous sequence.
#[tokio::test]
async fn f16_report_lamp_dispatch_when_cosmos_stays_on() -> Result {
    check(
        "f16.unobserved_stop",
        UnobservedStop,
        "Nexa, apagá el escritorio.",
    )
    .await
}

impl Goal {
    fn source(self) -> &'static str {
        match self {
            LightOn | LightOff | RoomOn | RoomOff | Unobserved | RejectSecond | RejectStop
            | UnobservedSecond | UnobservedStop => "escritorio",
            Time => "cocina",
            Weather => "hall",
            // The living light is OFF when the desk lamp is queried.
            Yellow | Dim | State | AskMode | AskScene | Cool | Reading => "living",
        }
    }

    fn reply(self) -> &'static str {
        match self {
            LightOn => "Luz encendida en el escritorio.",
            LightOff => "Luz apagada en el escritorio.",
            RoomOn => "Luces encendidas y Cosmos activado en el escritorio.",
            RoomOff => "Cosmos detenido y luces apagadas en el escritorio.",
            Yellow => "En el living, la luz está amarilla.",
            Dim => "En el living, la luz está al 40 por ciento.",
            State => "La luz está encendida.",
            // Harness clock 1_800_000_000 UTC seconds + 10 s, Montevideo.
            Time => "Son las 5:00.",
            Weather => "Hay 21 grados, soleado, 55 por ciento de humedad.",
            AskMode => "¿En qué modo? Podés decir «prendé el aire en frío».",
            AskScene => {
                "¿Qué escena querés activar? Repetí mi nombre y decime la escena y la habitación."
            }
            Cool => "El aire del living está en modo frío.",
            Reading => "Escena confirmada.",
            Unobserved => "Mandé la orden.",
            RejectSecond => "No pude confirmar todo el pedido. Revisá el panel antes de repetirlo.",
            RejectStop => "No pude enviar la orden.",
            UnobservedSecond => "Confirmé el cambio de Cosmos. No pude confirmar todas las luces.",
            UnobservedStop => "Confirmé el cambio de las luces. No pude confirmar Cosmos.",
        }
    }

    fn path(self) -> &'static str {
        match self {
            Time => "PATH_TYPE_FAST_TIME",
            Weather => "PATH_TYPE_FAST_WEATHER",
            _ => "PATH_TYPE_FAST_DOMOTICS",
        }
    }

    fn plan(self, lamps_withheld: bool) -> Option<Plan> {
        let (entity, operation, status, leaves): (_, _, _, Leaves) = match self {
            LightOn => (LIGHT, "turn_on", "confirmed", &[(LAMP, "confirmed")]),
            LightOff => (LIGHT, "turn_off", "confirmed", &[(LAMP, "confirmed")]),
            RoomOn => (
                ROOM,
                "turn_on",
                "confirmed",
                &[(LAMP, "confirmed"), (EFFECT, "confirmed")],
            ),
            RoomOff => (
                ROOM,
                "turn_off",
                "confirmed",
                &[(EFFECT, "confirmed"), (LAMP, "confirmed")],
            ),
            Yellow => (LIVING, "rgb_color", "confirmed", &[(LIVING, "confirmed")]),
            Dim => (LIVING, "brightness", "confirmed", &[(LIVING, "confirmed")]),
            Cool => (AIR, "set_hvac_mode", "confirmed", &[(AIR, "confirmed")]),
            Reading => (
                SCENE,
                "activate_scene",
                "confirmed",
                &[(LIVING, "confirmed")],
            ),
            Unobserved => (LIGHT, "turn_on", "accepted", &[(LAMP, "accepted")]),
            // A failed batch does not initiate point reads for accepted leaves.
            // With no state stream the first lamp remains unconfirmed.
            RejectSecond => (
                ROOM,
                "turn_on",
                "partial",
                &[
                    (LAMP, "accepted"),
                    (SECOND, "rejected"),
                    (EFFECT, "not_sent"),
                ],
            ),
            RejectStop => (
                ROOM,
                "turn_off",
                "rejected",
                &[
                    (EFFECT, "rejected"),
                    (LAMP, "not_sent"),
                    (SECOND, "not_sent"),
                ],
            ),
            UnobservedSecond => (
                ROOM,
                "turn_on",
                "accepted",
                &[
                    (LAMP, "confirmed"),
                    (SECOND, "accepted"),
                    (EFFECT, "confirmed"),
                ],
            ),
            UnobservedStop if lamps_withheld => (
                ROOM,
                "turn_off",
                "partial",
                &[
                    (EFFECT, "accepted"),
                    (LAMP, "not_sent"),
                    (SECOND, "not_sent"),
                ],
            ),
            UnobservedStop => (
                ROOM,
                "turn_off",
                "accepted",
                &[
                    (EFFECT, "accepted"),
                    (LAMP, "confirmed"),
                    (SECOND, "confirmed"),
                ],
            ),
            State | Time | Weather | AskMode | AskScene => return None,
        };
        Some(Plan {
            entity,
            operation,
            leaves,
            status,
        })
    }
}

type Leaves = &'static [(&'static str, &'static str)];

struct Plan {
    entity: &'static str,
    operation: &'static str,
    leaves: Leaves,
    status: &'static str,
}

impl Plan {
    fn leaf_operation(&self) -> &'static str {
        if self.entity == SCENE {
            "brightness"
        } else {
            self.operation
        }
    }

    fn posts(&self) -> Vec<Value> {
        self.leaves
            .iter()
            .filter(|(_, status)| *status != "not_sent")
            .map(|&(id, _)| {
                let (endpoint, body) = match self.leaf_operation() {
                    "brightness" => (
                        "light/turn_on".into(),
                        json!({"entity_id":id, "brightness_pct":40}),
                    ),
                    "rgb_color" => (
                        "light/turn_on".into(),
                        json!({"entity_id":id, "rgb_color":[255,255,0]}),
                    ),
                    "set_hvac_mode" => (
                        "climate/set_hvac_mode".into(),
                        json!({"entity_id":id, "hvac_mode":"cool"}),
                    ),
                    op => {
                        let domain = if id == EFFECT { "switch" } else { "light" };
                        (format!("{domain}/{op}"), json!({"entity_id":id}))
                    }
                };
                json!([format!("/api/services/{endpoint}"), body])
            })
            .collect()
    }

    fn check_receipt(&self, row: &v1::HomeActionReceipt) {
        assert_eq!(row.entity_id, self.entity);
        assert_eq!(row.operation, self.operation);
        assert_eq!(row.status, self.status);
        assert_eq!(row.effects.len(), self.leaves.len());
        for (effect, &(entity, status)) in row.effects.iter().zip(self.leaves) {
            assert_eq!(effect.entity_id, entity);
            assert_eq!(effect.operation, self.leaf_operation());
            assert_eq!(effect.status, status);
            match status {
                "rejected" => assert_eq!(effect.detail, "400"),
                "not_sent" => assert_eq!(effect.detail, "PriorFailure"),
                _ => (),
            }
        }
    }
}

// Ignore preflight GETs. With no WS, the first GET following the prerequisite
// POST is the earliest possible observation. Missing evidence is not a wait.
fn precedes_observation(
    requests: &[wiremock::Request],
    prerequisite: &str,
    dependent: &str,
) -> Option<bool> {
    let post = |target: &str| {
        requests.iter().position(|r| {
            r.method.as_str() == "POST"
                && r.body_json::<Value>()
                    .is_ok_and(|v| v["entity_id"] == target)
        })
    };
    let sent = post(prerequisite)?;
    let next = post(dependent)?;
    let path = format!("/api/states/{prerequisite}");
    let (first, _) = requests.iter().enumerate().skip(sent + 1).find(|(_, r)| {
        r.method.as_str() == "GET" && (r.url.path() == path || r.url.path() == "/api/states")
    })?;
    Some(sent < next && next < first)
}

async fn check(label: &str, goal: Goal, text: &str) -> Result {
    let (mut h, ha, state) = house::setup(goal).await?;
    let mut events = room_events(&mut h).await?;
    h.clock.advance(10);
    h.tail.answer(ID, v1::CommandTailState::Quiet).await;
    let read = v1::TranscribeResponse {
        text: text.into(),
        avg_logprob: -0.10,
        no_speech_prob: 0.01,
        compression_ratio: 1.1,
        ..Default::default()
    };
    h.capture_scripted(
        v1::AudioUtterance {
            utterance_id: ID.into(),
            room_id: goal.source().into(),
            kind: Kind::Command.into(),
            wake_score: 0.80,
            rms: 0.08,
            uncontested_wake: true,
            capture_epoch: 7,
            ..Default::default()
        },
        32_000,
        vec![read],
    )
    .await?;
    let event_turn = event(&mut events, Event::Turn, ID).await?;
    assert_eq!(event_turn.room_id, goal.source());
    let turn: Value = serde_json::from_str(&event_turn.payload_json)?;
    let mut reads = 0;
    while let Ok(mode) = h.modes.try_recv() {
        reads += usize::from(mode == SttMode::Command);
    }
    let admitted = turn["admitted"].as_bool().ok_or("missing verdict")?;
    let mut completed = false;
    if admitted {
        let frames = h.playback().await?;
        assert!(
            !frames.is_empty()
                && frames
                    .iter()
                    .all(|c| c.zone_id == format!("zone_{}", goal.source()))
        );
        for status in ["started", "completed"] {
            let tts = event(&mut events, Event::Tts, ID).await?;
            assert_eq!(
                serde_json::from_str::<Value>(&tts.payload_json)?["status"],
                status
            );
        }
        completed = true;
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
    let tails = h.tail.requests.lock().await.len();
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    drop(events);
    h.stop().await?;
    let answer = spoken.try_recv().ok();
    let requests = ha.received_requests().await.ok_or("missing POST log")?;
    let started_early = (goal == UnobservedSecond).then(|| {
        [LAMP, SECOND]
            .into_iter()
            .all(|id| precedes_observation(&requests, id, EFFECT) == Some(true))
    });
    let first_lamp_early = if goal == UnobservedStop {
        precedes_observation(&requests, EFFECT, LAMP)
    } else {
        None
    };
    let lamps_off = (goal == UnobservedStop)
        .then(|| house::lamps_off_with_cosmos_active(&state))
        .transpose()?;
    let posts: Vec<Value> = requests
        .into_iter()
        .filter(|r| r.method.as_str() == "POST")
        .map(|r| {
            // Count any unexpected model call as a failure without
            // reproducing its prompt or any unrelated request payload.
            if !r.url.path().starts_with("/api/services/") {
                return Ok(json!(["unexpected_post", null]));
            }
            r.body_json::<Value>()
                .map(|body| json!([r.url.path(), body]))
        })
        .collect::<std::result::Result<_, _>>()?;
    // Distinguish the two physical outcomes. A missing, partial or duplicate
    // POST sequence, stale success claim or dishonest receipt still fails.
    let lamps_withheld = lamps_off == Some(false);
    let reply = if lamps_withheld {
        "No pude confirmar todo el pedido. Revisá el panel antes de repetirlo."
    } else {
        goal.reply()
    };
    let plan = goal.plan(lamps_withheld);
    let expected = plan.as_ref().map(Plan::posts).unwrap_or_default();
    eprintln!(
        "F51 {}",
        json!({
            "case":label,"source":goal.source(),"goal":format!("{goal:?}"),
            "admitted":admitted,"route":turn["path"],"reason":turn["reason"],
            "reads":reads,"tails":tails,"posts":posts,"receipts":receipts.len(),
            "status":receipts.first().map(|r| &r.status),
            "cosmos_before_lamp_observations":started_early,
            "first_lamp_before_cosmos_observation":first_lamp_early,
            "lamps_off_with_cosmos_active":lamps_off,
            "effects":receipts.iter().flat_map(|r|r.effects.iter().map(|e|[&e.entity_id,&e.status])).collect::<Vec<_>>(),
            "reply_ok":answer.as_deref()==Some(reply),"completed":completed,
        })
    );
    assert_eq!(posts, expected, "{label}");
    if let Some(early) = started_early {
        assert!(early, "recheck Cosmos ordering in {label}");
    }
    assert_eq!(receipts.len(), usize::from(plan.is_some()), "{label}");
    if let Some(plan) = plan {
        plan.check_receipt(&receipts[0]);
    }
    // Withheld lamps must leave the whole house in its initial state.
    house::check(&snapshot, &state, goal, !lamps_withheld)?;
    assert!(admitted && completed, "{label}");
    assert_eq!(turn["path"], goal.path(), "{label}");
    assert_eq!(reads, 1, "{label}");
    assert_eq!(
        tails,
        usize::from(!matches!(goal, State | Time | Weather)),
        "{label}"
    );
    assert_eq!(answer.as_deref(), Some(reply), "{label}");
    assert!(spoken.try_recv().is_err(), "extra answer for {label}");
    Ok(())
}
