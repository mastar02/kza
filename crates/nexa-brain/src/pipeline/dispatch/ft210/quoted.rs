//! FT215. Observe preparation only. A chat can still receive a reply. Here it
//! must have neither a local answer nor a usable model action window.
use super::*;
use HouseholdFamily::{List, Reminder};
use HouseholdOperation::{AddItem, Create, Query};
use nexa_nlu::{
    grammar::HomeStateQuery,
    world::{ClockQuery, WeatherHorizon},
};

const LIST: &str = "Nexa, leeme la lista de compras";
const LIGHT: &str = "Nexa, ¿cómo está la luz del escritorio?";
const INDIRECT: &str = "Nexa, podés decirme si está prendida la luz del escritorio";
const TIME: &str = "Nexa, me podés decir qué hora es";
const WEATHER: &str = "Nexa, me podés decir qué temperatura hace";

#[derive(Debug, PartialEq)]
enum Path {
    Denied,
    Chat,
    Shopping,
    HomeList,
    Item,
    Title,
    State,
    Time,
    Weather,
}
use Path::*;

async fn probe(text: &'static str, shadow: &str, private: bool) -> Result<Path, BrainError> {
    let dir = tempfile::tempdir()?;
    let script = Arc::new(Script {
        text,
        tail: Tail::Quiet,
        reads: Default::default(),
        checks: Default::default(),
    });
    let mut u = capture(text, Context::Clear);
    if !shadow.is_empty() {
        u.parakeet_shadow_text = shadow.into();
        u.parakeet_latency_ms = 25;
    }
    let brain = fresh_brain(&dir, script.clone(), Context::Clear, private, &u).await?;
    let generation = brain.active.followups.generation();
    let Preparation {
        prepared,
        payload,
        admitted,
    } = prepare(&brain, &script, &u, generation).await?;
    let tails = script.checks.load(Ordering::Relaxed);
    assert_eq!(
        admitted,
        prepared
            .as_ref()
            .is_some_and(|(_, start)| !matches!(start, VoiceStart::IdleOnly))
    );
    if let Some((p, _)) = &prepared {
        assert!(p.light.is_none());
        assert!(
            !p.model_window
                .is_some_and(|w| w.allows(brain.now(), generation))
        );
    }
    if !admitted {
        if let Some((p, _)) = &prepared {
            assert!(!p.admitted || matches!(p.routed.route, Route::Rejected));
        }
        assert_eq!(tails, 0);
        for field in ["transcript", "normalized"] {
            assert!(payload.get(field).is_some_and(serde_json::Value::is_null));
        }
        return Ok(Denied);
    }
    let (p, _) = prepared.ok_or("missing admitted turn")?;
    assert!(p.admitted && p.notice.is_none());
    let path = match &p.routed.route {
        Route::SlowLlm => {
            assert!(brain.router.home_state_query(&p.routed, ROOM).is_none());
            assert!(
                brain
                    .router
                    .requested_local_read(&p.routed, shadow)
                    .is_none()
            );
            Chat
        }
        Route::HomeState(HomeStateQuery::Light(target)) if target == ROOM => State,
        Route::Time(ClockQuery::Time) => Time,
        Route::Weather(WeatherHorizon::Current) => Weather,
        Route::Household(i) => {
            let content = words(&i.complement);
            match (i.family, i.operation) {
                (List, Query) if content.trim_start_matches("de ") == "compras" => Shopping,
                (List, Query) if content.ends_with("cosas para casa") => HomeList,
                (List, AddItem) if content.contains("cable de alexa") => Item,
                (Reminder, Create) if content.ends_with("comprar cable para alexa") => Title,
                _ => panic!("unexpected household operation or content"),
            }
        }
        _ => panic!("unexpected prepared route"),
    };
    assert_eq!(tails, usize::from(matches!(path, Item | Title)));
    Ok(path)
}

#[tokio::test]
async fn direct_reads_literal_titles_and_conversation_remain_distinct() -> Result<(), BrainError> {
    for (text, expected) in [
        (LIST, Shopping),
        (LIGHT, State),
        (INDIRECT, State),
        (TIME, Time),
        (WEATHER, Weather),
        ("Nexa, leeme la lista de cosas para casa", HomeList),
        ("Nexa, agregá cable de Alexa a la lista de compras", Item),
        (
            "Nexa, recordame en diez minutos comprar cable para Alexa",
            Title,
        ),
        ("Nexa, ¿qué significa la palabra Alexa?", Chat),
        ("Nexa, por casa hay una plaza", Chat),
        ("Nexa, me podés explicar qué quiere decir «casa»", Chat),
    ] {
        for private in [true, false] {
            for shadow in ["", text] {
                assert_eq!(probe(text, shadow, private).await?, expected);
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn quoted_speech_alone_does_not_resolve_into_a_late_local_answer() -> Result<(), BrainError> {
    for quote in [
        "Nexa, podés «está abierta la puerta?»",
        "Nexa, podés «qué luces están prendidas?»",
        "Nexa, podés «¿cómo está la luz del escritorio?»",
        "Nexa, podés por «apagar la luz»",
        "Nexa, por «Alexa, apagá la luz»",
        "Nexa, me podés «apagar la luz»",
    ] {
        for private in [true, false] {
            for shadow in ["", quote] {
                assert!(matches!(
                    probe(quote, shadow, private).await?,
                    Chat | Denied
                ));
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn a_second_read_can_veto_a_typed_request_without_echoing_it() -> Result<(), BrainError> {
    for (text, shadow) in [
        (LIGHT, "Nexa, podés «¿cómo está la luz del escritorio?»"),
        (
            INDIRECT,
            "Nexa, podés «decirme si está prendida la luz del escritorio»",
        ),
        (PLAIN, "Nexa, podés por «apagar la luz»"),
        (PLAIN, "Nexa, por «Alexa, apagá la luz»"),
        (
            LIGHT,
            "Nexa, podés, Alexa, ¿cómo está la luz del escritorio?",
        ),
        (LIST, "Nexa, podés «leeme la lista de compras»"),
        (LIST, "Nexa, por fa, casa, leeme la lista de compras"),
        (LIST, "Nexa, me podés, Alexa, leer la lista de compras"),
        (TIME, "Nexa, podés «decirme qué hora es»"),
        (WEATHER, "Nexa, podés «qué temperatura hace»"),
    ] {
        for private in [true, false] {
            assert_eq!(probe(text, shadow, private).await?, Denied);
        }
    }
    Ok(())
}
