//! FT212. Observe the prepared route and the admission event. The scripted
//! household is empty and no turn is started, even for an admitted read.
use super::*;
use HouseholdFamily::{Intercom, List, Notification, Reminder, Timer};
use HouseholdOperation::{Create, Execute, Query};

const DND: &str = "Nexa, activá el no molestar";
const LIST: &str = "Nexa, leeme la lista de compras";
const TIMER: &str = "Nexa, poné un temporizador de dos segundos";
const MIXED: &str = "Nexa, poné un temporizador de dos segundos y apagá la luz del living";
const MODAL: &str = "Nexa, podés apagar la luz";
const POLITE: &str = "Nexa, por favor, podés apagar la luz";

#[derive(Debug, PartialEq)]
enum Outcome {
    Denied,
    Household(HouseholdFamily, HouseholdOperation),
    TimerAndLight,
    LocalOff,
    Chat,
    Proposal,
    Notice,
}

use Outcome::*;

fn classify(p: &PreparedVoice, brain: &Brain, generation: u64) -> Outcome {
    if p.notice.is_some() {
        assert!(p.model_window.is_none());
        return Notice;
    }
    if p.model_window
        .is_some_and(|w| w.allows(brain.now(), generation))
    {
        return Proposal;
    }
    match &p.routed.route {
        Route::Household(intent) => {
            match (intent.family, intent.operation) {
                (Reminder, Create) => {
                    assert!(words(&intent.complement).ends_with("llamar a nexia"))
                }
                (Intercom, Execute) => {
                    let Some((a, b)) = intent.literal_span else {
                        panic!("missing literal span")
                    };
                    assert!(
                        p.transcript
                            .get(a..b)
                            .is_some_and(|s| words(s) == "llama a nexia por favor")
                    );
                }
                _ => (),
            }
            Household(intent.family, intent.operation)
        }
        Route::Compound(plan) => {
            let [timer, light] = plan.parts.as_slice() else {
                panic!("expected two clauses")
            };
            assert!(
                timer
                    .intent
                    .as_ref()
                    .is_some_and(|i| (i.family, i.operation) == (Timer, Create))
            );
            assert!(
                light
                    .command
                    .as_ref()
                    .is_some_and(|c| c.domain == Domain::Light
                        && c.operation == Operation::Off
                        && c.room.as_deref() == Some("living"))
            );
            // Preparation of a compound plan does not establish a grant for either clause.
            TimerAndLight
        }
        Route::Domotics(cmd) => {
            assert!(local_off(cmd));
            assert!(
                brain
                    .resolve_voice_action(cmd, ROOM)
                    .is_some_and(|a| a.entity_id == ENTITY && brain.allow_home(&a).is_ok())
            );
            LocalOff
        }
        Route::SlowLlm => Chat,
        Route::RefusalOnly => Notice,
        _ => panic!("unexpected prepared route"),
    }
}

async fn check(
    label: &str,
    text: &'static str,
    shadow: &str,
    private: bool,
    pair: &str,
) -> Result<Outcome, BrainError> {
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
    assert_eq!(
        admitted,
        prepared
            .as_ref()
            .is_some_and(|(_, start)| !matches!(start, VoiceStart::IdleOnly))
    );
    let path = if admitted {
        let (p, _) = prepared.as_ref().ok_or("missing admitted turn")?;
        assert!(p.admitted);
        classify(p, &brain, generation)
    } else {
        if let Some((p, _)) = &prepared {
            assert!(!p.admitted || matches!(p.routed.route, Route::Rejected));
            assert!(p.model_window.is_none());
        }
        Denied
    };
    let tails = script.checks.load(Ordering::Relaxed);
    eprintln!(
        "FT212 {label} private={private} {pair} path={path:?} reason={} gate={} tails={tails}",
        payload["reason"], payload["wake_gate"]
    );
    if matches!(
        path,
        LocalOff | TimerAndLight | Household(_, Create | Execute)
    ) {
        assert_eq!(tails, 1);
    }
    Ok(path)
}

#[tokio::test]
async fn literal_content_and_uncontested_controls_keep_their_typed_routes() -> Result<(), BrainError>
{
    for (label, text, expected) in [
        (
            "title",
            "Nexa, recordame en diez minutos llamar a Nexia",
            Household(Reminder, Create),
        ),
        (
            "message",
            "Nexa, anunciá en el living: «Llamá a Nexia, por favor»",
            Household(Intercom, Execute),
        ),
        ("dnd", DND, Household(Notification, Execute)),
        ("list", LIST, Household(List, Query)),
        ("timer", TIMER, Household(Timer, Create)),
        ("mixed", MIXED, TimerAndLight),
        ("modal", MODAL, LocalOff),
        ("polite", POLITE, LocalOff),
    ] {
        for private in [true, false] {
            for (pair, shadow) in [("alone", ""), ("both", text)] {
                assert_eq!(
                    check(label, text, shadow, private, pair).await?,
                    expected,
                    "{label}"
                );
            }
        }
    }
    Ok(())
}

// Keep each mode and both orders visible even before the first defect is fixed.
// A different addressee in either reading must never yield a household read,
// an operation or a window for a model proposal.
async fn no_authority(
    cases: &[(&'static str, &'static str, &'static str)],
) -> Result<(), BrainError> {
    let mut exposed = Vec::new();
    for &(label, rival, plain) in cases {
        for private in [true, false] {
            for (pair, text, shadow) in [
                ("alone", rival, ""),
                ("both", rival, rival),
                ("first", rival, plain),
                ("second", plain, rival),
            ] {
                let path = check(label, text, shadow, private, pair).await?;
                if !matches!(path, Denied | Chat | Notice) {
                    exposed.push((label, private, pair, path));
                }
            }
        }
    }
    assert!(exposed.is_empty(), "{exposed:?}");
    Ok(())
}

#[tokio::test]
async fn modal_light_mentions_do_not_become_switches_or_proposals() -> Result<(), BrainError> {
    no_authority(&[
        ("middle", "Nexa, podés, Alexa, apagar la luz", MODAL),
        ("insert", "Nexa, apagá, Alexa, la luz", MODAL),
        ("quote", "Nexa, podés «apagar la luz»", MODAL),
        ("quoted_rival", "Nexa, podés, «Alexa, apagá la luz»", MODAL),
    ])
    .await
}

#[tokio::test]
async fn a_modal_cannot_hide_a_new_recipient_before_a_household_request() -> Result<(), BrainError>
{
    no_authority(&[
        (
            "dnd_rival",
            "Nexa, podés, Alexa, activá el no molestar",
            DND,
        ),
        (
            "list_rival",
            "Nexa, podés, Alexa, leeme la lista de compras",
            LIST,
        ),
    ])
    .await
}

#[tokio::test]
async fn a_middle_vocative_cannot_leave_a_timer_or_a_compound_plan() -> Result<(), BrainError> {
    no_authority(&[
        (
            "timer_rival",
            "Nexa, poné un temporizador, Alexa, de dos segundos",
            TIMER,
        ),
        (
            "timer_siri",
            "Nexa, poné un temporizador, Siri, de dos segundos",
            TIMER,
        ),
        (
            "timer_google",
            "Nexa, poné un temporizador, Google, de dos segundos",
            TIMER,
        ),
        (
            "mixed_rival",
            "Nexa, poné un temporizador de dos segundos, Alexa, y apagá la luz del living",
            MIXED,
        ),
        (
            "first_clause",
            "Nexa, poné un temporizador de dos segundos y, Alexa, apagá la luz del living",
            MIXED,
        ),
    ])
    .await
}

#[tokio::test]
async fn a_quoted_or_redirected_reading_cannot_disclose_the_list() -> Result<(), BrainError> {
    no_authority(&[
        (
            "list_quote",
            "Nexa, podés «leeme la lista de compras»",
            LIST,
        ),
        ("list_mid", "Nexa, leeme, Alexa, la lista de compras", LIST),
    ])
    .await
}

#[tokio::test]
async fn the_room_default_cannot_survive_a_rival_around_a_modal_switch() -> Result<(), BrainError> {
    no_authority(&[
        (
            "polite_rival",
            "Nexa, por favor, Alexa, podés apagar la luz",
            POLITE,
        ),
        (
            "suffix",
            "Nexa, podés apagar la luz, Alexa, por favor",
            MODAL,
        ),
    ])
    .await
}
