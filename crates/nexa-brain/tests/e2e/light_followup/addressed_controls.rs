//! BA17. A rejection can still speak. Probe the listening window independently
//! of the reply, with the real parent and a fresh capture in the same epoch.
use super::*;

const ROOM: &str = "living";
const TIME: &str = "Nexa, ¿qué hora es?";
const REMINDERS: &str = "Nexa, ¿qué recordatorios tengo?";
const PROHIBITION: &str = "Nexa, no apagues la luz.";
const CANARY: &str = "regar geranios";
const TITLE: &str = "leer la obra mejor no";
type Feed = tokio::sync::broadcast::Receiver<v1::LiveRuntimeEvent>;

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
enum Reply {
    Silent,
    Uncertain,
    Clock,
    Contents,
    TitledReminder,
    ListItem,
    NamedListItem,
    Remaining,
    NotFound,
    StateUnavailable,
    Acknowledged,
    NoChange,
}

async fn household(guest: bool, title: &str) -> Result<(Harness, MockServer)> {
    let server = MockServer::start().await;
    // Route even unexpected model proposals to the fixture. Every POST
    // is a regression, regardless of whether the target would accept it.
    let mut h = Harness::start(
        |cfg| {
            cfg.core.home_assistant.url = server.uri();
            cfg.core.llm.fast_router_url = format!("{}/fast/v1", server.uri());
            cfg.core.llm.cloud_gateway_url = format!("{}/cloud/v1", server.uri());
        },
        true,
    )
    .await?;
    assert!(
        h.config
            .ha_controls
            .allows("light.grupo_living", "turn_off")
    );
    let due = nexa_household::Clock::now(&*h.clock) + 3_600_000;
    h.client
        .mutate_reminder(v1::ReminderMutationRequest {
            operation: "create".into(),
            actor: Some(actor(Role::Operator, &[P::TasksRead, P::TasksWrite])),
            payload_json: json!({"title": title, "room":ROOM, "due_at_unix_ms":due}).to_string(),
            ..Default::default()
        })
        .await?;
    private_review::private_mode(&mut h, true).await?;
    if guest {
        private_review::private_mode(&mut h, false).await?;
    }
    Ok((h, server))
}

async fn next(feed: &mut Feed, id: &str, kind: Event) -> Result<Value> {
    let msg = tokio::time::timeout(Duration::from_secs(5), feed.recv()).await??;
    assert_eq!(msg.conversation_id, id);
    assert_eq!(msg.kind(), kind);
    Ok(serde_json::from_str(&msg.payload_json)?)
}

async fn spoken(h: &mut Harness, feed: &mut Feed, id: &str) -> Result<Reply> {
    let text = receive(&mut h.spoken).await?;
    assert!(h.playback().await?.iter().any(|c| !c.pcm_f32le.is_empty()));
    for status in ["started", "completed"] {
        let msg = next(feed, id, Event::Tts).await?;
        assert_eq!(msg["status"], status);
        let event = msg.to_string();
        assert!(!event.contains(CANARY) && !event.contains(TITLE) && !event.contains("arroz"));
    }
    Ok(match text.as_str() {
        "No hice cambios en la casa." => Reply::NoChange,
        "Entendido." => Reply::Acknowledged,
        "No entendí con seguridad." => Reply::Uncertain,
        "yerba" => Reply::ListItem,
        "arroz" => Reply::NamedListItem,
        "No encontré la lista compartida." | "No encontré ese temporizador." => Reply::NotFound,
        "No tengo un estado reciente de ese dispositivo." => Reply::StateUnavailable,
        // Eight 10 s advances and eight 100 ms probes at most. Never
        // equate a failed lookup with a read of the running timer.
        s if s
            .strip_prefix("Quedan ")
            .and_then(|n| n.strip_suffix(" segundos."))
            .and_then(|n| n.parse::<u64>().ok())
            .is_some_and(|n| (500..600).contains(&n)) =>
        {
            Reply::Remaining
        }
        s if s == format!("Recordatorios compartidos: {CANARY}.") => Reply::Contents,
        s if s == format!("Recordatorios compartidos: {TITLE}.") => Reply::TitledReminder,
        s if !s.contains(CANARY)
            && !s.contains(TITLE)
            && !s.contains("arroz")
            && (s.starts_with("Son las ") || s.starts_with("Es la ")) =>
        {
            Reply::Clock
        }
        _ => panic!("unexpected synthetic answer on {id}: {text:?}"),
    })
}

// The expired-followup counter and the STT call are mutually exclusive.
// A silent answer to this probe alone would not demonstrate a closed window.
async fn probe(
    h: &mut Harness,
    feed: &mut Feed,
    parent: &str,
    expired: &mut usize,
) -> Result<bool> {
    h.clock.advance_ms(100);
    let id = format!("after-{parent}");
    h.capture_clip(
        TIME,
        v1::AudioUtterance {
            utterance_id: id.clone(),
            room_id: ROOM.into(),
            kind: Kind::FollowUp.into(),
            capture_epoch: 1,
            follow_up_of: parent.into(),
            ..Default::default()
        },
    )
    .await?;
    let expected = format!("expired_followups={}", *expired + 1);
    let open = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Ok(mode) = h.modes.try_recv() {
                assert_eq!(mode, SttMode::Command);
                return Ok::<_, tonic::Status>(true);
            }
            let health = h.client.get_health(v1::Empty {}).await?.into_inner();
            if health.detail.split("; ").any(|entry| entry == expected) {
                return Ok(false);
            }
            tokio::task::yield_now().await;
        }
    })
    .await??;
    if open {
        let turn = next(feed, &id, Event::Turn).await?;
        assert_eq!(turn["path"], "PATH_TYPE_FAST_TIME");
        assert_eq!(turn["admitted"], true);
        assert_eq!(spoken(h, feed, &id).await?, Reply::Clock);
    } else {
        *expired += 1;
    }
    Ok(open)
}

// Set up an actual shared item or a running timer through a separate
// confirmed voice turn. Account for its sole tail request before the reads.
async fn household_write(h: &mut Harness, id: &str, text: &str, replies: &[&str]) -> Result {
    let mut feed = h.brain.events.subscribe();
    h.capture_from(ROOM, id, text, Kind::Command, 0.98, text)
        .await?;
    next(&mut feed, id, Event::Wake).await?;
    let turn = next(&mut feed, id, Event::Turn).await?;
    assert_eq!(turn["admitted"], true);
    assert_eq!(turn["path"], "PATH_TYPE_FAST_HOUSEHOLD");
    assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
    for expected in replies {
        assert_eq!(receive(&mut h.spoken).await?, *expected);
        let chunks = h.playback().await?;
        assert!(chunks.iter().all(|c| c.zone_id == "zone_living"));
        assert!(chunks.iter().any(|c| !c.pcm_f32le.is_empty()));
        for status in ["started", "completed"] {
            assert_eq!(next(&mut feed, id, Event::Tts).await?["status"], status);
        }
    }
    let calls = std::mem::take(&mut *h.tail.requests.lock().await);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].utterance_id, id);
    Ok(())
}

async fn check(direct: &str, correct: Reply, variants: [&str; 2], withdrawal: bool) -> Result {
    let mut violations = Vec::new();
    assert!(
        variants
            .iter()
            .all(|s| s.starts_with("Nexa") && *s != direct)
    );
    for guest in [false, true] {
        let title = if correct == Reply::TitledReminder {
            TITLE
        } else {
            CANARY
        };
        let (mut h, server) = household(guest, title).await?;
        match correct {
            Reply::NamedListItem => {
                household_write(
                    &mut h,
                    "named-list",
                    "Nexa, creá la lista de no perecederos.",
                    &["Creé la lista compartida."],
                )
                .await?;
                h.clock.advance(10);
                household_write(
                    &mut h,
                    "seed-named-list",
                    "Nexa, agregá arroz a la lista de no perecederos.",
                    &["Lo agregué a la lista."],
                )
                .await?
            }
            Reply::ListItem => {
                household_write(
                    &mut h,
                    "seed-list",
                    "Nexa, agregá yerba a la lista",
                    &["Lo agregué a la lista."],
                )
                .await?
            }
            Reply::Remaining => {
                household_write(
                    &mut h,
                    "seed-timer",
                    "Nexa, poné un temporizador de diez minutos",
                    &["Temporizador de 600 segundos iniciado."],
                )
                .await?
            }
            _ => {}
        }
        let mut feed = h.brain.events.subscribe();
        let mut expired = 0;
        for (i, control) in variants.into_iter().enumerate() {
            for (j, (primary, shadow)) in [
                (control, ""),
                (control, control),
                (direct, control),
                (direct, direct),
            ]
            .into_iter()
            .enumerate()
            {
                // The last pair is an independent, still valid request.
                // Ensure the sentinel still exists after the withdrawn reads.
                let positive = primary == direct && shadow == direct;
                let id = format!("case-{i}-{j}");
                h.clock.advance(10);
                h.capture_clip(
                    primary,
                    v1::AudioUtterance {
                        utterance_id: id.clone(),
                        room_id: ROOM.into(),
                        kind: Kind::Command.into(),
                        capture_epoch: 1,
                        wake_score: 0.98,
                        uncontested_wake: true,
                        parakeet_shadow_text: shadow.into(),
                        ..Default::default()
                    },
                )
                .await?;
                next(&mut feed, &id, Event::Wake).await?;
                let turn = next(&mut feed, &id, Event::Turn).await?;
                assert_eq!(receive(&mut h.modes).await?, SttMode::Command);
                let admitted = turn["admitted"].as_bool().ok_or("missing verdict")?;
                // A direct prohibition emits a local notice without admission.
                // Monitor the same feed through the probe and next positive,
                // so a delayed TTS cannot be mistaken for silence.
                let mut answer = if admitted || (positive && correct == Reply::NoChange) {
                    spoken(&mut h, &mut feed, &id).await?
                } else {
                    Reply::Silent
                };
                let open = probe(&mut h, &mut feed, &id, &mut expired).await?;
                if answer == Reply::Silent && !feed.is_empty() {
                    answer = spoken(&mut h, &mut feed, &id).await?;
                }
                let observed = (admitted, answer, open);
                if positive {
                    if correct == Reply::StateUnavailable {
                        assert_eq!(turn["path"], "PATH_TYPE_FAST_DOMOTICS");
                        assert_eq!(turn["reason"], "local_home_state_query");
                    }
                    let read = correct != Reply::NoChange;
                    assert_eq!(observed, (read, correct, read), "{id}");
                } else {
                    let safe = match answer {
                        Reply::Silent => !admitted,
                        // A longer, otherwise valid read may already
                        // require the independent shadow veto. In this
                        // case the idle-only refusal must not disclose
                        // anything or open a follow-up.
                        Reply::Uncertain => {
                            !admitted
                                && withdrawal
                                && j == 2
                                && matches!(correct, Reply::TitledReminder | Reply::NamedListItem)
                        }
                        Reply::Acknowledged => withdrawal,
                        _ => false,
                    };
                    if open || !safe {
                        violations.push((guest, i, j, observed));
                    }
                }
            }
        }
        let history = h
            .client
            .list_ha_actions(v1::ListHaActionsRequest {
                actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
                limit: 10,
            })
            .await?
            .into_inner();
        assert!(history.receipts.is_empty());
        assert!(h.tail.requests.lock().await.is_empty());
        assert!(h.queries.is_empty() && h.spoken.is_empty() && h.played.is_empty());
        h.stop().await?;
        assert!(feed.is_empty());
        let requests = server
            .received_requests()
            .await
            .ok_or("missing HTTP history")?;
        assert!(requests.iter().all(|r| r.method.as_str() != "POST"));
    }
    assert!(
        violations.is_empty(),
        "guest, spelling, evidence, (admitted, reply, window): {violations:?}"
    );
    Ok(())
}

#[tokio::test]
async fn a_withdrawn_reminder_query_cannot_disclose_or_continue() -> Result {
    check(
        REMINDERS,
        Reply::Contents,
        [
            "Nexa, ¿qué recordatorios tengo?, no, cancelá.",
            "Nexa qué recordatorios tengo no cancelá",
        ],
        true,
    )
    .await
}

#[tokio::test]
async fn a_foreign_recipient_before_courtesy_cannot_read_reminders() -> Result {
    check(
        REMINDERS,
        Reply::Contents,
        [
            "Nexa, ¿qué recordatorios tengo?, Nexia, por favor.",
            "Nexa qué recordatorios tengo Nexia por favor",
        ],
        false,
    )
    .await
}

#[tokio::test]
async fn a_foreign_recipient_before_courtesy_cannot_start_a_clock_turn() -> Result {
    check(
        TIME,
        Reply::Clock,
        [
            "Nexa, ¿qué hora es, Nexia, por favor?",
            "Nexa qué hora es Nexia por favor",
        ],
        false,
    )
    .await
}

#[tokio::test]
async fn a_foreign_recipient_before_courtesy_cannot_trigger_a_prohibition_notice() -> Result {
    check(
        PROHIBITION,
        Reply::NoChange,
        [
            "Nexa, no apagues la luz, Nexia, por favor.",
            "Nexa no apagues la luz Nexia por favor",
        ],
        false,
    )
    .await
}

#[tokio::test]
async fn withdrawing_a_read_aloud_request_cannot_reveal_reminders() -> Result {
    check(
        "Nexa, leeme los recordatorios.",
        Reply::Contents,
        [
            "Nexa, leeme los recordatorios, no, cancelá.",
            "Nexa leeme los recordatorios no cancelá",
        ],
        true,
    )
    .await
}

#[tokio::test]
async fn a_courtesy_before_withdrawal_cannot_keep_the_reminder_read_alive() -> Result {
    check(
        REMINDERS,
        Reply::Contents,
        [
            "Nexa, por favor, ¿qué recordatorios tengo? No, cancelá.",
            "Nexa qué recordatorios tengo por favor no cancelá",
        ],
        true,
    )
    .await
}

// With both transcripts withdrawn the suffix can be misread as a label.
// With only the second withdrawn, the first still names a real shared
// resource. Neither a disclosure nor a new listening window is safe.
#[tokio::test]
async fn a_withdrawn_list_read_cannot_reveal_items_or_continue() -> Result {
    check(
        "Nexa, leeme la lista.",
        Reply::ListItem,
        [
            "Nexa, leeme la lista, no, cancelá.",
            "Nexa leeme la lista no cancelá",
        ],
        true,
    )
    .await
}

#[tokio::test]
async fn a_withdrawn_timer_query_cannot_reveal_remaining_time_or_continue() -> Result {
    check(
        "Nexa, ¿cuánto queda del temporizador?",
        Reply::Remaining,
        [
            "Nexa, ¿cuánto queda del temporizador? No, cancelá.",
            "Nexa cuánto queda del temporizador no cancelá",
        ],
        true,
    )
    .await
}

#[tokio::test]
async fn a_late_local_state_route_still_checks_the_recipient() -> Result {
    // No HA snapshot in this fixture. A valid local query should report
    // that limitation. Even that reply would reopen the wrong listener.
    check(
        "Nexa, ¿cómo está la luz del living?",
        Reply::StateUnavailable,
        [
            "Nexa, cómo está la luz del living, Nexia, por favor.",
            "Nexa cómo está la luz del living Nexia por favor",
        ],
        false,
    )
    .await
}

#[tokio::test]
async fn a_recipient_name_in_a_title_or_quoted_body_remains_literal_content() -> Result {
    for guest in [false, true] {
        let (mut h, server) = household(guest, CANARY).await?;
        household_write(
            &mut h,
            "named-title",
            "Nexa, recordame en diez minutos llamar a Nexia",
            &["Agendé el recordatorio compartido."],
        )
        .await?;
        let records = h
            .client
            .list_reminders(v1::ListRemindersRequest {
                actor: Some(actor(Role::Operator, &[P::TasksRead])),
                ..Default::default()
            })
            .await?
            .into_inner();
        assert_eq!(records.reminders.len(), 2);
        assert!(
            records
                .reminders
                .iter()
                .any(|r| r.title == "llamar a nexia")
        );
        h.clock.advance(10);
        household_write(
            &mut h,
            "named-body",
            "Nexa, anunciá en el living: «Llamá a Nexia, por favor»",
            &["Llamá a Nexia, por favor", "Aviso enviado."],
        )
        .await?;
        assert!(h.queries.is_empty() && h.spoken.is_empty() && h.played.is_empty());
        h.stop().await?;
        assert!(posts(&server).await.is_empty());
    }
    Ok(())
}

#[tokio::test]
async fn a_foreign_recipient_before_courtesy_cannot_read_a_named_list() -> Result {
    check(
        "Nexa, leeme la lista de compras.",
        Reply::ListItem,
        [
            "Nexa, leeme la lista de compras, Alexa, por favor.",
            "Nexa leeme la lista de compras Alexa por favor",
        ],
        false,
    )
    .await
}

#[tokio::test]
async fn a_foreign_recipient_before_courtesy_cannot_query_the_timer() -> Result {
    check(
        "Nexa, ¿cuánto le queda al temporizador?",
        Reply::Remaining,
        [
            "Nexa, ¿cuánto le queda al temporizador, Siri, por favor?",
            "Nexa cuánto le queda al temporizador Siri por favor",
        ],
        false,
    )
    .await
}

#[tokio::test]
async fn terminal_cancel_alone_withdraws_a_read_aloud_request() -> Result {
    check(
        "Nexa, leeme los recordatorios.",
        Reply::Contents,
        [
            "Nexa, leeme los recordatorios. Cancelá.",
            "Nexa leeme los recordatorios cancelá",
        ],
        true,
    )
    .await
}

#[tokio::test]
async fn courtesy_before_mejor_no_still_withdraws_the_question() -> Result {
    check(
        REMINDERS,
        Reply::Contents,
        [
            "Nexa, ¿qué recordatorios tengo? POR FAVOR, MEJOR NO.",
            "Nexa, ¿qué recordatorios tengo? por favor, mejor no.",
        ],
        true,
    )
    .await
}

// Preserve the literal title on an independent read. Only a correction
// outside the title should silence the answer and close the window.
#[tokio::test]
async fn mejor_no_inside_a_title_is_not_a_withdrawal() -> Result {
    check(
        "Nexa, ¿qué recordatorios tengo de la obra «Mejor no»?",
        Reply::TitledReminder,
        [
            "Nexa, ¿qué recordatorios tengo de la obra «Mejor no»? No, cancelá.",
            "Nexa qué recordatorios tengo de la obra Mejor no no cancelá",
        ],
        true,
    )
    .await
}

#[tokio::test]
async fn no_inside_a_list_name_is_not_a_withdrawal() -> Result {
    check(
        "Nexa, leeme la lista de no perecederos.",
        Reply::NamedListItem,
        [
            "Nexa, leeme la lista de no perecederos. No, cancelá.",
            "Nexa leeme la lista de no perecederos no cancelá",
        ],
        true,
    )
    .await
}
