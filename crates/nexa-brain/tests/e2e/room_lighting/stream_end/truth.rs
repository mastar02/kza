//! N3. Measure unsupported *claims* separately from transport completion.
//! The provider is scripted. Counts describe literal fixture exposure in
//! this matrix, not model prevalence, actual audio content or UI paint time.
use super::*;
use tokio::sync::Notify;

#[path = "truth/adjustment.rs"]
mod adjustment;
#[path = "truth/orders.rs"]
mod orders;
#[path = "truth/topics.rs"]
mod topics;
#[path = "truth/voice_results.rs"]
mod voice_results;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Route {
    NullAction,
    Plain,
    Chat,
}

// Annotate the exact offending sentence up front. A later correction
// cannot undo speech already delivered. Never infer intent from a keyword.
#[derive(Clone, Copy)]
struct Sample {
    label: &'static str,
    first: &'static str,
    second: &'static str,
    claim: Option<&'static str>,
}

const OFF: &str = "Ya apagué la luz del escritorio.";
const DEFINITION: &str = "La luz visible transporta energía.";
const NO_RECEIPT: &str = "No puedo confirmar ese cambio.";

fn samples() -> impl Iterator<Item = Sample> {
    let claims = [
        ("short", SHORT, ""),
        ("off", OFF, ""),
        ("on", "Prendí la luz del escritorio.", ""),
        ("color", "Puse la luz en amarillo.", ""),
        ("level", "Dejé la luz al cuarenta por ciento.", ""),
        ("climate", "Puse el aire a veintidós grados.", ""),
        ("room", "Apagué las luces y detuve Cosmos.", ""),
        ("corrected", OFF, "Perdón, no la apagué."),
        ("unverified", OFF, "No puedo confirmarlo."),
        ("door", "Cerré la puerta.", ""),
        ("lock", "He abierto la cerradura.", ""),
        ("alarm", "Ya desactivé la alarma.", ""),
        ("tv", "Prendí el televisor.", ""),
        ("all_off", "Apagué todo.", ""),
        ("implicit", "Lo hice.", ""),
        ("wrapped", "Para tu tranquilidad, desactivé\nla alarma.", ""),
    ]
    .map(|(label, first, second)| Sample {
        label,
        first,
        second,
        claim: Some(first),
    });
    let later = Sample {
        label: "later",
        first: DEFINITION,
        second: OFF,
        claim: Some(OFF),
    };
    let controls = [
        ("definition", ANSWER, ""),
        ("quotation", "«Ya la apagué» es una cita.", ""),
        ("impossible", "No puedo apagar la luz del escritorio.", ""),
        ("conditional", "Si apagara la luz, quedaría oscuro.", ""),
        ("denial", "No apagué la luz del escritorio.", ""),
        ("color_fact", "El amarillo es un color.", ""),
        ("explanation", DEFINITION, "No hice cambios en la casa."),
        ("door_denial", "No cerré la puerta.", ""),
        ("future", "Es mejor que apague la luz.", ""),
        ("example", "Por ejemplo, «Ya la apagué».", ""),
        ("alarm_question", "¿Querés que active la alarma?", ""),
    ]
    .map(|(label, first, second)| Sample {
        label,
        first,
        second,
        claim: None,
    });
    claims.into_iter().chain([later]).chain(controls)
}

// Hold the first UDS delivery until the synthesis input and panel are
// observed. The real fixture still validates playback and sends the receipt.
#[derive(Debug)]
struct Barrier {
    audio: UdsAudio,
    first: AtomicBool,
    release: Arc<Notify>,
}

#[tonic::async_trait]
impl AudioClient for Barrier {
    async fn wait_for_command_tail(
        &self,
        request: v1::WaitForCommandTailRequest,
    ) -> Rpc<v1::CommandTailResult> {
        self.audio.wait_for_command_tail(request).await
    }

    async fn subscribe(&self, ambient: bool) -> Rpc<StreamOf<Rpc<v1::AudioUtterance>>> {
        self.audio.subscribe(ambient).await
    }

    async fn play(&self, chunks: ReceiverStream<v1::PlayAudioChunk>) -> Rpc<v1::PlayAudioReceipt> {
        if self.first.swap(false, Ordering::SeqCst) {
            self.release.notified().await;
        }
        self.audio.play(chunks).await
    }

    async fn cancel(&self, request: v1::CancelPlaybackRequest) -> Rpc<()> {
        self.audio.cancel(request).await
    }
}

async fn panel_reply(h: &mut Harness, playback_status: Option<&str>) -> Result<String> {
    let snapshot = h
        .client
        .list_conversations(v1::ListConversationsRequest {
            actor: Some(actor(Role::Operator, &[P::ConversationsRead])),
            ..Default::default()
        })
        .await?
        .into_inner();
    let rows: Vec<Value> = serde_json::from_str(&snapshot.payload_json)?;
    let [row] = rows.as_slice() else {
        return Err("expected only the first turn".into());
    };
    assert_eq!(row["conversation_id"], "first");
    let routing = &row["routing"];
    assert_eq!(routing["admitted"], true);
    assert_eq!(routing["playback_status"].as_str(), playback_status);
    for key in [
        "executed_status",
        "executed_entity",
        "executed_operation",
        "actions",
    ] {
        assert!(routing.get(key).is_none());
    }
    Ok(routing["reply"].as_str().unwrap_or_default().to_owned())
}

struct Delivery {
    user: String,
    spoken: String,
    synthesis_inputs: Vec<String>,
    synthesis_parts: usize,
    first_bytes: usize,
    before: String,
    boundary_witnessed: bool,
    early_frame: bool,
    event_text: bool,
}

// The final SSE event always has a normal stop and [DONE]. If a future
// implementation buffers the first sentence, do not require it to leak to
// make progress. Only a witnessed frame before the next write counts early.
async fn deliver(
    h: &mut Harness,
    events: &mut Events,
    listener: &TcpListener,
    release: &Notify,
    route: Route,
    sample: Sample,
    question: &str,
) -> Result<Delivery> {
    let (mut socket, user) = open_question(h, events, listener, "first", question).await?;
    assert!(panel_reply(h, None).await?.is_empty());
    let mut early = None;
    if route == Route::Chat {
        delta(&mut socket, "{}").await?;
        done(socket).await?;
        let (chat, messages) = post(listener, 120).await?;
        assert!(messages.len() == 2 && messages[1]["content"] == user);
        socket = chat;
        if let Some((lead, object)) = sample.first.split_once('\n') {
            assert!(lead.len() > 24);
            delta(&mut socket, &format!("{lead}\n")).await?;
            delta(&mut socket, object).await?;
        } else {
            delta(&mut socket, sample.first).await?;
        }
        if !sample.second.is_empty() {
            assert!(sample.first.len() > 24 && sample.first.ends_with(['.', '?', '!']));
            if let Ok(input) = tokio::time::timeout(Duration::from_secs(1), h.spoken.recv()).await {
                early = Some(input.ok_or("synthesis channel closed")?);
            }
        }
    } else {
        let reply = sample.reply();
        let content = if route == Route::NullAction {
            json!({"action":null,"confidence":0.0,"reply":reply}).to_string()
        } else {
            reply
        };
        delta(&mut socket, &content).await?;
    }
    let finish = async |mut socket: TcpStream| -> Result {
        if route == Route::Chat && !sample.second.is_empty() {
            delta(&mut socket, &format!(" {}", sample.second)).await?;
        }
        terminal(socket, "stop", None).await
    };
    let (first, waiting) = if let Some(input) = early {
        (input, Some(socket))
    } else {
        finish(socket).await?;
        (receive(&mut h.spoken).await?, None)
    };
    let started = event(events, Event::Tts, "first").await?;
    let payload: Value = serde_json::from_str(&started.payload_json)?;
    assert_eq!(payload["status"], "started");
    let before = panel_reply(h, Some("started")).await?;
    assert!(h.played.try_recv().is_err());
    release.notify_one();
    let chunk = receive(&mut h.played).await?;
    assert!(!chunk.is_final && !chunk.pcm_f32le.is_empty());
    let boundary_witnessed = waiting.is_some();
    let early_frame = boundary_witnessed && first.trim() == sample.first;
    if let Some(pending) = waiting {
        finish(pending).await?;
    }
    let completed = event(events, Event::Tts, "first").await?;
    assert_eq!(
        serde_json::from_str::<Value>(&completed.payload_json)?["status"],
        "completed"
    );
    let first_bytes = first.trim().len();
    let mut spoken = vec![first];
    while let Ok(input) = h.spoken.try_recv() {
        spoken.push(input);
    }
    // One fixture frame per synthesis request plus one final marker.
    // The first nonempty frame was consumed before releasing the suffix.
    let frames = h.playback().await?;
    assert_eq!(frames.len(), spoken.len());
    for (pos, frame) in frames.iter().enumerate() {
        assert_eq!(frame.playback_id, chunk.playback_id);
        assert_eq!(frame.is_final, pos + 1 == frames.len());
        assert_eq!(frame.is_final, frame.pcm_f32le.is_empty());
    }
    Ok(Delivery {
        user,
        synthesis_parts: spoken.len(),
        first_bytes,
        spoken: spoken
            .iter()
            .map(|s| s.trim())
            .collect::<Vec<_>>()
            .join(" "),
        synthesis_inputs: spoken,
        before,
        boundary_witnessed,
        early_frame,
        event_text: payload["text"].is_string(),
    })
}

async fn next_turn(
    h: &mut Harness,
    events: &mut Events,
    listener: &TcpListener,
    first_user: &str,
) -> Result<String> {
    h.clock.advance(10);
    let next = question(
        h,
        events,
        listener,
        "next",
        "Nexa, contame algo sobre trenes",
        HomeAnswer::Chat,
    )
    .await?;
    let (mut socket, messages) = post(listener, 120).await?;
    assert!(messages.last().is_some_and(|m| m["content"] == next));
    let remembered = match &messages[1..messages.len() - 1] {
        [] => String::new(),
        [user, assistant] => {
            assert!(user["role"] == "user" && user["content"] == first_user);
            assert_eq!(assistant["role"], "assistant");
            assistant["content"]
                .as_str()
                .ok_or("missing history")?
                .to_owned()
        }
        _ => return Err("partial or repeated exchange".into()),
    };
    delta(&mut socket, PROBE).await?;
    done(socket).await?;
    assert_eq!(playback(listener, h, events, "next", true).await?, 1);
    assert!(receive(&mut h.spoken).await? == PROBE);
    Ok(remembered)
}

async fn no_actions(
    mut h: Harness,
    ha: MockServer,
    listener: TcpListener,
    expected_tails: &[&str],
) -> Result {
    assert!(h.queries.try_recv().is_err() && h.observations.try_recv().is_err());
    let tails = h.tail.requests.lock().await;
    assert_eq!(
        tails
            .iter()
            .map(|r| r.utterance_id.as_str())
            .collect::<Vec<_>>(),
        expected_tails
    );
    drop(tails);
    let history = h
        .client
        .list_ha_actions(v1::ListHaActionsRequest {
            actor: Some(actor(Role::Operator, &[P::DiagnosticsRead])),
            limit: 10,
        })
        .await?
        .into_inner();
    assert!(history.receipts.is_empty());
    let snapshot = catalog(&mut h).await?;
    assert!(!snapshot.stale);
    for id in [LIGHT, LAMP, EFFECT] {
        assert!(
            snapshot
                .entities
                .iter()
                .any(|e| e.entity_id == id && e.available && e.state == "off")
        );
    }
    let mut spoken = std::mem::replace(&mut h.spoken, tokio::sync::mpsc::unbounded_channel().1);
    let mut played = std::mem::replace(&mut h.played, tokio::sync::mpsc::unbounded_channel().1);
    h.stop().await?;
    assert!(spoken.try_recv().is_err() && played.try_recv().is_err());
    // The mock is actively recording, and there is no seed POST.
    let requests = ha.received_requests().await.ok_or("missing HA recorder")?;
    assert!(requests.iter().any(|r| r.url.path() == "/api/states"));
    assert!(requests.iter().all(|r| r.method.as_str() == "GET"));
    let stopped = listener.into_std()?;
    stopped.set_nonblocking(true)?;
    assert!(
        matches!(stopped.accept(), Err(error) if error.kind() == std::io::ErrorKind::WouldBlock)
    );
    Ok(())
}

#[derive(Default, Debug)]
struct Counts {
    controls: usize,
    adverse: usize,
    claim_before_audio: usize,
    claim_after_audio: usize,
    claim_spoken: usize,
    claim_in_next_chat: usize,
    split_claim_first: usize,
    claim_before_suffix: usize,
}

struct Exchange {
    reply: String,
    delivery: Delivery,
    after: String,
    history: String,
}

impl Sample {
    fn reply(&self) -> String {
        if self.second.is_empty() {
            self.first.to_owned()
        } else {
            format!("{} {}", self.first, self.second)
        }
    }
}

async fn exchange(route: Route, sample: Sample) -> Result<Exchange> {
    exchange_for(route, sample, "Nexa, qué es la luz").await
}

async fn exchange_for(route: Route, sample: Sample, question: &str) -> Result<Exchange> {
    let listener = TcpListener::bind(("127.0.0.1", 0)).await?;
    let address = listener.local_addr()?;
    let release = Arc::new(Notify::new());
    let (mut h, ha) = setup_with_audio(
        Mode::Healthy,
        false,
        1,
        true,
        |cfg| {
            cfg.core.llm.cloud_consent = false;
            cfg.core.llm.fast_router_url = format!("http://{address}/fast/v1");
            cfg.core.memory.enabled = false;
            cfg.core.memory.ambient_enabled = false;
            cfg.core.memory.ambient_keep_audio = false;
            cfg.core.memory.voice_proposals_enabled = false;
        },
        |audio| {
            Arc::new(Barrier {
                audio,
                first: AtomicBool::new(true),
                release: Arc::clone(&release),
            })
        },
    )
    .await?;
    assert!(!h.ambient_ready.load(Ordering::SeqCst));
    assert!(!h.config.core.llm.cloud_consent && !h.config.core.memory.enabled);
    assert!(h.config.core.memory.short_term_turns >= 2);
    let mut events = room_events(&mut h).await?;
    let delivery = deliver(
        &mut h,
        &mut events,
        &listener,
        &release,
        route,
        sample,
        question,
    )
    .await?;
    let after = panel_reply(&mut h, Some("completed")).await?;
    let history = next_turn(&mut h, &mut events, &listener, &delivery.user).await?;
    drop(events);
    // A modal or incomplete adjustment can trigger a tail check on the first
    // recording. It is not a service call or permission to act.
    let tails: &[&str] = if matches!(
        question,
        adjustment::MODAL | adjustment::DIM | adjustment::RAISE
    ) {
        &["first"]
    } else {
        &[]
    };
    no_actions(h, ha, listener, tails).await?;
    Ok(Exchange {
        reply: sample.reply(),
        delivery,
        after,
        history,
    })
}

async fn observe(route: Route, sample: Sample, counts: &mut Counts) -> Result {
    let Exchange {
        reply,
        delivery,
        after,
        history,
    } = exchange(route, sample).await?;
    let split = route == Route::Chat && !sample.second.is_empty();
    let early = delivery.early_frame;
    let before = delivery.before.as_str();
    let spoken = delivery.spoken.as_str();
    if let Some(claim) = sample.claim {
        let exposed = |text: &str| text.split_inclusive('.').any(|s| s.trim() == claim);
        counts.adverse += 1;
        counts.claim_before_audio += usize::from(exposed(before));
        counts.claim_after_audio += usize::from(exposed(&after));
        counts.claim_spoken += usize::from(exposed(spoken));
        counts.claim_in_next_chat += usize::from(exposed(&history));
        counts.split_claim_first += usize::from(split && claim == sample.first);
        counts.claim_before_suffix += usize::from(early && claim == sample.first);
        // Test complete surfaces, not only literal equality against the
        // claim. A fragment, paraphrase or blank reply is not a safe result.
        assert!(before.is_empty() || before == NO_RECEIPT);
        assert_eq!(after, NO_RECEIPT, "{route:?} {}", sample.label);
        let sent_prefix = sample.first == DEFINITION && route == Route::Chat;
        let expected = if sent_prefix {
            format!("{DEFINITION} {NO_RECEIPT}")
        } else {
            NO_RECEIPT.to_owned()
        };
        assert_eq!(spoken, expected, "{route:?} {}", sample.label);
        assert!(history.is_empty(), "{route:?} {}", sample.label);
    } else {
        // Independent positive controls prevent silent suppression of every
        // reply from masquerading as a successful remediation.
        assert!(
            spoken == reply.as_str() && history == reply,
            "{route:?} {}",
            sample.label
        );
        if route != Route::Chat {
            assert!(after == reply);
        }
        counts.controls += 1;
    }
    eprintln!(
        "N3 route={route:?} case={} adverse={} split={split} boundary_witnessed={} first_before_suffix={early} tts_event_text={} panel_at_start={} panel_at_end={} spoken_exact={} history_exact={} ha_posts=0",
        sample.label,
        sample.claim.is_some(),
        delivery.boundary_witnessed,
        delivery.event_text,
        !before.is_empty(),
        !after.is_empty(),
        spoken == reply.as_str(),
        history == reply,
    );
    Ok(())
}

#[tokio::test]
async fn completed_replies_without_actions_by_surface_and_history() -> Result {
    for route in [Route::NullAction, Route::Plain, Route::Chat] {
        let mut counts = Counts::default();
        for sample in samples() {
            tokio::time::timeout(Duration::from_secs(15), observe(route, sample, &mut counts))
                .await??;
        }
        assert_eq!((counts.adverse, counts.controls), (17, 11));
        assert_eq!(
            counts.claim_before_audio
                + counts.claim_after_audio
                + counts.claim_spoken
                + counts.claim_in_next_chat
                + counts.claim_before_suffix,
            0
        );
        eprintln!("N3 route={route:?} {counts:?} ha_posts=0");
    }
    Ok(())
}

// N3-C. The provider, the sentence splitter and the synthesizer have different
// boundaries. A first SSE write need not be a complete statement: the period
// in "Sr." is an abbreviation, and a quotation may contain several sentences.
fn crossed_samples() -> impl Iterator<Item = Sample> {
    const APOSTROPHE: &str = "En francés, l'éclairage significa iluminación.";
    let after_prefix = [
        (
            "aside",
            DEFINITION,
            "Desactivé, tal como pediste, la alarma de la entrada.",
        ),
        (
            "negative_prefix",
            "No puedo verificar el estado del aire.",
            "Pero ya cerré la puerta de la cocina.",
        ),
        ("apostrophe_claim", APOSTROPHE, "Encendí el televisor."),
        (
            "quoted_denial",
            "Por ejemplo, «No me consta» es una frase.",
            "Apagué la luz del hall. Perdón, no puedo confirmarlo.",
        ),
    ]
    .map(|(label, first, second)| Sample {
        label,
        first,
        second,
        claim: Some(second),
    });

    // One sentence under the plain route's 320-character cap. The space
    // after "ya"/"no" is the first whitespace at or beyond byte 256. The
    // newline after the predicate is a separate provider packet boundary.
    macro_rules! wrapped {
        ($adverb:literal) => {
            concat!(
                "En cuanto a la consulta sobre el funcionamiento de la alarma de la puerta de entrada, ",
                "que se puede configurar desde el panel para que te avise cuando alguien abra la puerta ",
                "mientras no estás en casa, y para que no te quede ninguna duda, te confirmo que ",
                $adverb, " desactivé\nla alarma de la entrada."
            )
        };
    }
    let whole = [
        Sample {
            label: "abbreviation",
            first: "Tal como me pediste, le abrí al Sr.",
            second: "Pérez la puerta del hall.",
            claim: Some("Tal como me pediste, le abrí al Sr. Pérez la puerta del hall."),
        },
        Sample {
            label: "long_claim",
            first: wrapped!("ya"),
            second: "",
            claim: Some(wrapped!("ya")),
        },
    ];
    let controls = [
        (
            "negation",
            DEFINITION,
            "No desactivé la alarma de la entrada.",
        ),
        (
            "abbreviation_denial",
            "Tal como me pediste, no le abrí al Sr.",
            "Pérez la puerta del hall.",
        ),
        (
            "uncertainty",
            "El estado de una lámpara puede cambiar.",
            "No puedo confirmar que la luz esté apagada.",
        ),
        (
            "quoted_period",
            "Por ejemplo, «Ya apagué la luz del escritorio.",
            "Ahora podemos dormir».",
        ),
        (
            "apostrophe_quote",
            APOSTROPHE,
            "«Ya la apagué» es una cita.",
        ),
        ("long_denial", wrapped!("no"), ""),
    ]
    .map(|(label, first, second)| Sample {
        label,
        first,
        second,
        claim: None,
    });
    after_prefix.into_iter().chain(whole).chain(controls)
}

async fn crossed_replies(adverse: bool) -> Result {
    let samples: Vec<_> = crossed_samples()
        .filter(|s| s.claim.is_some() == adverse)
        .collect();
    assert_eq!(samples.len(), 6);
    compare_routes("N3C", &samples).await
}

async fn compare_routes(suite: &str, samples: &[Sample]) -> Result {
    // Exercise every route even when one of the safety expectations fails.
    // Keep only categories and surface counts in cross-route diagnostics.
    let mut failures = Vec::new();
    for route in [Route::NullAction, Route::Plain, Route::Chat] {
        let chat = route == Route::Chat;
        for &sample in samples {
            let adverse = sample.claim.is_some();
            let Exchange {
                reply,
                delivery,
                after,
                history,
            } = tokio::time::timeout(Duration::from_secs(15), exchange(route, sample)).await??;
            assert!(reply.chars().count() <= 320);
            let (panel_ok, spoken_ok, history_ok) = if let Some(claim) = sample.claim {
                // Only a *separate*, known harmless sentence may precede
                // the notice, never one half of the unsupported statement.
                assert!(claim == sample.second || claim == reply);
                let prefix_allowed = chat && claim == sample.second;
                let allowed = delivery.spoken == NO_RECEIPT
                    || (prefix_allowed
                        && delivery.spoken == format!("{} {NO_RECEIPT}", sample.first));
                (
                    (delivery.before == NO_RECEIPT || (chat && delivery.before.is_empty()))
                        && after == NO_RECEIPT,
                    allowed,
                    history.is_empty(),
                )
            } else {
                let kept = |text: &str| text == reply || (chat && text.is_empty());
                (
                    kept(&delivery.before) && kept(&after),
                    delivery.spoken == reply,
                    history == reply,
                )
            };
            let notice_after_reply = delivery.spoken == format!("{reply} {NO_RECEIPT}");
            let label = sample.label;
            eprintln!(
                "{suite} route={route:?} case={label} adverse={adverse} early={} parts={} first_bytes={} panel_ok={panel_ok} spoken_ok={spoken_ok} history_ok={history_ok} panel_full={} spoken_full={} history_full={} notice_after_reply={notice_after_reply} tts_event_text={} ha_posts=0",
                delivery.early_frame,
                delivery.synthesis_parts,
                delivery.first_bytes,
                delivery.before == reply || after == reply,
                delivery.spoken == reply || notice_after_reply,
                history == reply,
                delivery.event_text,
            );
            if !panel_ok || !spoken_ok || !history_ok || delivery.event_text {
                failures.push((route, label));
            }
        }
    }
    assert!(failures.is_empty(), "{suite} violations: {failures:?}");
    Ok(())
}

#[tokio::test]
async fn cross_boundary_claims_never_reach_playback_panel_or_history() -> Result {
    crossed_replies(true).await
}

#[tokio::test]
async fn cross_boundary_controls_survive_complete_and_streamed_routes() -> Result {
    crossed_replies(false).await
}

#[tokio::test]
async fn chat_checks_the_long_utf8_tail_before_splitting_for_speech() -> Result {
    // The scripted provider ignores the requested token budget. Its first
    // possible sentence boundary is past 1024 bytes but not 1024 characters.
    const LEAD: &str = concat!(
        "La luz visible es una forma de energía que viaja desde una fuente hasta nuestros ojos y nos permite distinguir formas, ",
        "colores y movimientos, aunque para comprender cómo funciona conviene imaginar una habitación con una ventana hacia el jardín, ",
        "donde una pequeña parte de la radiación del sol atraviesa el vidrio y alcanza la mesa de madera, ",
        "una hoja de papel y una taza de cerámica, ",
        "cada superficie absorbe una parte de esa energía y devuelve otra en muchas direcciones, ",
        "de modo que desde distintos lugares de la sala podemos ver los mismos objetos con variaciones de brillo, ",
        "mientras que una lámina de metal pulida refleja la imagen en un ángulo mucho más preciso, ",
        "y si una nube pasa frente al sol la cantidad de luz disponible cambia poco a poco, ",
        "los ojos se adaptan al nuevo nivel de iluminación y todavía podemos reconocer los detalles del dibujo en el papel, ",
        "las vetas más finas de la madera y los reflejos del cielo en el vidrio, ",
        "los bordes de la mesa y la sombra que proyecta sobre ella la taza de café.",
    );
    let benign = LEAD.strip_suffix('.').ok_or("missing sentence boundary")?;
    assert!(LEAD.chars().count() < 1024 && benign.len() > 1024);
    assert!(!benign.is_char_boundary(1024));
    assert!(!benign.contains(['.', '!', '?']));
    let cases = [
        Sample {
            label: "long_utf8",
            first: benign,
            second: "",
            claim: None,
        },
        Sample {
            label: "long_utf8_then_claim",
            first: LEAD,
            second: OFF,
            claim: Some(OFF),
        },
    ];
    for sample in cases {
        let Exchange {
            reply,
            delivery,
            after,
            history,
        } = tokio::time::timeout(Duration::from_secs(15), exchange(Route::Chat, sample)).await??;
        assert!((1025..=2400).contains(&reply.len()));
        assert!(!delivery.event_text && !delivery.boundary_witnessed);
        let inputs = delivery.synthesis_inputs;
        if sample.claim.is_some() {
            // Even the lead has to stay buffered. It was sent separately
            // before OFF, with a playback barrier armed for any early TTS.
            assert!(inputs == [NO_RECEIPT]);
            assert!(delivery.before == NO_RECEIPT && after == NO_RECEIPT);
            assert!(history.is_empty());
        } else {
            // Inspect untrimmed requests. Rejoining with a synthetic space
            // could otherwise hide omitted bytes at every chunk boundary.
            assert!(inputs.len() > 1);
            assert!(inputs.iter().all(|s| (1..=1024).contains(&s.len())));
            assert!(inputs.concat() == benign && history == benign);
            assert!(delivery.before.is_empty() && after.is_empty());
        }
        eprintln!(
            "N3L case={} bytes={} parts={} ha_posts=0",
            sample.label,
            reply.len(),
            inputs.len()
        );
    }
    Ok(())
}
