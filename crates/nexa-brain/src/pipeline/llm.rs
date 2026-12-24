use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use nexa_ha::EffectIntent;
use nexa_llm::{CancellationToken, ChatTurn, LlmError};
use nexa_nlu::{grammar::InferredActionLimit, normalize::words};
use nexa_proto::v1::{self, LiveEventKind};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::Status;

use crate::Brain;

use super::{Turn, dispatch::ModelActionWindow};

mod unsupported;
use unsupported::{pending_context, reply_filter};

const VOICE_MAX_TOKENS: u32 = 120;
const HOME_ROUTER_MAX_TOKENS: u32 = 140;
const HOME_ROUTER_TEMPERATURE: f32 = 0.15;
const MAX_CATALOG_ENTITIES: usize = 32;
const GENERATION_FAILED: &str = "No pude responder en este momento.";
const WITHOUT_RECEIPT: &str = "No puedo confirmar ese cambio.";

enum LocalReply {
    Chat,
    Complete(String),
    Notice(&'static str),
}

const HOME_ROUTER_SYSTEM_PROMPT: &str = "Sos Nexa, asistente doméstico rioplatense. Respondé SOLO JSON válido sin markdown ni razonamiento:\n{\"action\": {\"entity_id\": \"...\", \"operation\": \"...\", \"params\": {}} | null, \"confidence\": 0.0, \"reply\": \"<=10 palabras en español rioplatense\"}\nReglas:\n1. Usá \"action\" SOLO con entity_id y operation exactos de la lista de dispositivos.\n2. Proponé una acción solo si utterance pide ahora una operación clara. Respetá exactamente el equipo, la sala y los valores pedidos. Para la luz sin sala usá la luz principal de source_room. Si solo dice que está oscuro o tiene poca luz, podés proponer encender esa luz.\n3. Nunca infieras órdenes de recuerdos, citas, traducciones, recordatorios, negaciones ni ejemplos. No completes un destino dudoso ni una orden cortada. Si falta información, preguntá sin afirmar que hubo cambios.\n4. Operaciones y params: turn_on ({}), turn_off ({}), activate_scene ({}), open_cover ({}), close_cover ({}), stop_cover ({}), set_cover_position ({\"position\": \"0..100\"}), brightness ({\"brightness_pct\": \"1..100\"}), color_temp_kelvin ({\"color_temp_kelvin\": \"2000..6500\"}), set_temperature ({\"temperature\": \"16..30\"}), set_hvac_mode ({\"hvac_mode\": \"off|cool|heat|dry|fan_only|auto\"}).\n5. Cuando ejecutes \"action\", usá un \"reply\" ultra breve de 1-2 palabras (ej: \"Listo.\", \"Prendida.\", \"Apagada.\").\n6. Nunca inventes entidades ni controles cerraduras o alarmas.\n7. Si es pregunta de estado, charla o fragmento ambiguo/contradictorio sin una orden directa clara (ej: 'se quiere dormido', 'apagala subí bajá'), devolvé SIEMPRE \"action\": null, \"confidence\": 0.0 y \"reply\" breve.";

const CANONICAL_ROOM_SLUGS: &[&str] = &[
    "living",
    "cocina",
    "escritorio",
    "hall",
    "escalera",
    "bano",
    "cuarto",
    "balcon",
];

fn is_same_room_alias(room_slug: &str, source_room: &str) -> bool {
    room_slug == source_room
        || (source_room == "hall" && room_slug == "escalera")
        || (source_room == "escalera" && room_slug == "hall")
}

fn is_other_room_scene(scene_slug: &str, source_room: &str, other_rooms: &[String]) -> bool {
    other_rooms.iter().any(|room| {
        !is_same_room_alias(room, source_room)
            && (scene_slug == room || scene_slug.starts_with(&format!("{room}_")))
    })
}

#[derive(Debug, Deserialize)]
struct LlmHomeDecision {
    #[serde(default)]
    action: Option<LlmHomeAction>,
    #[serde(default)]
    confidence: f32,
    #[serde(default)]
    reply: Option<String>,
}

#[derive(Debug, Deserialize)]
struct LlmHomeAction {
    entity_id: String,
    operation: String,
    #[serde(default)]
    params: HashMap<String, Value>,
}

pub(crate) fn strip_json_fences(raw: &str) -> &str {
    let trimmed = raw.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let body = rest
            .strip_prefix("json")
            .or_else(|| rest.strip_prefix("JSON"))
            .unwrap_or(rest)
            .trim_start();
        if let Some(inner) = body.strip_suffix("```") {
            return inner.trim();
        }
    }
    trimmed
}

const REPHRASE: &str = "No entendí la pregunta. ¿Podés decirla de otra forma?";

fn without_name(text: &str) -> &str {
    text.strip_prefix("nexa ")
        .or_else(|| text.strip_prefix("next up "))
        .unwrap_or(text)
}

/// Compare whole utterances. A repeated subject in a useful answer is fine,
/// as are short greetings without a wake name. Never feed a verbatim question
/// (possibly with the wake name reinserted) back to speech and chat history.
fn answer<'a>(request: &str, reply: &'a str) -> &'a str {
    let spoken = words(reply);
    let body = without_name(&spoken);
    if (body != spoken || body.split_whitespace().nth(2).is_some())
        && body == without_name(&words(request))
    {
        REPHRASE
    } else {
        reply
    }
}

/// Delay a possible complete echo only until the first divergent boundary.
/// Always honor the original hard byte limit for streamed speech segments.
fn possible_echo(request_without_name: &str, segment: &str) -> bool {
    if segment.len() >= 1024 {
        return false;
    }
    let spoken = words(segment);
    !spoken.is_empty() && request_without_name.starts_with(without_name(&spoken))
}

// Up to 40 complete segments can be submitted synchronously before TTS
// polls the channel (1024 / 25). Each extra part consumes at least 256
// more bytes. Keep the exceptional long tail for review at EOF, when we
// can await the consumer instead of sending a burst or rescanning 32 KiB.
const SPEECH_QUEUE: usize = 64;
const STREAM_PREFIX_BYTES: usize = 1024;
const MIN_SENTENCE_BYTES: usize = 25;

fn stream_boundary(reply: &str, segment: &str) -> bool {
    reply.len() <= STREAM_PREFIX_BYTES
        && segment.len() >= MIN_SENTENCE_BYTES
        && segment.ends_with(['.', '!', '?'])
        && !pending_context(segment)
}

/// Chunk only *after* checking the sentence. A space, a provider packet or
/// a line wrap may separate a predicate from its object or negation.
fn speech_parts(mut checked: &str) -> impl Iterator<Item = &str> {
    std::iter::from_fn(move || {
        if checked.is_empty() {
            return None;
        }
        let limit = checked.floor_char_boundary(1024);
        let cut = checked[..limit]
            .char_indices()
            .find_map(|(i, c)| {
                let end = i + c.len_utf8();
                (end >= 256 && c.is_whitespace()).then_some(end)
            })
            .unwrap_or(limit);
        let (part, rest) = checked.split_at(cut);
        checked = rest;
        Some(part)
    })
}

fn parse_llm_home_decision(raw: &str) -> Option<LlmHomeDecision> {
    let clean = strip_json_fences(raw);
    if let Ok(parsed) = serde_json::from_str::<LlmHomeDecision>(clean) {
        return Some(parsed);
    }
    let start = clean.find('{')?;
    let end = clean.rfind('}')?;
    (end > start)
        .then(|| serde_json::from_str::<LlmHomeDecision>(&clean[start..=end]).ok())
        .flatten()
}

fn flatten_params(raw: &HashMap<String, Value>) -> Option<HashMap<String, String>> {
    let mut out = HashMap::with_capacity(raw.len());
    for (key, value) in raw {
        let text = match value {
            Value::String(s) => s.clone(),
            Value::Number(n) => n.to_string(),
            Value::Bool(b) => b.to_string(),
            _ => return None,
        };
        out.insert(key.clone(), text);
    }
    Some(out)
}

fn is_disallowed_security_entity(entity_id: &str) -> bool {
    matches!(
        entity_id.split_once('.').map(|(domain, _)| domain),
        Some("lock" | "alarm_control_panel")
    )
}

fn is_readonly_state_query(text: &str) -> bool {
    let folded = nexa_nlu::normalize::words(text);
    let tokens: Vec<&str> = folded.split_whitespace().collect();
    let Some(&first) = tokens.first() else {
        return false;
    };
    let asks_status_verb = matches!(
        first,
        "esta" | "estan" | "sigue" | "siguen" | "quedo" | "quedaron"
    );
    let has_state_adjective = tokens.iter().any(|word| {
        matches!(
            *word,
            "prendida"
                | "prendidas"
                | "prendido"
                | "prendidos"
                | "encendida"
                | "encendidas"
                | "encendido"
                | "encendidos"
                | "apagada"
                | "apagadas"
                | "apagado"
                | "apagados"
                | "abierta"
                | "abiertas"
                | "abierto"
                | "abiertos"
                | "cerrada"
                | "cerradas"
                | "cerrado"
                | "cerrados"
        )
    });
    if asks_status_verb && has_state_adjective {
        return true;
    }
    folded.starts_with("como esta ")
        || folded.starts_with("como estan ")
        || folded.starts_with("a cuanto esta ")
        || folded.starts_with("que temperatura ")
}

impl Brain {
    /// Upper bound for routes that can reach execute_voice_home. This is
    /// only a veto. Keep the exact entity, operation and expiry checks.
    pub(super) fn may_propose_effect(&self, text: &str, room: &str) -> bool {
        !is_readonly_state_query(text)
            && match self.router.inferred_action_limit(text) {
                InferredActionLimit::Block => false,
                InferredActionLimit::LocalLightOn => true,
                InferredActionLimit::Standard => {
                    self.router.inferred_home_command(text, room).is_some()
                }
            }
    }

    async fn memory_context(&self, text: &str) -> Result<Vec<String>, Status> {
        let Some(memory) = &self.memory else {
            return Ok(Vec::new());
        };
        if !self.config.core.memory.enabled {
            return Ok(Vec::new());
        }
        let response = self
            .ml
            .embed_text(v1::EmbedTextRequest {
                texts: vec![text.into()],
            })
            .await?;
        let mut vectors = response.vectors.into_iter();
        let Some(vector) = vectors.next() else {
            return Err(Status::data_loss("missing query embedding"));
        };
        if vector.values.is_empty()
            || vector.values.len() > 4096
            || !vector.values.iter().all(|value| value.is_finite())
        {
            return Err(Status::data_loss("invalid query embedding"));
        }
        let result = memory
            .query(v1::QueryMemoryRequest {
                query_embedding: vector.values,
                top_k: 4,
                include_shared: true,
                actor: Some(v1::ActorContext {
                    subject: "nexa-brain".into(),
                    role: v1::Role::Operator as i32,
                    permissions: vec![v1::Permission::MemoryRead as i32],
                    ..Default::default()
                }),
                ..v1::QueryMemoryRequest::default()
            })
            .await?;
        Ok(result
            .hits
            .into_iter()
            .take(4)
            .filter_map(|hit| hit.fact)
            .filter(|fact| fact.owner_user_id.is_empty() && fact.confirmed)
            .map(|fact| fact.content.chars().take(256).collect())
            .collect())
    }

    fn allowlisted_home_catalog(&self, source_room: &str) -> Vec<v1::HomeEntity> {
        let snapshot = self.catalog();
        let mut room_slugs = std::collections::BTreeSet::new();
        for room in &self.config.rooms.rooms {
            if !room.room_id.is_empty() {
                room_slugs.insert(room.room_id.clone());
            }
        }
        for &slug in CANONICAL_ROOM_SLUGS {
            room_slugs.insert(slug.to_owned());
        }
        for entity in &snapshot.entities {
            if !entity.room_id.is_empty() {
                room_slugs.insert(entity.room_id.clone());
            }
            if let Some(group_slug) = entity.entity_id.strip_prefix("light.grupo_")
                && !group_slug.is_empty()
            {
                room_slugs.insert(group_slug.to_owned());
            }
        }
        let other_rooms: Vec<String> = room_slugs
            .into_iter()
            .filter(|room| !is_same_room_alias(room, source_room))
            .collect();
        let mut entities: Vec<_> = snapshot
            .entities
            .into_iter()
            .map(|mut entity| {
                entity.capabilities.retain(|op| op != "rgb_color");
                entity
            })
            .filter(|entity| {
                if entity.capabilities.is_empty()
                    || is_disallowed_security_entity(&entity.entity_id)
                {
                    return false;
                }
                if let Some(scene_slug) = entity.entity_id.strip_prefix("scene.") {
                    // Keep global scenes and source_room scenes; omit scenes scoped to other rooms.
                    return !is_other_room_scene(scene_slug, source_room, &other_rooms);
                }
                true
            })
            .collect();
        // Prioritize devices in the room where the user spoke, then non-scene devices, then scenes.
        entities.sort_by(|a, b| {
            (
                a.room_id != source_room,
                a.entity_id.starts_with("scene."),
                &a.entity_id,
            )
                .cmp(&(
                    b.room_id != source_room,
                    b.entity_id.starts_with("scene."),
                    &b.entity_id,
                ))
        });
        entities.into_iter().take(MAX_CATALOG_ENTITIES).collect()
    }

    fn catalog_prompt(catalog: &[v1::HomeEntity]) -> String {
        catalog
            .iter()
            .map(|entity| {
                let room = if entity.room_id.is_empty() {
                    "-"
                } else {
                    entity.room_id.as_str()
                };
                format!(
                    "{}|room={}|state={}|ops={}",
                    entity.entity_id,
                    room,
                    entity.state,
                    entity.capabilities.join(",")
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    async fn try_local_home_router(
        &self,
        turn: &Turn,
        conversation: &str,
        text: &str,
        context: &[String],
        model_window: Option<ModelActionWindow>,
    ) -> Result<LocalReply, Status> {
        if self.home.deps.is_none() || self.config.ha_controls.entities.is_empty() {
            return Ok(LocalReply::Chat);
        }
        let catalog = self.allowlisted_home_catalog(&turn.zone);
        if catalog.is_empty() {
            return Ok(LocalReply::Chat);
        }
        // Keep stable device list first so llama-server reuses its KV prefix cache across turns.
        let mut user_prompt = format!(
            "Dispositivos permitidos:\n{}\n",
            Self::catalog_prompt(&catalog)
        );
        if !context.is_empty() {
            user_prompt.push_str("Memoria local: ");
            user_prompt.push_str(&json!(context).to_string());
            user_prompt.push('\n');
        }
        user_prompt.push_str(&format!("source_room: {}\nutterance: {}", turn.zone, text));
        let started = Instant::now();
        let cancel = turn.lease.cancel.child_token();
        let (endpoint_id, raw) = match self
            .llm
            .complete_local_with_system(
                HOME_ROUTER_SYSTEM_PROMPT,
                &user_prompt,
                HOME_ROUTER_MAX_TOKENS,
                HOME_ROUTER_TEMPERATURE,
                &cancel,
            )
            .await
        {
            Ok(result) => result,
            Err(LlmError::Cancelled) => return Err(Status::cancelled("turn cancelled")),
            // A terminal provider limit is neither a proposal nor an
            // invitation to repeat the request on another endpoint.
            Err(LlmError::Incomplete) => {
                tracing::warn!(
                    route = "llm_ha",
                    status = "incomplete",
                    "Local completion ended early"
                );
                return Ok(LocalReply::Notice(GENERATION_FAILED));
            }
            Err(error) => {
                tracing::warn!(
                    route = "llm_ha",
                    room_id = %turn.zone,
                    utterance_id = %conversation,
                    latency_ms = started.elapsed().as_millis(),
                    status = error.code(),
                    "Local HA LLM router failed; falling back to streaming reply"
                );
                return Ok(LocalReply::Chat);
            }
        };
        let llm_ms = started.elapsed().as_millis();
        let Some(decision) = parse_llm_home_decision(&raw) else {
            tracing::info!(
                route = "llm_ha",
                room_id = %turn.zone,
                utterance_id = %conversation,
                endpoint_id,
                latency_ms = llm_ms,
                status = "non_json_fallback",
                "Local HA LLM router returned non-JSON"
            );
            if super::dispatch::debug_voice_transcripts()
                && let Some(_legacy) = self.review.legacy_observation().await
            {
                tracing::info!(
                    debug_voice = true,
                    room_id = %turn.zone,
                    utterance_id = %conversation,
                    llm_raw = %raw.trim().chars().take(320).collect::<String>(),
                    "LLM home non-JSON trace"
                );
            }
            let fallback = raw.trim();
            let looks_like_broken_json = fallback.starts_with('{') || fallback.starts_with("```");
            let reply: Option<String> = (!fallback.is_empty() && !looks_like_broken_json)
                .then(|| answer(text, fallback).chars().take(320).collect());
            return Ok(self.generated_without_action(conversation, text, reply));
        };

        if super::dispatch::debug_voice_transcripts()
            && let Some(_legacy) = self.review.legacy_observation().await
        {
            tracing::info!(
                debug_voice = true,
                room_id = %turn.zone,
                utterance_id = %conversation,
                llm_action_entity = decision.action.as_ref().map(|a| a.entity_id.as_str()).unwrap_or("none"),
                llm_action_op = decision.action.as_ref().map(|a| a.operation.as_str()).unwrap_or("none"),
                llm_confidence = decision.confidence,
                llm_reply = decision.reply.as_deref().unwrap_or(""),
                "LLM home decision trace"
            );
        }

        let min_conf = self.config.core.nlu.min_llm_command_confidence;
        if let Some(action) = decision.action {
            let limit = self.router.inferred_action_limit(text);
            let readonly = is_readonly_state_query(text);
            if readonly
                || limit == InferredActionLimit::Block
                || model_window.is_none_or(|window| window.expired(self.now()))
            {
                // A generated claim of state or success is not a receipt.
                let reply = if readonly {
                    "No pude verificar el estado. No hice cambios."
                } else {
                    crate::events::NO_CHANGE_PROMPT
                };
                self.events.update_turn(
                    conversation,
                    json!({
                        "executed_status": "denied_action", "reply": reply
                    }),
                );
                return Ok(LocalReply::Complete(reply.into()));
            }
            if !(0.0..=1.0).contains(&min_conf) || !(min_conf..=1.0).contains(&decision.confidence)
            {
                let reply = "No entendí bien la orden. ¿Podés repetirla?";
                self.events.update_turn(
                    conversation,
                    json!({
                        "executed_status": "low_confidence", "reply": reply
                    }),
                );
                return Ok(LocalReply::Complete(reply.into()));
            }
            let allowed = action.operation != "rgb_color"
                && catalog.iter().any(|entity| {
                    entity.entity_id == action.entity_id
                        && entity.capabilities.contains(&action.operation)
                });
            let intent = if allowed {
                flatten_params(&action.params)
                    .and_then(|params| {
                        crate::home::typed_operation(&action.operation, &params).ok()
                    })
                    .map(|operation| EffectIntent {
                        entity_id: action.entity_id.clone(),
                        operation,
                    })
            } else {
                None
            };
            // The catalog bounds capabilities, not intent. Require the same
            // entity and typed values independently of the model and memory.
            if let Some(intent) = intent.filter(|intent| {
                model_window.is_some_and(|window| {
                    window.allows(self.now(), self.active.followups.generation())
                }) && self.may_propose_effect(text, &turn.zone)
                    && match limit {
                        InferredActionLimit::Block => false,
                        InferredActionLimit::LocalLightOn => {
                            intent.operation == nexa_ha::Operation::TurnOn
                                && self.local_light_switch(intent, &turn.zone)
                        }
                        InferredActionLimit::Standard => {
                            self.router
                                .inferred_home_command(text, &turn.zone)
                                .and_then(|cmd| self.resolve_voice_action(&cmd, &turn.zone))
                                .as_ref()
                                == Some(intent)
                        }
                    }
            }) {
                if cancel.is_cancelled() {
                    return Err(Status::cancelled("turn cancelled"));
                }
                let entity_id = intent.entity_id.clone();
                let operation = intent.operation.name();
                let result = self
                    .execute_voice_home(
                        conversation,
                        &intent,
                        crate::home::VoiceOrigin::Model(decision.confidence),
                    )
                    .await;
                let total_ms = started.elapsed().as_millis();
                match &result {
                    Ok(receipt) => {
                        tracing::info!(
                            route = "llm_ha",
                            room_id = %turn.zone,
                            utterance_id = %conversation,
                            endpoint_id,
                            entity_id = %entity_id,
                            operation,
                            confidence = decision.confidence,
                            latency_ms = total_ms,
                            status = %receipt.status,
                            detail = %receipt.detail,
                            "Voice route executed"
                        );
                    }
                    Err(error) => {
                        tracing::warn!(
                            route = "llm_ha",
                            room_id = %turn.zone,
                            utterance_id = %conversation,
                            endpoint_id,
                            entity_id = %entity_id,
                            operation,
                            confidence = decision.confidence,
                            latency_ms = total_ms,
                            status = ?error.code(),
                            "Voice route failed"
                        );
                        self.events.update_turn(
                            conversation,
                            json!({
                                "executed_entity": entity_id,
                                "executed_operation": operation,
                                "executed_status": format!("{:?}", error.code()),
                                "llm_confidence": decision.confidence,
                            }),
                        );
                    }
                }
                let spoken = self.voice_action_reply(&intent, &result);
                self.events
                    .update_turn(conversation, json!({"reply": spoken}));
                return Ok(LocalReply::Complete(spoken));
            }
            tracing::warn!(
                route = "llm_ha",
                room_id = %turn.zone,
                utterance_id = %conversation,
                endpoint_id,
                entity_id = %action.entity_id,
                operation = %action.operation,
                confidence = decision.confidence,
                latency_ms = llm_ms,
                status = "denied_action",
                "Local HA LLM proposed a disallowed or invalid action"
            );
            let denied = "No puedo ejecutar esa acción por voz.".to_owned();
            self.events.update_turn(
                conversation,
                json!({
                    "executed_entity": action.entity_id,
                    "executed_operation": action.operation,
                    "executed_status": "denied_action",
                    "reply": denied,
                }),
            );
            return Ok(LocalReply::Complete(denied));
        }

        tracing::info!(
            route = "llm",
            room_id = %turn.zone,
            utterance_id = %conversation,
            endpoint_id,
            latency_ms = llm_ms,
            local_only = true,
            status = "ok",
            "Voice route executed"
        );
        let reply = decision
            .reply
            .as_deref()
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(|value| answer(text, value).to_owned());
        Ok(self.generated_without_action(conversation, text, reply))
    }

    /// Both free text and a decision with action=null cross this boundary.
    /// Only the separate execution path can speak from a device receipt.
    fn generated_without_action(
        &self,
        conversation: &str,
        request: &str,
        reply: Option<String>,
    ) -> LocalReply {
        let Some(text) = reply else {
            return LocalReply::Chat;
        };
        if reply_filter(request)(&text) {
            return LocalReply::Notice(WITHOUT_RECEIPT);
        }
        self.events
            .update_turn(conversation, json!({"reply": text}));
        LocalReply::Complete(text)
    }

    pub(super) async fn slow_llm(
        &self,
        turn: &Turn,
        conversation: &str,
        text: &str,
        speaker_personality: Option<&str>,
        model_window: Option<ModelActionWindow>,
    ) -> Result<(), Status> {
        let context = match tokio::time::timeout(
            Duration::from_millis(1500),
            self.memory_context(text),
        )
        .await
        {
            Ok(Ok(context)) => context,
            Ok(Err(error)) => {
                tracing::warn!(room_id = %turn.zone, utterance_id = %conversation, code = ?error.code(),
                    "Shared memory lookup failed");
                Vec::new()
            }
            Err(_) => {
                tracing::warn!(room_id = %turn.zone, utterance_id = %conversation, code = ?tonic::Code::DeadlineExceeded,
                    "Shared memory lookup timed out");
                Vec::new()
            }
        };
        match self
            .try_local_home_router(turn, conversation, text, &context, model_window)
            .await?
        {
            LocalReply::Chat => {}
            LocalReply::Notice(message) => {
                self.events
                    .update_turn(conversation, json!({"reply": message}));
                return self.say(turn, conversation, message).await.map(|_| ());
            }
            LocalReply::Complete(reply) => {
                let playback = self.say(turn, conversation, reply.as_str()).await?;
                if playback.completed && !turn.lease.cancel.is_cancelled() {
                    self.ambient
                        .record_exchange(&turn.zone, conversation, text, &reply);
                }
                return Ok(());
            }
        }
        let local_prompt = (!context.is_empty()).then(|| {
            // Memory context can go only to the local model. Only the original
            // user input can be retried across the cloud consent boundary.
            format!(
                "Contexto local de la casa: {}\nConsulta: {text}",
                json!(context)
            )
        });
        let history = self.ambient.chat_turns(&turn.zone);
        let local_system_prompt = speaker_personality.map(|personality| {
            format!(
                "Sos Nexa, un asistente doméstico. Respondé en español, con claridad y brevedad.\nPersonalidad observada: {personality}"
            )
        });
        let has_local_context =
            local_prompt.is_some() || local_system_prompt.is_some() || !history.is_empty();
        let (tx, rx) = mpsc::channel(SPEECH_QUEUE);
        let cancel = turn.lease.cancel.child_token();
        let generate = async {
            let mut segment = String::new();
            let mut truncated = false;
            let mut started = false;
            let mut length = 0usize;
            let mut reply_buf = String::new();
            let mut withheld = false;
            let unsupported = reply_filter(text);
            let request_words = words(text);
            let request = without_name(&request_words);
            let mut emit = |chunk: &str,
                            segment: &mut String,
                            reply_buf: &mut String,
                            started: &mut bool,
                            truncated: &mut bool| {
                if *truncated {
                    return;
                }
                length = length.saturating_add(chunk.len());
                if length > 32 * 1024 {
                    *truncated = true;
                    cancel.cancel();
                    return;
                }
                if withheld {
                    return;
                }
                for character in chunk.chars() {
                    segment.push(character);
                    reply_buf.push(character);
                    if stream_boundary(reply_buf, segment) {
                        if !*started && possible_echo(request, segment) {
                            continue;
                        }
                        // Inspect only the prefix available at this boundary.
                        // A later correction cannot unsay a false success.
                        if unsupported(segment) || (*started && unsupported(reply_buf)) {
                            withheld = true;
                            return;
                        }
                        for part in speech_parts(segment) {
                            if tx.try_send(part.to_owned()).is_err() {
                                *truncated = true;
                                cancel.cancel();
                                return;
                            }
                            *started = true;
                        }
                        segment.clear();
                    }
                }
            };
            let mut result = self
                .stream_reply(
                    turn,
                    conversation,
                    local_system_prompt.as_deref(),
                    &history,
                    local_prompt.as_deref().unwrap_or(text),
                    has_local_context,
                    &cancel,
                    |chunk| {
                        emit(
                            chunk,
                            &mut segment,
                            &mut reply_buf,
                            &mut started,
                            &mut truncated,
                        )
                    },
                )
                .await;
            if result.is_err()
                && !matches!(result, Err(LlmError::Incomplete | LlmError::Cancelled))
                && has_local_context
                && !started
                && segment.is_empty()
                && !cancel.is_cancelled()
            {
                reply_buf.clear();
                result = self
                    .stream_reply(
                        turn,
                        conversation,
                        None,
                        &[],
                        text,
                        false,
                        &cancel,
                        |chunk| {
                            emit(
                                chunk,
                                &mut segment,
                                &mut reply_buf,
                                &mut started,
                                &mut truncated,
                            )
                        },
                    )
                    .await;
            }
            // Speech already delivered in real time cannot be taken back.
            // Never release the pending suffix after an interrupted stream
            // or insert a partial response into the next conversation.
            if result.is_err() {
                segment.clear();
                reply_buf.clear();
            }
            let complete = result.is_ok() && !truncated && !cancel.is_cancelled();
            if complete && (withheld || unsupported(&segment) || unsupported(&reply_buf)) {
                // Discard the untrusted exchange, including any prefix, from
                // chat memory. The fixed notice does not establish a change.
                reply_buf.clear();
                self.events
                    .update_turn(conversation, json!({"reply": WITHOUT_RECEIPT}));
                tx.send(WITHOUT_RECEIPT.into())
                    .await
                    .map_err(|_| Status::cancelled("speech stopped"))?;
            } else if complete && !segment.trim().is_empty() {
                if !started && answer(text, &segment) != segment {
                    segment = REPHRASE.into();
                    reply_buf.clone_from(&segment);
                    self.events
                        .update_turn(conversation, json!({"reply": REPHRASE}));
                }
                for part in speech_parts(&segment) {
                    tx.send(part.to_owned())
                        .await
                        .map_err(|_| Status::cancelled("speech stopped"))?;
                }
            } else if !started && result.is_err() && !cancel.is_cancelled() {
                self.events
                    .update_turn(conversation, json!({"reply": GENERATION_FAILED}));
                tx.send(GENERATION_FAILED.into())
                    .await
                    .map_err(|_| Status::cancelled("speech stopped"))?;
            }
            drop(tx);
            for endpoint in &self.endpoints {
                let remaining = self.llm.cooldown_remaining(&endpoint.id).await;
                if !remaining.is_zero() {
                    self.event(
                        LiveEventKind::Cooldown,
                        "",
                        "",
                        json!({
                            "endpoint_id": endpoint.id, "remaining_ms": remaining.as_millis()
                        }),
                    );
                }
            }
            if truncated {
                return Err(Status::resource_exhausted("speech queue full"));
            }
            Ok(reply_buf)
        };
        let play = self.speak(turn, conversation, Box::pin(ReceiverStream::new(rx)));
        let (spoken, playback) = tokio::try_join!(generate, play)?;
        if playback.completed && !turn.lease.cancel.is_cancelled() && !spoken.trim().is_empty() {
            self.ambient
                .record_exchange(&turn.zone, conversation, text, &spoken);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    async fn stream_reply(
        &self,
        turn: &Turn,
        conversation: &str,
        system_prompt: Option<&str>,
        history: &[ChatTurn],
        prompt: &str,
        local_only: bool,
        cancel: &CancellationToken,
        emit: impl FnMut(&str),
    ) -> Result<(), LlmError> {
        let started = Instant::now();
        let result = if local_only {
            self.llm
                .stream_local_with_history(
                    system_prompt,
                    history,
                    prompt,
                    VOICE_MAX_TOKENS,
                    cancel,
                    emit,
                )
                .await
        } else {
            self.llm
                .stream(prompt, VOICE_MAX_TOKENS, cancel, emit)
                .await
        };
        let latency_ms = started.elapsed().as_millis();
        match &result {
            Ok(endpoint_id) => {
                tracing::info!(route = "llm", room_id = %turn.zone, utterance_id = %conversation,
                latency_ms, endpoint_id, local_only, status = "ok", "Voice route executed")
            }
            Err(error) => {
                let http_status = match error {
                    LlmError::Status(status) => Some(status.as_u16()),
                    _ => None,
                };
                tracing::warn!(route = "llm", room_id = %turn.zone, utterance_id = %conversation,
                    latency_ms, local_only, status = error.code(), http_status, "Voice route failed");
            }
        }
        result.map(|_| ())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_echo_is_replaced() {
        let question = "Nexa, ¿qué comen los peces?";
        for response in [
            "Nexa que comen los peces",
            "«Qué comen los peces»",
            "NEXT UP: qué comen los peces?",
        ] {
            assert_eq!(answer(question, response), REPHRASE);
        }
        for reply in [
            "Los peces comen algas.",
            "¿Qué comen los peces? Depende.",
            "Peces.",
        ] {
            assert_eq!(answer(question, reply), reply);
        }
        assert_eq!(answer("Nexa, buenos días", "Buenos días."), "Buenos días.");
        assert_eq!(answer("Nexa, hola", "Nexa, hola."), REPHRASE);
    }

    #[test]
    fn unrelated_sentences_and_long_prefixes_are_not_delayed() {
        let normalized = words("Nexa, contáme algo sobre aves en primavera.");
        let request = without_name(&normalized);
        assert!(possible_echo(request, "Nexa, contame algo sobre aves."));
        assert!(!possible_echo(
            request,
            "Nexa, contame algo sobre aves. Las aves migran."
        ));
        assert!(!possible_echo(request, "Las aves migran en primavera."));
        assert!(!possible_echo(request, " ... "));
        assert!(!possible_echo(&"a".repeat(1500), &"a".repeat(1024)));
    }

    #[test]
    fn synchronous_speech_never_outgrows_the_queue_even_without_a_consumer() {
        let (tx, _rx) = mpsc::channel(SPEECH_QUEUE);
        let sentence = format!("{}.", "a".repeat(MIN_SENTENCE_BYTES - 1));
        let mut reply = String::new();
        let mut segment = String::new();
        let mut emitted = 0;
        for c in sentence.repeat(1200).chars() {
            reply.push(c);
            segment.push(c);
            if stream_boundary(&reply, &segment) {
                for part in speech_parts(&segment) {
                    tx.try_send(part.to_string()).expect("bounded prefix");
                    emitted += part.len();
                }
                segment.clear();
            }
        }
        assert_eq!(
            emitted,
            STREAM_PREFIX_BYTES / sentence.len() * sentence.len()
        );
        assert_eq!(emitted + segment.len(), reply.len());
        assert!(segment.len() > STREAM_PREFIX_BYTES);
        assert_eq!(speech_parts(&segment).collect::<String>(), segment);
    }

    #[test]
    fn uncertain_punctuation_is_not_a_speech_boundary() {
        for s in [
            "El informe que preparó la Sra.",
            "Por ejemplo, «Ya apagué la luz del escritorio.",
            "Una explicación útil, pero incompleta\n",
        ] {
            assert!(!stream_boundary(s, s));
        }
        let complete = "Por ejemplo, «Ya apagué la luz del escritorio. Ahora podemos dormir».";
        assert!(stream_boundary(complete, complete));
    }

    #[test]
    fn speech_chunks_preserve_utf8_and_transport_bounds_after_review() {
        assert_eq!(speech_parts("").count(), 0);
        for text in [
            "Último tren del día.".to_owned(),
            "Una explicación legítima. ".repeat(74),
            "🛤".repeat(344),
            format!("{} Está todo bien.", "a".repeat(1023)),
        ] {
            let parts: Vec<_> = speech_parts(&text).collect();
            assert!(parts.iter().all(|p| !p.is_empty() && p.len() <= 1024));
            assert_eq!(parts.concat(), text);
        }
    }

    #[test]
    fn parses_plain_and_fenced_llm_home_decisions() {
        let fenced = "```json\n{\"action\":{\"entity_id\":\"light.grupo_escritorio\",\"operation\":\"brightness\",\"params\":{\"brightness_pct\":50}},\"confidence\":0.92,\"reply\":\"Puse la luz al 50%.\"}\n```";
        let decision = parse_llm_home_decision(fenced).expect("fenced JSON must parse");
        let action = decision.action.expect("action present");
        assert_eq!(action.entity_id, "light.grupo_escritorio");
        assert_eq!(action.operation, "brightness");
        let params = flatten_params(&action.params).expect("params flatten");
        assert_eq!(params.get("brightness_pct").map(String::as_str), Some("50"));
        assert!(crate::home::typed_operation(&action.operation, &params).is_ok());
        assert!((decision.confidence - 0.92).abs() < 1e-6);
        assert_eq!(decision.reply.as_deref(), Some("Puse la luz al 50%."));
    }

    #[test]
    fn blocks_security_domains_even_if_proposed_by_llm() {
        assert!(is_disallowed_security_entity("lock.puerta_entrada"));
        assert!(is_disallowed_security_entity("alarm_control_panel.casa"));
        assert!(!is_disallowed_security_entity("light.grupo_escritorio"));
    }

    #[test]
    fn distinguishes_readonly_state_queries_from_natural_requests() {
        assert!(is_readonly_state_query("¿Está encendida la luz?"));
        assert!(is_readonly_state_query("quedo prendida la luz del living"));
        assert!(is_readonly_state_query("¿Cómo está el aire?"));
        assert!(!is_readonly_state_query("Tengo poca luz acá"));
        assert!(!is_readonly_state_query(
            "¿Podés prender la luz del escritorio?"
        ));
    }

    #[test]
    fn excludes_non_mic_other_room_scenes_from_home_catalog() {
        let rooms: Vec<String> = CANONICAL_ROOM_SLUGS
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        assert!(is_other_room_scene("balcon_descanso", "living", &rooms));
        assert!(is_other_room_scene("bano_noche", "living", &rooms));
        assert!(is_other_room_scene("escalera_tarde", "living", &rooms));
        assert!(!is_other_room_scene("living_descanso", "living", &rooms));
        assert!(!is_other_room_scene("cine", "living", &rooms));
        assert!(!is_other_room_scene("escalera_tarde", "hall", &rooms));
    }
}
