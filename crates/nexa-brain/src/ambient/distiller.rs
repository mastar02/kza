use std::{borrow::Cow, time::Duration};

use nexa_proto::v1::{self, Permission};
use serde::Deserialize;
use serde_json::Value;
use tracing::{info, warn};

use super::session::stitch_transcript;
use crate::{Brain, ambient::ClosedSession, pipeline::llm::strip_json_fences};

const DISTILL_TIMEOUT: Duration = Duration::from_secs(20);
const MAX_FACTS_PER_SESSION: usize = 5;
const MAX_PERSONALITIES_PER_SESSION: usize = 4;
const MAX_FACT_CHARS: usize = 256;
const MAX_TURN_DISTILL_CHARS: usize = 640;
const MAX_DISTILL_TRANSCRIPT_CHARS: usize = 7_500;
const MAX_SUMMARY_BYTES: usize = 4096;

const DISTILLER_SYSTEM_PROMPT: &str = "Sos un destilador de memoria doméstica local. Analizás una conversación ambiental en español y devolvés EXCLUSIVAMENTE JSON válido sin markdown:\n{\"facts\":[{\"content\":\"hecho concreto y duradero en <=256 caracteres\",\"category\":\"preferencia|hogar|rutina|recordatorio|general\"}],\"personalities\":[{\"profile_id\":\"id exacto si aparece como [perfil:<id>]\",\"summary\":{\"tone\":\"...\",\"style\":\"...\",\"interests\":[\"...\"]}}]}\nReglas:\n1. Máximo 5 facts relevantes y no triviales (no guardes saludos ni ruido).\n2. Máximo 4 personalities, SOLO para profile_id explícitamente vistos en [perfil:<id>] (nunca inventes IDs ni incluyas hablantes anónimos).\n3. Si no hay hechos ni rasgos claros, devolvé {\"facts\":[],\"personalities\":[]}.";

#[derive(Debug, Deserialize)]
struct DistilledPayload {
    #[serde(default)]
    facts: Vec<DistilledFact>,
    #[serde(default)]
    personalities: Vec<DistilledPersonality>,
}

#[derive(Debug, Deserialize)]
struct DistilledFact {
    content: String,
    #[serde(default = "default_category")]
    category: String,
}

fn default_category() -> String {
    "general".to_owned()
}

#[derive(Debug, Deserialize)]
struct DistilledPersonality {
    profile_id: String,
    summary: Value,
}

fn parse_distilled_payload(raw: &str) -> Option<DistilledPayload> {
    let clean = strip_json_fences(raw);
    if let Ok(parsed) = serde_json::from_str::<DistilledPayload>(clean) {
        return Some(parsed);
    }
    let start = clean.find('{')?;
    let end = clean.rfind('}')?;
    (end > start)
        .then(|| serde_json::from_str::<DistilledPayload>(&clean[start..=end]).ok())
        .flatten()
}

fn operator_actor(permissions: &[Permission]) -> v1::ActorContext {
    v1::ActorContext {
        subject: "nexa-brain".into(),
        role: v1::Role::Operator as i32,
        permissions: permissions.iter().map(|p| *p as i32).collect(),
        ..Default::default()
    }
}

pub(crate) fn should_distill(session: &ClosedSession) -> bool {
    let Some((first, rest)) = session.turns.split_first() else {
        return false;
    };
    // Splitting anonymous text at capture boundaries must not turn one short
    // intervention into two, or count repeated pre-roll towards the word floor.
    // This temporary count never replaces the original lines sent to the model.
    let mut intervention = Cow::Borrowed(first.text.as_str());
    for next in rest {
        if !next.continues_segment
            || matches!((&first.matched_profile_id, &next.matched_profile_id),
                (Some(a), Some(b)) if a != b)
            || intervention.split_whitespace().count() >= 20
        {
            return true;
        }
        intervention = Cow::Owned(stitch_transcript(&intervention, &next.text));
    }
    intervention.split_whitespace().count() >= 20
}

impl Brain {
    // A closed window may have waited in the queue or crossed a pause/resume
    // while local inference was running. Recheck before each derived write.
    async fn ambient_window_allowed(&self, session: &ClosedSession) -> bool {
        if !self.review.permits_legacy() {
            return false;
        }
        let Ok(control) = self.ambient_control().await else {
            return false;
        };
        control.revision == session.control_revision
            && session.turns.iter().all(|turn| {
                nexa_proto::ambient_observation_allowed(&control, turn.captured_at_unix_ms)
            })
            && !self.ambient.is_erased(&session.conversation_id)
    }

    pub(crate) async fn distill_closed_session(&self, session: ClosedSession) {
        if !should_distill(&session) || !self.ambient_window_allowed(&session).await {
            return;
        }
        let Some(memory) = self.memory.as_deref() else {
            return;
        };

        let mut lines = Vec::with_capacity(session.turns.len());
        let mut total_chars = 0_usize;
        for turn in &session.turns {
            let speaker = turn
                .matched_profile_id
                .as_deref()
                .map_or_else(|| "anon".to_owned(), |id| format!("perfil:{id}"));
            let text: String = turn
                .text
                .trim()
                .chars()
                .take(MAX_TURN_DISTILL_CHARS)
                .collect();
            let line = format!("[{speaker}] {text}");
            let line_chars = line.chars().count();
            if !lines.is_empty() && total_chars + line_chars + 1 > MAX_DISTILL_TRANSCRIPT_CHARS {
                break;
            }
            total_chars = total_chars.saturating_add(line_chars + usize::from(!lines.is_empty()));
            lines.push(line);
        }
        let transcript = lines.join("\n");
        if transcript.trim().is_empty() {
            return;
        }
        let prompt = match session
            .prior_context
            .as_deref()
            .map(str::trim)
            .filter(|ctx| !ctx.is_empty())
        {
            Some(ctx) => format!(
                "Habitación: {} (ventana #{})\nContexto previo de esta misma conversación (no repitas hechos ya registrados):\n{ctx}\nConversación:\n{transcript}",
                session.room_id, session.window_index
            ),
            None => format!(
                "Habitación: {} (ventana #{})\nConversación:\n{transcript}",
                session.room_id, session.window_index
            ),
        };
        let cancel = self.shutdown.child_token();
        let llm_future = self.llm.complete_local_with_system(
            DISTILLER_SYSTEM_PROMPT,
            &prompt,
            512,
            0.1,
            &cancel,
        );
        let raw = match tokio::time::timeout(DISTILL_TIMEOUT, llm_future).await {
            Ok(Ok((_, raw))) => raw,
            Ok(Err(error)) => {
                warn!(
                    conversation_id = %session.conversation_id,
                    room_id = %session.room_id,
                    status = error.code(),
                    "Ambient distiller local LLM failed"
                );
                return;
            }
            Err(_) => {
                warn!(
                    conversation_id = %session.conversation_id,
                    room_id = %session.room_id,
                    "Ambient distiller timed out"
                );
                return;
            }
        };
        if !self.ambient_window_allowed(&session).await {
            return;
        }
        let Some(payload) = parse_distilled_payload(&raw) else {
            warn!(
                conversation_id = %session.conversation_id,
                room_id = %session.room_id,
                "Ambient distiller returned invalid JSON"
            );
            return;
        };

        let facts: Vec<(String, String)> = payload
            .facts
            .into_iter()
            .filter_map(|fact| {
                let content: String = fact.content.trim().chars().take(MAX_FACT_CHARS).collect();
                if content.is_empty() {
                    return None;
                }
                let category: String = fact.category.trim().chars().take(64).collect::<String>();
                let category = if category.is_empty() {
                    default_category()
                } else {
                    category
                };
                Some((content, category))
            })
            .take(MAX_FACTS_PER_SESSION)
            .collect();

        let mut stored_fact_contents = Vec::new();
        if !facts.is_empty() {
            let texts: Vec<String> = facts.iter().map(|(content, _)| content.clone()).collect();
            match self.ml.embed_text(v1::EmbedTextRequest { texts }).await {
                Ok(batch) if batch.vectors.len() == facts.len() => {
                    for ((content, category), vector) in facts.into_iter().zip(batch.vectors) {
                        if !self.ambient_window_allowed(&session).await {
                            return;
                        }
                        if vector.values.is_empty()
                            || vector.values.len() > 4096
                            || !vector.values.iter().all(|v| v.is_finite())
                        {
                            continue;
                        }
                        let req = v1::StoreFactRequest {
                            conversation_id: session.conversation_id.clone(),
                            owner_user_id: String::new(),
                            content: content.clone(),
                            category,
                            embedding: vector.values,
                            actor: Some(operator_actor(&[Permission::MemoryReview])),
                            proposed: true,
                        };
                        let Some(_legacy) = self.review.legacy_observation().await else {
                            return;
                        };
                        match memory.store_fact(req).await {
                            Ok(_) => stored_fact_contents.push(content),
                            Err(error) => warn!(
                                conversation_id = %session.conversation_id,
                                code = ?error.code(),
                                "Failed to store distilled proposed fact"
                            ),
                        }
                    }
                }
                Ok(_) => warn!(
                    conversation_id = %session.conversation_id,
                    "Ambient distiller embedding count mismatch"
                ),
                Err(error) => warn!(
                    conversation_id = %session.conversation_id,
                    code = ?error.code(),
                    "Ambient distiller embed_text failed"
                ),
            }
        }
        if !stored_fact_contents.is_empty() {
            self.ambient.record_window_summary(
                &session.room_id,
                &session.conversation_id,
                &stored_fact_contents,
            );
        }

        let mut stored_personalities = 0_usize;
        for item in payload
            .personalities
            .into_iter()
            .filter(|entry| {
                session.matched_profiles.contains(&entry.profile_id) && entry.summary.is_object()
            })
            .take(MAX_PERSONALITIES_PER_SESSION)
        {
            if !self.ambient_window_allowed(&session).await {
                return;
            }
            let summary_json = item.summary.to_string();
            if summary_json.len() > MAX_SUMMARY_BYTES {
                continue;
            }
            let req = v1::UpsertVoicePersonalityRequest {
                profile_id: item.profile_id,
                summary_json,
                source_conversation_id: session.conversation_id.clone(),
                actor: Some(operator_actor(&[
                    Permission::MemoryReview,
                    Permission::VoicesReview,
                ])),
            };
            let Some(_legacy) = self.review.legacy_observation().await else {
                return;
            };
            match memory.upsert_voice_personality(req).await {
                Ok(_) => stored_personalities = stored_personalities.saturating_add(1),
                Err(error) => warn!(
                    conversation_id = %session.conversation_id,
                    code = ?error.code(),
                    "Failed to upsert distilled voice personality"
                ),
            }
        }
        info!(
            conversation_id = %session.conversation_id,
            room_id = %session.room_id,
            window_index = session.window_index,
            is_final = session.is_final,
            turns = session.turns.len(),
            facts = stored_fact_contents.len(),
            personalities = stored_personalities,
            "Ambient session distilled"
        );
    }
}
