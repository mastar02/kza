mod desk;

use std::ops::ControlFlow;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use nexa_nlu::{
    gate::{GateContext, SttConfidence},
    grammar::HomeCommand,
    household::{HouseholdFamily, HouseholdIntent, HouseholdOperation},
    normalize::{normalize_utterance, words},
    router_engine::{IndirectLightForm, Route, RouteContext, RoutedTurn},
    world,
};
use nexa_proto::v1::{
    AudioUtterance, LiveEventKind, ReleaseRejectedWakeRequest, SttMode, TranscribeResponse,
    UtteranceKind,
};
use serde_json::json;
use tonic::Status;

use crate::{Brain, home::VoiceOrigin};

use super::{
    Turn,
    compound::JointLamp,
    followup::{LightTurn, Previous, WindowKind},
    pending_light::{Arrival, Stamp},
};

/// Minimum Whisper avg_logprob for uncorroborated SlowLlm transcripts lacking a wake word.
/// Live captures showed real commands at [-0.69, -0.34] and non-speech hallucinations at <= -1.20.
const MIN_UNCORROBORATED_LLM_LOGPROB: f32 = -1.10;
const HIGH_CONFIDENCE_ACOUSTIC_WAKE: f32 = 0.92;
// Extra evidence for bounded recovery only. Never lower the configured
// wake floor or accept a late action after waiting for a peer and STT.
pub(super) const RECOVERY_MAX_AGE_MS: u64 = 10_000;
const RECOVERY_MAX_SILENCE: f32 = 0.10;
const RECOVERY_MIN_LOGPROB: f32 = -0.60;
const RECOVERY_COMPRESSION: std::ops::RangeInclusive<f32> = 0.1..=2.0;
// Local state questions are independent of the one-use light continuation.
const LOCAL_STATE_WAKE_FLOOR: f32 = 0.60;
const SAME_ROOM_LIGHT_FLOOR: f32 = 0.55;
const MODAL_LIGHT_WAKE_FLOOR: f32 = 0.60;

// Additional requirements below the ordinary state floor. Check the whole
// transcript before any name or prefix can be stripped by the router.
fn clear_local_light_question(utterance: &AudioUtterance, stt: &TranscribeResponse) -> bool {
    if !(SAME_ROOM_LIGHT_FLOOR..LOCAL_STATE_WAKE_FLOOR).contains(&utterance.wake_score)
        || !(0.0..=0.03).contains(&stt.no_speech_prob)
        || !(-0.45..=0.0).contains(&stt.avg_logprob)
    {
        return false;
    }
    let text = nexa_nlu::normalize::normalize_utterance(&stt.text);
    let body = text.strip_prefix('¿').unwrap_or(&text);
    let body = body.strip_suffix(['?', '.']).unwrap_or(body);
    let Some((prefix, room)) = body.trim().rsplit_once(' ') else {
        return false;
    };
    room == utterance.room_id
        && matches!(
            (nexa_nlu::normalize::fold(prefix).as_str(), room),
            (
                "como esta la luz del" | "como esta la luz de el" | "como esta la luz en el",
                "escritorio" | "living" | "hall"
            ) | (
                "como esta la luz de la" | "como esta la luz en la",
                "cocina"
            )
        )
}

fn recent_wake(utterance: &AudioUtterance, now_ms: u64) -> bool {
    utterance.captured_at_unix_ms != 0
        && now_ms
            .checked_sub(utterance.captured_at_unix_ms)
            .is_some_and(|age| age < RECOVERY_MAX_AGE_MS)
}

pub(super) fn recovery_evidence(
    utterance: &AudioUtterance,
    stt: &TranscribeResponse,
    now_ms: u64,
) -> bool {
    recent_wake(utterance, now_ms)
        && (0.0..=1.0).contains(&utterance.wake_score)
        && utterance.rms.is_finite()
        && utterance.rms > 0.0
        && utterance.rms <= 1.0
        && (0.0..=RECOVERY_MAX_SILENCE).contains(&stt.no_speech_prob)
        && (RECOVERY_MIN_LOGPROB..=0.0).contains(&stt.avg_logprob)
        && RECOVERY_COMPRESSION.contains(&stt.compression_ratio)
}

fn contains_wake_word(text: &str) -> bool {
    // Match explicit Nexa wake variants; intentionally exclude common nouns like "casa".
    words(text).split_whitespace().any(is_wake_variant)
}

fn is_wake_variant(word: &str) -> bool {
    matches!(
        word,
        "nexa"
            | "nexia"
            | "neza"
            | "nexta"
            | "nesa"
            | "neska"
            | "nexca"
            | "nexo"
            | "kaza"
            | "alexa"
            | "next"
            | "necks"
    )
}

fn other_assistant(word: &str) -> bool {
    (word != "nexa" && is_wake_variant(word)) || matches!(word, "siri" | "google" | "nexus")
}

// Both readings have already been folded with words(). Remove terminal
// courtesies only for vetoes, never to recognize a new instruction.
fn without_courtesies(mut text: &str) -> &str {
    loop {
        let shorter = nexa_nlu::normalize::without_terminal_courtesy(text);
        if shorter.len() == text.len() {
            return text;
        }
        text = shorter;
    }
}

fn foreign_recipient(text: &str) -> bool {
    without_courtesies(text)
        .split_whitespace()
        .next_back()
        .is_some_and(other_assistant)
}

// A recognizer can omit a pause or move a name from the end to the
// middle of a command. Start after the first token: address() checks
// the opening (including the special, separately verified "next up").
// This can veto typed routes and model proposals. It must never prevent
// delivery of an otherwise valid title, message or non-actionable chat.
fn rival_inside(plain: &str) -> bool {
    plain.split_whitespace().skip(1).any(other_assistant)
}

// Read-only household intents can disclose lists, reminders, calendar
// entries or integration details. Only these narrow local queries can
// stand alone without an initial name.
fn read_only_route(route: &Route) -> bool {
    matches!(
        route,
        Route::Time(_) | Route::HomeState(_) | Route::Weather(_)
    )
}

// Only for the handoff of an already admitted local switch. A household
// Query can have an arbitrary suffix. In particular, a change of mind or
// a quoted command must not keep an unsent switch alive. This is never
// a test of whether an unnamed query may be answered.
fn reminder_question(raw: &str) -> bool {
    let text = normalize_utterance(raw);
    if address(&text) != Address::Nexa {
        return false;
    }
    let Some(body) = text.strip_prefix('¿').unwrap_or(&text).strip_prefix("nexa") else {
        return false;
    };
    // Avoid treating a quoted speaker label ("Nexa: ...") as
    // independent evidence to keep an unsent switch alive.
    let body = body.trim_start_matches([' ', ',', '.', '!', '…']);
    let body = body
        .strip_prefix('¿')
        .unwrap_or(body)
        .trim_end_matches(['?', '.'])
        .trim();
    matches!(
        body.strip_prefix("qué ")
            .or_else(|| body.strip_prefix("que ")),
        Some("recordatorios tengo" | "recordatorios tengo pendientes")
    )
}

fn reminder_read(route: &Route) -> bool {
    matches!(route, Route::Household(i)
        if i.family == HouseholdFamily::Reminder && i.operation == HouseholdOperation::Query)
}

// The household grammar can accept a question followed by arbitrary
// text. Suppress the reply for common terminal withdrawals of this
// particular question, including qualifiers before a correction. A
// bare final "no" is ambiguous. Prefer a neutral reply in that case.
fn withdrawn_reminder_read(raw: &str) -> bool {
    let normalized = words(raw);
    let body = normalized.strip_prefix("nexa ").unwrap_or(&normalized);
    let body = strip_read_courtesies(body);
    // Match only the complete request. An arbitrary title before
    // "mejor no" is not evidence that the speaker changed their mind.
    let Some(rest) = body
        .strip_prefix("que recordatorios tengo ")
        .or_else(|| body.strip_prefix("leeme los recordatorios "))
        .or_else(|| body.strip_prefix("lee los recordatorios "))
        .or_else(|| body.strip_prefix("leeme mis recordatorios "))
    else {
        return false;
    };
    let tail = rest.strip_prefix("pendientes ").unwrap_or(rest);
    let tail = ["para hoy ", "para manana ", "hoy ", "manana "]
        .iter()
        .find_map(|when| tail.strip_prefix(when))
        .unwrap_or(tail);
    withdrawal(without_courtesies(strip_read_courtesies(tail)))
}

fn strip_read_courtesies(mut text: &str) -> &str {
    while let Some(rest) = text
        .strip_prefix("por favor ")
        .or_else(|| text.strip_prefix("porfa "))
    {
        text = rest;
    }
    text
}

fn withdrawal(tail: &str) -> bool {
    let no = tail.starts_with("no ");
    let tail = tail.trim_start_matches("no ");
    matches!(
        tail.strip_prefix("mejor ").unwrap_or(tail),
        "no" | "deja"
            | "dejala asi"
            | "dejalo asi"
            | "olvidalo"
            | "olvidate"
            | "cancelalo"
            | "cancela"
            | "cancela eso"
    ) || (no && tail == "importa")
}

// Only called for a typed read. A short headline can bypass the normal
// shadow veto, and an arbitrary suffix may be treated as a list or timer
// label. A clear correction in either reading vetoes the reply, even when
// the first reading only contained the question. Never strip the suffix
// and execute a reinterpreted command.
fn withdrawn_query(route: &Route, primary: &str, shadow: &str) -> bool {
    if !matches!(route, Route::Household(i) if i.operation == HouseholdOperation::Query) {
        return false;
    }
    [primary, shadow].into_iter().any(|text| {
        let text = without_courtesies(text);
        // Do not turn a title such as "Mejor no" into a cancellation.
        // For an arbitrary label require an explicit negative correction.
        text.rsplit_once(" no ")
            .is_some_and(|(head, _)| withdrawal(&text[head.len() + 1..]))
            || (reminder_read(route) && withdrawn_reminder_read(text))
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Address {
    Nexa,
    Split,
    Other,
    Absent,
}

// A courtesy can introduce another assistant or a whole quoted request.
// Distinguish a quote after a preamble from a direct quote: a named question
// about a quotation may still receive an ordinary non-actionable answer.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Prefix {
    Plain,
    Other,
    QuotedRequest,
}

fn prefix(text: &str) -> Prefix {
    let folded = nexa_nlu::normalize::fold(text);
    let mut rest = folded.as_str();
    let boundary = |c: char| !c.is_alphanumeric() && c != '_';
    const QUOTES: &[char] = &[
        '«', '»', '“', '”', '‘', '’', '"', '\'', '`', '＂', '＇', '„', '‹', '›',
    ];
    let mut modal = false;
    loop {
        let body = rest.trim_start_matches(boundary);
        if rest[..rest.len() - body.len()].contains(QUOTES) {
            return if modal {
                Prefix::QuotedRequest
            } else {
                Prefix::Other
            };
        }
        let (word, tail) = body.split_at(body.find(boundary).unwrap_or(body.len()));
        if word.is_empty() {
            return Prefix::Plain;
        }
        if other_assistant(word) || word == "casa" {
            return Prefix::Other;
        }
        match word {
            "por" => {
                // Skip only the pair, never a free preposition ("por casa").
                let next = tail.trim_start_matches(boundary);
                if tail[..tail.len() - next.len()].contains(QUOTES) {
                    // A quoted object of "por" can be an ordinary subject
                    // of conversation. Never promote the quote to an action.
                    return if next.split(boundary).next().is_some_and(other_assistant) {
                        Prefix::Other
                    } else {
                        Prefix::QuotedRequest
                    };
                }
                let Some(courtesy @ ("favor" | "fa")) = next.split(boundary).next() else {
                    return Prefix::Plain;
                };
                rest = &next[courtesy.len()..];
                continue;
            }
            "podes" | "podrias" | "puedes" | "podras" | "queres" | "quieres" => modal = true,
            // Even punctuation outside the household parser's short list
            // can precede a quoted request. This pass can only veto.
            "me" | "nos" | "le" | "les" | "no" | "nexa" | "ok" | "hey" => (),
            filler if nexa_nlu::normalize::ADDRESS_FILLERS.contains(&filler) => (),
            _ => return Prefix::Plain,
        }
        rest = tail;
    }
}

fn address(text: &str) -> Address {
    inspect_address(text).0
}

// "Casa" is also an ordinary destination ("la luz de casa"). Only
// count a separate vocative here, before words() erases the pauses.
// Literal reminder titles and announcements keep their content.
fn separate_house_address(text: &str) -> bool {
    text.split([',', ';', ':', '—', '–', '…', '!', '?', '.', '-'])
        .skip(1)
        .any(|clause| without_courtesies(&words(clause)) == "casa")
}

// Keep exact verification separate from negative evidence. Neither the
// folded preamble nor the second reader can supply a missing wake word.
fn inspect_address(text: &str) -> (Address, bool) {
    const PAUSE: &[char] = &[' ', ',', '.', '!', ':', ';', '-', '—', '–', '…', '?'];
    let (name, body) = if let Some(body) = text.strip_prefix("next up, ") {
        (Address::Split, body)
    } else {
        let text = text.strip_prefix(['¡', '¿']).unwrap_or(text);
        if let Some(body) = text.strip_prefix("nexa")
            && body.starts_with(PAUSE)
        {
            let body = body
                .trim_start_matches(PAUSE)
                .trim_start_matches(['¡', '¿']);
            if words(body).split_whitespace().all(|word| word == "nexa") {
                return (Address::Absent, false);
            }
            (Address::Nexa, body)
        } else {
            (Address::Absent, text)
        }
    };
    let cue = prefix(body);
    if cue == Prefix::Other
        || body
            .rsplit_once(',')
            .is_some_and(|(_, tail)| other_assistant(&words(tail)))
    {
        return (Address::Other, false);
    }
    (name, cue == Prefix::QuotedRequest)
}

// During an active ring the household parser also recognizes anonymous
// "listo". Only the literal request is safe in private or guest mode.
// Keep quotes, negation and question marks significant in both readings.
fn named_ring_stop(text: &str) -> bool {
    let Some(body) = ["nexa, ", "nexa ", "nexa. ", "nexa! ", "¡nexa! "]
        .iter()
        .find_map(|prefix| text.strip_prefix(prefix))
    else {
        return false;
    };
    matches!(
        nexa_nlu::normalize::without_terminal_courtesy(body),
        "listo" | "listo." | "listo!" | "¡listo!"
    )
}

// Matching device plans are not independent evidence of a missing noun.
// Check each typed part before preflight or deduplication. Literal intercom
// and reminder contents do not authorize a device operation.
fn missing_switch_object(route: &Route, text: &str) -> bool {
    use nexa_nlu::grammar::{Domain, unbound_switch_pronoun};
    let missing = |command: &HomeCommand, body: &str| {
        command.domain == Domain::Light && unbound_switch_pronoun(body)
    };
    match route {
        Route::Domotics(command) => missing(command, text),
        Route::Compound(plan) => plan.parts.iter().any(|part| {
            part.command
                .as_ref()
                .is_some_and(|command| missing(command, &part.segment))
        }),
        _ => false,
    }
}

// The same cut may leave the article separate and fall through to chat.
// Only a literal imperative followed by a dangling article can match.
fn dangling_article(plain: &str) -> bool {
    let body = plain.strip_prefix("nexa ").unwrap_or(plain);
    matches!(
        body.split_once(' '),
        Some((
            "apaga" | "apagame" | "prende" | "prendeme" | "encende" | "encendeme" | "enciende",
            "la" | "el" | "las" | "los"
        ))
    )
}

fn is_bare_clitic_command(text: &str) -> bool {
    let normalized = words(text);
    let mut tokens = normalized.split_whitespace();
    let Some(first) = tokens.next() else {
        return false;
    };
    tokens.next().is_none()
        && matches!(
            first,
            "apagala"
                | "apagalo"
                | "apagarla"
                | "apagarlo"
                | "prendela"
                | "prendelo"
                | "prenderla"
                | "prenderlo"
                | "encendela"
                | "encendelo"
                | "encenderla"
                | "encenderlo"
                | "bajala"
                | "bajalo"
                | "subila"
                | "subilo"
                | "ponela"
                | "ponelo"
        )
}

fn should_drop_unverified_wake(
    wake: bool,
    wake_score: f32,
    corroborated: bool,
    stt_text: &str,
    ring_stop: bool,
) -> bool {
    wake && !ring_stop
        && !corroborated
        && !contains_wake_word(stt_text)
        && (!wake_score.is_finite() || wake_score < HIGH_CONFIDENCE_ACOUSTIC_WAKE)
}

// Only bounded technical fields for the resolved-route trace. The original
// turn event and the admission decision do not consume this projection.
struct RouteChecks {
    corroborated: bool,
    multi_rate_gate: Option<&'static str>,
    state_check: Option<&'static str>,
    wake_evidence_veto: bool,
    wake_gate: Option<&'static str>,
}

impl RouteChecks {
    fn rejected_wake(
        &self,
        kind: UtteranceKind,
        admitted: bool,
        reason: &str,
    ) -> (Option<&'static str>, Option<&'static str>) {
        if admitted
            || reason != "unverified_wake"
            || !matches!(
                kind,
                UtteranceKind::Command
                    | UtteranceKind::FollowUp
                    | UtteranceKind::RecoveredCommand
                    | UtteranceKind::MultiRateWake
            )
        {
            return (None, None);
        }
        // A new gate needs explicit review before exposure. Never report
        // evidence alone if a second, unrecognized condition also fired.
        match self.wake_gate {
            Some(
                "unverified_ring_stop"
                | "unverified_split_name"
                | "unverified_followup"
                | "missing_initial_name"
                | "conflicting_address",
            ) => {
                let stage = if self.wake_evidence_veto {
                    "evidence_and_gate"
                } else {
                    "gate_only"
                };
                (Some(stage), self.wake_gate)
            }
            None if self.wake_evidence_veto => (Some("evidence_only"), None),
            _ => (None, None),
        }
    }

    fn trace(&self, utterance: &AudioUtterance, path: &str, admitted: bool, reason: &str) {
        let (wake_stage, wake_gate) = self.rejected_wake(utterance.kind(), admitted, reason);
        tracing::info!(
            room_id = %utterance.room_id,
            utterance_id = %utterance.utterance_id,
            path,
            admitted,
            reason,
            corroborated = self.corroborated,
            multi_rate_gate = self.multi_rate_gate,
            state_check = self.state_check,
            wake_stage,
            wake_gate,
            "NLU route resolved"
        );
    }
}

fn should_drop_unverified_followup(
    follow_up: bool,
    corroborated: bool,
    avg_logprob: f32,
    stt_text: &str,
    ring_stop: bool,
) -> Option<&'static str> {
    if !follow_up || ring_stop || corroborated || contains_wake_word(stt_text) {
        return None;
    }
    if avg_logprob.is_finite() && avg_logprob < MIN_UNCORROBORATED_LLM_LOGPROB {
        return Some("low_confidence_followup");
    }
    if is_bare_clitic_command(stt_text) {
        return Some("ambiguous_followup_clitic");
    }
    None
}

// A recognizer can preserve the name and collapse a full order to one
// unrelated word. Do not ask a generative model to infer a missing action.
fn weak_named_fragment(route: &Route, stt: &TranscribeResponse) -> bool {
    if !matches!(route, Route::SlowLlm)
        || !stt.avg_logprob.is_finite()
        || stt.avg_logprob >= MIN_UNCORROBORATED_LLM_LOGPROB
    {
        return false;
    }
    let plain = words(&stt.text);
    let mut tokens = plain.split_whitespace();
    tokens.next() == Some("nexa") && tokens.count() == 1
}

// words() erases questions, quotes and punctuation-only secondary reads.
// Keep the fragment classification on failure so the model never takes over.
fn permits_weak_repeat(utterance: &AudioUtterance, text: &str) -> bool {
    !utterance.continues_segment
        && utterance.parakeet_shadow_text.is_empty()
        && plain_fragment(text)
}

fn plain_fragment(text: &str) -> bool {
    !text.contains(['¿', '?', '«', '»', '“', '”', '‘', '’', '"', '\'', '`'])
}

fn should_drop_low_confidence_llm(route: &Route, avg_logprob: f32, stt_text: &str) -> bool {
    matches!(route, Route::SlowLlm)
        && avg_logprob.is_finite()
        && avg_logprob < MIN_UNCORROBORATED_LLM_LOGPROB
        && !contains_wake_word(stt_text)
}

/// Opt-in operator diagnostics flag (off by default) to log voice transcripts and LLM decisions.
pub(super) fn debug_voice_transcripts() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("NEXA_DEBUG_VOICE_TRANSCRIPTS")
            .ok()
            .is_some_and(|value| {
                matches!(
                    value.trim().to_ascii_lowercase().as_str(),
                    "1" | "true" | "yes" | "on"
                )
            })
    })
}

enum ConfirmedLight {
    Switch,
    Adjustment,
}

fn changes_household(intent: &HouseholdIntent) -> bool {
    !matches!(
        intent.operation,
        HouseholdOperation::Query | HouseholdOperation::Clarify
    )
}

fn requests_effect(route: &Route) -> bool {
    match route {
        Route::Domotics(_) => true,
        Route::Household(intent) => changes_household(intent),
        Route::Compound(intent) => intent.parts.iter().any(|part| {
            part.command.is_some() || part.intent.as_ref().is_some_and(changes_household)
        }),
        _ => false,
    }
}

fn same_household_action(
    a: &HouseholdIntent,
    left: &str,
    b: &HouseholdIntent,
    right: &str,
) -> bool {
    if a.family != b.family || a.operation != b.operation || a.reason != b.reason {
        return false;
    }
    if a.family == HouseholdFamily::Intercom {
        // Intercom reads its destination and message from the original
        // transcript. Matching byte offsets alone cannot establish either.
        let Some(((a_start, a_end), (b_start, b_end))) = a.literal_span.zip(b.literal_span) else {
            return false;
        };
        return left
            .get(..a_start)
            .zip(right.get(..b_start))
            .is_some_and(|(a, b)| words(a) == words(b))
            && left
                .get(a_start..a_end)
                .zip(right.get(b_start..b_end))
                .is_some_and(|(a, b)| normalize_utterance(a) == normalize_utterance(b));
    }
    // This is the exact value submitted to tasks::voice_household.
    words(&a.complement) == words(&b.complement)
}

/// Refusals can be answered without waiting. A model proposal can only
/// result in an effect after positive evidence for this stream and turn.
#[derive(Clone, Copy)]
pub(super) struct ModelActionWindow {
    deadline_ms: u64,
    quiet_generation: Option<u64>,
}

impl ModelActionWindow {
    pub(super) fn expired(self, now: u64) -> bool {
        now >= self.deadline_ms
    }

    pub(super) fn allows(self, now: u64, generation: u64) -> bool {
        !self.expired(now) && self.quiet_generation == Some(generation)
    }
}

pub(super) enum VoiceDrop {
    Silent,
    ReleaseWake(ReleaseRejectedWakeRequest),
}

// A reservation is transferred once, outside the command passed to
// respond(). Dropping a prepared result drops the Turn and frees its zone.
pub(super) enum VoiceStart {
    IdleOnly,
    Reserved(Turn),
    Replace(Arrival),
}

pub(super) struct PreparedVoice {
    routed: RoutedTurn,
    joint: Option<Box<JointLamp>>,
    transcript: String,
    admitted: bool,
    private_turn: bool,
    notice: Option<&'static str>,
    light: Option<Arc<LightTurn>>,
    review_after_confirmation: bool,
    origin: VoiceOrigin,
    model_window: Option<ModelActionWindow>,
}

impl PreparedVoice {
    fn independent_reminder_read(&self, u: &AudioUtterance, ordinary_shadow: bool) -> bool {
        reminder_read(&self.routed.route)
            && matches!(self.origin, VoiceOrigin::Command)
            && u.kind() == UtteranceKind::Command
            && u.uncontested_wake
            && !u.ambiguous_source
            && !u.continues_segment
            && !u.leading_speech_cut
            && reminder_question(&self.transcript)
            // An empty reading is absence only when the ordinary
            // verifier is disabled and no processing was reported.
            && ((!ordinary_shadow && u.parakeet_latency_ms == 0 && u.parakeet_shadow_text.is_empty())
                || reminder_question(&u.parakeet_shadow_text))
    }

    pub(super) fn asks_about_light(&self, room: &str) -> bool {
        matches!(&self.routed.route, Route::HomeState(nexa_nlu::grammar::HomeStateQuery::Light(target)) if target == room)
    }

    /// Only a direct local switch can need protection before enqueueing.
    /// Read-only routes cannot introduce a new effect or revive a permit.
    fn arrival(&self, brain: &Brain, u: &AudioUtterance, generation: u64) -> Arrival {
        if !self.admitted || self.notice.is_some() {
            return Arrival::Other;
        }
        let stamp = Stamp::of(u, generation);
        let ordinary_shadow = !brain.config.core.audio.parakeet_model.trim().is_empty();
        if read_only_route(&self.routed.route) || self.independent_reminder_read(u, ordinary_shadow)
        {
            return Arrival::Read(stamp);
        }
        if self.light.is_some()
            && u.kind() == UtteranceKind::Command
            && !u.ambiguous_source
            && !u.continues_segment
            && matches!(self.origin, VoiceOrigin::Command)
            && let Route::Domotics(command) = &self.routed.route
            && let Some(action) = brain.resolve_voice_action(command, &u.room_id)
            && brain.local_light_switch(&action, &u.room_id)
        {
            return Arrival::Switch(stamp, action);
        }
        Arrival::Other
    }
}

impl Brain {
    // A status request can become local only after admission. A second
    // engine may choose different words for the same question, but it
    // must not choose a different room, a device or a switch operation.
    fn conflicting_state_evidence(
        &self,
        turn: &RoutedTurn,
        source: &str,
        secondary: &str,
        mut context: RouteContext<'_>,
    ) -> bool {
        use nexa_nlu::grammar::HomeStateQuery;

        let Some(query) = self.router.home_state_query(turn, source) else {
            return false;
        };
        if query == HomeStateQuery::Clarify {
            return false;
        }
        if address(&normalize_utterance(secondary)) == Address::Other
            || foreign_recipient(&words(secondary))
        {
            return true;
        }
        context.gate.confidence = SttConfidence::default();
        let other = self.router.route(secondary, context);
        !other.acceptance.accept
            || other.acceptance.ring_stop
            || other.acceptance.refusal_only
            || self.router.home_state_query(&other, source) != Some(query)
    }

    /// A second recognizer can veto an action, never grant it.
    /// Compare complete parsed effects rather than token sets: punctuation
    /// can turn a command into a question, and voseo can vary by engine.
    fn conflicting_action_evidence(
        &self,
        utterance: &AudioUtterance,
        primary: &str,
        route: &Route,
        mut context: RouteContext<'_>,
    ) -> bool {
        let shadow = utterance.parakeet_shadow_text.as_str();
        if shadow.trim().is_empty()
            || shadow == primary
            || utterance.kind() == UtteranceKind::MultiRateWake
            || !requests_effect(route)
        {
            return false;
        }
        // The grammar tolerates wake aliases and closing names. The same
        // device and arguments still don't corroborate a request to
        // someone else, including in a legacy session without review.
        if matches!(route, Route::Domotics(_))
            && (address(&normalize_utterance(shadow)) == Address::Other
                || foreign_recipient(&words(shadow)))
        {
            return true;
        }
        // Secondary text has no associated scores in this protocol. Do
        // not assign it the primary engine's transcription confidence.
        context.gate.confidence = SttConfidence::default();
        let mut other = self.router.route(shadow, context);
        if missing_switch_object(&other.route, shadow) {
            return true;
        }
        if utterance.kind() == UtteranceKind::RecoveredCommand
            && !self.router.restrict_recovered_home(&mut other)
        {
            return true;
        }
        if let Route::Domotics(command) = route
            && command.slots.rgb_color.is_some()
        {
            return super::split_light::direct_color(utterance, &other).as_ref() != Some(command);
        }
        let room = &utterance.room_id;
        let same = |left: &HomeCommand, right: &HomeCommand| {
            left == right
                || (left.domain == right.domain
                    && left.room == right.room
                    && left.room_only == right.room_only
                    && self
                        .resolve_voice_action(left, room)
                        .zip(self.resolve_voice_action(right, room))
                        .is_some_and(|(a, b)| a == b))
        };
        match (route, &other.route) {
            (Route::Domotics(a), Route::Domotics(b)) => !same(a, b),
            (Route::Household(a), Route::Household(b)) => {
                !same_household_action(a, primary, b, shadow)
            }
            (Route::Compound(a), Route::Compound(b)) => {
                // A new reading must not corroborate an older form
                // solely because the expanded device effects coincide.
                a.is_modal_light_pair() != b.is_modal_light_pair()
                    || a.parts.len() != b.parts.len()
                    || a.parts.iter().zip(&b.parts).any(|(a, b)| {
                        a.security_refusal != b.security_refusal
                            || match (&a.intent, &b.intent) {
                                (Some(left), Some(right)) => {
                                    !same_household_action(left, &a.segment, right, &b.segment)
                                }
                                (None, None) => false,
                                _ => true,
                            }
                            || match (&a.command, &b.command) {
                                (Some(a), Some(b)) => !same(a, b),
                                (None, None) => false,
                                _ => true,
                            }
                    })
            }
            _ => true,
        }
    }

    /// Decide whether an utterance deserves a turn before interrupting any current one.
    pub(super) async fn prepare_voice(
        &self,
        utterance: &AudioUtterance,
        generation: u64,
    ) -> Result<ControlFlow<VoiceDrop, (PreparedVoice, VoiceStart)>, Status> {
        // The subscription branches before calling this method in rehearsal.
        // A future direct caller must not claim a continuation or start a turn.
        if self.config.core.audio.voice_evaluation_only {
            return Ok(ControlFlow::Break(VoiceDrop::Silent));
        }
        let room = &utterance.room_id;
        let conversation = &utterance.utterance_id;
        let recovered = utterance.kind() == UtteranceKind::RecoveredCommand;
        let multi_rate = utterance.kind() == UtteranceKind::MultiRateWake;
        // Keep the microphone for playback and accounting. The winner of
        // an acoustic tie must never fill an unspoken destination.
        let ambiguous_source =
            utterance.kind() == UtteranceKind::Command && utterance.ambiguous_source;
        let query_source = if ambiguous_source { "" } else { room.as_str() };
        let wake = (multi_rate || recovered || utterance.kind() == UtteranceKind::Command)
            && utterance.wake_score.is_finite()
            && utterance.wake_score >= self.config.core.audio.wake_threshold;
        let monotonic = self.clock.monotonic();
        let previous = self
            .active
            .followups
            .claim(utterance, generation, monotonic);
        let follow_up =
            utterance.kind() == UtteranceKind::FollowUp && !matches!(previous, Previous::None);
        if wake {
            tracing::info!(room_id = %room, utterance_id = %conversation, wake_score = utterance.wake_score, "Wake received");
            self.event(
                LiveEventKind::Wake,
                room,
                conversation,
                json!({"event": "acoustic_wake"}),
            );
        }
        let stt_started = Instant::now();
        let stt = self.transcribe(utterance, SttMode::Command).await?;
        let valid_confidence = [stt.no_speech_prob, stt.avg_logprob, stt.compression_ratio]
            .iter()
            .all(|value| value.is_finite());
        tracing::info!(
            room_id = %room,
            utterance_id = %conversation,
            latency_ms = stt_started.elapsed().as_millis(),
            word_count = stt.text.split_whitespace().count(),
            no_speech_prob = stt.no_speech_prob,
            avg_logprob = stt.avg_logprob,
            compression_ratio = stt.compression_ratio,
            vetoed = !valid_confidence,
            "STT ready"
        );
        let ring_room = room.to_owned();
        let ring_open = self
            .household
            .call(move |db| Ok(!db.ringing_timers(&ring_room)?.is_empty()))
            .await
            .map_err(crate::tasks::household_status)?;
        let context = RouteContext {
            gate: GateContext {
                confidence: SttConfidence {
                    no_speech_prob: Some(stt.no_speech_prob),
                    avg_logprob: Some(stt.avg_logprob),
                    compression_ratio: Some(stt.compression_ratio),
                },
                stt_vetoed: !valid_confidence,
                ring_stop_open: ring_open,
                ..GateContext::default()
            },
            acoustic_wake: wake,
            source_room: (!recovered && !ambiguous_source).then_some(room),
            wake_score: utterance.wake_score,
            rms: utterance.rms,
            ..RouteContext::default()
        };
        let mut routed = self.router.route(&stt.text, context);
        let primary = words(&stt.text);
        let shadow = words(&utterance.parakeet_shadow_text);
        let corroborated = !shadow.is_empty() && shadow == primary;
        let shadow_veto_ok = shadow.is_empty() || corroborated;
        let admitted = (wake || (follow_up && shadow_veto_ok) || routed.acceptance.ring_stop)
            && (!routed.requires_veto || shadow_veto_ok);
        let unverified_wake = should_drop_unverified_wake(
            wake,
            utterance.wake_score,
            corroborated,
            &stt.text,
            routed.acceptance.ring_stop,
        );
        // A fallback cannot interrupt a turn, start a follow-up or route to a
        // generative model. Validate its age *after* admission and recognition.
        let now_ms = self.now();
        let clear = !ring_open && shadow_veto_ok && recovery_evidence(utterance, &stt, now_ms);
        let trusted = wake && clear;
        let recovery_denied = recovered
            && !(trusted && !unverified_wake && self.router.restrict_recovered_home(&mut routed));
        // Separately, if ONLY the name is missing, a narrow status question
        // can be answered locally. Never use that exception to send an order.
        let mut private_query = false;
        let mut state_check = None;
        if !recovered && !multi_rate && unverified_wake {
            // Record which gate stopped the fallback without keeping any words,
            // target, or device state from an unverified utterance.
            let local_light_only = utterance.wake_score < LOCAL_STATE_WAKE_FLOOR;
            let has_shadow = !shadow.is_empty()
                || (local_light_only && !utterance.parakeet_shadow_text.trim().is_empty());
            state_check = Some(if has_shadow {
                "shadow_present"
            } else if !trusted {
                "insufficient_evidence"
            } else if local_light_only && !clear_local_light_question(utterance, &stt) {
                "below_state_floor"
            } else if let Some(query) = self.router.explicit_state_question(&routed).filter(|q| {
                !local_light_only || matches!(q, nexa_nlu::grammar::HomeStateQuery::Light(target) if target == room)
            }) {
                routed.route = Route::HomeState(query);
                routed.decision.path = nexa_proto::v1::PathType::FastDomotics;
                routed.decision.reason = Some(crate::events::ACOUSTIC_STATE_QUERY.into());
                private_query = true;
                "eligible"
            } else {
                "outside_pattern"
            });
        }
        let private_mode = !self.review.permits_legacy();
        let protected = private_mode && !routed.acceptance.ring_stop;
        let private_ring = private_mode && routed.acceptance.ring_stop;
        let unverified_stop = private_ring
            && !(wake
                && utterance.kind() == UtteranceKind::Command
                && recovery_evidence(utterance, &stt, now_ms)
                && self.active.followups.generation() == generation
                && shadow_veto_ok
                && named_ring_stop(&routed.decision.normalized_text)
                && (utterance.parakeet_shadow_text.trim().is_empty()
                    || named_ring_stop(&normalize_utterance(&utterance.parakeet_shadow_text)))
                && matches!(&routed.route, Route::Household(intent)
                    if intent.family == HouseholdFamily::Timer
                        && intent.operation == HouseholdOperation::Stop
                        && intent.reason == Some("ring_stop")
                        && intent.complement.is_empty()));
        let (name, quoted) = inspect_address(&routed.decision.normalized_text);
        let addressed = if protected {
            name == Address::Nexa
        } else {
            primary.split_whitespace().next() == Some("nexa")
        };
        let private_unnamed = wake
            && utterance.kind() == UtteranceKind::Command
            && protected
            && !matches!(name, Address::Nexa | Address::Split);
        // A strong second wake or matching shadow must still consume the
        // same single-use permit as a weaker, unnamed continuation.
        let after_light = matches!(previous, Previous::Light(_))
            && (follow_up
                || unverified_wake
                || (private_unnamed && matches!(routed.route, Route::Domotics(_))))
            && !recovered
            && !addressed
            && !routed.acceptance.ring_stop;
        // State queries can initially look like conversation or weather to
        // the router. Resolve them on the same local path used by respond().
        if ((after_light && follow_up) || private_unnamed)
            && admitted
            && routed.acceptance.accept
            && let Some(query) = self.router.home_state_query(&routed, query_source)
        {
            routed.route = Route::HomeState(query);
            routed.decision.path = nexa_proto::v1::PathType::FastDomotics;
        }
        // A named continuation is still a continuation, never a wake.
        // Keep the typed route and every check on the original reading.
        let named_body =
            if protected && follow_up && addressed && matches!(routed.route, Route::Domotics(_)) {
                previous.addressed_light(utterance, &stt.text)
            } else {
                None
            };
        let light_attempt = named_body.is_some()
            || (after_light
                && !private_query
                && !matches!(routed.route, Route::Time(_) | Route::HomeState(_)));
        let light_followup = light_attempt
            && !ambiguous_source
            && admitted
            && clear
            && previous.permits_light(self.clock.monotonic(), now_ms)
            && self.local_light_followup(&routed, named_body.unwrap_or(&stt.text), room);
        if light_followup {
            routed.decision.reason = Some("confirmed_light_followup".into());
            state_check = None;
        }
        let direct_command = (multi_rate || utterance.kind() == UtteranceKind::Command)
            && wake
            && admitted
            && !unverified_wake
            && !private_query
            && !light_attempt
            && !ring_open
            && shadow_veto_ok
            && valid_confidence
            && routed.acceptance.accept
            && !routed.acceptance.ring_stop
            && !routed.requires_veto
            && !routed.acceptance.refusal_only;
        let independent = !multi_rate && direct_command && shadow.is_empty();
        if independent
            && !ambiguous_source
            && trusted
            && addressed
            && let Some(command) = self.exclaimed_light(utterance, &routed)
        {
            routed.route = Route::Domotics(command);
            routed.decision.path = nexa_proto::v1::PathType::FastDomotics;
            routed.decision.reason = Some("exclaimed_light_switch".into());
        }
        // A deictic light request needs a unique source and all ordinary
        // effect checks, even when an ASR pause separates the courtesy.
        let courtesy = if independent && addressed && trusted && !ambiguous_source {
            self.courteous_light(utterance, &routed)
        } else {
            None
        };
        let local_courtesy = courtesy.is_some();
        if let Some(command) = courtesy {
            routed.earcon_eligible = false;
            routed.route = Route::Domotics(command);
            routed.decision.path = nexa_proto::v1::PathType::FastDomotics;
            routed.decision.reason = Some("local_light_courtesy".into());
        }
        // Additional spoken forms must never extend the grammar used by
        // model proposals or follow-ups. If the exact phrase is recognized
        // but lacks evidence, do not ask a model to act in its place.
        let switch = Self::medial_switch(&routed, room);
        let medial = switch.is_some();
        let fallback = !medial && matches!(routed.route, Route::SlowLlm);
        let text = &routed.decision.normalized_text;
        let setting = if fallback {
            nexa_nlu::grammar::direct_light_setting(text, Some(room))
        } else {
            None
        };
        // Recognize the same surface in a continuation for the denial below.
        // A follow-up cannot supply independent or direct_light_evidence.
        let paused = if fallback
            && setting.is_none()
            && matches!(
                utterance.kind(),
                UtteranceKind::Command | UtteranceKind::FollowUp
            ) {
            super::split_light::paused_percentage(text, room)
        } else {
            None
        };
        let explicit_setting = medial || setting.is_some() || paused.is_some();
        let onset_ok = paused.is_none() || super::multi_rate::bounded_onset(utterance);
        let mut setting_denied = false;
        if let Some(command) = switch.or(setting).or(paused) {
            if independent
                && onset_ok
                && addressed
                && trusted
                && !ambiguous_source
                && if medial {
                    self.medial_switch_allowed(utterance, &command)
                } else {
                    self.direct_setting_allowed(utterance, &command)
                }
            {
                routed.earcon_eligible = false;
                routed.route = Route::Domotics(command);
                routed.decision.path = nexa_proto::v1::PathType::FastDomotics;
                routed.decision.reason = Some(
                    if medial {
                        "medial_light_switch"
                    } else {
                        "direct_light_setting"
                    }
                    .into(),
                );
            } else {
                setting_denied = true;
            }
        }
        let tied_color = ambiguous_source
            && direct_command
            && trusted
            && addressed
            && super::split_light::unscoped_color(utterance, &routed);
        let color = if direct_command && trusted && addressed {
            let local = if independent && !ambiguous_source {
                self.local_color(utterance, &routed)
            } else {
                None
            };
            if local.is_some() {
                routed.earcon_eligible = false;
            }
            local
                .or_else(|| super::split_light::direct_color(utterance, &routed))
                .or_else(|| {
                    self.separated_light(utterance, &routed)
                        .filter(|cmd| cmd.slots.rgb_color.is_some())
                        .cloned()
                })
        } else {
            None
        };
        let color_denied = color.is_none() && super::split_light::has_color_action(&routed.route);
        let origin = if color.is_some() {
            VoiceOrigin::VerifiedColor
        } else {
            VoiceOrigin::Command
        };
        if let Some(command) = color {
            routed.route = Route::Domotics(command);
            routed.decision.path = nexa_proto::v1::PathType::FastDomotics;
            routed.decision.reason = Some("direct_light_color".into());
        }
        let implicit_split_request = independent
            && trusted
            && utterance.wake_score >= 0.50
            && super::reread::missing_room(&routed);
        if implicit_split_request {
            routed.decision.path = nexa_proto::v1::PathType::FastDomotics;
            if !ambiguous_source && let Some(command) = self.uncontested_light(utterance, &routed) {
                routed.route = Route::Domotics(command);
                routed.decision.reason = Some("uncontested_local_light".into());
            } else {
                routed.route = Route::RoomRequired;
                routed.decision.reason = Some(crate::events::ASK_EXPLICIT_ROOM.into());
            }
        } else if independent
            && trusted
            && addressed
            && let Some(query) = self.reread_state(utterance, &stt, &routed).await
        {
            routed.route = Route::HomeState(query);
            routed.decision.path = nexa_proto::v1::PathType::FastDomotics;
            routed.decision.reason = Some(crate::events::ACOUSTIC_STATE_QUERY.into());
            private_query = true;
        }
        let multi_rate_denied = multi_rate
            && !(direct_command
                && trusted
                && corroborated
                && addressed
                && self.restrict_multi_rate(utterance, &stt, &mut routed));
        if multi_rate && !multi_rate_denied && !matches!(routed.route, Route::RoomRequired) {
            let reason = if read_only_route(&routed.route) {
                crate::events::MULTI_RATE_QUERY
            } else {
                crate::events::VERIFIED_MULTI_RATE
            };
            routed.decision.reason = Some(reason.into());
        }
        // Expose a bounded diagnostic, never the words that disagreed.
        let multi_rate_gate = multi_rate.then_some(if shadow.is_empty() {
            "missing_verifier"
        } else if !corroborated {
            "tokens_disagree"
        } else if !addressed {
            "missing_name"
        } else if !direct_command || !trusted {
            "insufficient_evidence"
        } else if multi_rate_denied {
            "outside_pattern"
        } else {
            "matched"
        });
        let direct = independent && trusted && addressed && !ambiguous_source;
        let desk = self.route_desk_question(utterance, &mut routed, direct);
        if direct && desk == desk::DeskQuestion::Unrelated {
            self.route_room_closing(utterance, &mut routed);
        }
        let room_lighting = self.room_lighting_utterance(&routed);
        let polite_room = room_lighting == Some(false)
            && addressed
            && !ambiguous_source
            && (independent || (multi_rate && !multi_rate_denied))
            && if medial {
                independent && !setting_denied && self.medial_room_agrees(&routed, room)
            } else {
                desk == desk::DeskQuestion::Verified
                    || self.courteous_room_form(utterance, &routed)
                    || self
                        .separated_light(utterance, &routed)
                        .is_some_and(|cmd| cmd.room_only)
            };
        let room_denied = room_lighting.is_some()
            && !((room_lighting == Some(true) || polite_room)
                && direct_command
                && trusted
                && utterance.wake_score >= 0.50);
        // A clipped article and a bare pronoun can agree across all
        // readings. Neither grants a default light. Keep the original
        // route for all admission, secondary and quiet-tail vetoes.
        let incomplete_switch =
            matches!(routed.route, Route::SlowLlm) && dangling_article(&primary);
        let missing_object = incomplete_switch
            || missing_switch_object(&routed.route, &stt.text)
            || (matches!(routed.route, Route::SlowLlm)
                && nexa_nlu::grammar::unbound_switch_pronoun(&stt.text)
                && self.may_propose_effect(&routed.decision.normalized_text, room));
        let fragment = missing_object
            || (!multi_rate
                && !recovered
                && admitted
                && !corroborated
                && ((room_denied && independent && addressed)
                    || weak_named_fragment(&routed.route, &stt)
                    || (independent && addressed && super::reread::unclear_light(&routed, &stt))));
        let repeat = if missing_object {
            !multi_rate
                && !recovered
                && direct_command
                && trusted
                && addressed
                && !ambiguous_source
                && !utterance.continues_segment
                && (incomplete_switch || matches!(routed.route, Route::Domotics(_)))
                && plain_fragment(&stt.text)
                && (utterance.parakeet_shadow_text.is_empty()
                    || utterance.parakeet_shadow_text == stt.text)
        } else {
            fragment
                && shadow_veto_ok
                && !ring_open
                && (!matches!(routed.route, Route::SlowLlm)
                    || permits_weak_repeat(utterance, &stt.text))
        };
        // Never let a model confirm a switch on the strength of an
        // unresolved phrase. Keep all existing weak-fragment decisions.
        let unresolved = if !fragment
            && utterance.kind() == UtteranceKind::Command
            && admitted
            && matches!(routed.route, Route::SlowLlm)
            && name == Address::Nexa
        {
            super::reread::unresolved_light(&routed.decision.normalized_text)
        } else {
            None
        };
        if unresolved.is_some() {
            let prompt = nexa_nlu::grammar::HomeClarification::LightVerb;
            routed.route = Route::HomeClarification(prompt);
            routed.decision.path = nexa_proto::v1::PathType::FastDomotics;
            routed.decision.reason = Some(prompt.code().into());
        }
        // A near-match such as "aprende" may ask the speaker to repeat a
        // directly addressed request. Never accept it as a device operation,
        // conversational turn, recovery or continuation.
        let clarify = matches!(routed.route, Route::HomeClarification(_));
        // Token agreement alone would erase a secondary question or quote.
        let secondary = &utterance.parakeet_shadow_text;
        let invalid_noun = unresolved.is_some_and(|body| {
            utterance.continues_segment
                || (!secondary.is_empty()
                    && super::reread::unresolved_light(&normalize_utterance(secondary))
                        != Some(body))
        });
        let clarify_denied =
            invalid_noun || (clarify && !(direct_command && addressed && trusted && !multi_rate));
        // The negation was rejected by the gate. A fresh independently
        // addressed capture may receive a literal notice only. Do not
        // weaken direct_command or count this as an admitted route.
        let named_command =
            utterance.kind() == UtteranceKind::Command && admitted && trusted && addressed;
        let no_change = named_command && self.router.rejected_light_switch(&routed);
        let notice = if repeat {
            routed.decision.reason = Some(crate::events::WEAK_NAMED_FRAGMENT.into());
            Some(crate::events::REPEAT_PROMPT)
        } else if no_change {
            Some(crate::events::NO_CHANGE_PROMPT)
        } else {
            None
        };
        // Preflight every clause before dispatch or deduplication. Keep the
        // original route through the evidence checks below: a question about
        // the room must not replace a conflicting transcript or prohibition.
        let needs_room =
            tied_color || (ambiguous_source && self.needs_source_room(&routed, &stt.text, room));
        // A single terminal courtesy may differ across direct readings.
        // This narrower answer-only check must not change trusted, admitted,
        // the action conflict check below or the quiet-tail requirement.
        let room_prompt = needs_room
            && (trusted
                || (wake
                    && !ring_open
                    && !recovered
                    && !multi_rate
                    && valid_confidence
                    && recovery_evidence(utterance, &stt, now_ms)
                    && super::split_light::polite_room_pair(utterance, &stt.text, &routed)))
            && name == Address::Nexa
            && !unverified_wake
            && admitted
            && routed.acceptance.accept
            && !routed.acceptance.refusal_only
            && !light_attempt;
        let modal_lights =
            matches!(&routed.route, Route::Compound(plan) if plan.is_modal_light_pair());
        let private_turn = multi_rate
            || desk != desk::DeskQuestion::Unrelated
            || modal_lights
            || local_courtesy
            || explicit_setting
            || room_prompt
            || private_query
            || light_followup
            || notice.is_some()
            || clarify
            || implicit_split_request;
        let restricted = recovered || private_turn || room_lighting.is_some();
        let followup_drop_reason = should_drop_unverified_followup(
            follow_up,
            corroborated,
            stt.avg_logprob,
            &stt.text,
            routed.acceptance.ring_stop,
        );
        let low_confidence_llm =
            should_drop_low_confidence_llm(&routed.route, stt.avg_logprob, &stt.text);
        // Never carry window permissions across a lost subscription. An
        // independently authorized command or a ringing timer keeps its path.
        let stale_context = (follow_up || restricted)
            && !routed.acceptance.ring_stop
            && self.active.followups.generation() != generation;
        let split = protected && name == Address::Split;
        let verified_split = split
            && utterance.kind() == UtteranceKind::Command
            && direct_command
            && trusted
            && (implicit_split_request
                || matches!(routed.route, Route::Domotics(_) | Route::HomeState(_)));
        // A second transcript may veto a conflicting addressee or a quote.
        // It cannot supply a name the primary recognition did not hear.
        // A trailing wake spelling can also be dropped by the parser. It
        // may identify a different recipient even with no comma. A name
        // inside a reminder or message is not by itself an addressee.
        // Consent to retain audio must not change the recipient of a command.
        let foreign_tail = foreign_recipient(&primary) || foreign_recipient(&shadow);
        let shadow_text = normalize_utterance(&utterance.parakeet_shadow_text);
        let (shadow_name, shadow_quoted) = inspect_address(&shadow_text);
        let quoted_request = quoted || shadow_quoted;
        let rival = foreign_tail
            || rival_inside(&primary)
            || rival_inside(&shadow)
            || separate_house_address(&routed.decision.normalized_text)
            || separate_house_address(&shadow_text);
        // Local answers can disclose private information or start a new
        // listening window. Check the recipient even for a notice on a
        // rejected light request. Literal message bodies remain distinct.
        let checks_recipient = match &routed.route {
            Route::Domotics(_)
            | Route::Compound(_)
            | Route::HomeState(_)
            | Route::HomeClarification(_)
            | Route::Time(_)
            | Route::Weather(_)
            | Route::RoomRequired => true,
            // Keep the original route during admission. Some state and
            // clock questions are only resolved just before answering.
            Route::SlowLlm if rival || quoted_request => {
                self.router
                    .home_state_query(&routed, query_source)
                    .is_some()
                    || self
                        .router
                        .requested_local_read(&routed, secondary)
                        .is_some()
            }
            Route::Rejected => no_change || repeat,
            Route::Household(intent) => !matches!(
                (intent.family, intent.operation),
                (
                    HouseholdFamily::Reminder | HouseholdFamily::List,
                    HouseholdOperation::Create
                ) | (HouseholdFamily::List, HouseholdOperation::AddItem)
                    | (HouseholdFamily::Intercom, HouseholdOperation::Execute)
            ),
            _ => false,
        };
        let conflicting_address =
            (protected && shadow_name == Address::Other) || (rival && checks_recipient);
        // A legacy secondary conflict already has its own diagnostic.
        // A quotation after a preamble cannot be applied or read out, even
        // when the other reading drops every quote. A general chat about
        // it is still possible without a model action window.
        let disputed_request = (!protected && shadow_name == Address::Other)
            || (quoted_request && (!matches!(routed.route, Route::SlowLlm) || checks_recipient));
        let ordinary_followup_denied = protected
            && follow_up
            && !light_followup
            && matches!(
                &routed.route,
                Route::Domotics(_) | Route::Compound(_) | Route::Household(_)
            );
        // A withdrawal or question may have fallen through to chat instead of the
        // ordinary switch gate. The earlier one-shot claim stays consumed.
        let vetoed_light_chat = protected
            && follow_up
            && addressed
            && matches!(previous, Previous::Light(_))
            && matches!(routed.route, Route::SlowLlm)
            && super::followup::veto_named_light_chat(&stt.text, room);
        // Only a fresh command can receive the local clarification. A
        // general follow-up after a question must not fall through to chat.
        let vetoed_room_chat = follow_up
            && matches!(routed.route, Route::SlowLlm)
            && super::reread::unresolved_room_followup(&routed.decision.normalized_text);
        let wake_gate = if unverified_stop {
            Some("unverified_ring_stop")
        } else if split && !verified_split {
            Some("unverified_split_name")
        } else if ordinary_followup_denied {
            Some("unverified_followup")
        } else if (private_unnamed && !light_followup && !read_only_route(&routed.route))
            || name == Address::Other
            || (protected && recovered && !addressed)
        {
            Some("missing_initial_name")
        } else if conflicting_address {
            Some("conflicting_address")
        } else {
            None
        };
        // Count the evidence veto only where it actually applies. A private
        // exception may have consumed the earlier low-evidence result.
        let wake_evidence_veto = unverified_wake && !private_turn;
        // A cropped quotation can match a command in both engines. No
        // transcript, confidence, timer, or pending follow-up can restore
        // the missing context. Keep only the existing private evaluation.
        let mut silent_drop_reason = if utterance.leading_speech_cut {
            Some("preceding_speech_cut")
        } else if stale_context {
            Some("stale_voice_stream")
        } else if multi_rate_denied {
            Some("unverified_multi_rate_wake")
        } else if setting_denied {
            Some(if medial {
                "unverified_medial_switch"
            } else {
                "unverified_light_setting"
            })
        } else if color_denied && !(room_prompt && tied_color) {
            Some("unverified_light_color")
        } else if clarify_denied {
            Some("unverified_clarification")
        } else if fragment && !repeat {
            Some("fragment_vetoed")
        } else if desk == desk::DeskQuestion::Denied || (room_denied && !repeat) {
            Some("unverified_room_lighting")
        } else if recovery_denied {
            Some("unverified_recovery")
        } else if restricted && self.active.busy(room) {
            Some("busy_recovery")
        } else if (light_attempt && !light_followup) || vetoed_light_chat || vetoed_room_chat {
            Some("unverified_light_followup")
        } else if wake_evidence_veto || wake_gate.is_some() {
            Some("unverified_wake")
        } else if let Some(drop_reason) = followup_drop_reason {
            Some(drop_reason)
        } else if low_confidence_llm {
            Some("low_confidence_llm")
        } else if disputed_request
            || (!routed.acceptance.ring_stop
                && self.conflicting_action_evidence(utterance, &stt.text, &routed.route, context))
        {
            Some("conflicting_action_evidence")
        } else if admitted
            && !multi_rate
            && !routed.acceptance.ring_stop
            && !secondary.trim().is_empty()
            && *secondary != stt.text
            && self.conflicting_state_evidence(&routed, query_source, secondary, context)
        {
            Some("conflicting_state_evidence")
        } else if modal_lights
            && !(utterance.kind() == UtteranceKind::Command
                && addressed
                && trusted
                // Ordinary shadow_veto_ok permits absence. This form
                // needs a matching reading as well as the typed check above.
                && corroborated
                && utterance.wake_score >= MODAL_LIGHT_WAKE_FLOOR
                && utterance.uncontested_wake
                && !ambiguous_source
                && !utterance.continues_segment
                && utterance.follow_up_of.is_empty())
        {
            Some("unverified_modal_lights")
        } else if needs_room && !room_prompt {
            Some("ambiguous_source")
        } else if admitted
            && notice.is_none()
            && matches!(routed.route, Route::SlowLlm)
            && super::split_light::separated_light_request(&routed.decision.normalized_text)
        {
            // The local route already had its chance. Even without an
            // action window, a generated reply could announce success.
            Some("unverified_light_courtesy")
        } else if admitted
            && notice.is_none()
            // A verified request for an explicit room is answered locally
            // below, before the model window can be considered.
            && !room_prompt
            && matches!(routed.route, Route::SlowLlm)
            && super::split_light::exclaimed_switch(&routed.decision.normalized_text, room)
                .is_some()
        {
            // An exact switch after an exclamation is not a chat topic
            // merely because its independent verification failed.
            Some("unverified_exclaimed_switch")
        } else if admitted
            && notice.is_none()
            && name == Address::Nexa
            && matches!(routed.route, Route::SlowLlm)
            && super::split_light::incomplete_light_correction(&routed.decision.normalized_text)
        {
            // Neither a fresh model proposal nor a general follow-up can
            // supply the missing correction on the speaker's behalf.
            Some("incomplete_light_correction")
        } else {
            None
        };
        // A rejected prohibition may only withdraw the exact pending
        // local switch. It remains silent, unadmitted and single-purpose.
        // “¡Nexa!” alone creates no notice or restricted turn. Require
        // the current stream and all expected readings. withdraw_switch
        // itself requires a busy room with the matching unsent switch.
        let exclaimed_veto = silent_drop_reason.is_none()
            && named_command
            && super::withdrawal::exclaimed_rejection(&routed)
            && (corroborated
                || (utterance.parakeet_shadow_text.is_empty()
                    && utterance.parakeet_latency_ms == 0
                    && self.config.core.audio.parakeet_model.trim().is_empty()))
            && self.active.followups.generation() == generation;
        if (exclaimed_veto || (no_change && silent_drop_reason == Some("busy_recovery")))
            && !ambiguous_source
            && utterance.uncontested_wake
            && !utterance.continues_segment
            && shadow_veto_ok
            && self
                .active
                .withdraw_switch(utterance, generation, &stt.text)
        {
            silent_drop_reason = Some("withdrawn_pending_light");
        }
        if room_prompt && silent_drop_reason.is_none() {
            if matches!(&routed.route, Route::Compound(plan) if plan.parts.iter().any(|part| part.security_refusal))
            {
                Self::clarify_compound(&mut routed, crate::tasks::SECURITY_PART_BLOCKED);
            } else {
                routed.route = Route::RoomRequired;
                routed.decision.path = nexa_proto::v1::PathType::FastDomotics;
                routed.decision.reason = Some(crate::events::ASK_EXPLICIT_ROOM.into());
            }
        }
        let mut admitted_route =
            admitted && !matches!(routed.route, Route::Rejected) && silent_drop_reason.is_none();
        let checked = if admitted_route {
            self.check_compound(&mut routed, room)
        } else {
            Ok(None)
        };
        let compound_clarification = checked.is_err();
        let indirect_form = self.router.indirect_light_form(&routed);
        let indirect_read = indirect_form.is_some();
        // This deadline only restricts a future model proposal. Display-only
        // paths, explicit state questions and refusals need no quiet period.
        let mut model_window = (admitted_route
            && matches!(routed.route, Route::SlowLlm)
            && !nexa_nlu::grammar::unbound_switch_pronoun(&stt.text)
            && !nexa_nlu::grammar::unbound_switch_pronoun(secondary)
            && !dangling_article(&shadow)
            && !indirect_read
            && !multi_rate
            && !private_unnamed
            && !split
            && !rival
            && !quoted_request
            && !private_turn
            && direct_command
            && trusted
            && (!ambiguous_source || self.independent_model_target(&routed, room))
            && self
                .router
                .home_state_query(&routed, query_source)
                .is_none())
        .then(|| {
            utterance
                .captured_at_unix_ms
                .checked_add(RECOVERY_MAX_AGE_MS)
        })
        .flatten()
        .map(|deadline_ms| ModelActionWindow {
            deadline_ms,
            quiet_generation: None,
        });
        let potential_model_effect = model_window.is_some()
            && self.may_propose_effect(&routed.decision.normalized_text, room);
        // A cropped quote can ask for a room or reach chat before its
        // qualifying words arrive. A conversational mention of a room or
        // device alone must not add an acoustic dependency to a question.
        let wait_for_reply = repeat
            || matches!(
                routed.route,
                Route::RoomRequired | Route::HomeClarification(_)
            )
            || (wake
                && matches!(routed.route, Route::SlowLlm)
                && nexa_nlu::grammar::short_home_fragment(&routed.decision.normalized_text)
                && self
                    .router
                    .home_state_query(&routed, query_source)
                    .is_none());
        let wait_for_action =
            notice.is_none() && (requests_effect(&routed.route) || potential_model_effect);
        if admitted_route
            && (wait_for_action || wait_for_reply)
            && let Some(reason) = self
                .tail_veto(utterance, generation, &previous, light_followup)
                .await
        {
            silent_drop_reason = Some(reason);
            admitted_route = false;
        }
        // Another room may have started an announcement here while we
        // waited for Quiet. Claim the idle speaker before reporting an
        // admission. A restricted turn must never displace its owner.
        let mut reserved = None;
        if admitted_route && restricted {
            reserved = self.active.reserve_idle(room, &self.shutdown);
            if reserved.is_none() {
                silent_drop_reason = Some("busy_recovery");
                admitted_route = false;
            }
        }
        if admitted_route
            && wait_for_action
            && potential_model_effect
            && let Some(window) = &mut model_window
        {
            // A check performed only for a reply cannot grant a model
            // the right to propose an operation.
            window.quiet_generation = Some(generation);
        }
        // This is still a replacement. Do not reclassify it as a read,
        // salvage an older operation or open another listening window.
        let may_withdraw = admitted_route && !restricted && notice.is_none();
        let local_switch_reply =
            may_withdraw && matches!(routed.route, Route::SlowLlm) && name == Address::Nexa;
        let text = &routed.decision.normalized_text;
        let switch_notice = if local_switch_reply && super::split_light::withdrawn_switch(text) {
            Some((
                crate::events::WITHDRAWN_LIGHT_SWITCH,
                crate::events::NO_CHANGE_PROMPT,
            ))
        } else if local_switch_reply && super::split_light::restarted_light_request(text) {
            Some((
                crate::events::REPAIRED_LIGHT_SWITCH,
                crate::events::REPEAT_PROMPT,
            ))
        } else {
            None
        };
        let withdrawn = switch_notice.is_some()
            || (may_withdraw && withdrawn_query(&routed.route, &primary, &shadow));
        let private_turn = private_turn || withdrawn;
        let notice = if let Some((reason, prompt)) = switch_notice {
            // A denied tool offer would be safe, but free text can still
            // claim an effect. No model, action window or generated reply.
            model_window = None;
            routed.route = Route::RefusalOnly;
            routed.decision.path = nexa_proto::v1::PathType::FastHousehold;
            routed.decision.reason = Some(reason.into());
            Some(prompt)
        } else if withdrawn {
            let reason = if reminder_read(&routed.route) {
                "withdrawn_reminder_read"
            } else {
                "withdrawn_household_query"
            };
            routed.decision.reason = Some(reason.into());
            Some("Entendido.")
        } else {
            notice
        };
        let now_ms = self.now();
        if !indirect_read {
            self.review
                .annotate(utterance, &stt.text, admitted_route, now_ms);
        }
        // Padding calibration is narrower than private transcript review. Only a direct,
        // addressed home request is eligible. Never enqueue ambient, follow-up,
        // fallback, LLM, negative, unverified or conflicting transcripts.
        if admitted_route
            && !indirect_read
            && addressed
            && trusted
            && !private_turn
            && !recovered
            && !unverified_wake
            && routed.acceptance.accept
            && !routed.acceptance.refusal_only
            && (matches!(&routed.route, Route::Domotics(cmd) if matches!(cmd.domain, nexa_nlu::grammar::Domain::Light | nexa_nlu::grammar::Domain::Climate | nexa_nlu::grammar::Domain::Scene))
                || matches!(routed.route, Route::HomeState(_))
                || self.router.explicit_state_question(&routed).is_some())
        {
            self.review.retain(utterance, &stt.text, now_ms);
        }
        let review_after_confirmation = admitted_route
            && independent
            && trusted
            && !restricted
            && super::split_light::review_candidate(utterance, &routed);
        // Classify the local read before reporting the path. Keep the
        // original route for admission and retention checks above.
        if admitted_route
            && notice.is_none()
            && matches!(routed.route, Route::SlowLlm | Route::Weather(_))
            && let Some(query) = self.router.home_state_query(&routed, query_source)
        {
            routed.route = Route::HomeState(query);
            routed.decision.path = nexa_proto::v1::PathType::FastDomotics;
            routed.decision.reason = Some("local_home_state_query".into());
        } else if admitted_route
            && matches!(routed.route, Route::SlowLlm)
            && direct_command
            && trusted
            && addressed
            && !restricted
            && !ambiguous_source
            && utterance.uncontested_wake
            && !utterance.continues_segment
            && utterance.wake_score >= LOCAL_STATE_WAKE_FLOOR
            && let Some((path, read)) = self.router.requested_local_read(&routed, secondary)
            && self.active.followups.generation() == generation
            && recovery_evidence(utterance, &stt, self.now())
        {
            // No model proposal may survive conversion to a local answer.
            model_window = None;
            routed.route = read;
            routed.decision.path = path;
            routed.decision.reason = Some("named_local_read".into());
        } else if admitted_route && indirect_read {
            silent_drop_reason = Some("unverified_light_state");
            admitted_route = false;
        }
        if indirect_read {
            // The conditional exception must never become a model guess.
            // Record only its final local-read decision, including vetoes.
            self.review
                .annotate(utterance, &stt.text, admitted_route, self.now());
        }
        let path = routed.decision.path.as_str_name();
        let reminder_veto = !admitted
            && wake
            && routed.requires_veto
            && !shadow_veto_ok
            && reminder_read(&routed.route);
        let effective_reason = silent_drop_reason
            .or(routed.decision.reason.as_deref())
            .or(reminder_veto.then_some("reminder_shadow_veto"));
        let reason = effective_reason.unwrap_or("none");
        RouteChecks {
            corroborated,
            multi_rate_gate,
            state_check,
            wake_evidence_veto,
            wake_gate,
        }
        .trace(utterance, path, admitted_route, reason);
        let transcript_preview = (admitted_route && !private_turn)
            .then(|| stt.text.chars().take(320).collect::<String>());
        if let Some(preview) = &transcript_preview
            && debug_voice_transcripts()
            && let Some(_legacy) = self.review.legacy_observation().await
        {
            tracing::info!(
                debug_voice = true,
                room_id = %room,
                utterance_id = %conversation,
                kind = utterance.kind().as_str_name(),
                stt_text = %preview,
                normalized = %routed.decision.normalized_text,
                path,
                admitted = admitted_route,
                reason,
                "Voice transcript trace"
            );
        }
        self.event(
            LiveEventKind::Turn,
            room,
            conversation,
            json!({
                "kind": utterance.kind().as_str_name(),
                "transcript": transcript_preview,
                "normalized": (admitted_route && !private_turn).then_some(&routed.decision.normalized_text),
                "avg_logprob": stt.avg_logprob,
                "compression_ratio": stt.compression_ratio,
                "path": path,
                "reason": effective_reason,
                "wake_gate": wake_gate,
                "multi_rate_gate": multi_rate_gate,
                "admitted": admitted_route,
            }),
        );
        if silent_drop_reason.is_some()
            || (!admitted && !wake && !follow_up)
            || (matches!(routed.route, Route::Rejected)
                && !routed.earcon_eligible
                && !no_change
                && reason != "security_order")
        {
            // A gate-only denial can have the same public reason. Only a
            // fresh independent primary that failed wake verification may
            // release its own acoustic opportunity. This grants no turn.
            let rejected = if silent_drop_reason == Some("unverified_wake")
                && wake_evidence_veto
                && !admitted_route
                && !restricted
                && !ring_open
                && utterance.kind() == UtteranceKind::Command
                && !utterance.leading_speech_cut
                && !utterance.ambiguous_source
                && !utterance.continues_segment
                && utterance.follow_up_of.is_empty()
                && recent_wake(utterance, self.now())
                && self.active.followups.generation() == generation
            {
                VoiceDrop::ReleaseWake(ReleaseRejectedWakeRequest {
                    utterance_id: conversation.clone(),
                    room_id: room.clone(),
                    capture_epoch: utterance.capture_epoch,
                })
            } else {
                VoiceDrop::Silent
            };
            return Ok(ControlFlow::Break(rejected));
        }
        let mut light = None;
        if admitted_route
            && (ambiguous_source
                || restricted
                || compound_clarification
                || private_unnamed
                || withdrawn
                || split
                || private_ring
                || indirect_form == Some(IndirectLightForm::MeDecis))
        {
            // Do not inherit or extend another turn's listening window.
            self.active.followups.close(room);
        } else if admitted_route && wake && !matches!(routed.route, Route::RefusalOnly) {
            let window =
                Duration::from_secs(self.config.core.household.voice_choice_window_s.into());
            // Keep the legacy general window for brightness and tone. In
            // private/guest mode the only device exception is a verified
            // local switch after completed playback and a confirmed receipt.
            let direct_light = matches!(&routed.route, Route::Domotics(cmd)
                if cmd.domain == nexa_nlu::grammar::Domain::Light
                    && self.resolve_voice_action(cmd, room).is_some_and(|action|
                        matches!(action.operation, nexa_ha::Operation::TurnOn | nexa_ha::Operation::TurnOff)));
            let adjustment = protected
                && addressed
                && trusted
                && direct_command
                && matches!(&routed.route, Route::Domotics(cmd)
                    if cmd.domain == nexa_nlu::grammar::Domain::Light
                        && cmd.room.as_deref() == Some(room)
                        && self.resolve_voice_action(cmd, room)
                            .is_some_and(|action| self.local_light_adjustment(&action, room)));
            let kind = if direct_light {
                WindowKind::switch()
            } else if adjustment {
                WindowKind::adjusted_light()
            } else {
                WindowKind::General
            };
            let pending = self.active.followups.open(
                utterance,
                generation,
                monotonic.saturating_add(window),
                kind,
            );
            // Only an explicitly addressed ordinary command can create the
            // exception. A high score, alias, recovery or LLM is not enough.
            if (direct_light || adjustment)
                && matches!(&routed.route, Route::Domotics(cmd) if cmd.room.as_deref() == Some(room))
                && !ring_open
                && shadow_veto_ok
                && addressed
            {
                light = pending;
            }
        }
        let prepared = PreparedVoice {
            routed,
            joint: checked.ok().flatten(),
            transcript: stt.text,
            admitted,
            private_turn,
            notice,
            light,
            review_after_confirmation,
            origin,
            model_window,
        };
        let start = if let Some(turn) = reserved {
            VoiceStart::Reserved(turn)
        } else if admitted_route && !restricted {
            VoiceStart::Replace(prepared.arrival(self, utterance, generation))
        } else {
            VoiceStart::IdleOnly
        };
        Ok(ControlFlow::Continue((prepared, start)))
    }

    pub(super) async fn respond(
        &self,
        utterance: &AudioUtterance,
        turn: &Turn,
        prepared: PreparedVoice,
    ) -> Result<(), Status> {
        let room = &utterance.room_id;
        let conversation = &utterance.utterance_id;
        if !prepared.admitted {
            return self
                .say(turn, conversation, "No entendí con seguridad.")
                .await
                .map(|_| ());
        }
        if let Some(notice) = prepared.notice {
            return self.say(turn, conversation, notice).await.map(|_| ());
        }
        let mut confirmed_light = false;
        let routed = prepared.routed;
        let reply = match routed.route {
            Route::Rejected if routed.decision.reason.as_deref() == Some("security_order") => {
                crate::tasks::SECURITY_REFUSAL.into()
            }
            Route::Rejected if routed.earcon_eligible => "No entendí.".into(),
            Route::Rejected => return Ok(()),
            Route::RefusalOnly => "No puedo ejecutar esa acción por voz.".into(),
            Route::Domotics(command) => {
                let (text, confirmed) = self
                    .voice_action(
                        &command,
                        room,
                        conversation,
                        prepared.origin,
                        Some(turn),
                        None,
                    )
                    .await;
                if let Some(ticket) = turn.owned_switch() {
                    ticket.finish_without_send();
                    // The send can yield the speaker and resolve immediately
                    // in a single poll, ahead of the outer select.
                    if turn.lease.cancel.is_cancelled() {
                        self.event(
                            LiveEventKind::Tts,
                            room,
                            conversation,
                            json!({"status": "cancelled"}),
                        );
                        return Ok(());
                    }
                }
                confirmed_light = confirmed.is_some();
                if matches!(confirmed, Some(ConfirmedLight::Switch))
                    && prepared.review_after_confirmation
                {
                    // Recheck consent, epoch of the review window and age
                    // after the HA call. No receipt means no retention.
                    self.review
                        .retain(utterance, &prepared.transcript, self.now());
                }
                text
            }
            Route::HomeState(query) => self.home_state_reply(query),
            Route::HomeClarification(prompt) => match prompt {
                nexa_nlu::grammar::HomeClarification::RoomVerb => crate::events::ROOM_VERB_PROMPT,
                nexa_nlu::grammar::HomeClarification::LightVerb => crate::events::REPEAT_PROMPT,
                nexa_nlu::grammar::HomeClarification::SceneName => crate::events::SCENE_NAME_PROMPT,
            }
            .into(),
            Route::RoomRequired if prepared.private_turn => crate::events::ASK_ROOM_PROMPT.into(),
            Route::RoomRequired => {
                "Repetí el pedido diciendo Nexa y el nombre de la habitación.".into()
            }
            Route::Compound(intent) => {
                let mut answers = Vec::new();
                let mut joint = prepared.joint;
                for part in intent.parts {
                    if part.security_refusal {
                        answers.push(crate::tasks::SECURITY_REFUSAL.into());
                    } else if let Some(command) = part.command {
                        answers.push(
                            self.voice_action(
                                &command,
                                room,
                                conversation,
                                VoiceOrigin::Command,
                                None,
                                joint.take(),
                            )
                            .await
                            .0,
                        );
                    } else if let Some(intent) = part.intent {
                        answers.push(
                            self.dispatch_household(&intent, &part.segment, turn, conversation)
                                .await?,
                        );
                    }
                }
                answers.join(" ")
            }
            Route::Household(intent) => {
                self.dispatch_household(&intent, &prepared.transcript, turn, conversation)
                    .await?
            }
            Route::Media(_) => "Ese control no está disponible.".into(),
            Route::Time(query) => world::describe_clock(query, &self.local_now()),
            Route::Weather(horizon) => self.weather(horizon).await,
            Route::SlowLlm => {
                let speaker_personality = self.identify_speaker_personality(utterance).await;
                return self
                    .slow_llm(
                        turn,
                        conversation,
                        &routed.decision.normalized_text,
                        speaker_personality.as_deref(),
                        prepared.model_window,
                    )
                    .await;
            }
        };
        if !prepared.private_turn {
            self.events.update_turn(
                conversation,
                json!({
                    "reply": reply.chars().take(320).collect::<String>(),
                }),
            );
        }
        let playback = self.say(turn, conversation, reply.as_str()).await?;
        if !prepared.private_turn && playback.completed && !turn.lease.cancel.is_cancelled() {
            self.ambient.record_exchange(
                room,
                conversation,
                &routed.decision.normalized_text,
                &reply,
            );
        }
        if confirmed_light
            && playback.completed
            && !turn.lease.cancel.is_cancelled()
            && let Some(light) = prepared.light
        {
            light.complete(self.clock.monotonic(), self.now());
        }
        Ok(())
    }

    async fn identify_speaker_personality(&self, utterance: &AudioUtterance) -> Option<String> {
        let memory = self.memory.as_deref()?;
        if !self.config.core.memory.enabled {
            return None;
        }
        // A pending transition waits for any legacy profile lookup in flight.
        let _legacy = self.review.legacy_observation().await?;
        let lookup = async {
            let emb = self
                .ml
                .embed_speaker(nexa_proto::v1::EmbedSpeakerRequest {
                    pcm_f32le: utterance.pcm_f32le.clone(),
                    sample_rate: utterance.sample_rate,
                })
                .await
                .ok()?;
            if emb.vector.len() != 192
                || !emb.vector.iter().all(|v| v.is_finite())
                || emb.encoder_model_key.trim().is_empty()
            {
                return None;
            }
            let identified = memory
                .identify_voice(nexa_proto::v1::IdentifyVoiceRequest {
                    embedding: emb.vector,
                    encoder_model_key: emb.encoder_model_key,
                    room_id: utterance.room_id.clone(),
                    actor: Some(nexa_proto::v1::ActorContext {
                        subject: "nexa-brain".into(),
                        role: nexa_proto::v1::Role::Operator as i32,
                        permissions: vec![nexa_proto::v1::Permission::VoicesRead as i32],
                        ..Default::default()
                    }),
                })
                .await
                .ok()?;
            if !identified.consented || identified.profile_id.is_empty() {
                return None;
            }
            let personality = tokio::time::timeout(
                Duration::from_millis(200),
                memory.get_voice_personality(nexa_proto::v1::GetVoicePersonalityRequest {
                    profile_id: identified.profile_id.clone(),
                    actor: Some(nexa_proto::v1::ActorContext {
                        subject: "nexa-brain".into(),
                        role: nexa_proto::v1::Role::Operator as i32,
                        permissions: vec![nexa_proto::v1::Permission::MemoryRead as i32],
                        ..Default::default()
                    }),
                }),
            )
            .await
            .ok()?
            .ok()?;
            let summary = personality.summary_json.trim();
            (!summary.is_empty()).then(|| {
                let capped: String = summary.chars().take(512).collect();
                format!("Perfil vocal {}: {capped}", identified.profile_id)
            })
        };
        tokio::time::timeout(Duration::from_millis(300), lookup)
            .await
            .ok()
            .flatten()
    }

    async fn voice_action(
        &self,
        command: &nexa_nlu::grammar::HomeCommand,
        room: &str,
        conversation: &str,
        origin: VoiceOrigin,
        turn: Option<&Turn>,
        joint: Option<Box<JointLamp>>,
    ) -> (String, Option<ConfirmedLight>) {
        let started = Instant::now();
        let resolved = match joint {
            Some(pair) => pair.into_effect(command),
            None => self.resolve_voice_action(command, room),
        };
        let Some(action) = resolved else {
            tracing::info!(route = "ha", room_id = %room, utterance_id = %conversation,
                latency_ms = started.elapsed().as_millis(), status = "unresolved", "Voice route executed");
            self.events
                .update_turn(conversation, json!({"executed_status": "unresolved"}));
            if command.domain == nexa_nlu::grammar::Domain::Scene {
                return (
                    "No identifiqué la escena. Decí mi nombre y pedime activar la escena con el nombre completo y la habitación.".into(),
                    None,
                );
            }
            return ("¿A qué dispositivo te referís?".into(), None);
        };
        if command.domain == nexa_nlu::grammar::Domain::Climate
            && command.operation == nexa_nlu::grammar::Operation::On
        {
            self.events
                .update_turn(conversation, json!({"executed_status":"mode_required"}));
            let reply = if !self
                .config
                .ha_controls
                .allows(&action.entity_id, "set_hvac_mode")
            {
                "No tengo un aire configurado para esa habitación.".into()
            } else if let Some(example) =
                self.climate_mode_example(command, room, &action.entity_id)
            {
                format!("¿En qué modo? Decí mi nombre y después «{example}».")
            } else {
                "¿En qué modo? Decí mi nombre y repetí el pedido con la habitación y el modo."
                    .into()
            };
            return (reply, None);
        }
        let entity_id = action.entity_id.clone();
        let operation = action.operation.name();
        let submit = |observed| self.submit_voice_home(conversation, &action, origin, observed);
        let pending = if let Some(turn) = turn
            && let Some(ticket) = turn.owned_switch()
        {
            ticket.send(
                &turn.lease.id,
                &action,
                self.active.followups.generation(),
                self.now(),
                |observed| submit(Some(observed)),
            )
        } else {
            submit(None)
        };
        let result = match pending {
            Ok(receipt) => receipt.await,
            Err(error) => Err(error),
        };
        let latency_ms = started.elapsed().as_millis();
        match &result {
            Ok(receipt) => {
                tracing::info!(route = "ha", room_id = %room, utterance_id = %conversation,
                entity_id = %entity_id, operation, latency_ms, status = %receipt.status, detail = %receipt.detail, "Voice route executed");
            }
            Err(error) => {
                tracing::warn!(route = "ha", room_id = %room, utterance_id = %conversation,
                entity_id = %entity_id, operation, latency_ms, status = ?error.code(), "Voice route failed");
                self.events.update_turn(
                    conversation,
                    json!({
                        "executed_entity": entity_id,
                        "executed_operation": operation,
                        "executed_status": format!("{:?}", error.code()),
                    }),
                );
            }
        }
        // A follow-up token is created only for the local room. Review
        // may also concern a different, explicitly named destination.
        let confirmed_light = command.room.as_deref().and_then(|target| {
            if !result
                .as_ref()
                .is_ok_and(|receipt| crate::home::confirmed_effect(&action, receipt))
            {
                return None;
            }
            if self.local_light_switch(&action, target) {
                Some(ConfirmedLight::Switch)
            } else if target == room && self.local_light_adjustment(&action, target) {
                Some(ConfirmedLight::Adjustment)
            } else {
                None
            }
        });
        (self.voice_action_reply(&action, &result), confirmed_light)
    }

    async fn dispatch_household(
        &self,
        intent: &HouseholdIntent,
        input: &str,
        turn: &Turn,
        conversation: &str,
    ) -> Result<String, Status> {
        let started = Instant::now();
        let result = self
            .voice_household(intent, input, turn, conversation)
            .await;
        let latency_ms = started.elapsed().as_millis();
        match &result {
            Ok(_) => {
                tracing::info!(route = "household", room_id = %turn.zone, utterance_id = %conversation,
                latency_ms, status = "ok", "Voice route executed")
            }
            Err(error) => {
                tracing::warn!(route = "household", room_id = %turn.zone, utterance_id = %conversation,
                latency_ms, status = ?error.code(), "Voice route failed")
            }
        }
        result
    }
}

#[cfg(test)]
mod ft210;

#[cfg(test)]
mod wake_trace;

#[cfg(test)]
mod tests {
    use super::*;
    use nexa_nlu::grammar::{Domain, HomeCommand, Operation, Slots};
    use nexa_nlu::router_engine::RouterEngine;

    #[test]
    fn reminder_handoff_checks_the_whole_question() {
        for text in [
            "Nexa, qué recordatorios tengo",
            "NEXA ¿Qué recordatorios tengo pendientes?",
            "Nexa. Que recordatorios tengo.",
        ] {
            assert!(reminder_question(text), "{text}");
        }
        for text in [
            "Qué recordatorios tengo",
            "Alexa, qué recordatorios tengo",
            "Nexa, «qué recordatorios tengo»",
            "Nexa: qué recordatorios tengo",
            "Nexa: «qué recordatorios tengo»",
            "Nexa, que recordatorios tengo. No, dejala así",
            "Nexa, qué recordatorios tengo y prendé la luz",
            "Nexa, qué recordatorios tengo para cancelar",
            "Nexa, no, qué recordatorios tengo",
            "Nexa, cancelá el recordatorio de agua",
        ] {
            assert!(!reminder_question(text), "{text}");
        }
    }

    #[test]
    fn reminder_withdrawal_is_neither_a_title_nor_a_mutation() {
        for suffix in [
            "no",
            "mejor no",
            "no, dejala así",
            "No. Dejalo así.",
            "no cancelá eso",
            "no, cancelá",
            "mejor cancelá por favor",
            "cancelá, por favor, porfa",
            "cancelá",
            "no, cancelalo porfa",
            "olvidalo",
            "no, olvidate",
            "no, no, mejor no",
            "no importa",
            "mejor dejalo así",
            "no, dejá",
            "cancelalo",
            "por favor, mejor no",
            "porfa, cancelá por favor",
        ] {
            assert!(withdrawn_reminder_read(&format!(
                "Nexa, ¿qué recordatorios tengo pendientes? {suffix}"
            )));
            assert!(withdrawn_reminder_read(&format!(
                "Qué recordatorios tengo? {suffix}"
            )));
            assert!(withdrawn_reminder_read(&format!(
                "Nexa, qué recordatorios tengo para hoy. {suffix}"
            )));
            assert!(withdrawn_reminder_read(&format!(
                "Nexa, por favor, leeme mis recordatorios. {suffix}"
            )));
        }
        for text in [
            "Nexa, qué recordatorios tengo para hoy",
            "Nexa, qué recordatorios tengo de la obra Mejor no",
            "Nexa, qué recordatorios tengo de la obra Cancelá por favor",
            "Nexa leeme los recordatorios de la obra Mejor No",
            "Nexa lee los recordatorios de Cancelá por favor",
            "Nexa, qué recordatorios tengo de cancelación",
            "Nexa, qué recordatorios tengo para cancelar, por favor",
            "Nexa, cancelá el recordatorio de agua",
            "Nexa, creá un recordatorio para hoy. No, dejalo así",
            "Nexa, qué recordatorios tengo pendientes",
        ] {
            assert!(!withdrawn_reminder_read(text), "{text}");
        }
    }

    #[test]
    fn reminder_handoff_requires_an_independent_direct_read() {
        let text = "Nexa, qué recordatorios tengo";
        let context = RouteContext {
            acoustic_wake: true,
            source_room: Some("living"),
            ..Default::default()
        };
        let router = RouterEngine::default();
        let mut prepared = PreparedVoice {
            routed: router.route(text, context),
            joint: None,
            transcript: text.into(),
            admitted: true,
            private_turn: false,
            notice: None,
            light: None,
            review_after_confirmation: false,
            origin: VoiceOrigin::Command,
            model_window: None,
        };
        let direct = AudioUtterance {
            kind: UtteranceKind::Command.into(),
            uncontested_wake: true,
            ..Default::default()
        };
        assert!(prepared.independent_reminder_read(&direct, false));
        assert!(!prepared.independent_reminder_read(&direct, true));
        assert!(prepared.independent_reminder_read(
            &AudioUtterance {
                parakeet_shadow_text: "Nexa, ¿qué recordatorios tengo?".into(),
                ..direct.clone()
            },
            true
        ));
        for denied in [
            AudioUtterance {
                parakeet_latency_ms: 1,
                ..direct.clone()
            },
            AudioUtterance {
                parakeet_shadow_text: "   ".into(),
                ..direct.clone()
            },
            AudioUtterance {
                uncontested_wake: false,
                ..direct.clone()
            },
            AudioUtterance {
                ambiguous_source: true,
                ..direct.clone()
            },
            AudioUtterance {
                continues_segment: true,
                ..direct.clone()
            },
            AudioUtterance {
                leading_speech_cut: true,
                ..direct.clone()
            },
            AudioUtterance {
                kind: UtteranceKind::FollowUp.into(),
                ..direct.clone()
            },
            AudioUtterance {
                kind: UtteranceKind::MultiRateWake.into(),
                ..direct.clone()
            },
            AudioUtterance {
                parakeet_shadow_text: "Nexa, prendé la luz".into(),
                ..direct.clone()
            },
        ] {
            assert!(!prepared.independent_reminder_read(&denied, false));
            assert!(!prepared.independent_reminder_read(&denied, true));
        }
        prepared.origin = VoiceOrigin::Model(1.0);
        assert!(!prepared.independent_reminder_read(&direct, false));
        prepared.origin = VoiceOrigin::Command;
        prepared.transcript = format!("{text}. No, dejala así");
        assert!(!prepared.independent_reminder_read(&direct, false));
        prepared.transcript = text.into();
        prepared.routed = router.route("Nexa, cancelá el recordatorio de agua", context);
        assert!(!prepared.independent_reminder_read(&direct, false));
    }

    #[test]
    fn model_deadline_alone_never_authorizes_an_effect() {
        let mut window = ModelActionWindow {
            deadline_ms: 100,
            quiet_generation: None,
        };
        assert!(!window.allows(90, 0));
        window.quiet_generation = Some(7);
        assert!(window.allows(99, 7));
        assert!(!window.allows(99, 8));
        assert!(!window.allows(100, 7));
    }

    #[test]
    fn absent_secondary_scores_are_unknown_and_do_not_replace_the_primary_gate() {
        use nexa_nlu::gate::{GateReason, GateSettings};
        use nexa_nlu::router_engine::RouterSettings;
        let router = RouterEngine::new(RouterSettings {
            gate: GateSettings {
                enforce_confidence: true,
                ..Default::default()
            },
            ..Default::default()
        });
        let unknown = SttConfidence::default();
        assert_eq!(
            (
                unknown.avg_logprob,
                unknown.no_speech_prob,
                unknown.compression_ratio
            ),
            (None, None, None)
        );
        let mut context = RouteContext {
            acoustic_wake: true,
            source_room: Some("living"),
            ..Default::default()
        };
        context.gate.confidence.avg_logprob = Some(-1.9);
        let text = "Nexa, encendé la luz";
        let primary = router.route(text, context);
        context.gate.confidence = unknown;
        let shadow = router.route(text, context);
        assert_eq!(primary.acceptance.reason, GateReason::LowConfidence);
        assert!(!requests_effect(&primary.route));
        assert!(requests_effect(&shadow.route));
        assert_eq!(primary.acceptance.confidence.avg_logprob, Some(-1.9));
        assert_eq!(shadow.acceptance.confidence, unknown);
    }

    #[test]
    fn household_evidence_checks_each_effect_but_excludes_queries_and_clarifications() {
        let router = RouterEngine::default();
        let context = RouteContext {
            acoustic_wake: true,
            source_room: Some("living"),
            ..Default::default()
        };
        for (text, operation) in [
            ("Nexa, qué recordatorios tengo", HouseholdOperation::Query),
            (
                "Nexa, prendé la luz y apagá la luz",
                HouseholdOperation::Clarify,
            ),
        ] {
            let turn = router.route(text, context);
            assert!(
                matches!(&turn.route, Route::Household(i) if i.operation == operation),
                "{turn:?}"
            );
            assert!(!requests_effect(&turn.route));
        }
        let timer = "Nexa, poné un timer de dos minutos";
        let turn = router.route(timer, context);
        assert!(requests_effect(&turn.route));
        let Route::Household(intent) = turn.route else {
            panic!("timer")
        };
        let same = |other| same_household_action(&intent, timer, &other, timer);
        let mut variant = intent.clone();
        variant.rule = "alternate";
        variant.verb = "inicia".into();
        assert!(same(variant));
        for variant in [
            HouseholdIntent {
                family: HouseholdFamily::Reminder,
                ..intent.clone()
            },
            HouseholdIntent {
                operation: HouseholdOperation::Cancel,
                ..intent.clone()
            },
            HouseholdIntent {
                reason: Some("other_person"),
                ..intent.clone()
            },
            HouseholdIntent {
                complement: "tres minutos".into(),
                ..intent.clone()
            },
        ] {
            assert!(!same(variant));
        }
    }

    #[test]
    fn exact_address_retains_the_body_boundary_and_empty_name_is_not_a_conflict() {
        use Address::*;
        for (text, expected) in [
            ("Nexa", Absent),
            ("Nexa.", Absent),
            ("¡Nexa!", Absent),
            ("Nexa, ...", Absent),
            ("Nexa, Nexa.", Absent),
            ("Nexa, Nexa, por favor, Alexa, prendé la luz", Other),
            ("Nexa…  prendé la luz", Nexa),
            ("NEXA; prendé la luz", Nexa),
            ("Nexa - prendé la luz", Nexa),
            ("Nexa— prendé la luz", Nexa),
            ("Nexa? prendé la luz", Nexa),
            ("Nexa, ¿qué hora es?", Nexa),
            ("Nexa, por casa está lloviendo?", Nexa),
            ("Nexa, ¿por qué se apagó la luz?", Nexa),
            ("Nexa, ¡por fa! ¡Apagame la luz!", Nexa),
            ("Nexa, podés, por favor, NEXIA, poné un timer", Other),
            ("Nexa, por fa, Alexa, llamá a casa", Other),
            ("Nexa, podri\u{301}as — Siri, apagá la luz", Other),
            ("Nexa, podrÁs… ¿Ok Google, apagá la luz?", Other),
            ("Nexa, no — casa, apagá la luz", Other),
            ("Nexa, no… ＂apagá la luz＂", Other),
            ("Nexa, «podés» apagar la luz", Other),
            ("Nexa, che, por, favor… ¡google!", Other),
            ("Nexa, activá la escena antes de ir a casa", Nexa),
            ("Next up, por favor, Siri, apagá la luz", Other),
            ("«Nexa, prendé la luz»", Other),
            ("Nexa— «prendé la luz»", Other),
            ("Nexa ... “prendé la luz”", Other),
            ("Nexa; Alexa, prendé la luz", Other),
            ("Nexa? Siri, prendé la luz", Other),
            ("Next up, prendé la luz", Split),
            ("Next up… prendé la luz", Other),
            ("Casa, prendé la luz", Other),
            ("Nesa, prendé la luz", Other),
            ("Nexas, prendé la luz", Absent),
            ("Ayer Nexa, prendé la luz", Absent),
        ] {
            assert!(address(&normalize_utterance(text)) == expected, "{text}");
        }
    }

    #[test]
    fn recovery_requires_positive_normalized_rms() {
        let stt = TranscribeResponse {
            avg_logprob: -0.4,
            compression_ratio: 1.2,
            ..Default::default()
        };
        for (rms, expected) in [
            (0.0, false),
            (1.0 / 32_768.0, true),
            (1.0, true),
            (1.0_f32.next_up(), false),
        ] {
            let clip = AudioUtterance {
                captured_at_unix_ms: 11_000,
                wake_score: 0.6,
                rms,
                ..Default::default()
            };
            assert_eq!(recovery_evidence(&clip, &stt, 11_100), expected, "{rms:?}");
        }
    }

    #[test]
    fn fallback_requires_recent_finite_and_consistent_evidence() {
        let mut clip = AudioUtterance {
            captured_at_unix_ms: 11_000,
            rms: 0.011,
            wake_score: 0.611,
            ..Default::default()
        };
        let mut result = TranscribeResponse {
            avg_logprob: -0.406,
            compression_ratio: 0.77,
            ..Default::default()
        };
        assert!(recovery_evidence(&clip, &result, 20_999));
        for now in [10_999, 21_000, u64::MAX] {
            assert!(!recovery_evidence(&clip, &result, now));
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut corrupted = result.clone();
            corrupted.avg_logprob = bad;
            assert!(!recovery_evidence(&clip, &corrupted, 11_100));
            clip.rms = bad;
            assert!(!recovery_evidence(&clip, &result, 11_100));
            clip.rms = 0.011;
        }
        for (prob, lp, ratio) in [
            (0.0, -1.36, 0.77),
            (0.11, -0.40, 1.0),
            (0.0, -0.50, 2.01),
            (0.0, 0.0, 0.0),
        ] {
            result.no_speech_prob = prob;
            result.avg_logprob = lp;
            result.compression_ratio = ratio;
            assert!(!recovery_evidence(&clip, &result, 11_100));
        }
        result.no_speech_prob = 0.10;
        result.avg_logprob = -0.60;
        result.compression_ratio = 2.0;
        assert!(recovery_evidence(&clip, &result, 11_100));
        clip.captured_at_unix_ms = 0;
        assert!(!recovery_evidence(&clip, &result, 1));
    }

    #[test]
    fn lower_light_floor_requires_the_complete_local_question_and_clear_voice() {
        let mut clip = AudioUtterance {
            wake_score: 0.55,
            ..Default::default()
        };
        let mut stt = TranscribeResponse {
            no_speech_prob: 0.03,
            avg_logprob: -0.45,
            ..Default::default()
        };
        for (room, text) in [
            ("living", "Como esta la luz del living"),
            ("hall", "¿Cómo está la luz en el hall?"),
            ("cocina", "Cómo está la luz de la cocina."),
            ("escritorio", "¿CÓMO está la luz de el escritorio?"),
        ] {
            clip.room_id = room.into();
            stt.text = text.into();
            assert!(clear_local_light_question(&clip, &stt), "{text}");
        }
        for text in [
            "casa cómo está la luz del escritorio",
            "decime cómo está la luz del escritorio",
            "cómo está la luz del escritorio y apagá la luz",
            "cómo está la luz del estudio",
            "cómo está la luz del living",
            "cómo está la luz. Del escritorio",
            "¿Cómo está la luz del escritorio??",
            "qué brillo tiene la luz del escritorio",
            "¿Está prendida la luz del escritorio?",
            "«Cómo está la luz del escritorio»",
            "cómo están las luces del escritorio",
            "cómo está el aire del escritorio",
            "cómo está la luz",
        ] {
            stt.text = text.into();
            assert!(!clear_local_light_question(&clip, &stt), "{text}");
        }
        stt.text = "¿Cómo está la luz del escritorio?".into();
        assert!(clear_local_light_question(&clip, &stt));
        for (score, silence, lp) in [
            (0.5499, 0.0, -0.1),
            (0.60, 0.0, -0.1),
            (0.599, 0.031, -0.1),
            (0.599, 0.0, -0.451),
            (f32::NAN, 0.0, -0.1),
            (0.599, f32::NAN, -0.1),
            (0.599, 0.0, f32::NAN),
        ] {
            clip.wake_score = score;
            stt.no_speech_prob = silence;
            stt.avg_logprob = lp;
            assert!(!clear_local_light_question(&clip, &stt));
        }
    }

    #[test]
    fn a_weak_named_fragment_must_be_short_unclaimed_and_below_the_floor() {
        let mut stt = TranscribeResponse {
            text: "Nexa, ejemplo.".into(),
            avg_logprob: -1.12,
            ..Default::default()
        };
        assert!(weak_named_fragment(&Route::SlowLlm, &stt));
        assert!(!weak_named_fragment(&Route::Rejected, &stt));
        assert!(!weak_named_fragment(&Route::RoomRequired, &stt));
        for score in [-1.10, -0.50, f32::NAN, f32::NEG_INFINITY] {
            stt.avg_logprob = score;
            assert!(!weak_named_fragment(&Route::SlowLlm, &stt));
        }
        stt.avg_logprob = -1.16;
        for text in [
            "Nexa",
            "ejemplo",
            "Nexa, otro ejemplo",
            "casa ejemplo",
            "otro Nexa",
        ] {
            stt.text = text.into();
            assert!(!weak_named_fragment(&Route::SlowLlm, &stt), "{text}");
        }
    }

    #[test]
    fn drops_low_confidence_uncorroborated_llm_hallucinations_only() {
        assert!(should_drop_low_confidence_llm(
            &Route::SlowLlm,
            -1.205,
            "Cuidado."
        ));
        assert!(should_drop_low_confidence_llm(
            &Route::SlowLlm,
            -1.358,
            "Cuidado por la noche Cuidado por la noche"
        ));
        assert!(!should_drop_low_confidence_llm(
            &Route::SlowLlm,
            -0.494,
            "Nexa apagá levítorio."
        ));
        assert!(!should_drop_low_confidence_llm(
            &Route::SlowLlm,
            -1.25,
            "Nexa tengo poca luz acá"
        ));
        let domotics = Route::Domotics(HomeCommand {
            domain: Domain::Light,
            operation: Operation::On,
            target: String::new(),
            room: Some("escritorio".into()),
            room_only: false,
            slots: Slots::default(),
        });
        assert!(!should_drop_low_confidence_llm(
            &domotics,
            -1.30,
            "prendé la luz"
        ));
    }

    #[test]
    fn drops_unverified_false_wakes_while_keeping_real_wakes() {
        // Casual speech mentioning "casa" must not confirm a sub-0.92 false wake.
        assert!(should_drop_unverified_wake(
            true,
            0.55,
            false,
            "te escuché pero es que a su casa para la novia",
            false
        ));
        assert!(should_drop_unverified_wake(
            true,
            0.416,
            false,
            "se quiere dormido",
            false
        ));
        // Real wake word in transcript passes even with lower acoustic score.
        assert!(!should_drop_unverified_wake(
            true,
            0.476,
            false,
            "Nexa prendé la luz",
            false
        ));
        // Corroborated shadow, high-confidence acoustic wake, or active timer ring_stop pass.
        assert!(!should_drop_unverified_wake(
            true,
            0.55,
            true,
            "prendé la luz",
            false
        ));
        assert!(!should_drop_unverified_wake(
            true,
            0.92,
            false,
            "prendé la luz",
            false
        ));
        assert!(!should_drop_unverified_wake(
            true, 0.45, false, "pará", true
        ));
    }

    #[test]
    fn drops_low_confidence_or_bare_clitic_uncorroborated_followups() {
        assert_eq!(
            should_drop_unverified_followup(true, false, -0.72, "apagala", false),
            Some("ambiguous_followup_clitic")
        );
        assert_eq!(
            should_drop_unverified_followup(true, false, -1.236, "apagalo", false),
            Some("low_confidence_followup")
        );
        assert_eq!(
            should_drop_unverified_followup(true, false, -0.50, "apagala luz", false),
            None
        );
        assert_eq!(
            should_drop_unverified_followup(true, false, -1.30, "Nexa apagala", false),
            None
        );
        assert_eq!(
            should_drop_unverified_followup(true, false, -0.45, "Qué hora es", false),
            None
        );
    }
}
