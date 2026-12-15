//! Counterfactual only. The ordinary recovery policy still requires a
//! directed first transcript. No release feature or service calls this code.
use super::super::dispatch::recovery_evidence;
use super::*;
use nexa_nlu::{
    gate::{GateContext, SttConfidence},
    grammar::HomeStateQuery,
    router_engine::{Route, RouteContext, RoutedTurn},
};

mod cases;
mod stubs;

const EXTRA_BUDGET: Duration = Duration::from_millis(650);
const MAX_AGE_MS: u64 = 10_000;
const ROOMS: [&str; 4] = ["living", "hall", "escritorio", "cocina"];

// The wire contract does not expose live revocation, participants or
// concurrent speech evidence. A test fixture supplies these vetoes for
// one capture only. No attempt to infer speaker identity or consult review.
struct Reservation {
    id: String,
    epoch: u64,
    rooms: Vec<String>,
    isolated_speech: bool,
    cancelled: CancellationToken,
}

fn eligible(brain: &Brain, u: &AudioUtterance, lease: &Reservation) -> bool {
    u.kind() == UtteranceKind::RecoveredCommand
        && u.ambiguous_source // the current audiod marks every rescue
        && !u.uncontested_wake
        && !u.leading_speech_cut
        && !u.continues_segment
        && u.follow_up_of.is_empty()
        && u.parakeet_shadow_text.is_empty()
        && u.parakeet_latency_ms == 0
        && !u.utterance_id.trim().is_empty()
        && u.utterance_id == lease.id
        && u.capture_epoch != 0
        && u.capture_epoch == lease.epoch
        && lease.isolated_speech
        && matches!(lease.rooms.as_slice(), [a, b] if a != b && (a == &u.room_id || b == &u.room_id))
        && lease.rooms.iter().all(|room| {
            ROOMS.contains(&room.as_str()) && brain.config.rooms.rooms.iter().any(|r| r.room_id == *room)
        })
        && (0.60..=1.0).contains(&u.wake_score)
        && u.wake_score >= brain.config.core.audio.wake_threshold
        && u.rms.is_finite()
        && u.rms > 0.0 && u.rms <= 1.0
        && (1..=u.captured_at_unix_ms).contains(&u.audio_start_bound_unix_ms)
        && u.sample_rate == 16_000
        && brain.config.core.nlu.language == "es"
        && (1_280 * 4..=7 * 16_000 * 4).contains(&u.pcm_f32le.len())
        && u.pcm_f32le.len().is_multiple_of(4)
        && usable_pcm(&u.pcm_f32le)
}

fn usable_pcm(bytes: &[u8]) -> bool {
    let mut nonzero = false;
    for sample in bytes.as_chunks::<4>().0 {
        let x = f32::from_le_bytes(*sample);
        if !(-1.0..=1.0).contains(&x) {
            return false;
        }
        nonzero |= x != 0.0;
    }
    nonzero
}

fn gated(brain: &Brain, u: &AudioUtterance, reading: &TranscribeResponse) -> Option<RoutedTurn> {
    if reading.wake_replay.is_some()
        || !recovery_evidence(u, reading, brain.now())
        || reading.no_speech_prob > 0.03
        || reading.avg_logprob < -0.45
        || reading.text.len() > 100
    {
        return None;
    }
    let context = RouteContext {
        gate: GateContext {
            confidence: SttConfidence {
                no_speech_prob: Some(reading.no_speech_prob),
                avg_logprob: Some(reading.avg_logprob),
                compression_ratio: Some(reading.compression_ratio),
            },
            ..Default::default()
        },
        acoustic_wake: true,
        wake_score: u.wake_score,
        rms: u.rms,
        ..RouteContext::default()
    };
    let parsed = brain.router.route(&reading.text, context);
    parsed.acceptance.would_reject.is_empty().then_some(parsed)
}

async fn no_ringing(brain: &Brain, lease: &Reservation) -> bool {
    let rooms = lease.rooms.clone();
    brain
        .household
        .call(move |db| {
            for room in rooms {
                if !db.ringing_timers(&room)?.is_empty() {
                    return Ok(false);
                }
            }
            Ok(true)
        })
        .await
        .unwrap_or(false)
}

// The only possible result is a reviewed light status. No reconstructed
// command, dialogue turn, history entry, model proposal or follow-up.
async fn evaluate(brain: &Brain, u: &AudioUtterance, lease: &Reservation) -> Option<()> {
    let start = brain.now();
    let age = start.checked_sub(u.captured_at_unix_ms)?;
    if age >= MAX_AGE_MS || !eligible(brain, u, lease) {
        return None;
    }
    let monotonic = brain.clock.monotonic();
    let remaining = Duration::from_millis(MAX_AGE_MS - age);
    let deadline = Instant::now() + remaining;
    let mut admission = brain
        .active
        .reserve_capture(&u.room_id, &u.utterance_id, u.captured_at_unix_ms, None)
        .ok()?;
    let generation = admission.generation;
    let valid = || {
        !lease.cancelled.is_cancelled()
            && !brain.shutdown.is_cancelled()
            && !lease.rooms.iter().any(|room| brain.active.busy(room))
            && brain.active.followups.generation() == generation
            && Instant::now() < deadline
            && (start..start.saturating_add(MAX_AGE_MS - age)).contains(&brain.now())
            && brain
                .clock
                .monotonic()
                .checked_sub(monotonic)
                .is_some_and(|d| d < remaining)
    };
    let check = async {
        if let Some(prior) = admission.previous.take() {
            let _ = prior.await;
        }
        brain.active.followups.close(&u.room_id);
        if !valid() || !no_ringing(brain, lease).await || !valid() {
            return None;
        }
        let first = brain.transcribe(u, SttMode::Command).await.ok()?;
        let parsed = gated(brain, u, &first)?;
        let HomeStateQuery::Light(room) = brain.router.explicit_state_question(&parsed)? else {
            return None;
        };
        // Match the entire original strings, before stripping quotes,
        // trailing clauses, command aliases or names of other assistants.
        let target = match room.as_str() {
            "living" | "hall" | "escritorio" => format!("del {room}"),
            "cocina" => "de la cocina".to_owned(),
            _ => return None,
        };
        let question = format!("¿cómo está la luz {target}?");
        if first.text.to_lowercase() != question || !valid() {
            return None;
        }
        let extra = TranscribeRequest {
            mode: SttMode::Command.into(),
            language: "es".into(),
            beam_size: 1,
            sample_rate: u.sample_rate,
            pcm_f32le: u.pcm_f32le.clone(),
            ..Default::default()
        };
        let by = deadline.min(Instant::now() + EXTRA_BUDGET);
        let second = tokio::time::timeout_at(by, brain.ml.transcribe(extra))
            .await
            .ok()?
            .ok()?;
        if Instant::now() >= by
            || !valid()
            || second.text.len() > 100
            || second.text.to_lowercase() != format!("nexa, {question}")
        {
            return None;
        }
        let mut verified = gated(brain, u, &second)?;
        let query = HomeStateQuery::Light(room);
        if !brain.router.restrict_recovered_home(&mut verified)
            || verified.route != Route::HomeState(query.clone())
            || !no_ringing(brain, lease).await
        {
            return None;
        }
        Some(query)
    };
    let query = tokio::select! {
        biased;
        _ = lease.cancelled.cancelled() => None,
        _ = brain.shutdown.cancelled() => None,
        result = tokio::time::timeout_at(deadline, check) => result.ok().flatten(),
    }?;
    if !valid() {
        return None;
    }
    let reply = brain.home_state_reply(query);
    if !valid() {
        return None;
    }
    let (turn, _) = brain.active.start(&u.room_id, &brain.shutdown, false)?;
    let receipt = brain.say(&turn, &u.utterance_id, reply).await.ok()?;
    receipt.completed.then_some(())
}
