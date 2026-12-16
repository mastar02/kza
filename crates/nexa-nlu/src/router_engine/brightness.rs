//! A single explicit room can follow a light percentage. Keep this
//! surface out of subclauses, inferred commands and alternate wake paths.
use super::{
    GrammarMatch, HomeCommand, PathType, Route, RouteContext, RoutedTurn, RouterEngine, fold,
    grammar, strip_normalized_head, without_terminal_courtesy,
};
use grammar::{Domain, Operation, Slots};

regex_patterns! {
    ROOM_AFTER_PERCENT => concat!(
        r"^(?<device>(?:pone|poneme|pon|ajusta) (?:la luz|las luces|el brillo)) ",
        r"(?<level>al? (?:(?:0|[1-9][0-9]{0,2})(?: ?%| por ?ciento)|[a-z]+(?: y [a-z]+)? por ?ciento)) ",
        r"(?<target>en (?:el |la )?(?<room>[a-z]+))$"
    );
}

impl RouterEngine {
    /// Only Brain can establish a direct, independent primary. Never
    /// extend route() itself: secondary and inferred readings use it too.
    pub fn resolve_located_brightness(&self, turn: &mut RoutedTurn, context: RouteContext<'_>) {
        if !matches!(turn.route, Route::Rejected)
            || turn.decision.reason.as_deref()
                != Some(grammar::GrammarBlock::InvalidBrightness.code())
            || !context.acoustic_wake
            || context.tv_signal
            || context.gate.stt_vetoed
            || !turn.acceptance.accept
            || turn.acceptance.ring_stop
            || turn.acceptance.refusal_only
            || turn.requires_veto
            || !turn.acceptance.would_reject.is_empty()
            || turn.acceptance.confidence != context.gate.confidence
        {
            return;
        }
        let text = &turn.decision.normalized_text;
        let core = strip_normalized_head(text, &self.wakes);
        if grammar::parse_core(&core, context.source_room)
            == GrammarMatch::Blocked(grammar::GrammarBlock::InvalidBrightness)
            && let Some(cmd) = located(text, &core, context)
        {
            turn.route = Route::Domotics(cmd);
            turn.decision.path = PathType::FastDomotics;
            turn.decision.reason = Some("located_light_percentage".into());
            turn.earcon_eligible = false;
        }
    }
}

fn located(text: &str, core: &str, context: RouteContext<'_>) -> Option<HomeCommand> {
    // Brain removes confidence for secondary evidence and the source
    // room for recovery or a tie. Never expand those readings.
    let scores = context.gate.confidence;
    if !(context.wake_score > 0.0 && context.wake_score <= 1.0)
        || context.source_room.is_none_or(str::is_empty)
        || context.gate.ring_stop_open
        || context.gate.reply_to_deferred_routine
        || scores.no_speech_prob.is_none()
        || scores.avg_logprob.is_none()
        || scores.compression_ratio.is_none()
    {
        return None;
    }
    let body = text
        .strip_prefix("nexa, ")
        .or_else(|| text.strip_prefix("nexa "))?;
    if without_terminal_courtesy(body) != core {
        return None;
    }
    let folded = fold(core.strip_suffix(['.', '!']).unwrap_or(core));
    let m = ROOM_AFTER_PERCENT.captures(&folded)?;
    let room = grammar::canonical_room(&m["room"])?;
    // Let the usual grammar validate the entire spoken cardinal, range
    // and target with no microphone fallback. Keep the original transcript.
    let ordered = format!("{} {} {}", &m["device"], &m["target"], &m["level"]);
    let GrammarMatch::Command(cmd) = grammar::parse_core(&ordered, None) else {
        return None;
    };
    let level = Slots {
        brightness_pct: Some(cmd.slots.brightness_pct?),
        ..Default::default()
    };
    (cmd.domain == Domain::Light
        && cmd.operation == Operation::SetLight
        && !cmd.room_only
        && cmd.room.as_deref() == Some(room)
        && cmd.target == m["target"]
        && cmd.slots == level)
        .then_some(cmd)
}
