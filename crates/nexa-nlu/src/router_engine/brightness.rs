//! A single explicit room can follow a light percentage. Keep this
//! surface out of subclauses, inferred commands and alternate wake paths.
use super::{GrammarMatch, HomeCommand, RouteContext, fold, grammar, without_terminal_courtesy};
use grammar::{Domain, Operation, Slots};

regex_patterns! {
    ROOM_AFTER_PERCENT => concat!(
        r"^(?<device>(?:pone|poneme|pon|ajusta) (?:la luz|las luces|el brillo)) ",
        r"(?<level>al? (?:(?:0|[1-9][0-9]{0,2})(?: ?%| por ?ciento)|[a-z]+(?: y [a-z]+)? por ?ciento)) ",
        r"(?<target>en (?:el |la )?(?<room>[a-z]+))$"
    );
}

pub(super) fn located(text: &str, core: &str, context: RouteContext<'_>) -> Option<HomeCommand> {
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
