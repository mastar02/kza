//! Compound clauses, shared targets and all-or-nothing admission.

use crate::grammar::{self, GrammarBlock, GrammarMatch, Operation as DeviceOperation};
use crate::normalize::{fold, normalize_utterance};

use super::HouseholdFamily::{Compound, DeferredAction, Intercom, List, Reminder};
use super::HouseholdOperation::{Clarify, Create, Execute};
use super::lexicon::{
    CANCEL, CLEAR, CONJUNCTIONS, CONTENT_MARKERS, DETERMINERS, DISABLE, DOMOTICS, INTERCOM, PAUSE,
    RESUME, STOP, STOP_RINGING, verb_classes,
};
use super::rules::{clause_head, connector_end, intercom, single};
use super::tasks::{control_object, governed, object};
use super::utterance::{Utterance, Verb, verb_at};
use super::{HouseholdIntent, HouseholdIntentSettings, HouseholdPart};

const MODAL_LIGHT_PAIR: &str = "R5_modal_lights";

impl HouseholdIntent {
    /// The caller must corroborate this new form before any device send.
    pub fn is_modal_light_pair(&self) -> bool {
        self.rule == MODAL_LIGHT_PAIR
    }
}

// Never make infinitives generic clause heads: they can belong to a
// reminder, a quotation or a purpose. Locate one conjunction only in a
// whole, explicitly addressed request. The normal parser still has to
// resolve both segments and the caller must authorize the entire plan.
fn modal_light_join(utt: &Utterance<'_>, verb: Verb<'_>) -> Option<usize> {
    if !verb.infinitive || !verb.has(DOMOTICS) || !utt.has(&["y"]) {
        return None;
    }
    let text = normalize_utterance(utt.source);
    let body = text
        .strip_prefix("nexa, ")
        .or_else(|| text.strip_prefix("nexa "))?;
    let body = match body.strip_prefix('¿') {
        // A recognizer can omit the final question mark. All other
        // punctuation in either clause still fails the literal check.
        Some(question) => question.strip_suffix('?').unwrap_or(question),
        None => body.strip_suffix(['?', '.']).unwrap_or(body),
    };
    let (modal, pair) = body.split_once(' ')?;
    if !matches!(modal, "podés" | "podes" | "podrías" | "podrias") || pair != utt.heard() {
        return None;
    }
    let (left, right) = pair.split_once(" y ")?;
    let lamp = |clause: &str| {
        let Some((verb, target)) = clause.split_once(' ') else {
            return false;
        };
        matches!(verb, "apagar" | "encender" | "prender")
            && target
                .strip_prefix("la luz")
                .or_else(|| target.strip_prefix("las luces"))
                .is_some_and(|room| {
                    matches!(
                        room,
                        "" | " del hall" | " del living" | " del escritorio" | " de la cocina"
                    )
                })
    };
    (lamp(left) && lamp(right)).then(|| left.split_whitespace().count())
}

impl HouseholdPart {
    /// A coordinated target inherits its verb in the expanded segment.
    /// Use the same lexical analysis as the original clause, including clitics.
    pub(crate) fn starts_with_infinitive(&self) -> bool {
        let clause = Utterance::tokenize(&self.segment);
        verb_at(&clause, 0, false).is_some_and(|verb| verb.infinitive)
    }
}

fn split_clauses<'a>(utt: &Utterance<'a>) -> Vec<Utterance<'a>> {
    let mut segments = Vec::new();
    let mut start = 0;
    let mut content = false;
    for i in 1..utt.len() {
        if i <= start {
            continue;
        }
        content |= CONTENT_MARKERS.contains(&utt.at(i - 1));
        if utt.is_quoted(i) || !CONJUNCTIONS.contains(&utt.at(i)) {
            continue;
        }
        if verb_classes(utt.at(start)) & INTERCOM != 0
            && intercom(&utt.slice(start, utt.len())).is_some()
        {
            break;
        }
        if content {
            return Vec::new();
        }
        let next = connector_end(utt, i);
        if clause_head(utt, next) {
            segments.push(utt.slice(start, i));
            start = next;
            content = false;
        }
    }
    if !segments.is_empty() {
        segments.push(utt.slice(start, utt.len()));
    }
    segments
}

fn split_objects<'a>(utt: &Utterance<'a>, verb: Verb<'_>) -> Vec<Utterance<'a>> {
    let Some((family, _, noun)) = control_object(utt, verb) else {
        return Vec::new();
    };
    if family == Reminder && matches!(utt.at(noun + 1), "de" | "para" | "que") {
        return Vec::new();
    }
    let mut cuts = (noun + 1..utt.len())
        .filter_map(|i| {
            if utt.is_quoted(i) || utt.at(i) != "y" {
                return None;
            }
            let next = i + 1 + usize::from(utt.at(i + 1) == "tambien");
            governed(utt, next, false, false, false).map(|_| (i, next))
        })
        .peekable();
    let Some((first, _)) = cuts.peek().copied() else {
        return Vec::new();
    };
    let mut segments = vec![utt.slice(0, first)];
    let head = utt.slice(0, verb.end);
    while let Some((_, start)) = cuts.next() {
        let end = cuts.peek().map_or(utt.len(), |&(end, _)| end);
        segments.push(head.clone().join(&utt.slice(start, end)));
    }
    segments
}

fn room_at(utt: &Utterance<'_>, index: usize) -> bool {
    grammar::ROOM_PREPS.iter().any(|prep| {
        let mut i = index;
        prep.split_whitespace().all(|word| {
            let ok = utt.at(i) == word;
            i += 1;
            ok
        }) && grammar::canonical_room(utt.at(i)).is_some()
    })
}

fn split_targets<'a>(utt: &Utterance<'a>, verb: Verb<'_>) -> Vec<Utterance<'a>> {
    let domotics = verb.has(DOMOTICS);
    if !domotics && !verb.has(CANCEL | CLEAR | STOP | STOP_RINGING | PAUSE | RESUME | DISABLE) {
        return Vec::new();
    }
    let own_object = governed(utt, verb.end, false, false, false).is_some();
    let lists = (0..utt.len()).any(|i| object(utt, i, false) == Some(List));
    let mut segments = Vec::new();
    let mut carried = utt.slice(0, 0);
    let mut start = 0;
    let mut content = false;
    for i in verb.end..utt.len() {
        content |= CONTENT_MARKERS.contains(&utt.at(i - 1));
        if utt.is_quoted(i) || utt.at(i) != "y" || i <= start {
            continue;
        }
        if content {
            return Vec::new();
        }
        let next = i + 1 + usize::from(utt.at(i + 1) == "tambien");
        let target = next + usize::from(DETERMINERS.contains(&utt.at(next)));
        let repeat_room = domotics && !lists && room_at(utt, next);
        let repeat_device =
            domotics && !lists && target > next && grammar::entity_at(utt.at(target)).is_some();
        let repeat_object = !own_object && governed(utt, next, false, false, false).is_some();
        if !(repeat_room || repeat_device || repeat_object) {
            continue;
        }
        let previous = carried.join(&utt.slice(start, i));
        carried = if repeat_room {
            let end = (verb.end..previous.len())
                .find(|&i| room_at(&previous, i))
                .unwrap_or(previous.len());
            previous.slice(0, end)
        } else {
            utt.slice(0, verb.end)
        };
        segments.push(previous);
        start = next;
    }
    if !segments.is_empty() {
        segments.push(carried.join(&utt.slice(start, utt.len())));
    }
    segments
}

fn conflicts(parts: &[HouseholdPart]) -> bool {
    parts
        .iter()
        .filter_map(|part| part.command.as_ref())
        .enumerate()
        .any(|(i, left)| {
            parts
                .iter()
                .filter_map(|part| part.command.as_ref())
                .skip(i + 1)
                .any(|right| {
                    left.domain == right.domain
                        && left.room == right.room
                        && matches!(
                            (left.operation, right.operation),
                            (DeviceOperation::On, DeviceOperation::Off)
                                | (DeviceOperation::Off, DeviceOperation::On)
                                | (DeviceOperation::OpenCover, DeviceOperation::CloseCover)
                                | (DeviceOperation::CloseCover, DeviceOperation::OpenCover)
                                | (DeviceOperation::MediaPlay, DeviceOperation::MediaPause)
                                | (DeviceOperation::MediaPause, DeviceOperation::MediaPlay)
                        )
                })
        })
}

pub(super) fn compound(
    utt: &Utterance<'_>,
    settings: &HouseholdIntentSettings,
    source_room: Option<&str>,
) -> Option<HouseholdIntent> {
    let verb = verb_at(utt, 0, false)?;
    let mut segments = split_clauses(utt);
    if segments.is_empty() {
        segments = split_objects(utt, verb);
    }
    if segments.is_empty() {
        segments = split_targets(utt, verb);
    }
    let mut rule = "R5";
    if segments.is_empty()
        && let Some(join) = modal_light_join(utt, verb)
    {
        segments = vec![utt.slice(0, join), utt.slice(join + 1, utt.len())];
        rule = MODAL_LIGHT_PAIR;
    }
    if segments.len() < 2 {
        return None;
    }
    let clarify = |reason| {
        HouseholdIntent::new(Compound, Clarify, "R5", utt.heard(), verb.form).because(reason)
    };
    let intents: Vec<_> = segments.iter().map(single).collect();
    // Intercom spans refer to the original recording transcript. A
    // normalized compound segment cannot preserve its recipient or literal.
    // Ask before sending any earlier clause, including device operations.
    if intents.iter().flatten().any(|i| i.family == Intercom) {
        return Some(clarify("intercom_part"));
    }
    if intents
        .iter()
        .flatten()
        .any(HouseholdIntent::controls_routine)
    {
        return Some(clarify("routine_control_part"));
    }
    if segments.len() > settings.compound_max_parts {
        return Some(clarify("too_many_parts"));
    }
    if !settings.compound_execute {
        return Some(clarify("compound_disabled"));
    }
    let mut parts = Vec::with_capacity(segments.len());
    for (segment, intent) in segments.iter().zip(intents) {
        if intent.as_ref().is_some_and(|i| {
            i.family == DeferredAction || (i.family == Reminder && i.operation == Create)
        }) {
            return Some(clarify("deferred_part"));
        }
        // parse_core checks security first, then deferral. Preserve both outcomes
        // without evaluating the full device grammar twice for each clause.
        let (command, security_refusal) = if intent.is_none() {
            let text = segment.grammar_text();
            match grammar::parse_core(&text, source_room) {
                GrammarMatch::Command(command) => (Some(command), false),
                GrammarMatch::Blocked(GrammarBlock::Security) => {
                    if grammar::has_deferral_time(&fold(&text)) {
                        return Some(clarify("deferred_part"));
                    }
                    (None, true)
                }
                GrammarMatch::Blocked(GrammarBlock::Deferred) => {
                    return Some(clarify("deferred_part"));
                }
                _ => return Some(clarify("unparsed_part")),
            }
        } else {
            (None, false)
        };
        if intent.as_ref().is_some_and(|i| i.operation == Clarify) {
            return Some(clarify("unparsed_part"));
        }
        parts.push(HouseholdPart {
            segment: segment.heard(),
            intent,
            command,
            security_refusal,
        });
    }
    if rule == MODAL_LIGHT_PAIR {
        // The device parser has now resolved an implicit room. Leave
        // repetitions of that same logical target on their original
        // route. Physical overlap across rooms is checked by Brain.
        let [left, right] = parts.as_slice() else {
            return None;
        };
        if left.command.as_ref()?.room == right.command.as_ref()?.room {
            return None;
        }
    }
    if conflicts(&parts) {
        return Some(clarify("conflicting_parts"));
    }
    Some(HouseholdIntent {
        parts,
        ..HouseholdIntent::new(Compound, Execute, rule, utt.heard(), verb.form)
    })
}
