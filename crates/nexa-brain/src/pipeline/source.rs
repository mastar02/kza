//! Additional veto for an elected microphone whose room is uncertain.
//! The router has already parsed the command without a source-room default.
use crate::Brain;
use nexa_nlu::{
    grammar::{
        self, CommandGrammar, Domain, GrammarMatch, HomeCommand, HomeStateQuery,
        InferredActionLimit,
    },
    household::{HouseholdFamily as Family, HouseholdIntent, HouseholdOperation as Op},
    router_engine::{Route, RoutedTurn},
};

fn household_needs_source(intent: &HouseholdIntent, input: &str) -> bool {
    if intent.operation == Op::Clarify {
        return false;
    }
    match intent.family {
        // Timers and quiet mode are scoped to the microphone. Reminders
        // also use it for delivery and disambiguation on cancellation.
        Family::Timer | Family::Notification => true,
        Family::Reminder => intent.operation != Op::Query,
        Family::Intercom => Brain::intercom_needs_source(intent, input),
        _ => false,
    }
}

impl Brain {
    fn device_needs_source(&self, command: &HomeCommand) -> bool {
        if command.domain != Domain::Scene {
            return command.room.as_deref().is_none_or(str::is_empty);
        }
        // Scenes normally choose a local slug at execution, even if the
        // grammar received no source. Check the spoken scope against the
        // same reviewed target. A global slug resembling the whole phrase
        // cannot substitute for a scene of the requested room.
        let Some((name, alias)) = grammar::split_scene_qualifier(&command.target) else {
            return true;
        };
        let Some(room) = grammar::canonical_room(alias) else {
            return true;
        };
        if name.is_empty() || name.starts_with("general ") {
            return true;
        }
        let mut scoped = command.clone();
        scoped.room = Some(room.into());
        self.resolve_voice_action(&scoped, "").is_none()
    }

    pub(super) fn independent_model_target(&self, turn: &RoutedTurn) -> bool {
        matches!(turn.route, Route::SlowLlm)
            && self
                .router
                .inferred_home_command(&turn.decision.normalized_text, "")
                .is_some_and(|command| !self.device_needs_source(&command))
    }

    pub(super) fn needs_source_room(&self, turn: &RoutedTurn, input: &str) -> bool {
        match &turn.route {
            Route::Domotics(command) => self.device_needs_source(command),
            Route::Household(intent) => household_needs_source(intent, input),
            Route::Compound(intent) => intent.parts.iter().any(|part| {
                part.command
                    .as_ref()
                    .is_some_and(|c| self.device_needs_source(c))
                    || part
                        .intent
                        .as_ref()
                        .is_some_and(|i| household_needs_source(i, &part.segment))
            }),
            Route::HomeState(_) | Route::Weather(_) | Route::SlowLlm => {
                if let Some(query) = self.router.home_state_query(turn, "") {
                    return matches!(query, HomeStateQuery::Light(room)
                        | HomeStateQuery::Climate(room)
                        | HomeStateQuery::RoomTemperature(room) if room.is_empty());
                }
                let text = &turn.decision.normalized_text;
                if let Some(body) = text
                    .strip_prefix("¡nexa! ")
                    .or_else(|| text.strip_prefix("nexa! "))
                    && let GrammarMatch::Command(command) =
                        CommandGrammar::default().parse(body, None)
                {
                    return self.device_needs_source(&command);
                }
                // These are exactly the two ways a model proposal could
                // depend on the microphone. Ask locally, before inference.
                matches!(turn.route, Route::SlowLlm)
                    && (self.router.inferred_action_limit(text)
                        == InferredActionLimit::LocalLightOn
                        || self
                            .router
                            .inferred_home_command(text, "")
                            .is_some_and(|cmd| self.device_needs_source(&cmd)))
            }
            _ => false,
        }
    }
}
