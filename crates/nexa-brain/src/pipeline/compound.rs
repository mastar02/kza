//! Check all device clauses before dispatching any part of a compound turn.
use crate::{
    Brain,
    tasks::{HOME_UNAVAILABLE, OVERLAPPING_EFFECTS, SECURITY_PART_BLOCKED, UNVERIFIED_EFFECTS},
};
use nexa_ha::{EffectIntent, HvacMode, Operation};
use nexa_nlu::{
    grammar::{Domain, HomeCommand, Operation as Verb, Slots},
    household::{HouseholdIntent, HouseholdOperation},
    router_engine::{Route, RoutedTurn},
};
use nexa_proto::v1::PathType;

/// An exact pair was checked as a unit. It cannot make either room's
/// default unambiguous for direct commands, retries or model proposals.
pub(super) struct JointLamp {
    first: HomeCommand,
    effect: EffectIntent,
}

impl JointLamp {
    pub(super) fn into_effect(self, command: &HomeCommand) -> Option<EffectIntent> {
        (self.first == *command).then_some(self.effect)
    }
}

fn overlaps(a: &EffectIntent, b: &EffectIntent) -> bool {
    use Operation::{SetHvacMode, SetTemperature};
    // Setting a mode and a setpoint are separate instructions. Other
    // overlapping plans cannot safely be sequenced or partially merged.
    a.entity_id == b.entity_id
        && !matches!(
            (&a.operation, &b.operation),
            (SetHvacMode { hvac_mode }, SetTemperature { .. })
            | (SetTemperature { .. }, SetHvacMode { hvac_mode }) if *hvac_mode != HvacMode::Off
        )
}

impl Brain {
    /// Return Err when the only permitted outcome is a clarification.
    /// Keep the original compound route for repeats, so that collapsing an
    /// echo cannot create a directly addressed single-device permission.
    pub(super) fn check_compound(
        &self,
        turn: &mut RoutedTurn,
        room: &str,
    ) -> Result<Option<Box<JointLamp>>, ()> {
        let Route::Compound(intent) = &mut turn.route else {
            return Ok(None);
        };
        if intent
            .parts
            .iter()
            .filter(|part| part.command.is_some())
            .count()
            < 2
        {
            return Ok(None);
        }
        let security = intent.parts.iter().any(|part| part.security_refusal);
        if let Some(result) = self.joint_lamp(intent) {
            return match result {
                Ok(pair) => {
                    intent.parts.truncate(1);
                    turn.decision.reason = Some("duplicate_effect_collapsed".into());
                    Ok(Some(Box::new(pair)))
                }
                Err(reason) => {
                    Self::clarify_compound(turn, reason);
                    Err(())
                }
            };
        }
        match self.check_device_parts(intent, room) {
            Ok(collapsed) => {
                if collapsed {
                    turn.decision.reason = Some("duplicate_effect_collapsed".into());
                }
                Ok(None)
            }
            Err(reason) => {
                let reason = if security {
                    SECURITY_PART_BLOCKED
                } else {
                    reason
                };
                Self::clarify_compound(turn, reason);
                Err(())
            }
        }
    }

    /// Only the fully corroborated modal grammar admits this shape. Check
    /// both leaf grants before classifying a collision. Opposite switches
    /// require clarification even if one clause used the local default.
    fn joint_lamp(&self, intent: &HouseholdIntent) -> Option<Result<JointLamp, &'static str>> {
        let [left, right] = intent.parts.as_slice() else {
            return None;
        };
        if !intent.is_modal_light_pair()
            || intent.operation != HouseholdOperation::Execute
            || [left, right]
                .iter()
                .any(|p| p.security_refusal || p.intent.is_some())
        {
            return None;
        }
        let (a, b) = (left.command.as_ref()?, right.command.as_ref()?);
        let (first, second) = (a.room.as_deref()?, b.room.as_deref()?);
        let entity = self.lamp_with_two_owners(first, second)?;
        let switch = |cmd: &HomeCommand| {
            if cmd.domain != Domain::Light || cmd.room_only || cmd.slots != Slots::default() {
                return None;
            }
            let operation = match cmd.operation {
                Verb::On => Operation::TurnOn,
                Verb::Off => Operation::TurnOff,
                _ => return None,
            };
            Some(EffectIntent {
                entity_id: entity.to_owned(),
                operation,
            })
        };
        let (effect, other) = (switch(a)?, switch(b)?);
        let Some(home) = self.home.deps.as_ref() else {
            return Some(Err(HOME_UNAVAILABLE));
        };
        if [&effect, &other].iter().any(|root| {
            self.allow_home(root).is_err() || home.control.preview_effects(root).is_err()
        }) {
            return Some(Err(UNVERIFIED_EFFECTS));
        }
        if effect != other {
            return Some(Err(OVERLAPPING_EFFECTS));
        }
        if !Self::names_source_room(&a.target, first) || !Self::names_source_room(&b.target, second)
        {
            return Some(Err(UNVERIFIED_EFFECTS));
        }
        Some(Ok(JointLamp {
            first: a.clone(),
            effect,
        }))
    }

    pub(super) fn clarify_compound(turn: &mut RoutedTurn, reason: &'static str) {
        if let Route::Compound(intent) = &mut turn.route {
            intent.parts.clear();
            intent.operation = HouseholdOperation::Clarify;
            intent.reason = Some(reason);
            turn.route = Route::Household(intent.clone());
            turn.decision.path = PathType::FastHousehold;
            turn.decision.reason = Some(reason.into());
        }
    }

    fn check_device_parts(
        &self,
        intent: &mut HouseholdIntent,
        room: &str,
    ) -> Result<bool, &'static str> {
        let home = self.home.deps.as_ref().ok_or(HOME_UNAVAILABLE)?;
        let mut roots = Vec::new();
        let mut leaves = Vec::new();
        let mut collapsed = false;
        for part in std::mem::take(&mut intent.parts) {
            if let Some(command) = &part.command {
                let root = self
                    .resolve_voice_action(command, room)
                    .ok_or(UNVERIFIED_EFFECTS)?;
                if roots.contains(&root) {
                    collapsed = true;
                    continue;
                }
                let effects = home
                    .control
                    .preview_effects(&root)
                    .map_err(|_| UNVERIFIED_EFFECTS)?;
                if effects
                    .iter()
                    .any(|next| leaves.iter().any(|prior| overlaps(prior, next)))
                {
                    return Err(OVERLAPPING_EFFECTS);
                }
                roots.push(root);
                leaves.extend(effects);
            }
            intent.parts.push(part);
        }
        Ok(collapsed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_joint_preflight_cannot_be_used_for_a_different_first_request() {
        let original = HomeCommand {
            domain: Domain::Light,
            operation: Verb::Off,
            room: Some("cocina".into()),
            target: "de la cocina".into(),
            room_only: false,
            slots: Slots::default(),
        };
        let checked = || JointLamp {
            first: original.clone(),
            effect: EffectIntent {
                entity_id: "light.unica".into(),
                operation: Operation::TurnOff,
            },
        };
        assert!(checked().into_effect(&original).is_some());
        let mut variants = std::array::from_fn::<_, 6, _>(|_| original.clone());
        variants[0].target.clear();
        variants[1].operation = Verb::On;
        variants[2].room_only = true;
        variants[3].room = Some("living".into());
        variants[4].slots.brightness_pct = Some(40);
        variants[5].domain = Domain::Climate;
        for other in variants {
            assert!(checked().into_effect(&other).is_none());
        }
    }

    #[test]
    fn one_climate_device_can_receive_a_mode_and_temperature_but_not_conflicting_values() {
        let air = |operation| EffectIntent {
            entity_id: "climate.living".into(),
            operation,
        };
        let cooling = air(Operation::SetHvacMode {
            hvac_mode: HvacMode::Cool,
        });
        let off = air(Operation::SetHvacMode {
            hvac_mode: HvacMode::Off,
        });
        let temperature = air(Operation::SetTemperature { temperature: 22.0 });
        let warmer = air(Operation::SetTemperature { temperature: 24.0 });
        assert!(!overlaps(&cooling, &temperature));
        assert!(!overlaps(&temperature, &cooling));
        assert!(overlaps(&cooling, &off));
        assert!(overlaps(&off, &temperature));
        assert!(overlaps(&temperature, &warmer));
    }
}
