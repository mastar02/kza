//! Check all device clauses before dispatching any part of a compound turn.
use crate::{
    Brain,
    tasks::{HOME_UNAVAILABLE, OVERLAPPING_EFFECTS, SECURITY_PART_BLOCKED, UNVERIFIED_EFFECTS},
};
use nexa_ha::{EffectIntent, HvacMode, Operation};
use nexa_nlu::{
    household::{HouseholdIntent, HouseholdOperation},
    router_engine::{Route, RoutedTurn},
};
use nexa_proto::v1::PathType;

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
    /// Return true when the only permitted outcome is a clarification.
    /// Keep the original compound route for repeats, so that collapsing an
    /// echo cannot create a directly addressed single-device permission.
    pub(super) fn check_compound(&self, turn: &mut RoutedTurn, room: &str) -> bool {
        let Route::Compound(intent) = &mut turn.route else {
            return false;
        };
        if intent
            .parts
            .iter()
            .filter(|part| part.command.is_some())
            .count()
            < 2
        {
            return false;
        }
        let security = intent.parts.iter().any(|part| part.security_refusal);
        match self.check_device_parts(intent, room) {
            Ok(collapsed) => {
                if collapsed {
                    turn.decision.reason = Some("duplicate_effect_collapsed".into());
                }
                false
            }
            Err(reason) => {
                let reason = if security {
                    SECURITY_PART_BLOCKED
                } else {
                    reason
                };
                Self::clarify_compound(turn, reason);
                true
            }
        }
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
