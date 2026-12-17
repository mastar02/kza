use std::collections::{BTreeMap, BTreeSet, HashMap};

use nexa_config::HaControlPolicyConfig;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

use crate::{
    operations::Operation,
    state::{EntityState, domain},
};

mod light_group;
pub use light_group::LightGroupView;

pub(crate) const MAX_EFFECTS: usize = 128;
const MAX_GROUP_DEPTH: usize = 8;
const MAX_REFERENCES: usize = MAX_EFFECTS * 4;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum ControlPolicyError {
    #[error("control denied by fail-closed policy for {entity_id}.{operation}")]
    Denied {
        entity_id: String,
        operation: String,
    },
}

pub fn authorize_action(
    policy: &HaControlPolicyConfig,
    entity_id: &str,
    operation: &str,
) -> Result<(), ControlPolicyError> {
    if nexa_config::supports_ha_operation(entity_id, operation)
        && policy.allows(entity_id, operation)
    {
        Ok(())
    } else {
        Err(ControlPolicyError::Denied {
            entity_id: entity_id.to_owned(),
            operation: operation.to_owned(),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EffectIntent {
    pub entity_id: String,
    pub operation: Operation,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MembershipSource {
    #[default]
    HaState,
    ReviewedCopy,
}

#[derive(Debug, Clone)]
pub struct ReviewedGroup {
    pub members: Vec<String>,
    pub source: MembershipSource,
}

/// Trusted, static grants and reviewed effect definitions. Empty grants deny all actions.
#[derive(Debug, Clone, Default)]
pub struct ControlPolicy {
    grants: HaControlPolicyConfig,
    scenes: HashMap<String, Vec<EffectIntent>>,
    groups: HashMap<String, ReviewedGroup>,
}

impl ControlPolicy {
    pub fn new(grants: HaControlPolicyConfig) -> Self {
        Self {
            grants,
            ..Self::default()
        }
    }

    /// The panel and executor must expand the same state-backed groups.
    pub fn reviewed_groups(grants: &HaControlPolicyConfig) -> HashMap<String, ReviewedGroup> {
        grants
            .groups
            .iter()
            .map(|(id, members)| {
                (
                    id.clone(),
                    ReviewedGroup {
                        members: members.clone(),
                        source: MembershipSource::HaState,
                    },
                )
            })
            .collect()
    }

    /// Hide color if any grant, membership or capability is missing. The
    /// executor repeats the checks against live state before sending.
    pub fn offers_rgb(
        &self,
        id: &str,
        frame: &crate::StateFrame,
        now: tokio::time::Instant,
    ) -> bool {
        if frame.access_denied() || !frame.snapshot_is_fresh(now) {
            return false;
        }
        let Ok(plan) = self.plan(&EffectIntent {
            entity_id: id.to_owned(),
            operation: Operation::RgbColor {
                rgb_color: [255, 255, 0],
                brightness: None,
            },
        }) else {
            return false;
        };
        !plan.leaves.is_empty()
            && plan.references.iter().all(|(id, reference)| {
                frame.entity(id, now).is_ok_and(|state| {
                    reference.validate(state).is_ok() && crate::operations::supports_rgb(state)
                })
            })
            && plan.leaves.iter().all(|intent| {
                frame
                    .entity(&intent.entity_id, now)
                    .is_ok_and(|state| intent.operation.validate_leaf(state, false).is_ok())
            })
    }

    /// Attach server-owned definitions. Each leaf must still have its own exact grant.
    pub fn with_effects(
        mut self,
        scenes: HashMap<String, Vec<EffectIntent>>,
        groups: HashMap<String, ReviewedGroup>,
    ) -> Self {
        self.scenes = scenes;
        self.groups = groups;
        self
    }

    pub(crate) fn plan(&self, root: &EffectIntent) -> Result<EffectPlan, PlanError> {
        let mut plan = EffectPlan::default();
        let mut visits = 0;
        if let Some(room) = root.entity_id.strip_prefix("nexa_room.") {
            // A synthetic root only. Never grant a "nexa_room" HA service.
            // Both effects share one idempotency key, preflight and FIFO
            // reservation with any concurrent light or switch operations.
            let pair = self.grants.lighting_for(room).ok_or(PlanError::Denied)?;
            let group = self
                .groups
                .get(&pair.light_group)
                .ok_or(PlanError::Unreviewed)?;
            if group.source != MembershipSource::HaState
                || self.grants.groups.get(&pair.light_group) != Some(&group.members)
                || group.members.iter().any(|id| self.groups.contains_key(id))
                || self.groups.contains_key(&pair.cosmos_switch)
            {
                return Err(PlanError::InvalidExpansion);
            }
            let order = match root.operation {
                Operation::TurnOn => [&pair.light_group, &pair.cosmos_switch],
                Operation::TurnOff => [&pair.cosmos_switch, &pair.light_group],
                _ => return Err(PlanError::Denied),
            };
            for (phase, id) in order.into_iter().enumerate() {
                let effect = EffectIntent {
                    entity_id: id.clone(),
                    operation: root.operation.clone(),
                };
                self.expand(&effect, &mut plan, &mut Vec::new(), &mut visits)?;
                if phase == 0 {
                    plan.room_boundary = Some(plan.leaves.len());
                }
            }
        } else if root.operation == Operation::ActivateScene {
            self.authorize(root)?;
            let scene = self
                .scenes
                .get(&root.entity_id)
                .ok_or(PlanError::Unreviewed)?;
            let members = members(scene.iter().map(|effect| effect.entity_id.as_str()))?;
            plan.references.insert(
                root.entity_id.clone(),
                Reference {
                    members,
                    source: MembershipSource::HaState,
                },
            );
            for effect in scene {
                if matches!(effect.operation, Operation::RgbColor { .. }) {
                    return Err(PlanError::InvalidExpansion);
                }
                self.expand(effect, &mut plan, &mut Vec::new(), &mut visits)?;
            }
        } else {
            self.expand(root, &mut plan, &mut Vec::new(), &mut visits)?;
        }
        Ok(plan)
    }

    fn authorize(&self, intent: &EffectIntent) -> Result<(), PlanError> {
        authorize_action(&self.grants, &intent.entity_id, intent.operation.name())
            .map_err(|_| PlanError::Denied)?;
        intent
            .operation
            .validate()
            .map_err(|_| PlanError::InvalidParameters)?;
        if let Operation::ColorTempKelvin {
            brightness: Some(_),
            ..
        }
        | Operation::RgbColor {
            brightness: Some(_),
            ..
        } = &intent.operation
        {
            authorize_action(&self.grants, &intent.entity_id, "brightness")
                .map_err(|_| PlanError::Denied)?;
        }
        Ok(())
    }

    fn expand(
        &self,
        intent: &EffectIntent,
        plan: &mut EffectPlan,
        path: &mut Vec<String>,
        visits: &mut usize,
    ) -> Result<(), PlanError> {
        *visits += 1;
        if *visits > MAX_REFERENCES
            || path.len() > MAX_GROUP_DEPTH
            || path.contains(&intent.entity_id)
        {
            return Err(PlanError::InvalidExpansion);
        }
        self.authorize(intent)?;
        if intent.operation == Operation::ActivateScene {
            return Err(PlanError::InvalidExpansion);
        }
        if let Some(group) = self.groups.get(&intent.entity_id) {
            if domain(&intent.entity_id) != Some("light")
                || group
                    .members
                    .iter()
                    .any(|member| domain(member) != Some("light"))
            {
                return Err(PlanError::InvalidExpansion);
            }
            let members = members(group.members.iter().map(String::as_str))?;
            plan.references.insert(
                intent.entity_id.clone(),
                Reference {
                    members,
                    source: group.source,
                },
            );
            path.push(intent.entity_id.clone());
            for entity_id in &group.members {
                let child = EffectIntent {
                    entity_id: entity_id.clone(),
                    operation: intent.operation.clone(),
                };
                self.expand(&child, plan, path, visits)?;
            }
            path.pop();
        } else if let Some(previous) = plan
            .leaves
            .iter()
            .find(|leaf| leaf.entity_id == intent.entity_id)
        {
            if !previous.operation.same_body(&intent.operation) {
                return Err(PlanError::InvalidExpansion);
            }
        } else {
            if plan.leaves.len() >= MAX_EFFECTS {
                return Err(PlanError::InvalidExpansion);
            }
            plan.leaves.push(intent.clone());
        }
        Ok(())
    }
}

fn members<'a>(ids: impl ExactSizeIterator<Item = &'a str>) -> Result<BTreeSet<String>, PlanError> {
    let count = ids.len();
    if !(1..=MAX_EFFECTS).contains(&count) {
        return Err(PlanError::InvalidExpansion);
    }
    let unique: BTreeSet<_> = ids.map(str::to_owned).collect();
    (unique.len() == count)
        .then_some(unique)
        .ok_or(PlanError::InvalidExpansion)
}

#[derive(Debug, Clone, Copy, Error, PartialEq, Eq)]
pub enum PlanError {
    #[error("control policy denied the operation")]
    Denied,
    #[error("invalid operation parameters")]
    InvalidParameters,
    #[error("scene effects have not been reviewed")]
    Unreviewed,
    #[error("invalid, conflicting or excessive effect expansion")]
    InvalidExpansion,
    #[error("live group or scene membership differs from the reviewed definition")]
    MembershipChanged,
}

#[derive(Default)]
pub(crate) struct EffectPlan {
    pub references: BTreeMap<String, Reference>,
    pub leaves: Vec<EffectIntent>,
    /// Only a reviewed RoomLighting pair has an ordered dependency. The
    /// complete prefix of this length must be observed before the suffix.
    pub room_boundary: Option<usize>,
}

pub(crate) struct Reference {
    members: BTreeSet<String>,
    source: MembershipSource,
}

impl Reference {
    pub fn validate(&self, state: &EntityState) -> Result<(), PlanError> {
        let Some(actual) = state
            .attributes()
            .get("entity_id")
            .filter(|value| !value.is_null())
        else {
            return (self.source == MembershipSource::ReviewedCopy)
                .then_some(())
                .ok_or(PlanError::MembershipChanged);
        };
        let actual = actual.as_array().ok_or(PlanError::MembershipChanged)?;
        if actual.len() != self.members.len() {
            return Err(PlanError::MembershipChanged);
        }
        let checked: Option<BTreeSet<_>> = actual.iter().map(Value::as_str).collect();
        if checked.is_some_and(|members| {
            members
                .into_iter()
                .eq(self.members.iter().map(String::as_str))
        }) {
            return Ok(());
        }
        Err(PlanError::MembershipChanged)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_lighting_is_an_ordered_plan_with_one_live_group_and_no_virtual_leaf() {
        let mut grants = HaControlPolicyConfig::default();
        let group = "light.grupo_living";
        let effect = "switch.living_cosmos";
        let members: Vec<String> = vec!["light.a".into(), "light.b".into()];
        for id in [group, effect, "light.a", "light.b"] {
            grants
                .entities
                .insert(id.into(), vec!["turn_on".into(), "turn_off".into()]);
        }
        grants.groups.insert(group.into(), members.clone());
        grants.room_lighting.insert(
            "living".into(),
            nexa_config::RoomLightingConfig {
                light_group: group.into(),
                cosmos_switch: effect.into(),
            },
        );
        let mut policy = ControlPolicy::new(grants.clone()).with_effects(
            HashMap::new(),
            HashMap::from([(
                group.into(),
                ReviewedGroup {
                    members: members.clone(),
                    source: MembershipSource::HaState,
                },
            )]),
        );
        let request = |op| EffectIntent {
            entity_id: "nexa_room.living".into(),
            operation: op,
        };
        assert!(authorize_action(&grants, "nexa_room.living", "turn_on").is_err());
        for (op, expected) in [
            (Operation::TurnOn, ["light.a", "light.b", effect]),
            (Operation::TurnOff, [effect, "light.a", "light.b"]),
        ] {
            let plan = policy.plan(&request(op.clone())).unwrap();
            assert_eq!(
                plan.room_boundary,
                Some(if op == Operation::TurnOn { 2 } else { 1 })
            );
            assert_eq!(plan.references.keys().collect::<Vec<_>>(), [group]);
            assert_eq!(
                plan.leaves
                    .iter()
                    .map(|e| e.entity_id.as_str())
                    .collect::<Vec<_>>(),
                expected
            );
            assert!(plan.leaves.iter().all(|e| e.operation == op));
        }
        for id in [group, effect] {
            let mut plain = request(Operation::TurnOn);
            plain.entity_id = id.into();
            assert_eq!(policy.plan(&plain).unwrap().room_boundary, None);
        }
        assert!(policy.plan(&request(Operation::ActivateScene)).is_err());
        let on = request(Operation::TurnOn);
        assert!(ControlPolicy::new(grants).plan(&on).is_err());
        let mut foreign = on.clone();
        foreign.entity_id = "nexa_room.cocina".into();
        assert!(policy.plan(&foreign).is_err());
        policy.groups.get_mut(group).unwrap().source = MembershipSource::ReviewedCopy;
        assert!(policy.plan(&on).is_err());
        policy.groups.get_mut(group).unwrap().source = MembershipSource::HaState;
        policy.groups.get_mut(group).unwrap().members.pop();
        assert!(policy.plan(&on).is_err());
        policy.groups.get_mut(group).unwrap().members = members;
        policy.grants.entities.remove(effect);
        assert!(policy.plan(&on).is_err());
    }

    #[test]
    fn a_reviewed_scene_cannot_inherit_an_explicit_lamp_color_grant() {
        let mut grants = HaControlPolicyConfig::default();
        grants.entities.insert(
            "light.test".into(),
            vec!["turn_on".into(), "rgb_color".into()],
        );
        grants
            .entities
            .insert("scene.test".into(), vec!["activate_scene".into()]);
        let lamp = EffectIntent {
            entity_id: "light.test".into(),
            operation: Operation::RgbColor {
                rgb_color: [255, 255, 0],
                brightness: None,
            },
        };
        let scene = EffectIntent {
            entity_id: "scene.test".into(),
            operation: Operation::ActivateScene,
        };
        let policy = ControlPolicy::new(grants).with_effects(
            HashMap::from([("scene.test".into(), vec![lamp.clone()])]),
            HashMap::new(),
        );
        assert!(policy.plan(&lamp).is_ok());
        assert!(matches!(
            policy.plan(&scene),
            Err(PlanError::InvalidExpansion)
        ));
    }

    #[test]
    fn nested_groups_detect_cycles_and_conflicting_scene_effects() {
        let mut grants = HaControlPolicyConfig::default();
        for light in ["light.a", "light.b"] {
            grants
                .entities
                .insert(light.into(), vec!["turn_on".into(), "turn_off".into()]);
        }
        grants
            .entities
            .insert("scene.test".into(), vec!["activate_scene".into()]);
        let intent = |id: &str, operation| EffectIntent {
            entity_id: id.into(),
            operation,
        };
        let group = |id: &str| ReviewedGroup {
            members: vec![id.into()],
            source: MembershipSource::HaState,
        };
        let cycle = ControlPolicy::new(grants.clone()).with_effects(
            HashMap::new(),
            HashMap::from([
                ("light.a".into(), group("light.b")),
                ("light.b".into(), group("light.a")),
            ]),
        );
        assert!(matches!(
            cycle.plan(&intent("light.a", Operation::TurnOn)),
            Err(PlanError::InvalidExpansion)
        ));
        let overlap = ControlPolicy::new(grants).with_effects(
            HashMap::from([(
                "scene.test".into(),
                vec![
                    intent("light.a", Operation::TurnOn),
                    intent("light.b", Operation::TurnOff),
                ],
            )]),
            HashMap::from([("light.a".into(), group("light.b"))]),
        );
        assert!(matches!(
            overlap.plan(&intent("scene.test", Operation::ActivateScene)),
            Err(PlanError::InvalidExpansion)
        ));
    }
}
