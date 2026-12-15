//! Read-only projection for a group whose members can be observed before HA
//! publishes the updated aggregate. Do not synthesize an HA observation, a
//! receipt, or a capability from the state of the members.

use super::{ControlPolicy, MembershipSource, Reference, domain, members};
use crate::StateFrame;
use tokio::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightGroupView {
    Reported,
    Unknown,
    On,
    Off,
}

impl ControlPolicy {
    /// Prefer the aggregate reported by HA on a tie or when newer. Use only
    /// local observation order, never compare the HA clocks of two entities.
    pub fn light_group_view(&self, id: &str, frame: &StateFrame, now: Instant) -> LightGroupView {
        use LightGroupView::*;
        let Some(group) = self.groups.get(id) else {
            return Reported;
        };
        let Ok(parent) = frame.current(id, now) else {
            return Unknown;
        };
        if !frame.snapshot_is_fresh(now) {
            return Unknown;
        }
        if !matches!(parent.state.state(), "on" | "off") {
            return Reported;
        }
        let newer = group.members.iter().any(|member| {
            frame
                .entries
                .get(member)
                .is_some_and(|row| row.as_of > parent.as_of)
                || frame
                    .deletions
                    .get(member)
                    .is_some_and(|at| *at > parent.as_of)
        });
        if !newer {
            return Reported;
        }
        let Ok(reviewed) = members(group.members.iter().map(String::as_str)) else {
            return Unknown;
        };
        let reference = Reference {
            members: reviewed,
            source: group.source,
        };
        if group.source != MembershipSource::HaState
            || domain(id) != Some("light")
            || !self.grants.entities.contains_key(id)
            || self.grants.groups.get(id) != Some(&group.members)
            || reference.validate(&parent.state).is_err()
        {
            return Unknown;
        }
        let mut result = None;
        for member in &group.members {
            let Ok(observation) = frame.current(member, now) else {
                return Unknown;
            };
            let leaf = &observation.state;
            if observation.as_of < parent.as_of
                || domain(member) != Some("light")
                || !self.grants.entities.contains_key(member)
                || self.groups.contains_key(member)
                || leaf
                    .attributes()
                    .get("entity_id")
                    .is_some_and(|v| !v.is_null())
            {
                return Unknown;
            }
            let state = match leaf.state() {
                "on" => On,
                "off" => Off,
                _ => return Unknown,
            };
            // A mixed group may be configured for "any" or "all". Do not
            // assume which until HA reports the new aggregate.
            if result.is_some_and(|prior| prior != state) {
                return Unknown;
            }
            result = Some(state);
        }
        result.unwrap_or(Unknown)
    }
}

#[cfg(test)]
mod tests {
    use super::{LightGroupView::*, *};
    use crate::RefreshFailure;
    use nexa_config::HaControlPolicyConfig;
    use serde_json::json;
    use std::time::Duration;

    const GROUP: &str = "light.group";
    const FIRST: &str = "light.first";
    const SECOND: &str = "light.second";

    fn fixture(second: &str) -> (ControlPolicy, StateFrame, Instant) {
        let mut grants = HaControlPolicyConfig::default();
        for id in [GROUP, FIRST, SECOND] {
            grants.entities.insert(id.into(), vec!["turn_on".into()]);
        }
        grants
            .groups
            .insert(GROUP.into(), vec![FIRST.into(), SECOND.into()]);
        let groups = ControlPolicy::reviewed_groups(&grants);
        let policy = ControlPolicy::new(grants).with_effects(Default::default(), groups);
        let at = Instant::now();
        let frame = StateFrame::test_snapshot(
            Duration::from_secs(5),
            at,
            &[
                json!({"entity_id": GROUP, "state":"off", "attributes":{"entity_id":[SECOND, FIRST]},
                   "last_updated":"2100-01-01T00:00:00+00:00"}),
                json!({"entity_id": FIRST,"state":"on","attributes":{},
                   "last_updated":"2000-01-01T00:00:00+00:00"}),
                json!({"entity_id": SECOND,"state":second,"attributes":{}}),
            ],
        );
        (policy, frame, at + Duration::from_secs(1))
    }

    #[test]
    fn only_newer_unanimous_leaves_override_the_display_and_never_mutate_the_frame() {
        let (policy, mut frame, now) = fixture("on");
        let view = |frame: &StateFrame| policy.light_group_view(GROUP, frame, now);
        assert_eq!(view(&frame), Reported);
        frame.entries.get_mut(FIRST).unwrap().as_of = now;
        assert_eq!(view(&frame), On);
        assert_eq!(frame.entity(GROUP, now).unwrap().state(), "off");
        frame.entries.get_mut(GROUP).unwrap().as_of = now - Duration::from_millis(50);
        assert_eq!(view(&frame), Unknown, "second leaf predates latest parent");
        frame.entries.get_mut(SECOND).unwrap().as_of = now;
        assert_eq!(view(&frame), On);
        frame.entries.get_mut(GROUP).unwrap().as_of = now;
        assert_eq!(view(&frame), Reported);
    }

    #[test]
    fn mixed_missing_disabled_or_unreviewed_members_cannot_imply_a_group_state() {
        for status in ["off", "unknown", "unavailable"] {
            let (policy, mut frame, now) = fixture(status);
            frame.entries.get_mut(FIRST).unwrap().as_of = now;
            assert_eq!(policy.light_group_view(GROUP, &frame, now), Unknown);
        }
        let (mut policy, mut frame, now) = fixture("on");
        let mut deleted = frame.clone();
        deleted.entries.remove(FIRST);
        deleted.deletions.insert(FIRST.into(), now);
        assert_eq!(policy.light_group_view(GROUP, &deleted, now), Unknown);
        frame.entries.get_mut(FIRST).unwrap().as_of = now;
        let mut changed = frame.clone();
        changed.entries.get_mut(GROUP).unwrap().state = std::sync::Arc::new(
            serde_json::from_value(json!({"entity_id":GROUP,"state":"off",
                "attributes":{"entity_id":[FIRST,"light.other"]}}))
            .unwrap(),
        );
        assert_eq!(policy.light_group_view(GROUP, &changed, now), Unknown);
        assert_eq!(
            policy.light_group_view(GROUP, &frame, now + Duration::from_secs(5)),
            Unknown
        );
        let mut denied = frame.clone();
        denied.refresh_failure = Some(RefreshFailure::Unauthorized);
        assert_eq!(policy.light_group_view(GROUP, &denied, now), Unknown);
        policy.grants.entities.remove(SECOND);
        assert_eq!(policy.light_group_view(GROUP, &frame, now), Unknown);
    }
}
