use std::{collections::HashMap, fmt, sync::Arc, time::Duration};

use chrono::{DateTime, FixedOffset};
use serde::Deserialize;
use serde_json::{Map, Value};
use thiserror::Error;
use tokio::time::Instant;

#[derive(Clone, Deserialize)]
pub struct EntityState {
    entity_id: String,
    state: String,
    attributes: Map<String, Value>,
    last_updated: Option<DateTime<FixedOffset>>,
    last_reported: Option<DateTime<FixedOffset>>,
}

impl fmt::Debug for EntityState {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EntityState")
            .finish_non_exhaustive()
    }
}

impl EntityState {
    pub fn entity_id(&self) -> &str {
        &self.entity_id
    }

    pub fn state(&self) -> &str {
        &self.state
    }

    pub fn attributes(&self) -> &Map<String, Value> {
        &self.attributes
    }

    pub fn reported_at(&self) -> Option<DateTime<FixedOffset>> {
        self.last_reported.or(self.last_updated)
    }

    /// Ignore an older report of the same binary light only when both
    /// versions are known. Never carry over permissions, membership or
    /// capability metadata across a change, an outage or a deletion.
    pub(crate) fn older_light_report(&self, prior: &Self) -> bool {
        // Switching the light can clear or remove its dynamic attributes.
        // Ignore only those fields. Require equal metadata in both
        // directions so a removed capability is not silently restored.
        let unchanged = |source: &Self, target: &Self| {
            source.attributes.iter().all(|(key, value)| {
                matches!(
                    key.as_str(),
                    "brightness"
                        | "color_mode"
                        | "color_temp"
                        | "color_temp_kelvin"
                        | "hs_color"
                        | "rgb_color"
                        | "rgbw_color"
                        | "rgbww_color"
                        | "xy_color"
                        | "effect"
                ) || target.attributes.get(key) == Some(value)
            })
        };
        self.reported_at()
            .zip(prior.reported_at())
            .is_some_and(|(new, old)| new < old)
            && self.entity_id.starts_with("light.")
            && self.entity_id == prior.entity_id
            && matches!(self.state(), "on" | "off")
            && unchanged(self, prior)
            && unchanged(prior, self)
    }

    pub(crate) fn valid(&self) -> bool {
        // Home Assistant text/sensor entities (e.g. sensor.kza_focus_name) legitimately report "".
        domain(&self.entity_id).is_some()
    }
}

pub(crate) fn domain(entity_id: &str) -> Option<&str> {
    let (domain, name) = entity_id.split_once('.')?;
    let valid_part = |part: &str| {
        !part.is_empty()
            && part
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_')
    };
    (valid_part(domain) && valid_part(name)).then_some(domain)
}

#[derive(Debug, Clone, Copy, Error, PartialEq, Eq)]
pub enum StateReadError {
    #[error("no observation for this entity")]
    Missing,
    #[error("entity observation has expired")]
    Stale,
}

#[derive(Clone)]
pub(crate) struct Observation {
    pub state: Arc<EntityState>,
    pub as_of: Instant,
}

pub(crate) fn is_fresh(as_of: Instant, now: Instant, max_staleness: Duration) -> bool {
    now.checked_duration_since(as_of)
        .is_some_and(|age| age < max_staleness)
}

/// Last full refresh failure or rejected credential. Only bounded, non-sensitive codes reach the dashboard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefreshFailure {
    Unauthorized,
    CredentialsPaused,
    Forbidden,
    Transport,
    InvalidResponse,
    Http,
}

impl RefreshFailure {
    pub fn code(self) -> &'static str {
        match self {
            Self::Unauthorized => "unauthorized",
            Self::CredentialsPaused => "credentials_paused",
            Self::Forbidden => "forbidden",
            Self::Transport => "transport",
            Self::InvalidResponse => "invalid_response",
            Self::Http => "http_error",
        }
    }
}

/// A point-in-time view. Publishing a new frame never changes an earlier frame.
#[derive(Clone)]
pub struct StateFrame {
    pub(crate) entries: HashMap<String, Observation>,
    pub(crate) deletions: HashMap<String, Instant>,
    pub(crate) snapshot_at: Option<Instant>,
    pub(crate) refresh_failure: Option<RefreshFailure>,
    pub(crate) credential_rejected_at: Option<Instant>,
    // A recovered frame must not make plans admitted before a denial eligible again.
    pub(crate) access_epoch: u64,
    pub(crate) consecutive_failures: u64,
    pub(crate) max_staleness: Duration,
}

impl fmt::Debug for StateFrame {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("StateFrame")
            .field("entity_count", &self.entries.len())
            .field("max_staleness", &self.max_staleness)
            .finish()
    }
}

impl StateFrame {
    pub(crate) fn empty(max_staleness: Duration) -> Self {
        Self {
            entries: HashMap::new(),
            deletions: HashMap::new(),
            snapshot_at: None,
            refresh_failure: None,
            credential_rejected_at: None,
            access_epoch: 0,
            consecutive_failures: 0,
            max_staleness,
        }
    }

    pub fn max_staleness(&self) -> Duration {
        self.max_staleness
    }

    pub fn refresh_failure(&self) -> Option<RefreshFailure> {
        self.refresh_failure
    }

    pub fn consecutive_failures(&self) -> u64 {
        self.consecutive_failures
    }

    pub fn access_denied(&self) -> bool {
        matches!(
            self.refresh_failure,
            Some(
                RefreshFailure::Unauthorized
                    | RefreshFailure::CredentialsPaused
                    | RefreshFailure::Forbidden
            )
        )
    }

    pub(crate) fn permits_epoch(&self, epoch: u64) -> bool {
        !self.access_denied() && self.access_epoch == epoch
    }

    pub fn snapshot_age(&self, now: Instant) -> Option<Duration> {
        now.checked_duration_since(self.snapshot_at?)
    }

    pub fn snapshot_is_fresh(&self, now: Instant) -> bool {
        !self.access_denied()
            && self
                .snapshot_at
                .is_some_and(|at| is_fresh(at, now, self.max_staleness))
    }

    #[doc(hidden)]
    pub fn test_snapshot(max_staleness: Duration, as_of: Instant, states_json: &[Value]) -> Self {
        let mut frame = Self::empty(max_staleness);
        frame.snapshot_at = Some(as_of);
        for raw in states_json {
            if let Ok(entity) = serde_json::from_value::<EntityState>(raw.clone()) {
                let id = entity.entity_id.clone();
                frame.entries.insert(
                    id,
                    Observation {
                        state: Arc::new(entity),
                        as_of,
                    },
                );
            }
        }
        frame
    }

    /// Freshness is per entity. An event for one entity cannot renew another.
    pub fn entity(&self, entity_id: &str, now: Instant) -> Result<&EntityState, StateReadError> {
        self.current(entity_id, now)
            .map(|observation| observation.state.as_ref())
    }

    pub(crate) fn current(
        &self,
        entity_id: &str,
        now: Instant,
    ) -> Result<&Observation, StateReadError> {
        if self.access_denied() {
            return Err(StateReadError::Stale);
        }
        let observation = self.entries.get(entity_id).ok_or(StateReadError::Missing)?;
        if !is_fresh(observation.as_of, now, self.max_staleness) {
            return Err(StateReadError::Stale);
        }
        Ok(observation)
    }
}

#[derive(Clone)]
pub(crate) struct Delta {
    pub entity_id: String,
    pub state: Option<Observation>,
    pub fired_at: Option<DateTime<FixedOffset>>,
    pub as_of: Instant,
}

impl Delta {
    pub fn apply(&self, frame: &mut StateFrame) -> bool {
        let version = match &self.state {
            Some(observation) => observation.state.last_updated,
            None => self.fired_at,
        };
        let prior = frame.entries.get(&self.entity_id);
        let current_version = prior.and_then(|current| current.state.last_updated);
        if matches!((version, current_version), (Some(incoming), Some(current)) if incoming < current)
        {
            return false;
        }
        if let Some(observation) = &self.state {
            if prior.is_some_and(|current| observation.state.older_light_report(&current.state)) {
                return false;
            }
            frame.deletions.remove(&self.entity_id);
            frame
                .entries
                .insert(self.entity_id.clone(), observation.clone());
        } else {
            frame.entries.remove(&self.entity_id);
            frame.deletions.insert(self.entity_id.clone(), self.as_of);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation(entity_id: &str, as_of: Instant) -> Delta {
        Delta {
            entity_id: entity_id.into(),
            state: Some(Observation {
                state: Arc::new(EntityState {
                    entity_id: entity_id.into(),
                    state: "off".into(),
                    attributes: Map::new(),
                    last_updated: None,
                    last_reported: None,
                }),
                as_of,
            }),
            fired_at: None,
            as_of,
        }
    }

    #[test]
    fn retaining_a_known_newer_light_never_extends_age_or_masks_changes_to_access() {
        let at = Instant::now();
        let mut frame = StateFrame::empty(Duration::from_secs(5));
        let mut initial = observation("light.one", at);
        let mut old = observation("light.one", at + Duration::from_secs(4));
        let old_time = "2026-11-25T00:01:00Z".parse().unwrap();
        let new_time = "2026-11-25T00:02:00Z".parse().unwrap();
        Arc::make_mut(&mut initial.state.as_mut().unwrap().state).last_reported = Some(new_time);
        let incoming = Arc::make_mut(&mut old.state.as_mut().unwrap().state);
        incoming.last_reported = Some(old_time);
        incoming.state = "on".into();
        assert!(initial.apply(&mut frame));
        assert!(!old.apply(&mut frame));
        assert!(matches!(
            frame.entity("light.one", at + Duration::from_secs(5)),
            Err(StateReadError::Stale)
        ));
        for status in ["unavailable", "unknown"] {
            let mut invalid = old.clone();
            Arc::make_mut(&mut invalid.state.as_mut().unwrap().state).state = status.into();
            assert!(invalid.apply(&mut frame.clone()));
        }
        let mut changed = old.clone();
        Arc::make_mut(&mut changed.state.as_mut().unwrap().state)
            .attributes
            .insert("entity_id".into(), serde_json::json!(["light.other"]));
        assert!(changed.apply(&mut frame.clone()));
        let mut dynamic = old.clone();
        let attrs = &mut Arc::make_mut(&mut dynamic.state.as_mut().unwrap().state).attributes;
        attrs.insert("brightness".into(), serde_json::json!(128));
        attrs.insert("color_mode".into(), serde_json::json!("rgb"));
        attrs.insert("rgb_color".into(), serde_json::json!([255, 255, 0]));
        assert!(!dynamic.apply(&mut frame.clone()));
        for key in ["supported_features", "supported_color_modes", "entity_id"] {
            let mut changed = frame.clone();
            Arc::make_mut(&mut changed.entries.get_mut("light.one").unwrap().state)
                .attributes
                .insert(key.into(), serde_json::json!(["test"]));
            assert!(dynamic.apply(&mut changed), "preserved a removed {key}");
            let state = changed.entity("light.one", dynamic.as_of).unwrap();
            assert!(!state.attributes().contains_key(key));
        }
        let mut unversioned = old.clone();
        Arc::make_mut(&mut unversioned.state.as_mut().unwrap().state).last_reported = None;
        assert!(unversioned.apply(&mut frame.clone()));
        old.state = None;
        assert!(old.apply(&mut frame));
        assert!(matches!(
            frame.entity("light.one", at),
            Err(StateReadError::Missing)
        ));
    }

    #[test]
    fn updating_one_entity_does_not_renew_another() {
        let mut frame = StateFrame::empty(Duration::from_secs(5));
        let start = Instant::now();
        observation("light.one", start).apply(&mut frame);
        let later = start + Duration::from_secs(5);
        observation("light.two", later).apply(&mut frame);
        assert!(matches!(
            frame.entity("light.one", later),
            Err(StateReadError::Stale)
        ));
        assert!(frame.entity("light.two", later).is_ok());
    }
}
