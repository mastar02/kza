//! Optional source clock for paired synthetic streams. No delay is added to
//! the real audio service, and no PCM is appended to manufacture quiet frames.
use std::ffi::OsStr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[cfg(any(feature = "voice-lab", test))]
use serde_json::{Value, json};
use tokio::time::Instant;

pub(super) const PERIOD: Duration = Duration::from_millis(80);

pub(super) fn enabled(value: Option<&OsStr>, replay: bool) -> bool {
    match value {
        None => false,
        Some(v) if v == "1" && replay => true,
        _ => panic!("paced replay requires 1, voice-lab and a frozen read cache"),
    }
}

#[derive(Clone, Default)]
pub(super) struct Cadence(Arc<Mutex<Vec<u64>>>);

impl Cadence {
    /// One absolute deadline per frame, including the first. A late inference
    /// does not shift every subsequent frame. Preserve overruns for analysis.
    pub(super) async fn wait(start: Instant, number: usize) -> Instant {
        let due = start + PERIOD * u32::try_from(number + 1).unwrap();
        tokio::time::sleep_until(due).await;
        due
    }

    pub(super) fn published(&self, due: Instant) {
        let lag = u64::try_from(Instant::now().saturating_duration_since(due).as_micros()).unwrap();
        self.0.lock().unwrap().push(lag);
    }

    #[cfg(any(feature = "voice-lab", test))]
    pub(super) fn report(self, id: &str, frames: usize) -> Value {
        let mut lag = self.0.lock().unwrap();
        assert_eq!(lag.len(), frames);
        json!({"id":id, "late_us":std::mem::take(&mut *lag)})
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn late_frame_does_not_move_following_deadlines() {
        let clock = Cadence::default();
        let start = Instant::now();
        for i in 0..4 {
            let due = Cadence::wait(start, i).await;
            if i == 1 {
                tokio::time::advance(Duration::from_millis(103)).await;
            }
            clock.published(due);
        }
        let report = clock.report("pair", 4);
        let times = report["late_us"].as_array().unwrap();
        for (actual, expected) in times.iter().zip([0, 103_000, 23_000, 0]) {
            assert!(actual.as_u64().unwrap().abs_diff(expected) <= 1_000);
        }
    }

    #[test]
    fn never_enable_by_default_or_on_unbound_data() {
        assert!(!enabled(None, true));
        assert!(!enabled(None, false));
        assert!(enabled(Some(OsStr::new("1")), true));
        for (arg, read) in [("1", false), ("", true), ("2", true), ("0", true)] {
            assert!(std::panic::catch_unwind(|| enabled(Some(OsStr::new(arg)), read)).is_err());
        }
    }
}
