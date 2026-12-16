//! PR4. Explicit four-channel lab only. Sustained speech without a wake
//! may veto a room assumption, never supply an utterance or a destination.

use super::{Group, SourceEvidence, State, WakeArbiter};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

const CAP: usize = 256;
const ROOMS: usize = 4;
const SKEW: Duration = Duration::from_millis(120);

#[derive(Default, Debug)]
pub(super) struct Scene {
    rooms: Vec<(String, VecDeque<Point>)>,
    overflow: bool,
}

#[derive(Clone, Copy, Debug)]
struct Point {
    at: Instant,
    seq: u64,
    level: Level,
}

#[derive(Debug, Clone, Copy, Default)]
struct Level {
    raw: f32,
    relative: f32,
}

impl Level {
    fn voiced(rms: f32, vad: f32, floor: f32) -> Self {
        let relative = rms / (1.8 * floor);
        if (0.5..=1.).contains(&vad)
            && rms.is_finite()
            && rms > 0.
            && relative.is_finite()
            && relative >= 1.
        {
            Self { raw: rms, relative }
        } else {
            Self::default()
        }
    }

    fn leads(self, other: Self) -> bool {
        self.raw > 0.
            && (other.raw == 0.
                || (Group::clear_lead(self.raw, other.raw)
                    && Group::clear_lead(self.relative, other.relative)))
    }
}

fn measure(points: &VecDeque<Point>, trigger: Instant) -> Option<Level> {
    let distance = |p: &Point| trigger.max(p.at).duration_since(trigger.min(p.at));
    let (at, nearest) = points.iter().enumerate().min_by_key(|(_, p)| distance(p))?;
    if distance(nearest) > SKEW {
        return None;
    }
    // Never use a level from a second intervention or bridge a lost frame.
    // Cap by both frame count and arrival time even for bursty capture.
    let mut best = Level::default();
    let mut a = Level::default();
    let mut b = Level::default();
    let mut prev: Option<&Point> = None;
    for p in points.range(at.saturating_sub(15)..(at + 4).min(points.len())) {
        let limit = if p.at <= trigger { 15 * 80 } else { 3 * 80 };
        if distance(p) > Duration::from_millis(limit) {
            continue;
        }
        if let Some(last) = prev
            && (last.seq.checked_add(1) != Some(p.seq)
                || p.at.checked_duration_since(last.at)? > SKEW)
        {
            return None;
        }
        best.raw = best.raw.max(a.raw.min(b.raw).min(p.level.raw));
        best.relative = best
            .relative
            .max(a.relative.min(b.relative).min(p.level.relative));
        (a, b) = (b, p.level);
        prev = Some(p);
    }
    Some(best)
}

impl Scene {
    fn observe(&mut self, room: &str, point: Point) {
        let idx = self.rooms.iter().position(|(id, _)| id == room);
        let points = if let Some(index) = idx {
            &mut self.rooms[index].1
        } else if self.rooms.len() == ROOMS || room.is_empty() {
            self.overflow = true;
            return;
        } else {
            let index = self.rooms.len();
            self.rooms.push((room.into(), VecDeque::with_capacity(CAP)));
            &mut self.rooms[index].1
        };
        if points
            .back()
            .is_some_and(|p| point.at < p.at || point.seq <= p.seq)
        {
            points.clear();
        }
        if points.len() == CAP {
            points.pop_front();
        }
        points.push_back(point);
    }

    pub(super) fn clear(&self, room: &str, trigger: Instant) -> bool {
        if self.overflow || self.rooms.len() != ROOMS {
            return false;
        }
        let Some(own) = self
            .rooms
            .iter()
            .find(|(id, _)| id == room)
            .and_then(|(_, points)| measure(points, trigger))
        else {
            return false;
        };
        self.rooms.iter().all(|(id, points)| {
            id == room || measure(points, trigger).is_some_and(|other| own.leads(other))
        })
    }

    pub(super) fn restrict(
        &self,
        room: &str,
        trigger: Instant,
        source: SourceEvidence,
    ) -> SourceEvidence {
        if source.ambiguous || self.clear(room, trigger) {
            source
        } else {
            SourceEvidence {
                alone: false,
                ambiguous: true,
            }
        }
    }
}

impl WakeArbiter {
    /// Synthetic opt-in only. Neither the normal constructor nor PR3 records these levels.
    #[must_use]
    pub fn synthetic_room_veto() -> Self {
        let state = State {
            secondary: Some(super::secondary_lab::Election::default()),
            scene: Some(Scene::default()),
            ..Default::default()
        };
        Self {
            state: Arc::new(Mutex::new(state)),
            ..Default::default()
        }
    }

    pub(crate) fn room_veto_enabled(&self) -> bool {
        self.state.lock().is_ok_and(|s| s.scene.is_some())
    }

    pub(crate) fn observe_room(
        &self,
        room: &str,
        at: Instant,
        seq: u64,
        rms: f32,
        vad: f32,
        floor: f32,
    ) {
        if let Ok(mut s) = self.state.lock()
            && let Some(scene) = s.scene.as_mut()
        {
            scene.observe(
                room,
                Point {
                    at,
                    seq,
                    level: Level::voiced(rms, vad, floor),
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(t: Instant, seq: u64, level: f32, floor: f32) -> Point {
        Point {
            at: t + Duration::from_millis(80 * seq),
            seq,
            level: Level::voiced(level, 1., floor),
        }
    }

    fn array(t: Instant, level: f32, floor: f32) -> Scene {
        let mut s = Scene::default();
        for seq in 0..20 {
            s.observe("a", signal(t, seq, 0.04, 0.004));
            s.observe("b", signal(t, seq, level, floor));
            s.observe("c", signal(t, seq, 0., 0.004));
            s.observe("d", signal(t, seq, 0., 0.004));
        }
        s
    }

    #[test]
    fn synthetic_veto_demands_absolute_and_relative_leads() {
        let t = Instant::now();
        for (raw, floor, clear) in [
            (0., 0.004, true),
            (0.025, 0.004, true),
            (0.03, 0.004, false),
            (0.02, 0.001, false),
            (0.06, 0.02, false),
            (0.04, 0.004, false),
        ] {
            let s = array(t, raw, floor);
            assert_eq!(s.clear("a", t + Duration::from_millis(1200)), clear);
        }
        assert!(!WakeArbiter::default().room_veto_enabled());
        assert!(!WakeArbiter::synthetic_secondary().room_veto_enabled());
    }

    #[test]
    fn synthetic_veto_is_one_way_and_never_uses_a_transient() {
        let t = Instant::now();
        let at = t + Duration::from_millis(1200);
        let mut s = array(t, 0., 0.004);
        let ambiguous = SourceEvidence {
            alone: false,
            ambiguous: true,
        };
        let solo = SourceEvidence {
            alone: true,
            ambiguous: false,
        };
        for i in 10..12 {
            s.rooms[1].1[i] = signal(t, i as u64, 0.2, 0.004);
        }
        assert_eq!(s.restrict("a", at, solo), solo);
        assert_eq!(s.restrict("a", at, ambiguous), ambiguous);
        s.rooms[1].1[12] = signal(t, 12, 0.2, 0.004);
        assert_eq!(s.restrict("a", at, solo), ambiguous);
        assert_eq!(s.restrict("b", at, ambiguous), ambiguous);
        assert!(!s.clear("b", at + Duration::from_secs(1)));
    }

    #[test]
    fn synthetic_veto_breaks_on_discontinuities_and_limits_memory() {
        let t = Instant::now();
        let mut s = array(t, 0., 0.004);
        s.rooms[1].1.remove(12);
        assert!(!s.clear("a", t + Duration::from_millis(1200)));
        assert!(!s.clear("unknown", t));
        for i in 20..400 {
            s.observe("a", signal(t, i, 0.04, 0.004));
        }
        assert_eq!(s.rooms[0].1.len(), CAP);
        assert!(!s.clear("a", t));
        s.observe("a", signal(t, 1, 0.04, 0.004));
        assert_eq!(s.rooms[0].1.len(), 1);
        s.observe("e", signal(t, 1, 0.04, 0.004));
        assert_eq!(s.rooms.len(), ROOMS);
        assert!(s.overflow);
    }
}
