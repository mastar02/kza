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
    // None keeps PR4 outside the two explicit instrumented PR6 arms.
    contrast: Option<bool>,
}

#[derive(Clone, Copy, Debug)]
struct Point {
    at: Instant,
    seq: u64,
    level: Option<Level>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Level {
    raw: f32,
    relative: f32,
}

impl Level {
    fn voiced(rms: f32, vad: f32, floor: f32) -> Option<Self> {
        if !(0.0..=1.).contains(&rms)
            || !(0.0..=1.).contains(&vad)
            || !floor.is_finite()
            || floor <= 0.
            || floor > 1.
        {
            return None;
        }
        let relative = rms / (1.8 * floor);
        if !relative.is_finite() {
            None
        } else if vad >= 0.5 && relative >= 1. {
            Some(Self { raw: rms, relative })
        } else {
            Some(Self::default())
        }
    }

    fn leads(self, other: Self) -> bool {
        self.raw > 0.
            && (other.raw == 0.
                || (Group::clear_lead(self.raw, other.raw)
                    && Group::clear_lead(self.relative, other.relative)))
    }
}

fn measure(points: &VecDeque<Point>, trigger: Instant) -> Option<Vec<Level>> {
    let distance = |p: &Point| trigger.max(p.at).duration_since(trigger.min(p.at));
    let (at, nearest) = points.iter().enumerate().min_by_key(|(_, p)| distance(p))?;
    if distance(nearest) > SKEW {
        return None;
    }
    // Never use a level from a second intervention or bridge a lost frame.
    // Cap by both frame count and arrival time even for bursty capture.
    let mut windows = Vec::with_capacity(17);
    let mut count = 0usize;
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
        let level = p.level?;
        if count >= 2 {
            windows.push(Level {
                raw: a.raw.min(b.raw).min(level.raw),
                relative: a.relative.min(b.relative).min(level.relative),
            });
        }
        count += 1;
        (a, b) = (b, level);
        prev = Some(p);
    }
    (!windows.is_empty()).then_some(windows)
}

// Only the two synthetic consumers compare the exact ordered f32 inputs
// to the veto. Missing evidence cannot be confused with a silent scene.
fn fingerprint(evidence: Option<&(Vec<Level>, Level)>) -> String {
    use ring::digest::{Context, SHA256};
    use std::fmt::Write;
    let Some((own, rival)) = evidence else {
        return String::new();
    };
    let mut hash = Context::new(&SHA256);
    for level in own.iter().chain([rival]) {
        hash.update(&level.raw.to_le_bytes());
        hash.update(&level.relative.to_le_bytes());
    }
    let mut hex = String::with_capacity(64);
    for byte in hash.finish().as_ref() {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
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

    fn evidence(&self, room: &str, trigger: Instant) -> Option<(Vec<Level>, Level)> {
        if self.overflow || self.rooms.len() != ROOMS {
            return None;
        }
        let own = self
            .rooms
            .iter()
            .find(|(id, _)| id == room)
            .and_then(|(_, points)| measure(points, trigger))?;
        let mut strongest = Level::default();
        for (id, points) in &self.rooms {
            if id != room {
                for other in measure(points, trigger)? {
                    strongest.raw = strongest.raw.max(other.raw);
                    strongest.relative = strongest.relative.max(other.relative);
                }
            }
        }
        Some((own, strongest))
    }

    fn check(&self, room: &str, trigger: Instant, tempo: bool) -> bool {
        let evidence = self.evidence(room, trigger);
        // PR4 always demands a single physical triple clearing both bounds.
        let reference = evidence
            .as_ref()
            .is_some_and(|(own, peer)| own.iter().any(|level| level.leads(*peer)));
        let Some(relative_only) = self.contrast else {
            return reference;
        };
        // PR6 only. Preserve the sustained local voice requirement, every
        // integrity check, and the strongest relative rival across all rooms.
        let relative = evidence.as_ref().is_some_and(|(own, peer)| {
            own.iter().any(|level| {
                level.raw > 0.
                    && (peer.raw == 0. || Group::clear_lead(level.relative, peer.relative))
            })
        });
        let allowed = if relative_only { relative } else { reference };
        let input = fingerprint(evidence.as_ref());
        tracing::info!(
            room_id = room,
            multi_rate = tempo,
            pr6_input = input.as_str(),
            pr6_reference = reference,
            pr6_relative = relative,
            pr6_allowed = allowed,
            "synthetic room veto"
        );
        allowed
    }

    pub(super) fn clear(&self, room: &str, trigger: Instant) -> bool {
        self.check(room, trigger, true)
    }

    pub(super) fn restrict(
        &self,
        room: &str,
        trigger: Instant,
        source: SourceEvidence,
    ) -> SourceEvidence {
        if source.ambiguous || self.check(room, trigger, false) {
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
        Self::with_synthetic_scene(Scene::default())
    }

    /// PR6 only. Both arms observe the same two bounds on each query.
    /// The reference retains PR4. The variant omits only the raw RMS lead.
    #[must_use]
    pub fn synthetic_room_contrast(relative_only: bool) -> Self {
        Self::with_synthetic_scene(Scene {
            contrast: Some(relative_only),
            ..Scene::default()
        })
    }

    fn with_synthetic_scene(scene: Scene) -> Self {
        let state = State {
            secondary: Some(super::secondary_lab::Election::default()),
            scene: Some(scene),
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
    fn contrast_drops_only_the_absolute_lead_and_never_resolves_prior_doubt() {
        let t = Instant::now();
        let at = t + Duration::from_millis(1200);
        let dubious = SourceEvidence {
            alone: false,
            ambiguous: true,
        };
        for (raw, floor, reference, relative) in [
            (0., 0.004, true, true),
            (0.025, 0.004, true, true),
            (0.025, 0.001, false, false),
            (0.040, 0.004, false, false),
            (0.060, 0.020, false, true),
        ] {
            let mut scene = array(t, raw, floor);
            for (arm, expected) in [
                (None, reference),
                (Some(false), reference),
                (Some(true), relative),
            ] {
                scene.contrast = arm;
                assert_eq!(scene.clear("a", at), expected);
                assert_eq!(scene.restrict("a", at, dubious), dubious);
                assert!(!scene.clear("c", at));
                assert!(!scene.clear("unknown", at));
            }
        }
    }

    #[test]
    fn contrast_only_lifts_the_synthetic_veto_before_existing_elections() {
        let t = Instant::now();
        let at = t + Duration::from_millis(1200);
        let end = at + super::super::OVERLAP_WINDOW;
        for arm in [false, true] {
            let a = WakeArbiter::synthetic_room_contrast(arm);
            let mut scene = array(t, 0.060, 0.020);
            scene.contrast = Some(arm);
            a.state.lock().unwrap().scene = Some(scene);
            let mut p = a.quiet_proof(at, Duration::ZERO).unwrap();
            p.enter_secondary("a", at, 1., [3.; 3].into_iter());
            assert_eq!(p.secondary_publication_for("a", end), arm.then_some(true));
            assert_eq!(p.secondary_publication_for("a", end), None);
            let claim = a.begin("a", at, 0.8, 0.05);
            let (_, _, source) = claim.finish_capture(0.04, end, true);
            assert_eq!(source.ambiguous, !arm);
            assert_eq!(source.alone, arm);
        }
    }

    #[test]
    fn contrast_requires_complete_consecutive_triples_on_every_channel() {
        let t = Instant::now();
        let at = t + Duration::from_millis(1200);
        for arm in [false, true] {
            let mut s = array(t, 0., 0.004);
            s.contrast = Some(arm);
            let before = fingerprint(s.evidence("a", at).as_ref());
            assert_eq!(before.len(), 64);
            for p in s.rooms[0].1.range_mut(2..) {
                p.level = Some(Level::default());
            }
            assert_ne!(before, fingerprint(s.evidence("a", at).as_ref()));
            assert!(!s.clear("a", at));
            s.rooms[0].1[2] = signal(t, 2, 0.04, 0.004);
            assert!(s.clear("a", at));
            s.rooms[1].1[10].level = None;
            assert!(!s.clear("a", at));
            assert!(fingerprint(s.evidence("a", at).as_ref()).is_empty());
            s.rooms[1].1.remove(10);
            assert!(!s.clear("a", at));
            s.rooms.pop();
            assert!(!s.clear("a", at));
        }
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
        for point in s.rooms[1].1.range_mut(10..12) {
            point.level = Level::voiced(0.2, 1., 0.004);
        }
        assert_eq!(s.restrict("a", at, solo), solo);
        assert_eq!(s.restrict("a", at, ambiguous), ambiguous);
        s.rooms[1].1[12] = signal(t, 12, 0.2, 0.004);
        assert_eq!(s.restrict("a", at, solo), ambiguous);
        assert_eq!(s.restrict("b", at, ambiguous), ambiguous);
        assert!(!s.clear("b", at + Duration::from_secs(1)));
    }

    #[test]
    fn synthetic_veto_unknown_data_is_not_background() {
        let t = Instant::now();
        let at = t + Duration::from_millis(1200);
        for (rms, vad, floor) in [
            (0.08, f32::NAN, 0.004),
            (0.08, 1.01, 0.004),
            (0.08, 1., 0.),
            (0.1, 1., f32::INFINITY),
            (f32::NAN, 0., 0.004),
            (-0.1, 0., 0.004),
        ] {
            let mut s = array(t, 0., 0.004);
            s.rooms[1].1[12].level = Level::voiced(rms, vad, floor);
            assert!(!s.clear("a", at));
        }
    }

    #[test]
    fn synthetic_veto_does_not_mix_independent_peak_windows() {
        let t = Instant::now();
        let at = t + Duration::from_millis(1200);
        let mut s = array(t, 0.04, 0.004);
        for (i, point) in s.rooms[0].1.iter_mut().enumerate() {
            let (raw, floor) = if i < 9 { (0.08, 0.008) } else { (0.04, 0.002) };
            point.level = Level::voiced(raw, 1., floor);
        }
        assert!(!s.clear("a", at));
        for point in s.rooms[0].1.range_mut(10..13) {
            point.level = Level::voiced(0.08, 1., 0.002);
        }
        assert!(s.clear("a", at));
    }

    #[test]
    fn synthetic_veto_time_limits_are_asymmetric_and_inclusive() {
        let t = Instant::now();
        let at = t + Duration::from_millis(1200);
        for (index, clear) in [(0, false), (16, false), (17, true)] {
            let mut s = array(t, 0., 0.004);
            for point in s.rooms[1].1.range_mut(index..index + 3) {
                point.level = Level::voiced(0.07, 1., 0.004);
            }
            assert_eq!(s.clear("a", at), clear);
        }
        let mut s = array(t, 0., 0.004);
        for point in s.rooms[1].1.range_mut(..3) {
            point.level = Level::voiced(0.07, 1., 0.004);
        }
        assert!(s.clear("a", at + Duration::from_millis(80)));
    }

    #[test]
    fn synthetic_veto_only_withholds_without_selecting_another_source() {
        let t = Instant::now();
        let at = t + Duration::from_millis(1200);
        for winner in ["a", "b"] {
            let a = WakeArbiter::synthetic_room_veto();
            a.state.lock().unwrap().scene = Some(array(t, 0.08, 0.004));
            let mut p = a.quiet_proof(at, Duration::ZERO).unwrap();
            p.enter_secondary(winner, at, 1., [3.; 3].into_iter());
            let end = at + super::super::OVERLAP_WINDOW;
            if winner == "a" {
                assert_eq!(p.secondary_publication_for("b", end), None);
            }
            assert_eq!(
                p.secondary_publication_for(winner, end),
                (winner == "b").then_some(true)
            );
            let claim = a.begin(winner, at, 0.8, 0.05);
            let (_, _, source) = claim.finish_capture(0.04, end, true);
            assert_eq!(source.ambiguous, winner == "a");
            assert_eq!(source.alone, winner == "b");
        }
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
