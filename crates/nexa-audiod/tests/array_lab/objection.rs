//! AR380. Synthetic, aligned 80 ms frames only. These bits describe evidence
//! at W+3 for hypothetical winners, without deciding eligibility for delivery.

use std::f32::consts::SQRT_2;

const W: usize = 15; // Index of the crossing within W-15..=W+3.
const WINDOW: usize = W + 1 + 3;
const IDLE: usize = 125;

struct Background {
    samples: [f32; IDLE],
    next: usize,
    len: usize,
    cached: Option<f32>,
}

impl Default for Background {
    fn default() -> Self {
        Self {
            samples: [0.0; IDLE],
            next: 0,
            len: 0,
            cached: None,
        }
    }
}

impl Background {
    fn push(&mut self, level: f32) {
        self.samples[self.next] = level;
        self.next = (self.next + 1) % IDLE;
        self.len = (self.len + 1).min(IDLE);
        self.cached = None;
    }

    // Same f32 interpolation as wake_onset_gate._floor. Sort a copy so
    // eviction always follows idle observation order, not level or time.
    fn floor(&mut self) -> f32 {
        if self.len < 13 {
            return 0.002;
        }
        *self.cached.get_or_insert_with(|| {
            let mut levels = self.samples;
            levels[..self.len].sort_unstable_by(f32::total_cmp);
            let rank = (self.len - 1) as f32 / 5.0;
            let i = rank as usize;
            (levels[i] + (levels[i + 1] - levels[i]) * rank.fract()).clamp(0.0006, 0.05)
        })
    }
}

#[derive(Clone, Copy, Default)]
struct Frame {
    voiced: [f32; 4],
    floor: [f32; 4],
    first: [bool; 4],
}

#[derive(Default)]
pub struct Meter {
    noise: [Background; 4],
    window: [Frame; WINDOW],
    seen: [bool; 4],
    filled: usize,
    invalid: bool,
}

impl Meter {
    /// Push one aligned frame. On a role's first crossing plus three frames
    /// the mask is 1 (eligible), plus 2 (one rival) and 4 (two simultaneous
    /// rivals). All other positions are zero. Invalid input ends the trial.
    pub fn push(&mut self, rms: [f32; 4], vad: [f32; 4], crossed: [bool; 4]) -> Option<[u8; 4]> {
        if self.invalid || !rms.iter().chain(&vad).all(|x| (0.0..=1.0).contains(x)) {
            self.invalid = true;
            return None;
        }
        let first = std::array::from_fn(|i| crossed[i] && !self.seen[i]);
        let mut frame = Frame {
            first,
            ..Frame::default()
        };
        for (i, noise) in self.noise.iter_mut().enumerate() {
            self.seen[i] |= crossed[i];
            // Snapshot all four floors before W, even for idle rivals.
            // Later crossings still use their own advancing histories.
            if first.contains(&true) || vad[i] >= 0.5 {
                frame.floor[i] = noise.floor();
            }
            if vad[i] < 0.2 {
                noise.push(rms[i]);
            } else if vad[i] >= 0.5 {
                frame.voiced[i] = rms[i];
            }
        }
        self.window.rotate_left(1);
        self.window[WINDOW - 1] = frame;
        self.filled = (self.filled + 1).min(WINDOW);
        Some(std::array::from_fn(|i| {
            if self.filled == WINDOW && self.window[W].first[i] {
                self.assess(i)
            } else {
                0
            }
        }))
    }

    // A triple carries a 19-bit time mask and its two minima. Each voiced
    // frame before W uses its own floor. W and all later frames use W's.
    fn triples(&self, role: usize) -> impl Iterator<Item = (u32, f32, f32)> {
        self.window
            .windows(3)
            .enumerate()
            .filter_map(move |(start, frames)| {
                let mut raw = 1.0_f32;
                let mut relative = f32::INFINITY;
                for (j, frame) in frames.iter().enumerate() {
                    let level = frame.voiced[role];
                    if level == 0.0 {
                        return None;
                    }
                    let floor = self.window[(start + j).min(W)].floor[role];
                    let ratio = level / (1.8 * floor);
                    if ratio < 1.0 {
                        return None;
                    }
                    raw = raw.min(level);
                    relative = relative.min(ratio);
                }
                Some((0b111 << start, raw, relative))
            })
    }

    fn assess(&self, winner: usize) -> u8 {
        let mut own = 0;
        let (mut raw, mut relative) = (0.0_f32, 0.0_f32);
        for (frames, level, ratio) in self.triples(winner) {
            own |= frames;
            raw = raw.max(level);
            relative = relative.max(ratio);
        }
        if own == 0 {
            return 0;
        }
        let mut shared = 0;
        for (role, &crossed) in self.seen.iter().enumerate() {
            if crossed {
                continue;
            }
            // Union within a role before checking intersections across roles.
            let mut rival = 0;
            for (frames, level, ratio) in self.triples(role) {
                if level >= raw * SQRT_2 && ratio >= relative * SQRT_2 {
                    rival |= frames & own;
                }
            }
            if shared & rival != 0 {
                return 7;
            }
            shared |= rival;
        }
        if shared == 0 { 1 } else { 3 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy)]
    struct Tick {
        rms: [f32; 4],
        vad: [f32; 4],
        crossed: [bool; 4],
    }

    const IDLE_TICK: Tick = Tick {
        rms: [0.002; 4],
        vad: [0.0; 4],
        crossed: [false; 4],
    };

    fn voice(frames: &mut [Tick], role: usize, level: f32) {
        for tick in frames {
            tick.rms[role] = level;
            tick.vad[role] = 0.5;
        }
    }

    fn replay<const N: usize>(frames: [Tick; N]) -> [[u8; 4]; N] {
        let mut meter = Meter::default();
        frames.map(|t| meter.push(t.rms, t.vad, t.crossed).unwrap())
    }

    fn trial() -> [Tick; 36] {
        let mut frames = [IDLE_TICK; 36];
        frames[28].crossed[0] = true;
        voice(&mut frames[20..23], 0, 0.02);
        frames
    }

    #[test]
    fn first_crossing_only_even_if_too_early_or_simultaneous() {
        let mut frames = [IDLE_TICK; 24];
        for role in 0..4 {
            voice(&mut frames[8..11], role, 0.02);
        }
        frames[14].crossed[0] = true;
        frames[15].crossed = [true, true, false, true];
        frames[16].crossed = [true; 4];
        frames[19].crossed = [true; 4];
        let mut expected = [[0; 4]; 24];
        expected[18] = [0, 1, 0, 1];
        expected[19] = [0, 0, 1, 0];
        assert_eq!(replay(frames), expected);
    }

    #[test]
    fn crossings_before_history_and_through_w_plus_three_veto_a_rival() {
        let mut frames = trial();
        voice(&mut frames[20..23], 1, 0.04);
        voice(&mut frames[20..23], 2, 0.04);
        assert_eq!(replay(frames)[31], [7, 0, 0, 0]);
        for at in [0, 12, 13, 28, 31, 32, 35] {
            let mut variant = frames;
            variant[at].crossed[1] = true;
            assert_eq!(replay(variant)[31][0], if at <= 31 { 3 } else { 7 });
        }
    }

    #[test]
    fn exact_window_edges_even_for_a_long_rival_run() {
        for (start, expected) in [(12, 3), (13, 7), (29, 7), (30, 3)] {
            let mut frames = trial();
            voice(&mut frames, 0, 0.02);
            voice(&mut frames, 1, 0.04);
            voice(&mut frames[start..start + 3], 2, 0.04);
            assert_eq!(replay(frames)[31][0], expected);
        }
    }

    #[test]
    fn pairwise_contact_does_not_replace_three_way_overlap() {
        let mut frames = trial();
        voice(&mut frames[18..21], 1, 0.04);
        voice(&mut frames[22..25], 2, 0.04);
        assert_eq!(replay(frames)[31][0], 3);
        // A third rival shares exactly frame 20 with the winner and role 1.
        voice(&mut frames[20..23], 3, 0.04);
        assert_eq!(replay(frames)[31][0], 7);

        // Rivals overlap each other only in a gap of the winner.
        let mut frames = [IDLE_TICK; 36];
        frames[28].crossed[3] = true;
        voice(&mut frames[18..21], 3, 0.02);
        voice(&mut frames[24..27], 3, 0.02);
        voice(&mut frames[20..23], 0, 0.04);
        voice(&mut frames[22..25], 2, 0.04);
        assert_eq!(replay(frames)[31], [0, 0, 0, 3]);
    }

    #[test]
    fn separate_advantages_and_unshared_winner_maximum() {
        let mut frames = trial();
        for (i, t) in frames.iter_mut().enumerate() {
            t.rms[1] = if i < 4 { 0.001 } else { 0.02 };
            t.rms[2] = 0.006;
        }
        for at in [13, 28] {
            voice(&mut frames[at..at + 3], 0, 0.02);
        }
        voice(&mut frames[13..16], 1, 0.018); // relative only
        voice(&mut frames[28..31], 1, 0.04); // absolute only
        voice(&mut frames[13..16], 2, 0.04); // absolute only
        assert_eq!(replay(frames)[31][0], 1);
        voice(&mut frames[20..23], 3, 0.04);
        assert_eq!(replay(frames)[31][0], 3);
        voice(&mut frames[13..16], 0, 0.05);
        assert_eq!(replay(frames)[31][0], 1);
    }

    #[test]
    fn both_f32_bounds_are_inclusive_on_the_same_triple() {
        for (denominator, scale) in [(1.0 / 512.0, 1.0 / 32.0), (1.0 / 128.0, 1.0 / 16.0)] {
            // The first case isolates raw advantage, the second relative.
            let bound = SQRT_2 * scale;
            for (level, expected) in [(bound.next_down(), 3), (bound, 7), (bound.next_up(), 7)] {
                let mut frames = trial();
                for t in &mut frames {
                    t.rms[0] = (1.0 / 256.0) / 1.8;
                    t.rms[2] = denominator / 1.8;
                }
                voice(&mut frames[20..23], 0, 1.0 / 32.0);
                voice(&mut frames[20..23], 1, 0.5);
                voice(&mut frames[20..23], 2, level);
                assert_eq!(replay(frames)[31][0], expected);
            }
        }
    }

    #[test]
    fn cold_floor_until_thirteen_idle_levels_then_interpolate_and_evict() {
        let mut noise = Background::default();
        for rms in [0.001, 0.001, 0.002, 0.006].into_iter().chain([0.01; 8]) {
            noise.push(rms);
        }
        assert_eq!(noise.floor(), 0.002);
        noise.push(0.01);
        // Reference bits from wake_onset_gate._floor, including f32 rank.
        assert_eq!(noise.floor().to_bits(), 0x3b6b_edfc);
        for i in 0..125 {
            noise.push(i as f32 / 10_000.0);
        }
        assert_eq!(noise.floor().to_bits(), 0x3b22_877e);
        noise.push(0.0125);
        assert_eq!(noise.floor().to_bits(), 0x3b29_1537);
        for (level, expected) in [(1.0, 0.05), (0.0, 0.0006)] {
            for _ in 0..125 {
                noise.push(level);
            }
            assert_eq!(noise.floor(), expected);
        }
    }

    #[test]
    fn freeze_before_w_for_all_roles_without_freezing_a_later_clock() {
        let mut frames = [Tick {
            rms: [0.03; 4],
            vad: [0.2; 4],
            ..IDLE_TICK
        }; 20];
        for tick in &mut frames[..12] {
            tick.vad = [0.2_f32.next_down(); 4];
        }
        frames[15].vad = [0.0; 4]; // thirteenth idle level
        frames[15].crossed[0] = true;
        frames[16].crossed[1] = true;
        voice(&mut frames[16..19], 0, 0.004);
        voice(&mut frames[16..19], 1, 0.004);
        voice(&mut frames[16..19], 2, 0.008);
        let got = replay(frames);
        assert_eq!(got[18], [3, 0, 0, 0]);
        assert_eq!(got[19], [0; 4]);
    }

    #[test]
    fn early_voice_keeps_its_own_floor_and_requires_three_full_votes() {
        let mut frames = [Tick {
            rms: [0.03; 4],
            ..IDLE_TICK
        }; 20];
        frames[16].crossed[0] = true;
        let bound = 1.8_f32 * 0.002;
        voice(&mut frames[12..15], 0, bound);
        // The thirteenth background frame at 15 would invalidate this
        // triple if the final floor were also applied retroactively.
        assert_eq!(replay(frames)[19][0], 1);
        frames[13].rms[0] = bound.next_down();
        assert_eq!(replay(frames)[19][0], 0);
        frames[13].rms[0] = bound;
        frames[13].vad[0] = 0.5_f32.next_down();
        assert_eq!(replay(frames)[19][0], 0);
    }

    #[test]
    fn bad_input_is_terminal_even_on_decision_frame_and_reset_is_explicit() {
        for value in [
            f32::NAN,
            f32::NEG_INFINITY,
            f32::INFINITY,
            0.0_f32.next_down(),
            1.0_f32.next_up(),
        ] {
            for channel in 0..8 {
                let mut meter = Meter::default();
                for t in &trial()[..31] {
                    assert_eq!(meter.push(t.rms, t.vad, t.crossed), Some([0; 4]));
                }
                let mut bad = [0.0; 8];
                bad[channel] = value;
                assert_eq!(
                    meter.push(
                        bad[..4].try_into().unwrap(),
                        bad[4..].try_into().unwrap(),
                        [false; 4]
                    ),
                    None
                );
                assert_eq!(meter.push([0.0; 4], [1.0; 4], [true; 4]), None);
            }
        }
        assert_eq!(replay(trial())[31][0], 1);
    }
}
