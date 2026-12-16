//! SP1 lab intervention. Count consecutive inactive frames, never samples or words.
//! A quiet crossing must still block the secondary route and stay in the trace.
use super::WAKE_PREROLL_FRAMES;

#[derive(Default)]
pub(super) struct QuietRun(usize);

impl QuietRun {
    pub(super) fn update(&mut self, busy: bool, speech: f32, rms: f32) -> bool {
        if busy || !(0.0..0.20).contains(&speech) || !(0.0..=0.004).contains(&rms) {
            self.0 = 0;
        } else {
            self.0 = (self.0 + 1).min(WAKE_PREROLL_FRAMES);
        }
        self.0 == WAKE_PREROLL_FRAMES
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wait_for_quiet(run: &mut QuietRun) {
        for _ in 0..14 {
            assert!(!run.update(false, 0.0, 0.0));
        }
        assert!(run.update(false, 0.199, 0.004));
    }

    #[test]
    fn only_the_fifteenth_consecutive_frame_counts() {
        let mut run = QuietRun::default();
        wait_for_quiet(&mut run);
        for _ in 0..10_000 {
            assert!(run.update(false, 0.199, 0.004));
        }
        for (busy, vad, rms) in [
            (true, 0.0, 0.0),
            (false, 0.20, 0.0),
            (false, 0.0, 0.004_001),
            (false, f32::NAN, 0.0),
            (false, 0.0, f32::NAN),
            (false, f32::INFINITY, 0.0),
            (false, 0.0, f32::NEG_INFINITY),
            (false, -0.1, 0.0),
            (false, 0.0, -0.01),
        ] {
            assert!(!run.update(busy, vad, rms));
            wait_for_quiet(&mut run);
        }
    }

    #[test]
    fn a_new_producer_has_no_quiet_history() {
        let mut run = QuietRun::default();
        wait_for_quiet(&mut run);
        run = QuietRun::default();
        wait_for_quiet(&mut run);
    }
}
