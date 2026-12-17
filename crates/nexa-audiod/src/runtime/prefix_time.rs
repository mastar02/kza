//! Arrival times of the three most recent voiced frames of ordinary
//! pre-roll. A late trigger can complete with no speech after it. The
//! detector time alone then says little about the age of the delivered PCM.
//! Never consult review stamps, wall time, VAD scores or sample data here.

use std::time::Instant;

use super::{PREROLL_MIN_VOICED_FRAMES, WAKE_PREROLL_FRAMES};

#[derive(Clone, Copy)]
struct Mark {
    age: usize,
    arrived: Instant,
}

#[derive(Default)]
pub(super) struct VoiceTimes([Option<Mark>; PREROLL_MIN_VOICED_FRAMES]);

impl VoiceTimes {
    /// Called exactly once per insertion, including on a full audio deque.
    /// Age counts original frames from the back, never an estimate in ms.
    pub(super) fn push(&mut self, voiced: bool, arrived: Instant) {
        for entry in &mut self.0 {
            if let Some(mark) = entry {
                mark.age += 1;
                if mark.age > WAKE_PREROLL_FRAMES {
                    *entry = None;
                }
            }
        }
        if voiced {
            self.0.rotate_right(1);
            self.0[0] = Some(Mark { age: 1, arrived });
        }
    }

    /// Use only the most recent qualifying evidence. A long earlier
    /// conversation in the same buffer must not move a later phrase back.
    /// Secondary delivery may have consumed a prefix before the trigger.
    pub(super) fn take(&mut self, retained: usize) -> Option<(Instant, Instant)> {
        std::mem::take(self).retained(retained)
    }

    // Provisional captures leave the same evidence available to the primary.
    pub(super) fn retained(&self, retained: usize) -> Option<(Instant, Instant)> {
        let marks = &self.0;
        let start = marks[PREROLL_MIN_VOICED_FRAMES - 1]?;
        (start.age <= retained).then_some((start.arrived, marks[0]?.arrived))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn arrival(t: Instant, i: usize) -> Instant {
        t + Duration::from_millis((i * (i + 1) / 2) as u64)
    }

    #[test]
    fn every_fifteen_frame_mask_matches_the_retained_suffix_after_trimming() {
        let t = Instant::now();
        assert_eq!(PREROLL_MIN_VOICED_FRAMES, 3);
        assert_eq!(WAKE_PREROLL_FRAMES, 15);
        for mask in 0..1_u32 << 15 {
            let mut times = VoiceTimes::default();
            // Three prior marks must expire even on silent extensions.
            for _ in 0..3 {
                times.push(true, t);
            }
            for i in 0..15 {
                times.push(mask & (1 << i) != 0, arrival(t, i));
            }
            for retained in 0..=15 {
                let mut trial = VoiceTimes(times.0);
                let mut voiced = (15 - retained..15).rev().filter(|i| mask & (1 << i) != 0);
                let newest = voiced.next();
                let expected = voiced
                    .nth(1)
                    .zip(newest)
                    .map(|(start, end)| (arrival(t, start), arrival(t, end)));
                assert_eq!(trial.take(retained), expected);
                assert!(trial.take(15).is_none());
            }
        }
    }

    #[test]
    fn an_entire_usb_burst_can_share_an_arrival_time() {
        let mut times = VoiceTimes::default();
        let old = Instant::now();
        let fresh = old + Duration::from_secs(2);
        for _ in 0..3 {
            times.push(true, old);
        }
        for _ in 0..3 {
            times.push(true, fresh);
        }
        assert_eq!(times.take(6), Some((fresh, fresh)));
    }
}
