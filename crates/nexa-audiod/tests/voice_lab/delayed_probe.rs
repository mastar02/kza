//! Synthetic-only alignment experiment. Each WAV owns one fixed delay line.
//! The main detector and existing rate bank are always evaluated immediately.
//! A delayed score has no live capture stamp and must never be used on a device.
use super::RawWake;

pub(super) struct Delay {
    values: [f32; 10],
    length: usize,
    index: usize,
}

impl Delay {
    pub(super) fn new(ms: u64) -> Self {
        assert!(matches!(ms, 0 | 480 | 640 | 800));
        Delay {
            values: [0.; 10],
            length: (ms / 80) as usize,
            index: 0,
        }
    }

    pub(super) fn reset(&mut self) {
        self.values.fill(0.);
        self.index = 0;
    }

    pub(super) fn shift(&mut self, mut raw: RawWake) -> RawWake {
        if self.length != 0 {
            if let Some(value) = &mut raw.probe {
                std::mem::swap(value, &mut self.values[self.index]);
                self.index = (self.index + 1) % self.length;
            } else {
                self.reset();
            }
        }
        raw
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(score: Option<f32>) -> RawWake {
        RawWake {
            primary: 0.4,
            bank: Some(0.72),
            probe: score,
            native_ms: 1.,
        }
    }
    #[test]
    fn only_the_probe_is_delayed_and_the_input_timing_is_retained() {
        for ms in [0, 480, 640, 800] {
            let mut line = Delay::new(ms);
            for i in 0..32_u64 {
                let h = line.shift(sample(Some(i as f32 / 32.)));
                assert_eq!(h.primary, 0.4);
                assert_eq!(h.bank, Some(0.72));
                assert_eq!(h.native_ms, 1.);
                assert_eq!(h.probe, Some(i.saturating_sub(ms / 80) as f32 / 32.));
            }
        }
    }

    #[test]
    fn existing_scores_remain_live_and_never_disappear_during_warmup() {
        let mut line = Delay::new(640);
        for i in 0..12 {
            let h = line.shift(sample(Some(if i == 0 { 0.96 } else { 0.89 })));
            assert_eq!(
                h.additional(Some(0.90)).unwrap(),
                Some(if i == 8 { 0.96 } else { 0.72 })
            );
        }
    }
    #[test]
    fn neither_reset_nor_missing_probe_can_resurrect_a_crossing() {
        for explicit in [true, false] {
            let mut line = Delay::new(480);
            for _ in 0..4 {
                let _ = line.shift(sample(Some(1.)));
            }
            if explicit {
                line.reset();
            } else {
                assert!(line.shift(sample(None)).probe.is_none());
            }
            for _ in 0..15 {
                assert_eq!(line.shift(sample(Some(0.))).probe, Some(0.));
            }
        }
    }
}
