//! HF4. Only totals in a complete grant-bound coverage block can be read.
use super::Floor;
use crate::signal_watchdog::RUN_FRAMES;
use nexa_proto::v1::PrivateChannelFloor;

#[derive(Default)]
pub(super) struct Meter {
    consecutive: usize,
    pub(super) totals: PrivateChannelFloor,
}

impl Meter {
    pub(super) fn observe(&mut self, pair: Option<Floor>) {
        let Some(level) = pair else {
            self.consecutive = 0;
            return;
        };
        let t = &mut self.totals;
        let add = |n: &mut u64| *n = n.saturating_add(1);
        add(&mut t.paired_frames);
        if level == Floor::Above {
            self.consecutive = 0;
            return;
        }
        add(&mut t.low_frames);
        self.consecutive = self.consecutive.saturating_add(1);
        if self.consecutive < RUN_FRAMES {
            return;
        }
        if self.consecutive == RUN_FRAMES {
            add(&mut t.runs);
        }
        add(&mut t.sustained);
        match level {
            Floor::QuietPeer => add(&mut t.peer_quiet),
            Floor::StrongPeer => {
                add(&mut t.peer_raised);
                add(&mut t.peer_strong);
            }
            Floor::RaisedPeer => add(&mut t.peer_raised),
            Floor::IntermediatePeer | Floor::Above => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::channel_comparison::Floor::*;

    #[test]
    fn only_the_seventy_fifth_pair_and_its_successors_classify_the_other_input() {
        for gap in [None, Some(Above)] {
            let mut m = Meter::default();
            for _ in 1..75 {
                m.observe(Some(StrongPeer));
            }
            m.observe(gap);
            for _ in 1..75 {
                m.observe(Some(StrongPeer));
            }
            assert_eq!(m.totals.sustained, 0);
            for item in [QuietPeer, IntermediatePeer, RaisedPeer, StrongPeer] {
                m.observe(Some(item));
            }
            assert_eq!(
                m.totals,
                PrivateChannelFloor {
                    paired_frames: 152 + u64::from(gap.is_some()),
                    low_frames: 152,
                    runs: 1,
                    sustained: 4,
                    peer_quiet: 1,
                    peer_raised: 2,
                    peer_strong: 1,
                    peer_voice: None,
                }
            );
            m.observe(None);
            for _ in 0..=75 {
                m.observe(Some(QuietPeer));
            }
            assert_eq!(
                (m.totals.runs, m.totals.sustained, m.totals.peer_quiet),
                (2, 6, 3)
            );
        }
    }

    #[test]
    fn counters_do_not_wrap() {
        let mut m = Meter {
            consecutive: 74,
            totals: PrivateChannelFloor {
                paired_frames: u64::MAX,
                low_frames: u64::MAX,
                sustained: u64::MAX,
                runs: u64::MAX,
                peer_quiet: u64::MAX,
                peer_raised: u64::MAX,
                peer_strong: u64::MAX,
                peer_voice: None,
            },
        };
        let before = m.totals;
        m.observe(Some(StrongPeer));
        m.observe(Some(QuietPeer));
        assert_eq!(before, m.totals);
    }
}
