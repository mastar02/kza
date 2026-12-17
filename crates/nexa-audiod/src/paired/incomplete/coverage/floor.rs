//! HF4–HF20. Only totals in a complete grant-bound coverage block can be read.
use super::Floor;
use crate::channel_comparison::{Frame, Totals};
use crate::dsp::FRAME_SAMPLES;
use crate::signal_watchdog::RUN_FRAMES;
use nexa_proto::v1::{PrivateChannelFloor, PrivatePeerVoice};

mod activity;
pub(super) use activity::Activity;
mod mixed;
mod raw;

const LEN: usize = 25;

/// Travel with the authenticated span. By completion the live streak may
/// have ended or moved to a different band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Band {
    Early,
    Sustained,
    Soft,
    Mixed,
}

impl Band {
    pub(super) fn counter(self, totals: &mut PrivateChannelFloor) -> &mut Option<PrivatePeerVoice> {
        match self {
            Self::Early => &mut totals.early_voice,
            Self::Sustained => &mut totals.peer_voice,
            Self::Soft => &mut totals.soft_voice,
            Self::Mixed => &mut totals.mixed_voice,
        }
    }
}

#[derive(Default)]
pub(super) struct Meter {
    consecutive: usize,
    soft_consecutive: usize,
    pub(super) totals: PrivateChannelFloor,
    batch: Option<Totals>,
    edge: mixed::Edge,
    recent: activity::Recent,
}

impl Meter {
    pub(super) fn live_in(&self, band: Band) -> Option<Activity> {
        self.recent.activity(band)
    }

    /// No PCM here. Retain only the authenticated span of the most recent
    /// non-overlapping 25-frame interval within this uninterrupted run.
    pub(super) fn interval(
        &mut self,
        pair: Option<(Floor, Option<Frame>)>,
    ) -> Option<(Band, Totals)> {
        const _: () = assert!(RUN_FRAMES == 3 * LEN);
        self.observe(pair.map(|(level, _)| level));
        let Some((level, Some(frame))) = pair else {
            // A missing stereo observation is outside paired_frames. In
            // contrast, an admitted pair without HF6 support would give a
            // partial denominator. Never resume those extensions in these totals.
            if pair.is_some() {
                self.totals.soft = None;
                self.totals.soft_voice = None;
                self.totals.raw_pairs = None;
                self.totals.mixed_voice = None;
                self.totals.voice_pairs = None;
                self.totals.reset_pairs = None;
                self.edge.clear();
            }
            self.recent = activity::Recent::default();
            self.soft_consecutive = 0;
            self.batch = None;
            return None;
        };
        // Account for every admitted pair before either band selects a window.
        raw::observe(&mut self.totals, frame.s16(level));
        self.recent.push(frame.private_activity);
        if self.totals.paired_frames == 1 {
            self.totals.mixed_voice = Some(Default::default());
            self.totals.voice_pairs = Some(activity::empty());
            self.totals.reset_pairs = Some(activity::empty_resets());
        }
        if self.totals.raw_pairs.is_none() {
            self.totals.mixed_voice = None;
            self.totals.voice_pairs = None;
            self.totals.reset_pairs = None;
            self.edge.clear();
        }
        // A valid pair and a configured peer distinguish a measured zero
        // in each band from absence of the diagnostic.
        self.totals.peer_voice.get_or_insert_default();
        self.totals.early_voice.get_or_insert_default();
        // The first pair in either band overwrites any unfinished batch
        // of the other band. HF9 alone decides soft membership.
        let (band, position) = if self.observe_soft(level, frame) {
            self.soft_consecutive = self.soft_consecutive.saturating_add(1);
            (Band::Soft, self.soft_consecutive)
        } else {
            self.soft_consecutive = 0;
            if self.consecutive == 0 {
                self.batch = None;
                self.edge.clear();
                return None;
            }
            let band = if self.consecutive < RUN_FRAMES {
                Band::Early
            } else {
                Band::Sustained
            };
            (band, self.consecutive)
        };
        if (position - 1).is_multiple_of(LEN) {
            self.batch = Some(Totals::default());
        }
        self.batch = self
            .batch
            .and_then(|batch| batch.append(frame, FRAME_SAMPLES));
        if band == Band::Soft && self.batch.is_none() {
            // A mixed live channel or generation inside the same measured
            // run cannot certify HF10. Missing ciphertext alone, in contrast,
            // preserves the frame totals and still costs an opportunity.
            self.totals.soft_voice = None;
            self.totals.mixed_voice = None;
            self.edge.clear();
            self.soft_consecutive = 0;
            return None;
        }
        if !position.is_multiple_of(LEN) {
            return self
                .edge
                .observe(&mut self.totals, frame, position == 1)
                .map(|totals| (Band::Mixed, totals));
        }
        // A homogeneous window always wins. Retire all older evidence,
        // even if the reader is busy or its ciphertext is not available.
        self.edge.clear();
        // Include expired or unavailable spans in the denominator, even
        // when the worker is busy. Absence of an assessment is not silence.
        let voice = band.counter(&mut self.totals).as_mut()?;
        voice.opportunities = voice.opportunities.saturating_add(1);
        Some((band, self.batch.take()?))
    }

    // Update HF9 even if the HF10 series has become unavailable. Neither
    // the level nor the inferred activity of the peer selects a window.
    fn observe_soft(&mut self, level: Floor, frame: Frame) -> bool {
        if self.totals.paired_frames == 1 {
            self.totals.soft = Some(Default::default());
            self.totals.soft_voice = Some(Default::default());
        }
        if let Some(soft) = &mut self.totals.soft
            && let Some(peer) = frame.soft_peer(level)
        {
            soft.frames = soft.frames.saturating_add(1);
            if matches!(peer, Floor::RaisedPeer | Floor::StrongPeer) {
                soft.peer_raised = soft.peer_raised.saturating_add(1);
            }
            if peer == Floor::StrongPeer {
                soft.peer_strong = soft.peer_strong.saturating_add(1);
            }
            return self.totals.soft_voice.is_some();
        }
        false
    }

    // Only interval() may count a pair. A discontinuity can break the
    // current run, but must not add a pair without its HF9 evidence.
    pub(super) fn gap(&mut self) {
        self.observe(None);
    }

    fn observe(&mut self, pair: Option<Floor>) {
        let Some(level) = pair else {
            // Discontinuities can arrive directly from the coverage meter.
            self.recent = activity::Recent::default();
            self.batch = None;
            self.consecutive = 0;
            self.soft_consecutive = 0;
            self.edge.clear();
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
                    early_voice: None,
                    soft: None,
                    soft_voice: None,
                    raw_pairs: None,
                    mixed_voice: None,
                    voice_pairs: None,
                    reset_pairs: None,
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
    fn opportunity_at_75_and_every_25_never_inherits_the_previous_run() {
        for n in [0, 1, 24, 25, 26, 49, 50, 51, 74, 75, 99, 100, 101, 751] {
            let mut m = Meter::default();
            for gap in [None, Some((Above, Some(Frame::default())))] {
                for i in 1..=n {
                    let band = m
                        .interval(Some((StrongPeer, Some(Frame::default()))))
                        .map(|(band, _)| band);
                    assert_eq!(
                        band == Some(Band::Sustained),
                        i >= 75 && i % 25 == 0,
                        "frame {i}"
                    );
                    assert_eq!(band == Some(Band::Early), matches!(i, 25 | 50), "frame {i}");
                }
                assert!(m.interval(gap).is_none());
            }
            let early = m.totals.early_voice.unwrap_or_default();
            assert_eq!(early.opportunities, 2 * (n as u64 / 25).min(2));
            assert_eq!((early.assessed, early.speech_like), (0, 0));
            let v = m.totals.peer_voice.unwrap_or_default();
            assert_eq!(v.opportunities, 2 * (n as u64 / 25).saturating_sub(2));
            assert_eq!((v.assessed, v.speech_like), (0, 0));
        }
    }

    #[test]
    fn missing_peer_support_is_not_an_observed_zero() {
        let mut m = Meter::default();
        for _ in 0..100 {
            assert!(m.interval(Some((StrongPeer, None))).is_none());
        }
        assert_eq!((m.totals.runs, m.totals.sustained), (1, 26));
        assert_eq!(m.totals.peer_voice, None);
        assert_eq!(m.totals.early_voice, None);
        assert!(m.interval(Some((Above, Some(Frame::default())))).is_none());
        assert_eq!(m.totals.peer_voice, Some(Default::default()));
        assert_eq!(m.totals.early_voice, Some(Default::default()));
    }

    #[test]
    fn counters_do_not_wrap() {
        let mut m = Meter {
            consecutive: 74,
            soft_consecutive: 0,
            batch: None,
            edge: mixed::Edge::default(),
            recent: activity::Recent::default(),
            totals: PrivateChannelFloor {
                paired_frames: u64::MAX,
                low_frames: u64::MAX,
                sustained: u64::MAX,
                runs: u64::MAX,
                peer_quiet: u64::MAX,
                peer_raised: u64::MAX,
                peer_strong: u64::MAX,
                peer_voice: None,
                early_voice: None,
                soft: None,
                soft_voice: None,
                raw_pairs: None,
                mixed_voice: None,
                voice_pairs: None,
                reset_pairs: None,
            },
        };
        let before = m.totals;
        m.observe(Some(StrongPeer));
        m.observe(Some(QuietPeer));
        assert_eq!(before, m.totals);
    }
}
