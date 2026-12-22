use std::collections::HashMap;

use nexa_proto::v1::{AudioUtterance, TranscribeResponse};

const MIN_NO_SPEECH_PROB: f32 = 0.70;
const MIN_AVG_LOGPROB: f32 = -1.10;
const MAX_COMPRESSION_RATIO: f32 = 2.40;
const MEDIA_HA_SPEECH_RATIO: f32 = 0.85;
const MEDIA_HA_DOA_STABILITY: f32 = 0.90;
const MEDIA_STREAK_SPEECH_RATIO: f32 = 0.92;
const MEDIA_STREAK_DOA_STABILITY: f32 = 0.96;
const SAME_DIRECTION_MAX_RAD: f32 = 0.14;
const MEDIA_STREAK_MIN_SEGMENTS: u32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SourceKind {
    Live,
    MediaTv { confirmed_by_ha: bool },
    Noise(NoiseReason),
}

/// First matching rejection only. Never include transcript or score values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NoiseReason {
    InvalidCapture,
    InvalidScores,
    Empty,
    NoSpeech,
    LowLogprob,
    Compression,
}

impl NoiseReason {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::InvalidCapture => "invalid_capture",
            Self::InvalidScores => "invalid_scores",
            Self::Empty => "empty",
            Self::NoSpeech => "no_speech",
            Self::LowLogprob => "low_logprob",
            Self::Compression => "compression",
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct TvTracker {
    streaks: HashMap<String, MediaStreak>,
}

#[derive(Debug)]
struct MediaStreak {
    azimuth: f32,
    latest_ms: u64,
    epoch: u64,
    count: u32,
}

impl TvTracker {
    pub(crate) fn reset(&mut self, room_id: &str) {
        self.streaks.remove(room_id);
    }

    fn observe_static_monologue(&mut self, utterance: &AudioUtterance) -> u32 {
        let current = self
            .streaks
            .entry(utterance.room_id.clone())
            .or_insert(MediaStreak {
                azimuth: utterance.doa_azimuth_rad,
                latest_ms: utterance.captured_at_unix_ms,
                epoch: utterance.capture_epoch,
                count: 0,
            });
        current.count = if current.epoch == utterance.capture_epoch
            && super::session::same_capture_window(current.latest_ms, utterance.captured_at_unix_ms)
            && circular_angle_diff(current.azimuth, utterance.doa_azimuth_rad)
                <= SAME_DIRECTION_MAX_RAD
        {
            current.count.saturating_add(1)
        } else {
            1
        };
        current.azimuth = utterance.doa_azimuth_rad;
        current.latest_ms = utterance.captured_at_unix_ms;
        current.epoch = utterance.capture_epoch;
        current.count
    }
}

pub(crate) struct SourceClassifier;

impl SourceClassifier {
    pub(crate) fn classify(
        utterance: &AudioUtterance,
        stt: &TranscribeResponse,
        room_media_playing: bool,
        tv_tracker: &mut TvTracker,
    ) -> SourceKind {
        let noise = if !(0.0..=1.0).contains(&utterance.speech_ratio)
            || (utterance.has_doa
                && (!(0.0..=1.0).contains(&utterance.doa_stability)
                    || !utterance.doa_azimuth_rad.is_finite()))
        {
            Some(NoiseReason::InvalidCapture)
        } else if !stt.no_speech_prob.is_finite()
            || !stt.avg_logprob.is_finite()
            || !stt.compression_ratio.is_finite()
        {
            Some(NoiseReason::InvalidScores)
        } else if stt.text.trim().is_empty() {
            Some(NoiseReason::Empty)
        } else if stt.no_speech_prob > MIN_NO_SPEECH_PROB {
            Some(NoiseReason::NoSpeech)
        } else if stt.avg_logprob < MIN_AVG_LOGPROB {
            Some(NoiseReason::LowLogprob)
        } else if stt.compression_ratio > MAX_COMPRESSION_RATIO {
            Some(NoiseReason::Compression)
        } else {
            None
        };
        if let Some(reason) = noise {
            tv_tracker.reset(&utterance.room_id);
            return SourceKind::Noise(reason);
        }

        if room_media_playing
            && (utterance.speech_ratio >= MEDIA_HA_SPEECH_RATIO
                || (utterance.has_doa && utterance.doa_stability >= MEDIA_HA_DOA_STABILITY))
        {
            return SourceKind::MediaTv {
                confirmed_by_ha: true,
            };
        }

        if utterance.has_doa
            && utterance.doa_stability >= MEDIA_STREAK_DOA_STABILITY
            && utterance.speech_ratio >= MEDIA_STREAK_SPEECH_RATIO
        {
            let streak = tv_tracker.observe_static_monologue(utterance);
            if streak >= MEDIA_STREAK_MIN_SEGMENTS {
                return SourceKind::MediaTv {
                    confirmed_by_ha: false,
                };
            }
        } else {
            tv_tracker.reset(&utterance.room_id);
        }

        SourceKind::Live
    }
}

fn circular_angle_diff(a: f32, b: f32) -> f32 {
    let diff = a - b;
    diff.sin().atan2(diff.cos()).abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stt(text: &str) -> TranscribeResponse {
        TranscribeResponse {
            text: text.into(),
            no_speech_prob: 0.05,
            avg_logprob: -0.35,
            compression_ratio: 1.2,
            latency_ms: 50,
            model_id: "whisper-v3-turbo".into(),
            wake_replay: None,
        }
    }

    #[test]
    fn rejects_non_finite_ambient_metrics_but_keeps_finite_boundaries() {
        let mut tracker = TvTracker::default();
        let utterance = AudioUtterance {
            room_id: "living".into(),
            ..Default::default()
        };
        let valid = TranscribeResponse {
            no_speech_prob: MIN_NO_SPEECH_PROB,
            avg_logprob: MIN_AVG_LOGPROB,
            compression_ratio: MAX_COMPRESSION_RATIO,
            ..stt("no, no, gracias por ver el video que te mandé")
        };
        assert_eq!(
            SourceClassifier::classify(&utterance, &valid, false, &mut tracker),
            SourceKind::Live
        );
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for (silence, logprob, compression) in [
                (invalid, -0.3, 1.0),
                (0.1, invalid, 1.0),
                (0.1, -0.3, invalid),
            ] {
                let response = TranscribeResponse {
                    no_speech_prob: silence,
                    avg_logprob: logprob,
                    compression_ratio: compression,
                    ..valid.clone()
                };
                tracker.observe_static_monologue(&utterance);
                assert_eq!(
                    SourceClassifier::classify(&utterance, &response, false, &mut tracker),
                    SourceKind::Noise(NoiseReason::InvalidScores)
                );
                assert!(tracker.streaks.is_empty());
            }
        }
    }

    #[test]
    fn noise_membership_matches_the_original_finite_boundaries() {
        // Use the old acceptance region independently of the label priority.
        let around = |v: f32| {
            [
                v.next_down(),
                v,
                v.next_up(),
                f32::MIN,
                f32::MAX,
                f32::NAN,
                f32::NEG_INFINITY,
                f32::INFINITY,
            ]
        };
        let mut tracker = TvTracker::default();
        for (speech_ratio, has_doa, doa_stability, doa_azimuth_rad, valid) in [
            (0., false, f32::NAN, f32::INFINITY, true),
            (1., true, 0., f32::MAX, true),
            (1., true, 1., 0., true),
            (0_f32.next_down(), false, 0., 0., false),
            (1_f32.next_up(), false, 0., 0., false),
            (0., true, 0_f32.next_down(), 0., false),
            (0., true, 1_f32.next_up(), 0., false),
            (0., true, 1., f32::NAN, false),
            (0., true, 1., f32::INFINITY, false),
            (0., true, 1., f32::NEG_INFINITY, false),
            (0., true, f32::NAN, 0., false),
            (0., true, f32::INFINITY, 0., false),
            (0., true, f32::NEG_INFINITY, 0., false),
            (f32::NAN, false, 0., 0., false),
            (f32::INFINITY, false, 0., 0., false),
            (f32::NEG_INFINITY, false, 0., 0., false),
        ] {
            let u = AudioUtterance {
                speech_ratio,
                has_doa,
                doa_stability,
                doa_azimuth_rad,
                ..Default::default()
            };
            let mut result = stt("prueba");
            for silence in around(0.70) {
                for logprob in around(-1.10) {
                    for ratio in around(2.40) {
                        result.no_speech_prob = silence;
                        result.avg_logprob = logprob;
                        result.compression_ratio = ratio;
                        let accepted = valid
                            && silence.is_finite()
                            && silence <= 0.70
                            && logprob.is_finite()
                            && logprob >= -1.10
                            && ratio.is_finite()
                            && ratio <= 2.40;
                        let kind = SourceClassifier::classify(&u, &result, false, &mut tracker);
                        assert_eq!(!matches!(kind, SourceKind::Noise(_)), accepted);
                    }
                }
            }
        }
    }

    #[test]
    fn overlapping_rejections_report_one_label_and_reset_only_the_affected_room() {
        let sample = AudioUtterance {
            room_id: "a".into(),
            speech_ratio: 0.95,
            has_doa: true,
            doa_stability: 1.,
            captured_at_unix_ms: 1_000,
            ..Default::default()
        };
        let peer = AudioUtterance {
            room_id: "b".into(),
            ..sample.clone()
        };
        let ok = stt("prueba");
        // Resolve one fault at a time. A later fault must never mask an earlier one.
        for (direction, text, silence, logprob, expected) in [
            (f32::NAN, "", f32::NAN, -2., "invalid_capture"),
            (0., "", f32::NAN, -2., "invalid_scores"),
            (0., "\u{2003}\t", 0.8, -2., "empty"),
            (0., "x", 0.8, -2., "no_speech"),
            (0., "x", 0.7, -2., "low_logprob"),
            (0., "x", 0.7, -1.1, "compression"),
        ] {
            let mut tracker = TvTracker::default();
            for _ in 0..3 {
                for room in [&sample, &peer] {
                    assert_eq!(
                        SourceClassifier::classify(room, &ok, false, &mut tracker),
                        SourceKind::Live
                    );
                }
            }
            let rejected = AudioUtterance {
                doa_azimuth_rad: direction,
                ..sample.clone()
            };
            let result = TranscribeResponse {
                no_speech_prob: silence,
                avg_logprob: logprob,
                compression_ratio: 3.,
                ..stt(text)
            };
            let SourceKind::Noise(reason) =
                SourceClassifier::classify(&rejected, &result, true, &mut tracker)
            else {
                panic!("expected a rejection before media detection");
            };
            assert_eq!(reason.label(), expected);
            assert!(!tracker.streaks.contains_key(&sample.room_id));
            assert_eq!(
                SourceClassifier::classify(&sample, &ok, false, &mut tracker),
                SourceKind::Live
            );
            assert_eq!(
                SourceClassifier::classify(&peer, &ok, false, &mut tracker),
                SourceKind::MediaTv {
                    confirmed_by_ha: false
                }
            );
        }
    }

    #[test]
    fn unrelated_turns_cannot_complete_a_static_media_streak() {
        let sample = AudioUtterance {
            room_id: "room".into(),
            has_doa: true,
            doa_azimuth_rad: 1.1,
            doa_stability: 0.97,
            speech_ratio: 0.93,
            capture_epoch: 1,
            ..Default::default()
        };
        for (at, epoch, expected) in [
            (
                48_000,
                1,
                SourceKind::MediaTv {
                    confirmed_by_ha: false,
                },
            ),
            (48_001, 1, SourceKind::Live),
            (2_999, 1, SourceKind::Live),
            (4_000, 2, SourceKind::Live),
        ] {
            let mut tracker = TvTracker::default();
            let mut segment = sample.clone();
            for start in [1000, 2000, 3000] {
                segment.captured_at_unix_ms = start;
                assert_eq!(
                    SourceClassifier::classify(&segment, &stt("prueba"), false, &mut tracker),
                    SourceKind::Live
                );
            }
            segment.captured_at_unix_ms = at;
            segment.capture_epoch = epoch;
            assert_eq!(
                SourceClassifier::classify(&segment, &stt("otra prueba"), false, &mut tracker),
                expected,
                "at={at}, epoch={epoch}"
            );
        }
    }

    #[test]
    fn malformed_direction_or_speech_ratio_cannot_pass_as_live_speech() {
        for (speech, stability, direction) in [
            (f32::NAN, 1.0, 0.0),
            (-0.1, 0.2, 0.0),
            (1.01, 0.2, 0.1),
            (0.5, f32::NAN, 0.0),
            (0.5, 1.1, 0.0),
            (0.5, 0.7, f32::INFINITY),
        ] {
            let utterance = AudioUtterance {
                room_id: "room".into(),
                speech_ratio: speech,
                has_doa: true,
                doa_azimuth_rad: direction,
                doa_stability: stability,
                ..Default::default()
            };
            assert_eq!(
                SourceClassifier::classify(
                    &utterance,
                    &stt("prueba"),
                    false,
                    &mut TvTracker::default()
                ),
                SourceKind::Noise(NoiseReason::InvalidCapture)
            );
        }
    }

    #[test]
    fn filters_noise_and_tv_streams() {
        let mut tracker = TvTracker::default();
        let live_utt = AudioUtterance {
            room_id: "living".into(),
            speech_ratio: 0.55,
            ..Default::default()
        };
        assert_eq!(
            SourceClassifier::classify(&live_utt, &stt("hola como estas"), false, &mut tracker),
            SourceKind::Live
        );
        assert_eq!(
            SourceClassifier::classify(&live_utt, &stt("   "), false, &mut tracker),
            SourceKind::Noise(NoiseReason::Empty)
        );
        let tv_utt = AudioUtterance {
            room_id: "living".into(),
            has_doa: true,
            doa_azimuth_rad: 1.1,
            doa_stability: 0.97,
            speech_ratio: 0.93,
            ..Default::default()
        };
        assert_eq!(
            SourceClassifier::classify(&tv_utt, &stt("monologo de television"), true, &mut tracker),
            SourceKind::MediaTv {
                confirmed_by_ha: true
            }
        );
        // Without HA state, segments 1..3 remain Live; segment 4 classifies as unconfirmed MediaTv.
        for label in ["parte uno", "parte dos", "parte tres"] {
            assert_eq!(
                SourceClassifier::classify(&tv_utt, &stt(label), false, &mut tracker),
                SourceKind::Live
            );
        }
        assert_eq!(
            SourceClassifier::classify(&tv_utt, &stt("parte cuatro"), false, &mut tracker),
            SourceKind::MediaTv {
                confirmed_by_ha: false
            }
        );
        // Moving > 0.14 rad resets the static-DoA streak back to Live.
        let moved_utt = AudioUtterance {
            doa_azimuth_rad: 1.4,
            ..tv_utt.clone()
        };
        assert_eq!(
            SourceClassifier::classify(
                &moved_utt,
                &stt("hable desde otro lado"),
                false,
                &mut tracker
            ),
            SourceKind::Live
        );
    }
}
