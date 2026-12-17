//! Private comparisons of one interval. No audio playback or action.
use super::{Failure, Guess, Origin, Panel, Replay, Row, quality_code, string_variant};
use serde::{Deserialize, Serialize};

mod paired_windows;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Trials {
    neutral: Reading,
    peak: Reading,
    hp100: Reading,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    other_neutral: Option<Reading>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Reading {
    status: String,
    #[serde(
        default,
        deserialize_with = "string_variant",
        skip_serializing_if = "Failure::missing"
    )]
    failure: Failure,
    #[serde(
        default,
        deserialize_with = "quality_code",
        skip_serializing_if = "Option::is_none"
    )]
    quality: Option<u8>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    replay: Option<Replay>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    levels: Option<Levels>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    paired_windows: Option<paired_windows::Pair>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    channel_timing: Option<paired_windows::Timing>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    trial_voice: Option<TrialVoice>,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    text: Option<String>,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    guess: Option<Guess>,
}

// Complete 80 ms input frames only. A recurrent VAD can still vote on
// silence. Only strong frames also require RMS >= 0.006 (S16 peak >= 197).
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TrialVoice {
    frames: u32,
    voiced: u32,
    strong: u32,
    longest: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bounds: Option<TrialVoiceBounds>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct TrialVoiceBounds {
    first: u32,
    last: u32,
    first_strong: u32,
    last_strong: u32,
}

impl TrialVoiceBounds {
    // Inclusive one-based endpoints. Only an empty set uses two zeroes.
    fn interval(first: u32, last: u32, count: u32, frames: u32) -> bool {
        if count == 0 {
            return first == 0 && last == 0;
        }
        first > 0
            && first <= last
            && last <= frames
            && last - first + 1 >= count
            && (first == last) == (count == 1)
    }

    // TrialVoice has already bounded every count by 87. Validate both
    // intervals before subtracting endpoints supplied by the upstream.
    fn valid(&self, voice: &TrialVoice) -> bool {
        if !Self::interval(self.first, self.last, voice.voiced, voice.frames)
            || !Self::interval(
                self.first_strong,
                self.last_strong,
                voice.strong,
                voice.frames,
            )
        {
            return false;
        }
        if voice.strong == 0 {
            return true;
        }
        // Each distinct outer endpoint consumes a non-strong voice vote.
        let outer =
            u32::from(self.first < self.first_strong) + u32::from(self.last_strong < self.last);
        let width = self.last_strong - self.first_strong + 1;
        self.first <= self.first_strong
            && self.last_strong <= self.last
            && voice.strong + outer <= voice.voiced
            // Gaps in the strong span separate runs. Without a gap there
            // must be exactly one run, and conversely.
            && voice.strong <= voice.longest * (width - voice.strong + 1)
            && (voice.longest == voice.strong) == (width == voice.strong)
    }
}

impl TrialVoice {
    fn valid(&self, levels: &Levels) -> bool {
        let Some(nonzero) = levels.samples.checked_sub(levels.zeros) else {
            return false;
        };
        (1..=87).contains(&self.frames)
            && self.frames == levels.samples / 1280
            && self.voiced <= self.frames
            && self.strong <= self.voiced
            && self.longest <= self.strong
            && (self.longest == 0) == (self.strong == 0)
            // Each non-strong frame can separate at most two runs.
            && self.strong <= self.longest * (self.frames - self.strong + 1)
            && (self.strong == 0 || (levels.peak_abs >= 197 && self.strong <= nonzero))
            && self.bounds.as_ref().is_none_or(|bounds| bounds.valid(self))
    }
}

// Scalar S16 diagnostics for the exact replay input, never including its
// trailing detector silence. See tests-v2/voice_lab/CLIP_LEVELS.md.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Levels {
    samples: u32,
    peak_abs: u32,
    rms_floor: u32,
    bias_abs: u32,
    zeros: u32,
    zero_run: u32,
    repeat_frames: u32,
    near_full: u32,
    rails: u32,
    x2_limit: u32,
    x4_limit: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    windows: Option<Windows>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bands: Option<[u8; 4]>,
}

// Aggregate counts across complete 20 ms blocks. No positions or time series.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Windows {
    blocks: u32,
    quiet: u32,
    strong: u32,
    near_full: u32,
    gap_runs: u32,
    gap_blocks: u32,
    max_gap: u32,
}

impl Windows {
    fn valid(&self, levels: &Levels) -> bool {
        const BLOCK: u32 = 320;
        // Levels already bounds samples and zeros. Bound each count before
        // arithmetic, including gap products (at most 350 * 350).
        if self.blocks != levels.samples / BLOCK
            || self.quiet > self.blocks
            || self.strong > self.blocks - self.quiet
            || self.strong > levels.samples - levels.zeros
            || (levels.peak_abs <= 32 && self.quiet != self.blocks)
            || (levels.peak_abs < 512 && self.strong != 0)
            || self.near_full > self.strong
            || self.near_full > levels.near_full
            || levels.near_full > BLOCK * self.near_full + levels.samples % BLOCK
            || self.gap_blocks > self.quiet
            || self.gap_runs > self.gap_blocks
        {
            return false;
        }
        if self.gap_runs == 0 {
            return self.gap_blocks == 0 && self.max_gap == 0;
        }
        self.gap_runs < self.strong
            && (1..=self.gap_blocks).contains(&self.max_gap)
            && self.max_gap + self.gap_runs - 1 <= self.gap_blocks
            && self.gap_blocks <= self.max_gap * self.gap_runs
    }
}

impl Levels {
    fn valid(&self, duration_ms: u32, panel: Panel) -> bool {
        if !(1..=112_000).contains(&self.samples)
            || duration_ms.checked_mul(16) != Some(self.samples)
            || self.zeros > self.samples
        {
            return false;
        }
        let nonzero = self.samples - self.zeros;
        self.bias_abs <= self.rms_floor
            && self.rms_floor <= self.peak_abs
            && self.peak_abs <= 32_768
            && self.zero_run <= self.zeros
            && (self.zero_run == 0) == (self.zeros == 0)
            && (nonzero != 0 || self.zero_run == self.samples)
            && (self.peak_abs == 0) == (nonzero == 0)
            && self.rails <= self.near_full
            && self.near_full <= self.x2_limit
            && self.x2_limit <= self.x4_limit
            && self.x4_limit <= nonzero
            && (self.near_full > 0) == (self.peak_abs >= 32_441)
            && (self.x2_limit > 0) == (self.peak_abs >= 16_384)
            && (self.x4_limit > 0) == (self.peak_abs >= 8192)
            // -32767 and +32767 have the same magnitude. Only the latter
            // touches a rail, whereas magnitude 32768 always does.
            && (self.rails == 0 || self.peak_abs >= 32_767)
            && (self.peak_abs != 32_768 || self.rails > 0)
            && self.repeat_frames <= (self.samples / 1280).saturating_sub(1)
            && (self.repeat_frames == 0 || self.repeat_frames < nonzero)
            && self.windows.as_ref().is_none_or(|windows| windows.valid(self))
            // An isolated, tiny sample can have a zero RMS floor. Require
            // energy, not a VAD vote. The unsigned sum bounds each bin too.
            && self.bands.is_none_or(|bands| {
                panel.supports_signal_bands()
                    && self.peak_abs > 0
                    && nonzero > 0
                    && bands.into_iter().map(u16::from).sum::<u16>() == 100
            })
    }
}

// Only omission is backward compatible. Serde would otherwise also decode
// positional arrays as structs, including the reading, guess, replay and levels.
pub(super) fn present<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<Trials>, D::Error> {
    let fields = serde_json::Map::deserialize(d)?;
    if fields.iter().any(|(name, reading)| {
        !reading.is_object()
            || reading.get("replay").is_some_and(|r| !r.is_object())
            || reading
                .get("trial_voice")
                .is_some_and(|v| !v.is_object() || v.get("bounds").is_some_and(|b| !b.is_object()))
            || reading.get("paired_windows").is_some_and(|pair| {
                name != "other_neutral"
                    || !pair.is_object()
                    || !pair["aligned"].is_object()
                    || !pair["shifted"].is_object()
            })
            || reading.get("channel_timing").is_some_and(|timing| {
                name != "other_neutral"
                    || !timing.is_object()
                    || !timing
                        .get("contrast")
                        .is_some_and(|v| v.is_null() || v.is_object())
            })
            || reading.get("levels").is_some_and(|l| {
                !l.is_object()
                    || l.get("windows").is_some_and(|w| !w.is_object())
                    || l.get("bands").is_some_and(|b| !b.is_array())
            })
            || !reading
                .get("guess")
                .is_some_and(|g| g.is_null() || g.is_object())
    }) {
        return Err(serde::de::Error::custom("invalid private signal reading"));
    }
    Trials::deserialize(serde_json::Value::Object(fields))
        .map(Some)
        .map_err(|_| serde::de::Error::custom("invalid private signal trials"))
}

impl Trials {
    pub(super) fn remove_paired_windows(&mut self) {
        if let Some(other) = &mut self.other_neutral {
            other.paired_windows = None;
        }
    }

    pub(super) fn remove_windows(&mut self) {
        let Self {
            neutral,
            peak,
            hp100,
            other_neutral,
        } = self;
        for reading in [neutral, peak, hp100].into_iter().chain(other_neutral) {
            if let Some(levels) = &mut reading.levels {
                levels.windows = None;
            }
        }
    }

    pub(super) fn valid(&self, row: &Row, panel: Panel) -> bool {
        let eligible = match (row.kind.as_str(), &row.evaluation.origin) {
            ("command" | "incomplete", _) => (1..=7000).contains(&row.duration_ms),
            // These turns have only the live channel. A channel card
            // alone neither opts in the reader nor establishes origin.
            ("recovered", Origin::Recovered) | ("follow_up", Origin::FollowUp) => {
                panel.supports_turn_signals()
                    && row.channels.is_some()
                    && (80..=6960).contains(&row.duration_ms)
                    && row.duration_ms.is_multiple_of(80)
                    && self.other_neutral.is_none()
            }
            // The card must match this exact interval. It never certifies
            // that a second channel was retained for an ambient recording.
            ("conversation", Origin::Ambient) => {
                row.channels.is_some()
                    && (800..=6960).contains(&row.duration_ms)
                    && row.duration_ms.is_multiple_of(80)
                    && !row.continues
                    && !row.interrupted
                    && self.other_neutral.is_none()
            }
            _ => false,
        };
        eligible
            && [&self.neutral, &self.peak, &self.hp100]
                .into_iter()
                .all(|reading| reading.valid(row.duration_ms, panel))
            && self.other_neutral.as_ref().is_none_or(|other| {
                // The winning microphone can supply both channels even when
                // the room is uncertain. The channel card binds both sides
                // to the same whole 80 ms frames (1280 samples each at 16 kHz).
                row.kind == "command"
                    && matches!(row.evaluation.origin, Origin::Direct | Origin::Ambiguous)
                    && row.channels.is_some()
                    && row.duration_ms <= 87 * 80
                    && other.valid(row.duration_ms, panel)
                    && other
                        .paired_windows
                        .as_ref()
                        .is_none_or(|pair| pair.valid(&self.neutral, other))
                    && other.channel_timing.as_ref().is_none_or(|timing| {
                        panel.supports_timing() && timing.valid(&self.neutral, other)
                    })
            })
    }
}

impl Reading {
    fn valid(&self, duration_ms: u32, panel: Panel) -> bool {
        if !self.failure.valid(&self.status, self.quality, panel)
            || self.replay.as_ref().is_some_and(|r| !r.valid(duration_ms))
            || self
                .levels
                .as_ref()
                .is_some_and(|levels| self.replay.is_none() || !levels.valid(duration_ms, panel))
            || self.trial_voice.as_ref().is_some_and(|voice| {
                !panel.supports_trial_voice()
                    || (voice.bounds.is_some() && !panel.supports_voice_bounds())
                    || self
                        .levels
                        .as_ref()
                        .is_none_or(|levels| !voice.valid(levels))
            })
        {
            return false;
        }
        match (self.status.as_str(), &self.text, &self.guess) {
            ("pending", None, None) => self.replay.is_none(),
            ("unavailable", None, None) => {
                // Legacy failures without a cause cannot prove a response.
                self.replay.is_none() || (!self.failure.missing() && self.failure.permits_replay())
            }
            ("done", Some(text), Some(guess)) => {
                text.len() <= 512
                    && !text.trim().is_empty()
                    && !text.chars().any(|c| c.is_control() || c == '\u{feff}')
                    && guess.valid()
            }
            _ => false,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::super::{Value, json, page};

    mod ambient;
    mod channel_timing;
    mod levels;
    mod paired_windows;
    mod signal_bands;
    mod trial_voice;
    mod turn_signals;
    mod voice_bounds;
    mod windows;

    fn sample() -> Value {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../frontend/tests/privateSignalTrials.json"
        )))
        .unwrap()
    }

    fn paired() -> Value {
        let wire: Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../frontend/tests/privateReviewWire.json"
        )))
        .unwrap();
        let mut row = sample();
        row["channels"] = wire["channels"].clone();
        row["signal_trials"]["other_neutral"] = row["signal_trials"]["neutral"].clone();
        row
    }

    fn valid(row: &Value) -> bool {
        let doc = json!({"rows":[row]});
        page(doc.clone(), "fixture", 0, 80).ok() == Some(doc)
    }

    fn reject(row: &Value) {
        assert!(page(json!({"rows":[row]}), "fixture", 0, 80).is_err());
    }

    fn replay() -> Value {
        json!({"primary_peak":0.4_f32, "probe_peak":0.9_f32, "primary_ms":80, "probe_ms":2800})
    }

    #[test]
    fn private_trial_replay_requires_a_response_on_that_profile() {
        for mut row in [sample(), paired()] {
            let original = row["signal_trials"].clone();
            assert!(valid(&row));
            for key in original.as_object().unwrap().keys() {
                row["signal_trials"] = original.clone();
                row["signal_trials"][key] = original["neutral"].clone();
                row["signal_trials"][key]["replay"] = replay();
                assert!(valid(&row));
                row["signal_trials"][key]["failure"] = json!("empty");
                reject(&row);
                for state in ["peak", "hp100"] {
                    row["signal_trials"][key] = original[state].clone();
                    row["signal_trials"][key]["replay"] = replay();
                    reject(&row);
                }
                for failure in [
                    "empty",
                    "quality",
                    "storage",
                    "operation",
                    "timeout",
                    "busy",
                    "interrupted",
                ] {
                    row["signal_trials"][key]["failure"] = json!(failure);
                    if matches!(failure, "empty" | "quality" | "storage") {
                        assert!(valid(&row), "{key} {failure}");
                    } else {
                        reject(&row);
                    }
                }
            }
        }
    }

    #[test]
    fn private_trial_replay_is_a_closed_object_bounded_by_the_crop_and_silence() {
        let mut row = sample();
        let path = "/signal_trials/neutral";
        for bad in [
            Value::Null,
            json!([0.4, 0.9, 80, 2800]),
            json!(false),
            json!({}),
        ] {
            row.pointer_mut(path).unwrap()["replay"] = bad;
            reject(&row);
        }
        for key in replay().as_object().unwrap().keys() {
            let mut partial = replay();
            partial.as_object_mut().unwrap().remove(key);
            row.pointer_mut(path).unwrap()["replay"] = partial;
            reject(&row);
        }
        for (key, bad) in [
            ("primary_peak", json!(1.01)),
            ("probe_peak", json!(-0.01)),
            ("primary_peak", Value::Null),
            ("probe_peak", json!("0.9")),
            ("primary_ms", json!(0)),
            ("probe_ms", json!(2880)),
            ("primary_ms", json!(80.1)),
            ("probe_ms", json!(81)),
            ("audio", json!("unexpected")),
        ] {
            let mut invalid = replay();
            invalid[key] = bad;
            row.pointer_mut(path).unwrap()["replay"] = invalid;
            reject(&row);
        }
        for length in [1_u32, 80, 81, 2001, 7000] {
            let end = 80 * (length.div_ceil(80) + 10);
            row["duration_ms"] = json!(length);
            row.pointer_mut(path).unwrap()["replay"] = json!({
                "primary_peak":0.0,"probe_peak":1.0,"primary_ms":end,"probe_ms":80
            });
            assert!(valid(&row));
            row.pointer_mut(path).unwrap()["replay"]["primary_ms"] = json!(end + 80);
            reject(&row);
        }
    }

    #[test]
    fn private_trial_replays_fit_a_full_page_with_maximum_escaped_text() {
        let mut row = paired();
        let room = "x".repeat(128);
        row["room_id"] = json!(room);
        let text = json!("\u{1}".repeat(4096));
        row["text"] = text.clone();
        row["alternative"] = text.clone();
        row["check"] = json!("done");
        let guess = row["evaluation"]["first"].clone();
        row["evaluation"]["second"] = guess.clone();
        row["evaluation"]["third"] = guess;
        row["evaluation"]["status"] = json!("done");
        row["evaluation"]["text"] = text;
        row["evaluation"]["replay"] = replay();
        row["evaluation"]["rate_replay"] = json!({
            "peak_11":0.550000011920929,"frame_11":38,
            "peak_12":0.5499999523162842,"frame_12":42
        });
        let mut trial = row["signal_trials"]["neutral"].clone();
        trial["text"] = json!("\"".repeat(512));
        trial["replay"] = replay();
        trial["levels"] = levels::constant(32_000, 32_768);
        trial["levels"]["windows"] = windows::counts(100, 0, 100, 100, [0, 0, 0]);
        for key in ["neutral", "other_neutral", "peak", "hp100"] {
            row["signal_trials"][key] = trial.clone();
        }
        row["signal_trials"]["other_neutral"]["paired_windows"] = paired_windows::empty(100);
        let rows: Vec<_> = (1..=24)
            .rev()
            .map(|index| {
                row["index"] = json!(index);
                row.clone()
            })
            .collect();
        let doc = json!({"rows":rows});
        let projected = page(doc.clone(), &room, 0, 80).ok().unwrap();
        assert!(doc == projected);
        let bytes = projected.to_string().len();
        assert!((24 * 3 * 4096 * 6..2 * 1024 * 1024).contains(&bytes));

        // Keep the previous projection intact and budget the complete
        // negotiated response, including all four readings on every row.
        let mut full = doc;
        for row in full["rows"].as_array_mut().unwrap() {
            for trial in row["signal_trials"].as_object_mut().unwrap().values_mut() {
                trial["trial_voice"] = json!({"frames":25,"voiced":25,"strong":25,"longest":25});
            }
            row["signal_trials"]["other_neutral"]["channel_timing"] =
                json!({"strong_at_zero":0,"confident_halves":0,"contrast":null});
        }
        for panel in [
            super::Panel::TrialVoice,
            super::Panel::TurnSignals,
            super::Panel::VoiceBounds,
            super::Panel::SignalBands,
            super::Panel::LiteralProbe,
        ] {
            if panel == super::Panel::VoiceBounds {
                for row in full["rows"].as_array_mut().unwrap() {
                    for trial in row["signal_trials"].as_object_mut().unwrap().values_mut() {
                        trial["trial_voice"]["bounds"] =
                            json!({"first":1,"last":25,"first_strong":1,"last_strong":25});
                    }
                }
            }
            if panel == super::Panel::SignalBands {
                for row in full["rows"].as_array_mut().unwrap() {
                    for trial in row["signal_trials"].as_object_mut().unwrap().values_mut() {
                        trial["levels"]["bands"] = json!([25, 25, 25, 25]);
                    }
                }
            }
            if panel == super::Panel::LiteralProbe {
                for row in full["rows"].as_array_mut().unwrap() {
                    row["evaluation"]["literal_probe"] = json!({"label":4,"band":3});
                }
            }
            let projected = super::super::page_for_panel(full.clone(), &room, 0, 80, panel)
                .ok()
                .unwrap();
            assert!(projected == full);
            assert!(projected.to_string().len() < 2 * 1024 * 1024);
        }
    }

    #[test]
    fn private_signal_failures_are_optional_and_closed_on_each_reading() {
        for mut row in [sample(), paired()] {
            let original = row["signal_trials"].clone();
            for key in original.as_object().unwrap().keys() {
                row["signal_trials"] = original.clone();
                row["signal_trials"][key] = original["hp100"].clone();
                assert!(valid(&row));
                for cause in [
                    "empty",
                    "quality",
                    "timeout",
                    "interrupted",
                    "busy",
                    "operation",
                    "storage",
                ] {
                    row["signal_trials"][key]["failure"] = json!(cause);
                    assert!(valid(&row), "{key} {cause}");
                }
                for cause in [
                    Value::Null,
                    json!("missing"),
                    json!("constructor"),
                    json!("__proto__"),
                    json!("raw message"),
                    json!(0),
                    json!(true),
                    json!(["busy"]),
                    json!({"busy":null}),
                ] {
                    row["signal_trials"][key]["failure"] = cause;
                    reject(&row);
                }
                for template in ["neutral", "peak"] {
                    row["signal_trials"][key] = original[template].clone();
                    row["signal_trials"][key]["failure"] = json!("quality");
                    reject(&row);
                }
                for (property, value) in [
                    ("text", json!("rejected")),
                    ("guess", original["neutral"]["guess"].clone()),
                    ("error", json!("raw message")),
                ] {
                    row["signal_trials"][key] = original["hp100"].clone();
                    row["signal_trials"][key]["failure"] = json!("empty");
                    row["signal_trials"][key][property] = value;
                    reject(&row);
                }
            }
        }
    }

    #[test]
    fn private_other_neutral_accepts_a_paired_direct_command_with_complete_frames() {
        check_pair("direct");
    }

    #[test]
    fn private_other_neutral_accepts_a_paired_command_when_the_room_is_uncertain() {
        check_pair("ambiguous");
    }

    #[test]
    fn private_other_neutral_rejects_other_origins_and_non_commands() {
        let row = paired();
        for (kind, origin) in [
            ("command", json!("cut")),
            ("command", json!("secondary")),
            ("command", json!({"direct":null})),
            ("command", json!({"ambiguous":null})),
            ("recovered", json!("ambiguous")),
            ("follow_up", json!("ambiguous")),
            ("follow_up", json!("follow_up")),
            ("recovered", json!("recovered")),
            ("conversation", json!("ambient")),
        ] {
            let mut r = row.clone();
            r["kind"] = json!(kind);
            r["evaluation"]["origin"] = origin;
            if kind == "conversation" {
                r["admitted"] = Value::Null;
                r["session"] = json!(1);
            }
            reject(&r);
        }
        let mut r = row.clone();
        r["evaluation"].as_object_mut().unwrap().remove("origin");
        reject(&r);
    }

    fn check_pair(origin: &str) {
        let mut row = paired();
        row["evaluation"]["origin"] = json!(origin);
        assert!(valid(&row));
        assert!(page(json!({"rows":[row]}), "fixture", 0, 100).is_err());
        assert!(page(json!({"rows":[row]}), "other", 0, 80).is_err());
        let mut legacy = row.clone();
        legacy.as_object_mut().unwrap().remove("channels");
        reject(&legacy);
        legacy["signal_trials"]
            .as_object_mut()
            .unwrap()
            .remove("other_neutral");
        assert!(valid(&legacy));
        for key in ["peak", "hp100"] {
            let mut r = row.clone();
            r["signal_trials"]["other_neutral"] = row["signal_trials"][key].clone();
            assert!(valid(&r));
        }
        for (field, bad) in [
            ("frames", json!(24)),
            ("live_channel", json!(2)),
            ("sample_rate", json!(16000)),
            ("zero_frames", json!([25, 0])),
            ("levels_dbfs", Value::Null),
        ] {
            let mut r = row.clone();
            r["channels"][field] = bad;
            reject(&r);
        }
        for frames in [1, 87] {
            let mut r = row.clone();
            r["channels"] = json!({"live_channel":0,"frames":frames,"voice_frames":1,
                "background_frames":0,"clipped_samples":[0,0],"zero_frames":[0,0],
                "power_ratio_db":[null,null]});
            r["duration_ms"] = json!(frames * 80);
            assert!(valid(&r));
            r["duration_ms"] = json!(frames * 80 + 1);
            reject(&r);
        }
        let mut r = row;
        r["channels"]["frames"] = json!(88);
        r["duration_ms"] = json!(88 * 80);
        reject(&r);
    }

    #[test]
    fn private_other_neutral_is_one_closed_reading_or_absent() {
        let row = paired();
        let done = &row["signal_trials"]["neutral"];
        let mut r = row.clone();
        for bad in [
            Value::Null,
            json!({}),
            json!(false),
            json!([done]),
            json!(["done", done["text"], done["guess"]]),
            json!({"status":"pending","text":"texto","guess":null}),
            json!({"status":"unavailable","text":null}),
        ] {
            r["signal_trials"]["other_neutral"] = bad;
            reject(&r);
        }
        for (key, bad) in [
            ("status", json!("unavailable")),
            ("status", json!("other")),
            ("text", Value::Null),
            ("text", json!(" ")),
            ("text", json!("x\n")),
            ("text", json!("ñ".repeat(257))),
            ("guess", Value::Null),
            ("guess", json!([true, "brightness", "hall", 40])),
            (
                "guess",
                json!({"named":true,"intent":"brightness","target":"hall","percent":101}),
            ),
            ("audio", json!("unexpected")),
        ] {
            r["signal_trials"]["other_neutral"] = done.clone();
            r["signal_trials"]["other_neutral"][key] = bad;
            reject(&r);
        }
        r["signal_trials"]["other_neutral"] = done.clone();
        r["signal_trials"]["other_neutral"]["text"] = json!("ñ".repeat(256));
        assert!(valid(&r));
        r["signal_trials"]["other_neutral"]["guess"]["private"] = json!(false);
        reject(&r);
        let mut rows = Vec::new();
        for index in (1..=24).rev() {
            let mut example = row.clone();
            example["index"] = json!(index);
            for key in ["neutral", "peak", "hp100", "other_neutral"] {
                example["signal_trials"][key] = done.clone();
                example["signal_trials"][key]["text"] = json!("x".repeat(512));
            }
            rows.push(example);
        }
        let full = json!({"rows":rows});
        assert!(page(full.clone(), "fixture", 0, 80).ok() == Some(full));
        let mut extra = row;
        extra["index"] = json!(25);
        rows.insert(0, extra);
        assert!(page(json!({"rows":rows}), "fixture", 0, 80).is_err());
    }

    #[test]
    fn private_command_trials_without_a_channel_card_keep_their_legacy_bounds() {
        let mut row = sample();
        assert!(valid(&row));
        assert!(page(json!({"rows":[row]}), "fixture", 0, 100).is_err());
        assert!(page(json!({"rows":[row]}), "other", 0, 80).is_err());
        for n in [1, 7000] {
            row["duration_ms"] = json!(n);
            assert!(valid(&row));
        }
        for n in [0, 7001, 12000] {
            row["duration_ms"] = json!(n);
            reject(&row);
        }
        for (kind, origin) in [
            ("recovered", "recovered"),
            ("follow_up", "follow_up"),
            ("conversation", "ambient"),
        ] {
            let mut r = sample();
            r["kind"] = json!(kind);
            r["evaluation"]["origin"] = json!(origin);
            if kind == "conversation" {
                r["admitted"] = Value::Null;
                r["session"] = json!(1);
            }
            reject(&r);
            r.as_object_mut().unwrap().remove("signal_trials");
            assert!(valid(&r));
        }
        row.as_object_mut().unwrap().remove("signal_trials");
        assert!(valid(&row));
    }

    #[test]
    fn private_signal_trials_reject_unknown_fields_partial_objects_and_positional_arrays() {
        let mut row = sample();
        let trials = row["signal_trials"].clone();
        let t = &trials["neutral"];
        for bad in [
            Value::Null,
            json!(false),
            json!({}),
            json!([t, trials["peak"], trials["hp100"]]),
        ] {
            row["signal_trials"] = bad;
            reject(&row);
        }
        for (path, extra) in [
            ("/signal_trials", "audio"),
            ("/signal_trials/neutral", "profile"),
            ("/signal_trials/neutral/guess", "raw"),
        ] {
            let mut r = sample();
            r.pointer_mut(path).unwrap()[extra] = json!("unexpected");
            reject(&r);
            let original = sample();
            for key in original.pointer(path).unwrap().as_object().unwrap().keys() {
                let mut r = sample();
                r.pointer_mut(path)
                    .unwrap()
                    .as_object_mut()
                    .unwrap()
                    .remove(key);
                reject(&r);
            }
        }
        for key in ["neutral", "peak", "hp100"] {
            let mut r = sample();
            for bad in [
                Value::Null,
                json!(false),
                json!({}),
                json!(["done", t["text"], t["guess"]]),
            ] {
                r["signal_trials"][key] = bad;
                reject(&r);
            }
            r["signal_trials"][key] = t.clone();
            assert!(valid(&r));
            for bad in [
                Value::Null,
                json!([true, "brightness", "hall", 40]),
                json!({"named":true}),
                json!({"named":true,"intent":"time","target":"hall","percent":40}),
            ] {
                r["signal_trials"][key]["guess"] = bad;
                reject(&r);
            }
        }
    }

    #[test]
    fn private_signal_trials_bind_text_and_guess_to_done_and_count_utf8_bytes() {
        let mut row = sample();
        for ok in ["x".to_string(), "ñ".repeat(256), "🌙".repeat(128)] {
            row["signal_trials"]["neutral"]["text"] = json!(ok);
            assert!(valid(&row));
        }
        for bad in [
            "",
            " ",
            "\u{a0}\u{3000}",
            "\u{feff}",
            "a\u{feff}b",
            "x\n",
            "a\0b",
            "a\u{7f}",
            "a\u{85}",
            "a\u{9f}",
            &"x".repeat(513),
            &"á".repeat(257),
        ] {
            row["signal_trials"]["neutral"]["text"] = json!(bad);
            reject(&row);
        }
        for (key, prop, bad) in [
            ("neutral", "status", json!("ok")),
            ("neutral", "status", json!({"done": null})),
            ("neutral", "text", Value::Null),
            ("neutral", "guess", Value::Null),
            ("peak", "status", json!("done")),
            ("peak", "text", json!("texto")),
            ("peak", "guess", sample()["evaluation"]["first"].clone()),
            ("hp100", "text", json!("texto")),
            ("hp100", "guess", sample()["evaluation"]["first"].clone()),
        ] {
            let mut r = sample();
            r["signal_trials"][key][prop] = bad;
            reject(&r);
        }
    }
}
