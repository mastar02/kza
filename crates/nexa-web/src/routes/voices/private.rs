//! Private text needs all four permissions and a live receipt. The inventory
//! registers a POST with no query parameters. No profile IDs are exposed.
mod acoustic;
#[cfg(test)]
mod channel_cards;
mod channels;
mod signal_trials;
mod spanish;

use super::{
    BAD_UPSTREAM, INVALID, Result, Value, exact_fields, json, request_id, string, unsigned,
};

use super::{ActorContext, AuthError, CommandReviewStatus, Permission};

pub(super) const READ: &[Permission] = &[
    Permission::AdminManage,
    Permission::ConversationsRead,
    Permission::VoicesRead,
    Permission::VoicesReview,
];

/// These capabilities describe strict panel decoders, never permission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Panel {
    Legacy,
    Ambient,
    Windows,
    Paired,
    Rates,
    Quality,
    Timing,
    TrialVoice,
    TurnSignals,
    VoiceBounds,
    SignalBands,
    LiteralProbe,
    CapLevels,
    AcousticOnly,
    CommandOrigin,
    ReadCoverage,
    PhaseContrast,
    OnsetContrast,
    SpanishPair,
}

impl Panel {
    fn acoustic(self) -> bool {
        self == Self::AcousticOnly || self.supports_origin()
    }

    fn supports_origin(self) -> bool {
        matches!(
            self,
            Self::CommandOrigin | Self::ReadCoverage | Self::PhaseContrast | Self::OnsetContrast
        )
    }

    fn supports_quality(self) -> bool {
        self == Self::Quality || self.supports_timing()
    }

    fn supports_timing(self) -> bool {
        self == Self::Timing || self.supports_trial_voice()
    }

    fn supports_trial_voice(self) -> bool {
        self == Self::TrialVoice || self.supports_turn_signals()
    }

    fn supports_turn_signals(self) -> bool {
        self == Self::TurnSignals || self.supports_voice_bounds()
    }

    fn supports_voice_bounds(self) -> bool {
        self == Self::VoiceBounds || self.supports_signal_bands()
    }

    fn supports_signal_bands(self) -> bool {
        self.acoustic()
            || matches!(self, Self::SignalBands | Self::SpanishPair)
            || self.supports_literal_probe()
    }

    fn supports_literal_probe(self) -> bool {
        matches!(self, Self::LiteralProbe | Self::CapLevels)
    }

    /// The four original capabilities only affect the Web projection.
    /// Forward negotiated extensions only after authorizing the base query.
    pub(super) fn rpc(self, query: &Value) -> String {
        if !self.supports_quality() {
            return query.to_string();
        }
        let mut body = query.clone();
        body["quality_reasons"] = json!(true);
        if self.supports_timing() {
            body["channel_timing"] = json!(true);
        }
        if self.supports_trial_voice() {
            body["trial_voice"] = json!(true);
        }
        if self.supports_turn_signals() {
            body["turn_signals"] = json!(true);
        }
        if self.supports_voice_bounds() {
            body["voice_bounds"] = json!(true);
        }
        if self.supports_signal_bands() {
            body["signal_bands"] = json!(true);
        }
        if self == Self::SpanishPair {
            body["spanish_pair"] = json!(true);
        }
        if self.supports_literal_probe() {
            body["literal_probe"] = json!(true);
        }
        if self == Self::CapLevels {
            body["cap_levels"] = json!(true);
        }
        if self.acoustic() {
            body["acoustic_only"] = json!(true);
        }
        if self.supports_origin() {
            body["command_origin"] = json!(true);
        }
        if self == Self::ReadCoverage {
            body["read_coverage"] = json!(true);
        }
        if self == Self::PhaseContrast {
            body["phase_contrast"] = json!(true);
        }
        if self == Self::OnsetContrast {
            body["onset_contrast"] = json!(true);
        }
        body.to_string()
    }
}

// Capabilities must be a contiguous prefix of explicit true values.
pub(super) fn take_panel(body: &mut Value) -> Result<Panel> {
    let fields = body.as_object_mut().ok_or(INVALID)?;
    let mut current = Panel::Legacy;
    let mut complete = true;
    for (name, panel) in [
        ("ambient_signals", Panel::Ambient),
        ("signal_windows", Panel::Windows),
        ("paired_windows", Panel::Paired),
        ("rate_replay", Panel::Rates),
        ("quality_reasons", Panel::Quality),
        ("channel_timing", Panel::Timing),
        ("trial_voice", Panel::TrialVoice),
        ("turn_signals", Panel::TurnSignals),
        ("voice_bounds", Panel::VoiceBounds),
        ("signal_bands", Panel::SignalBands),
        ("acoustic_only", Panel::AcousticOnly),
        ("command_origin", Panel::CommandOrigin),
    ] {
        match fields.remove(name) {
            None => complete = false,
            Some(Value::Bool(true)) if complete => current = panel,
            _ => return Err(INVALID),
        }
    }
    // Each branch requires its exact parent, excluding every sibling.
    for (name, required, panel) in [
        ("read_coverage", Panel::CommandOrigin, Panel::ReadCoverage),
        ("phase_contrast", Panel::CommandOrigin, Panel::PhaseContrast),
        ("onset_contrast", Panel::CommandOrigin, Panel::OnsetContrast),
        ("spanish_pair", Panel::SignalBands, Panel::SpanishPair),
        ("literal_probe", Panel::SignalBands, Panel::LiteralProbe),
        ("cap_levels", Panel::LiteralProbe, Panel::CapLevels),
    ] {
        match fields.remove(name) {
            None => {}
            Some(Value::Bool(true)) if current == required => current = panel,
            _ => return Err(INVALID),
        }
    }
    Ok(current)
}

/// No search text, room or revision may go in a URL. Check the actual RPC
/// actor, then revalidate the lease and consent revision after both reads.
pub(super) fn authorize_query<'a>(
    actor: &ActorContext,
    from_url: bool,
    body: &'a Value,
) -> Result<(&'a str, &'a str, u64)> {
    if !READ
        .iter()
        .all(|p| actor.permissions.contains(&(*p as i32)))
    {
        return Err(AuthError::Forbidden.into());
    }
    if from_url {
        return Err(INVALID);
    }
    query(body)
}

pub(super) fn confirm(
    actor: &ActorContext,
    current: &ActorContext,
    revision: &str,
    active: &CommandReviewStatus,
) -> Result<()> {
    if current != actor
        || !active.enabled
        || !active.private_mode
        || active.persistence_failed
        || active.revision != revision
    {
        return Err(AuthError::Forbidden.into());
    }
    Ok(())
}

const PAGE: usize = 24;
const SAFE_INTEGER: u64 = 9_007_199_254_740_991;

fn query(body: &Value) -> Result<(&str, &str, u64)> {
    exact_fields(body, &["view", "room_id", "revision", "before"])?;
    let before = unsigned(body, "before")?;
    let revision = request_id(string(body, "revision")?)?;
    if before > SAFE_INTEGER || body["view"] != "private_review" || revision.len() > 64 {
        return Err(INVALID);
    }
    Ok((request_id(string(body, "room_id")?)?, revision, before))
}

// All nullable fields in a comparison are required on the wire. Treating an
// omitted key as null could hide a partial or incompatible result from brain.
#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Guess {
    named: bool,
    intent: String,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    target: Option<String>,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    percent: Option<u8>,
}

impl Guess {
    fn valid(&self) -> bool {
        matches!(
            self.target.as_deref(),
            None | Some("escritorio" | "hall" | "living" | "cocina" | "other")
        ) && match self.intent.as_str() {
            "brightness" => self.percent.is_some_and(|p| p <= 100),
            "unknown" | "blocked" | "clarify" | "time" | "temperature" | "light_state"
            | "climate_state" | "light_on" | "light_off" | "room_on" | "room_off" | "yellow"
            | "light_setting" | "climate" | "scene" | "compound" => self.percent.is_none(),
            _ => false,
        }
    }
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Replay {
    primary_peak: f64,
    probe_peak: f64,
    primary_ms: u32,
    probe_ms: u32,
}

impl Replay {
    fn valid(&self, duration_ms: u32) -> bool {
        [self.primary_peak, self.probe_peak]
            .into_iter()
            .all(|p| (0.0..=1.0).contains(&p))
            && [self.primary_ms, self.probe_ms].into_iter().all(|ms| {
                ms > 0 && ms.is_multiple_of(80) && ms / 80 <= duration_ms.div_ceil(80) + 10
            })
    }
}

// A local measurement on the third pass, independent of any intent or admission.
#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct LiteralProbe {
    label: u8,
    band: u8,
}

// Measured at the duration cap, independently of later model responses.
// Both channels are required. Only an explicit null means digital zero.
#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct CapLevels {
    live: u8,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    ch0_dbfs: Option<i16>,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    ch1_dbfs: Option<i16>,
}

impl CapLevels {
    fn valid(&self) -> bool {
        self.live <= 1
            && [self.ch0_dbfs, self.ch1_dbfs]
                .into_iter()
                .flatten()
                .all(|db| (-141..=0).contains(&db))
    }
}

// Indices are one-based in the emitted view, after its own silent prefix.
#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct RateReplay {
    peak_11: f64,
    frame_11: u32,
    peak_12: f64,
    frame_12: u32,
}

impl RateReplay {
    fn valid(&self, duration_ms: u32) -> bool {
        let source = duration_ms.div_ceil(80) + 10;
        [
            (self.peak_11, self.frame_11, 11),
            (self.peak_12, self.frame_12, 12),
        ]
        .into_iter()
        .all(|(peak, frame, rate)| {
            (0.0..=1.0).contains(&peak) && (1..=source * rate / 10).contains(&frame)
        })
    }
}

#[derive(Default, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum Origin {
    // Wire compatibility with older local brain versions only. No origin
    // from a previous version is evidence of a direct command.
    #[default]
    #[serde(skip)]
    Missing,
    Direct,
    Ambiguous,
    Cut,
    Secondary,
    Ambient,
    Recovered,
    FollowUp,
    Incomplete,
}

impl Origin {
    fn missing(&self) -> bool {
        matches!(self, Self::Missing)
    }

    fn valid(&self, kind: &str) -> bool {
        match self {
            Self::Missing => kind != "incomplete",
            Self::Incomplete => kind == "incomplete",
            Self::Direct | Self::Ambiguous | Self::Cut | Self::Secondary => kind == "command",
            Self::Ambient => kind == "conversation",
            Self::Recovered => kind == "recovered",
            Self::FollowUp => kind == "follow_up",
        }
    }
}

#[derive(Default, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum PrimaryStatus {
    #[default]
    #[serde(skip)]
    Missing,
    Pending,
    Ok,
    Empty,
    Failed,
    Timeout,
    Cancelled,
    Skipped,
}

impl PrimaryStatus {
    fn missing(&self) -> bool {
        matches!(self, Self::Missing)
    }

    fn valid(&self, row: &Row) -> bool {
        self.missing()
            || (row.kind != "conversation"
                && row.admitted == Some(false)
                && !row.evaluation.origin.missing()
                && matches!(self, Self::Ok) == row.text.is_some())
    }
}

#[derive(Default, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
enum Failure {
    #[default]
    #[serde(skip)]
    Missing,
    Empty,
    Quality,
    Timeout,
    Interrupted,
    Busy,
    Operation,
    Storage,
}

// Externally tagged unit variants such as {"direct":null} are not valid
// evidence of a direct command. Only omission means a legacy field.
fn string_variant<'de, D, T>(d: D) -> std::result::Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de>,
{
    use serde::{Deserialize, de::value::StringDeserializer};
    T::deserialize(StringDeserializer::<D::Error>::new(String::deserialize(d)?))
}

impl Failure {
    fn missing(&self) -> bool {
        matches!(self, Self::Missing)
    }

    fn valid(&self, status: &str, quality: Option<u8>, panel: Panel) -> bool {
        (self.missing() || status == "unavailable")
            && (quality.is_none() || (panel.supports_quality() && matches!(self, Self::Quality)))
    }

    // A replay requires a third model response. Text may still be absent,
    // fail quality filtering or fail to seal after that response.
    fn permits_replay(&self) -> bool {
        matches!(
            self,
            Self::Missing | Self::Empty | Self::Quality | Self::Storage
        )
    }
}

// Missing is distinct from null. Bits 1, 2 and 4 are independent filters.
// Code 8 means unusable input, and cannot be combined with a known filter.
fn quality_code<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> std::result::Result<Option<u8>, D::Error> {
    use serde::Deserialize;
    match u8::deserialize(d)? {
        code @ 1..=8 => Ok(Some(code)),
        _ => Err(serde::de::Error::custom("invalid quality code")),
    }
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Evaluation {
    #[serde(default, skip_serializing_if = "PrimaryStatus::missing")]
    primary_status: PrimaryStatus,
    #[serde(
        default,
        deserialize_with = "string_variant",
        skip_serializing_if = "Failure::missing"
    )]
    second_failure: Failure,
    #[serde(
        default,
        deserialize_with = "string_variant",
        skip_serializing_if = "Failure::missing"
    )]
    third_failure: Failure,
    #[serde(
        default,
        deserialize_with = "quality_code",
        skip_serializing_if = "Option::is_none"
    )]
    second_quality: Option<u8>,
    #[serde(
        default,
        deserialize_with = "quality_code",
        skip_serializing_if = "Option::is_none"
    )]
    third_quality: Option<u8>,
    #[serde(
        default,
        deserialize_with = "string_variant",
        skip_serializing_if = "Origin::missing"
    )]
    origin: Origin,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    vad_voice_ms: Option<u32>,
    status: String,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    text: Option<String>,
    changed: bool,
    possible_miss: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    replay: Option<Replay>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    rate_replay: Option<RateReplay>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    literal_probe: Option<LiteralProbe>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cap_levels: Option<CapLevels>,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    first: Option<Guess>,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    second: Option<Guess>,
    #[serde(deserialize_with = "serde::Deserialize::deserialize")]
    third: Option<Guess>,
}

impl Evaluation {
    fn valid(&self, row: &Row, panel: Panel) -> bool {
        let named = [&self.first, &self.third]
            .into_iter()
            .any(|guess| guess.as_ref().is_some_and(|g| g.named));
        self.origin.valid(&row.kind)
            && self.primary_status.valid(row)
            && self
                .second_failure
                .valid(&row.check, self.second_quality, panel)
            && self
                .third_failure
                .valid(&self.status, self.third_quality, panel)
            && matches!(self.status.as_str(), "pending" | "unavailable" | "done")
            && (self.status == "done") == self.text.is_some()
            && (!self.changed
                || (row.text.is_some() && self.text.is_some() && self.text != row.text))
            && (!self.possible_miss || (row.kind == "conversation" && named))
            && self.replay.as_ref().is_none_or(|replay| {
                self.status != "pending"
                    && self.third_failure.permits_replay()
                    && replay.valid(row.duration_ms)
            })
            && self
                .rate_replay
                .as_ref()
                .is_none_or(|rates| self.replay.is_some() && rates.valid(row.duration_ms))
            && self.literal_probe.as_ref().is_none_or(|probe| {
                panel.supports_literal_probe()
                    && self.rate_replay.is_some()
                    && (320..=7000).contains(&row.duration_ms)
                    && matches!((probe.label, probe.band), (0, 0) | (1..=4, 1..=3))
            })
            && self.cap_levels.as_ref().is_none_or(|levels| {
                panel == Panel::CapLevels
                    && matches!(self.origin, Origin::Incomplete)
                    && levels.valid()
            })
            && [
                (&self.first, &row.text),
                (&self.second, &row.alternative),
                (&self.third, &self.text),
            ]
            .into_iter()
            .all(|(guess, text)| {
                guess.is_some() == text.is_some() && guess.as_ref().is_none_or(Guess::valid)
            })
    }
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Row {
    room_id: String,
    index: u64,
    kind: String,
    at_ms: u64,
    duration_ms: u32,
    session: Option<u64>,
    voice: Option<u8>,
    continues: bool,
    interrupted: bool,
    admitted: Option<bool>,
    text: Option<String>,
    alternative: Option<String>,
    check: String,
    changed: bool,
    evaluation: Evaluation,
    #[serde(
        default,
        deserialize_with = "channels::present",
        skip_serializing_if = "Option::is_none"
    )]
    channels: Option<channels::Card>,
    #[serde(
        default,
        deserialize_with = "signal_trials::present",
        skip_serializing_if = "Option::is_none"
    )]
    signal_trials: Option<signal_trials::Trials>,
    expires_at: u64,
    older: bool,
}

impl Row {
    // Option alone cannot distinguish an omitted key from explicit null.
    // A partial payload must not become evidence of a discard or a complete
    // ambient interval. Only named comparisons belong in either case.
    fn valid_evidence(&self, raw: &Value) -> bool {
        let Some(evaluation) = raw.get("evaluation").and_then(Value::as_object) else {
            return false;
        };
        // Require named objects for measurements and their dependencies.
        // Neither serde's positional structs nor explicit null denote omission.
        if evaluation.get("rate_replay").is_some_and(|rates| {
            !rates.is_object() || !evaluation.get("replay").is_some_and(Value::is_object)
        }) || ["literal_probe", "cap_levels"]
            .into_iter()
            .any(|key| evaluation.get(key).is_some_and(|v| !v.is_object()))
        {
            return false;
        }
        if self.kind != "incomplete" {
            if evaluation.contains_key("vad_voice_ms") {
                return false;
            }
            if self.signal_trials.is_none() {
                return true;
            }
            let named = match self.kind.as_str() {
                "conversation" => {
                    raw.get("admitted").is_some_and(Value::is_null) && raw.get("voice").is_some()
                }
                "recovered" | "follow_up" => {
                    ["session", "voice"]
                        .into_iter()
                        .all(|k| raw.get(k).is_some_and(Value::is_null))
                        && raw.get("admitted").is_some()
                        && raw.get("text").is_some()
                        && evaluation
                            .get("primary_status")
                            .is_none_or(Value::is_string)
                }
                _ => return true,
            };
            // Brain sends a null evaluation replay until a response arrives.
            // A trial's own replay has a separate, stricter wire contract.
            return named
                && raw.get("alternative").is_some()
                && ["first", "second", "third"].into_iter().all(|k| {
                    evaluation
                        .get(k)
                        .is_some_and(|v| v.is_null() || v.is_object())
                })
                && evaluation
                    .get("replay")
                    .is_none_or(|v| v.is_null() || v.is_object());
        }
        (5080..=7000).contains(&self.duration_ms)
            && self.duration_ms % 80 == 40
            && self.evaluation.vad_voice_ms.is_some_and(|ms| {
                (240..=5000).contains(&ms) && ms.is_multiple_of(40)
            })
            && self.admitted == Some(false)
            && self.evaluation.primary_status.missing()
            && self.channels.is_none()
            && self.signal_trials.is_some()
            && ["session", "voice", "text"].into_iter().all(|k| raw.get(k).is_some_and(Value::is_null))
            && raw.get("alternative").is_some()
            // Serde structs also accept positional arrays. Only named
            // evidence of a private comparison belongs in this row.
            && ["second", "third"].into_iter().all(|k| {
                evaluation.get(k).is_some_and(|v| v.is_null() || v.is_object())
            })
            && evaluation.get("replay").is_none_or(Value::is_object)
    }
}

#[cfg(test)]
fn page(doc: Value, room: &str, before: u64, now: u64) -> Result<Value> {
    page_for_panel(doc, room, before, now, Panel::Rates)
}

/// Disjoint projections share the same scope, lifetime and cursor.
/// Count every row before projecting anything, including the final page.
struct PageCursor<'a> {
    room: &'a str,
    now: u64,
    before: u64,
    count: usize,
}

impl PageCursor<'_> {
    fn accept(
        &mut self,
        room: &str,
        index: u64,
        kind: &str,
        at_ms: u64,
        expires_at: u64,
        older: bool,
    ) -> bool {
        self.count += 1;
        if room != self.room
            || index == 0
            || index >= self.before
            || !matches!(
                kind,
                "conversation" | "command" | "follow_up" | "recovered" | "incomplete"
            )
            || at_ms == 0
            || at_ms / 1000 > self.now
            || self.now.saturating_sub(at_ms / 1000) >= 86_400
            || expires_at <= self.now
            || expires_at > at_ms / 1000 + 86_400
            || (older && self.count != PAGE)
        {
            return false;
        }
        self.before = index;
        true
    }
}

pub(super) fn page_for_panel(
    doc: Value,
    room: &str,
    before: u64,
    now: u64,
    panel: Panel,
) -> Result<Value> {
    let fields = doc.as_object().ok_or(BAD_UPSTREAM)?;
    if (panel.acoustic() || panel == Panel::SpanishPair) && fields.len() != 1 {
        return Err(BAD_UPSTREAM);
    }
    if fields.iter().any(|(key, value)| {
        key != "rows"
            && (super::PRIVATE_KEYS.contains(&key.as_str())
                || super::contains_private_key(value, &[]))
    }) {
        return Err(BAD_UPSTREAM);
    }
    let raw = fields.get("rows").ok_or(BAD_UPSTREAM)?;
    if raw.as_array().is_none_or(|items| items.len() > PAGE) {
        return Err(BAD_UPSTREAM);
    }
    let mut cursor = PageCursor {
        room,
        now,
        before: if before == 0 { SAFE_INTEGER } else { before },
        count: 0,
    };
    if panel == Panel::SpanishPair {
        return spanish::page(raw, cursor);
    }
    if panel.acoustic() {
        return acoustic::page(raw, cursor, panel);
    }
    let mut rows: Vec<Row> = serde::Deserialize::deserialize(raw).map_err(|_| BAD_UPSTREAM)?;
    for (i, row) in rows.iter().enumerate() {
        let ambient = row.kind == "conversation";
        if !cursor.accept(
            &row.room_id,
            row.index,
            &row.kind,
            row.at_ms,
            row.expires_at,
            row.older,
        ) || !row.valid_evidence(&raw[i])
            || !(1..=12_000).contains(&row.duration_ms)
            || ambient != row.session.is_some()
            || row.session.is_some_and(|n| n == 0 || n > row.index)
            || row.voice.is_some_and(|n| !ambient || !(1..=8).contains(&n))
            || (ambient && (row.admitted.is_some() || row.text.is_none()))
            || (!ambient && (row.continues || row.interrupted))
            || !matches!(row.check.as_str(), "pending" | "unavailable" | "done")
            || (row.check == "done") != row.alternative.is_some()
            || (row.changed && (row.text.is_none() || row.alternative.is_none()))
            || !row.evaluation.valid(row, panel)
            || row
                .channels
                .as_ref()
                .is_some_and(|c| !c.valid(row.duration_ms))
            || row
                .signal_trials
                .as_ref()
                .is_some_and(|trials| !trials.valid(row, panel))
            || row
                .text
                .iter()
                .chain(row.alternative.iter())
                .chain(row.evaluation.text.iter())
                .any(|s| s.len() > 4096 || s.chars().all(|c| c.is_whitespace() || c == '\u{feff}'))
        {
            return Err(BAD_UPSTREAM);
        }
    }
    // Never hide malformed, expired or unrecognized upstream data by
    // stripping a field before validation.
    if panel != Panel::Rates && !panel.supports_quality() {
        for row in &mut rows {
            row.evaluation.rate_replay = None;
            if panel == Panel::Paired {
                continue;
            }
            if panel == Panel::Legacy && row.kind == "conversation" {
                row.signal_trials = None;
            } else if let Some(trials) = &mut row.signal_trials {
                trials.remove_paired_windows();
                if panel != Panel::Windows {
                    trials.remove_windows();
                }
            }
        }
    }
    Ok(json!({"rows":rows}))
}

#[cfg(test)]
mod incomplete;
#[cfg(test)]
mod quality;
#[cfg(test)]
mod rate_replay;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signal_windows_requires_both_explicit_panel_only_capabilities() {
        let req = json!({"view":"private_review","room_id":"fixture","revision":"rev","before":0});
        let mut legacy = req.clone();
        assert_eq!(take_panel(&mut legacy).ok(), Some(Panel::Legacy));
        assert_eq!(legacy, req);
        let mut modern = req.clone();
        modern["ambient_signals"] = json!(true);
        assert!(query(&modern).is_err());
        assert_eq!(take_panel(&mut modern).ok(), Some(Panel::Ambient));
        assert_eq!(modern, req);
        assert!(query(&modern).is_ok());
        modern["signal_windows"] = json!(true);
        assert!(take_panel(&mut modern).is_err());
        let mut full = req.clone();
        full["ambient_signals"] = json!(true);
        full["signal_windows"] = json!(true);
        assert!(query(&full).is_err());
        let mut rpc = full.clone();
        assert_eq!(take_panel(&mut rpc).ok(), Some(Panel::Windows));
        assert_eq!(rpc, req);
        assert!(query(&rpc).is_ok());
        for bad in [
            Value::Null,
            json!(0),
            json!(false),
            json!("true"),
            json!({}),
            json!([true]),
        ] {
            let mut body = req.clone();
            body["ambient_signals"] = bad.clone();
            assert!(take_panel(&mut body).is_err());
            for field in ["ambient_signals", "signal_windows"] {
                let mut invalid = full.clone();
                invalid[field] = bad.clone();
                assert!(take_panel(&mut invalid).is_err());
            }
        }
        let mut unknown = full;
        unknown["extra"] = json!(true);
        assert_eq!(take_panel(&mut unknown).ok(), Some(Panel::Windows));
        assert!(query(&unknown).is_err());
    }

    #[test]
    fn paired_windows_requires_all_three_private_capabilities_and_stays_off_the_rpc() {
        let bare = json!({"view":"private_review","room_id":"fixture","revision":"rev","before":0});
        let mut full = bare.clone();
        for key in ["ambient_signals", "signal_windows", "paired_windows"] {
            full[key] = json!(true);
        }
        for key in ["ambient_signals", "signal_windows", "paired_windows"] {
            for bad in [
                Value::Null,
                json!(false),
                json!(1),
                json!("true"),
                json!({}),
                json!([true]),
            ] {
                let mut invalid = full.clone();
                invalid[key] = bad;
                assert!(take_panel(&mut invalid).is_err());
            }
        }
        for missing in ["ambient_signals", "signal_windows"] {
            let mut invalid = full.clone();
            invalid.as_object_mut().unwrap().remove(missing);
            assert!(take_panel(&mut invalid).is_err());
        }
        let mut lone = bare.clone();
        lone["paired_windows"] = json!(true);
        assert!(take_panel(&mut lone).is_err());
        let mut nested = full.clone();
        nested["room_id"] = json!({"paired_windows":true});
        assert_eq!(take_panel(&mut nested).ok(), Some(Panel::Paired));
        assert!(query(&nested).is_err());
        assert!(query(&full).is_err());
        assert_eq!(take_panel(&mut full).ok(), Some(Panel::Paired));
        assert_eq!(full, bare);
        assert!(query(&full).is_ok());
    }

    #[test]
    fn private_read_requires_every_grant_post_data_and_same_current_session() {
        use super::super::StatusCode;
        use Permission::{AdminManage, ConversationsRead, VoicesRead, VoicesReview};
        let actor = ActorContext {
            subject: "fixture".into(),
            permissions: vec![
                AdminManage as i32,
                ConversationsRead as i32,
                VoicesRead as i32,
                VoicesReview as i32,
            ],
            lease_epoch: 4,
            ..Default::default()
        };
        let mut req = json!({"view":"private_review","room_id":"fixture","revision":"rev","before":0,
                             "ambient_signals":true, "signal_windows":true,"paired_windows":true});
        let mut full = req.clone();
        for key in [
            "rate_replay",
            "quality_reasons",
            "channel_timing",
            "trial_voice",
        ] {
            full[key] = json!(true);
        }
        let mut turns = full.clone();
        turns["turn_signals"] = json!(true);
        let mut bounds = turns.clone();
        bounds["voice_bounds"] = json!(true);
        let mut bands = bounds.clone();
        bands["signal_bands"] = json!(true);
        let mut pair = bands.clone();
        pair["spanish_pair"] = json!(true);
        assert!(authorize_query(&actor, false, &pair).is_err());
        assert_eq!(take_panel(&mut pair).ok(), Some(Panel::SpanishPair));
        let mut literal = bands.clone();
        literal["literal_probe"] = json!(true);
        let mut capped = literal.clone();
        capped["cap_levels"] = json!(true);
        assert!(authorize_query(&actor, false, &capped).is_err());
        assert_eq!(take_panel(&mut capped).ok(), Some(Panel::CapLevels));
        assert!(authorize_query(&actor, false, &literal).is_err());
        assert_eq!(take_panel(&mut literal).ok(), Some(Panel::LiteralProbe));
        let mut acoustic = bands.clone();
        acoustic["acoustic_only"] = json!(true);
        let mut coverage = acoustic.clone();
        coverage["command_origin"] = json!(true);
        let mut phase = coverage.clone();
        phase["phase_contrast"] = json!(true);
        assert!(authorize_query(&actor, false, &phase).is_err());
        assert_eq!(take_panel(&mut phase).ok(), Some(Panel::PhaseContrast));
        let mut onset = coverage.clone();
        onset["onset_contrast"] = json!(true);
        assert!(authorize_query(&actor, false, &onset).is_err());
        assert_eq!(take_panel(&mut onset).ok(), Some(Panel::OnsetContrast));
        coverage["read_coverage"] = json!(true);
        assert!(authorize_query(&actor, false, &coverage).is_err());
        assert_eq!(take_panel(&mut coverage).ok(), Some(Panel::ReadCoverage));
        assert!(authorize_query(&actor, false, &acoustic).is_err());
        assert_eq!(take_panel(&mut acoustic).ok(), Some(Panel::AcousticOnly));
        assert!(authorize_query(&actor, false, &bands).is_err());
        assert_eq!(take_panel(&mut bands).ok(), Some(Panel::SignalBands));
        assert!(authorize_query(&actor, false, &bounds).is_err());
        assert_eq!(take_panel(&mut bounds).ok(), Some(Panel::VoiceBounds));
        assert!(authorize_query(&actor, false, &turns).is_err());
        assert_eq!(take_panel(&mut turns).ok(), Some(Panel::TurnSignals));
        assert!(authorize_query(&actor, false, &full).is_err());
        assert_eq!(take_panel(&mut full).ok(), Some(Panel::TrialVoice));
        assert_eq!(capped, literal);
        assert_eq!(literal, bands);
        assert_eq!(acoustic, bands);
        assert_eq!(bands, bounds);
        assert_eq!(bounds, turns);
        assert_eq!(turns, full);
        assert!(authorize_query(&actor, false, &req).is_err());
        assert_eq!(take_panel(&mut req).ok(), Some(Panel::Paired));
        // Identical base query, with the same permission and lease checks.
        assert_eq!(full, req);
        assert_eq!(pair, req);
        assert_eq!(coverage, req);
        assert_eq!(phase, req);
        assert_eq!(onset, req);
        // Without negotiation each extra key must fail on its own, even
        // with a complete grant and an otherwise admissible base query.
        assert_eq!(
            authorize_query(&actor, false, &req).ok(),
            Some(("fixture", "rev", 0))
        );
        for (name, value) in [
            ("read_coverage", json!(true)),
            ("phase_contrast", json!(true)),
            ("onset_contrast", json!(true)),
            ("second", json!("pending")),
            ("third", json!("done")),
        ] {
            let mut extra = req.clone();
            extra[name] = value;
            assert_eq!(
                authorize_query(&actor, false, &extra)
                    .err()
                    .map(|e| (e.0, e.1)),
                Some((INVALID.0, INVALID.1)),
                "{name}"
            );
        }
        for normalized in [&req, &capped, &pair, &coverage, &phase, &onset] {
            assert!(authorize_query(&actor, false, normalized).is_ok());
            assert_eq!(
                authorize_query(&actor, true, normalized).err().map(|e| e.0),
                Some(INVALID.0)
            );
            for i in 0..actor.permissions.len() {
                let mut limited = actor.clone();
                limited.permissions.remove(i);
                assert_eq!(
                    authorize_query(&limited, false, normalized)
                        .err()
                        .map(|e| e.0),
                    Some(StatusCode::FORBIDDEN)
                );
            }
        }
        let active = CommandReviewStatus {
            enabled: true,
            private_mode: true,
            revision: "rev".into(),
            ..Default::default()
        };
        assert!(confirm(&actor, &actor, "rev", &active).is_ok());
        for changed in [
            CommandReviewStatus {
                enabled: false,
                ..active.clone()
            },
            CommandReviewStatus {
                private_mode: false,
                ..active.clone()
            },
            CommandReviewStatus {
                persistence_failed: true,
                ..active.clone()
            },
            CommandReviewStatus {
                revision: "new".into(),
                ..active.clone()
            },
        ] {
            assert_eq!(
                confirm(&actor, &actor, "rev", &changed).err().map(|e| e.0),
                Some(StatusCode::FORBIDDEN)
            );
        }
        for changed in [
            ActorContext {
                subject: "other".into(),
                ..actor.clone()
            },
            ActorContext {
                lease_epoch: 5,
                ..actor.clone()
            },
            ActorContext {
                permissions: vec![],
                ..actor.clone()
            },
        ] {
            assert_eq!(
                confirm(&actor, &changed, "rev", &active).err().map(|e| e.0),
                Some(StatusCode::FORBIDDEN)
            );
        }
    }

    #[test]
    fn comparison_requires_one_closed_guess_per_available_text() {
        let first = json!({"named":false,"intent":"unknown","target":null,"percent":null});
        let second = json!({"named":true,"intent":"light_on","target":"hall","percent":null});
        let third = json!({"named":true,"intent":"brightness","target":"escritorio","percent":40});
        let row = json!({"room_id":"fixture","index":2,"kind":"conversation","at_ms":50_000,
            "duration_ms":1200,"session":1,"voice":null,"continues":false,"interrupted":false,"admitted":null,
            "text":"Prueba","alternative":"Nexa, prendé la luz del hall","check":"done","changed":true,
            "expires_at":100,"older":false,"evaluation":{"status":"done",
                "text":"Nexa, poné la luz del escritorio al 40 por ciento","changed":true,
                "possible_miss":true,"first":first,"second":second,"third":third}});
        let project = |r: &Value| page(json!({"rows":[r]}), "fixture", 0, 80);
        assert_eq!(project(&row).ok(), Some(json!({"rows":[row]})));
        let mut pair = row.clone();
        pair["evaluation"]["replay"] = json!({
            "primary_peak":0.0, "probe_peak":1.0, "primary_ms":80, "probe_ms":2000
        });
        assert_eq!(project(&pair).ok(), Some(json!({"rows":[pair]})));
        for (field, value) in [
            ("primary_peak", json!(1.1)),
            ("probe_peak", json!(-0.01)),
            ("primary_ms", json!(0)),
            ("probe_ms", json!(81)),
            ("probe_ms", json!(2080)),
            ("pcm", json!("data")),
            ("extra", json!("unauthorized")),
        ] {
            let mut invalid = pair.clone();
            invalid["evaluation"]["replay"][field] = value;
            assert!(project(&invalid).is_err());
        }
        pair["evaluation"]["status"] = json!("pending");
        pair["evaluation"]["text"] = Value::Null;
        pair["evaluation"]["third"] = Value::Null;
        pair["evaluation"]["changed"] = json!(false);
        pair["evaluation"]["possible_miss"] = json!(false);
        assert!(project(&pair).is_err());
        for target in [
            None,
            Some("hall"),
            Some("living"),
            Some("escritorio"),
            Some("cocina"),
            Some("other"),
        ] {
            for pct in [0, 40, 100] {
                let mut valid = row.clone();
                valid["evaluation"]["third"]["target"] = json!(target);
                valid["evaluation"]["third"]["percent"] = json!(pct);
                assert!(project(&valid).is_ok());
            }
        }
        for (key, value) in [
            ("first", Value::Null),
            ("second", Value::Null),
            ("third", Value::Null),
            ("text", json!("  ")),
            ("text", json!("á".repeat(2049))),
            ("text", Value::Null),
            ("text", json!("Prueba")),
            ("status", json!("pending")),
            ("status", json!("partial")),
            ("recording", json!("forbidden")),
            ("possible_miss", json!(1)),
        ] {
            let mut invalid = row.clone();
            invalid["evaluation"][key] = value;
            assert!(project(&invalid).is_err(), "{key}");
        }
        for (key, value) in [
            ("named", json!(false)), // The second reading alone cannot establish a possible miss.
            ("intent", json!("on")),
            ("intent", json!("room_on")),
            ("target", json!("light.fixture")),
            ("percent", json!(-1)),
            ("percent", json!(101)),
            ("percent", json!(0.5)),
            ("percent", Value::Null),
            ("text", json!("forbidden")),
            ("id", json!("fixture")),
        ] {
            let mut invalid = row.clone();
            invalid["evaluation"]["third"][key] = value;
            assert!(project(&invalid).is_err(), "{key}");
        }
        // Even null keys must be present. No hidden profile, audio or identifier fields.
        for (pointer, key) in [
            ("", "evaluation"),
            ("/evaluation", "text"),
            ("/evaluation", "first"),
            ("/evaluation", "second"),
            ("/evaluation", "third"),
            ("/evaluation/first", "target"),
            ("/evaluation/first", "percent"),
        ] {
            let mut invalid = row.clone();
            assert!(
                invalid
                    .pointer_mut(pointer)
                    .and_then(Value::as_object_mut)
                    .and_then(|map| map.remove(key))
                    .is_some()
            );
            assert!(project(&invalid).is_err(), "{key}");
        }
        let mut command = row;
        command["kind"] = json!("command");
        command["session"] = Value::Null;
        assert!(project(&command).is_err());
        command["evaluation"]["possible_miss"] = json!(false);
        assert!(project(&command).is_ok());
        for (kind, origins) in [
            ("command", &["direct", "secondary", "ambiguous", "cut"][..]),
            ("recovered", &["recovered"]),
            ("follow_up", &["follow_up"]),
            ("conversation", &["ambient"]),
        ] {
            let mut typed = command.clone();
            if kind == "conversation" {
                typed["session"] = json!(1);
            }
            typed["kind"] = json!(kind);
            for field in [
                "direct",
                "secondary",
                "ambiguous",
                "cut",
                "recovered",
                "follow_up",
                "ambient",
                "missing",
                "arbitrary",
            ] {
                typed["evaluation"]["origin"] = json!(field);
                let out = project(&typed);
                if origins.contains(&field) {
                    assert_eq!(out.ok(), Some(json!({"rows":[typed]})));
                } else {
                    assert!(out.is_err(), "{kind} {field}");
                }
            }
            for invalid in [Value::Null, json!(true), json!({"direct":true})] {
                typed["evaluation"]["origin"] = invalid;
                assert!(project(&typed).is_err());
            }
        }
        command["text"] = Value::Null;
        command["changed"] = json!(false);
        command["evaluation"]["first"] = Value::Null;
        assert!(project(&command).is_err());
        command["evaluation"]["changed"] = json!(false);
        assert!(project(&command).is_ok());
    }

    #[test]
    fn rehearsal_primary_status_is_private_closed_and_consistent_with_the_read() {
        let project = |r: &Value| page(json!({"rows":[r]}), "fixture", 0, 80);
        let mut row = json!({"room_id":"fixture","index":2,"kind":"command","at_ms":50_000,
            "duration_ms":1200,"session":null,"voice":null,"continues":false,"interrupted":false,"admitted":false,
            "text":null,"alternative":null,"check":"pending","changed":false,"expires_at":100,"older":false,
            "evaluation":{"origin":"direct","status":"pending","text":null,"changed":false,"possible_miss":false,
                "first":null,"second":null,"third":null}});
        assert_eq!(project(&row).ok(), Some(json!({"rows":[row]})));
        for value in [
            "pending",
            "timeout",
            "failed",
            "empty",
            "cancelled",
            "skipped",
        ] {
            row["evaluation"]["primary_status"] = json!(value);
            assert_eq!(project(&row).ok(), Some(json!({"rows":[row]})));
            for admitted in [Value::Null, json!(true)] {
                let mut wrong = row.clone();
                wrong["admitted"] = admitted;
                assert!(project(&wrong).is_err());
            }
        }
        for value in [
            Value::Null,
            json!(false),
            json!("ok"),
            json!("message"),
            json!({"error":"raw"}),
        ] {
            row["evaluation"]["primary_status"] = value;
            assert!(project(&row).is_err());
        }
        row["text"] = json!("prueba");
        row["evaluation"]["first"] =
            json!({"named":false,"intent":"unknown","target":null,"percent":null});
        row["evaluation"]["primary_status"] = json!("timeout");
        assert!(project(&row).is_err());
        row["evaluation"]["primary_status"] = json!("ok");
        assert_eq!(project(&row).ok(), Some(json!({"rows":[row]})));
        let mut raw = row.clone();
        raw["evaluation"]["error"] = json!("raw");
        assert!(project(&raw).is_err());
        row["kind"] = json!("conversation");
        row["admitted"] = Value::Null;
        row["session"] = json!(1);
        row["evaluation"]["origin"] = json!("ambient");
        assert!(project(&row).is_err());
    }

    #[test]
    fn private_failures_are_closed_strings_bound_to_the_failed_reading() {
        let project = |r: &Value| page(json!({"rows":[r]}), "fixture", 0, 80);
        let row = json!({"room_id":"fixture","index":2,"kind":"conversation","at_ms":50_000,
            "duration_ms":1200,"session":1,"voice":null,"continues":false,"interrupted":false,
            "admitted":null,"text":"Prueba","alternative":null,"check":"unavailable","changed":false,
            "expires_at":100,"older":false,"evaluation":{"origin":"ambient","status":"unavailable",
                "text":null,"changed":false,"possible_miss":false,
                "first":{"named":false,"intent":"unknown","target":null,"percent":null},
                "second":null,"third":null}});
        assert_eq!(project(&row).ok(), Some(json!({"rows":[row]})));
        for key in ["second_failure", "third_failure"] {
            let mut bad = row.clone();
            for invalid in [
                Value::Null,
                json!(false),
                json!(1),
                json!("missing"),
                json!("unknown"),
                json!("RPC detail"),
                json!(["timeout"]),
                json!({"busy":null}),
            ] {
                bad["evaluation"][key] = invalid;
                assert!(project(&bad).is_err());
            }
            for reason in [
                "empty",
                "quality",
                "busy",
                "timeout",
                "interrupted",
                "operation",
                "storage",
            ] {
                let mut valid = row.clone();
                valid["evaluation"][key] = json!(reason);
                assert_eq!(project(&valid).ok(), Some(json!({"rows":[valid]})));
                let mut replay = valid.clone();
                replay["evaluation"]["replay"] = json!({
                    "primary_peak":0.4,"probe_peak":0.9,"primary_ms":80,"probe_ms":240
                });
                assert_eq!(
                    project(&replay).is_ok(),
                    key == "second_failure" || matches!(reason, "empty" | "quality" | "storage")
                );
                for status in ["pending", "done"] {
                    let mut invalid = valid.clone();
                    let second = key == "second_failure";
                    if second {
                        invalid["check"] = json!(status);
                    } else {
                        invalid["evaluation"]["status"] = json!(status);
                    }
                    if status == "done" {
                        if second {
                            invalid["alternative"] = json!("Texto");
                            invalid["evaluation"]["second"] = row["evaluation"]["first"].clone();
                        } else {
                            invalid["evaluation"]["text"] = json!("Texto");
                            invalid["evaluation"]["third"] = row["evaluation"]["first"].clone();
                        }
                    }
                    assert!(project(&invalid).is_err());
                }
            }
        }
    }

    #[test]
    fn strict_single_room_review_has_no_identifier_vector_audio_or_expired_text() {
        let req = json!({"view":"private_review","room_id":"fixture","revision":"rev","before":0});
        assert!(query(&req).is_ok());
        for (key, value) in [
            ("before", json!(SAFE_INTEGER + 1)),
            ("revision", json!("x".repeat(65))),
        ] {
            let mut invalid = req.clone();
            invalid[key] = value;
            assert!(query(&invalid).is_err());
        }
        let mut extra = req;
        extra["text"] = json!("search");
        assert!(query(&extra).is_err());
        let row = json!({"room_id":"fixture","index":2,"kind":"conversation","at_ms":50_000,
            "duration_ms":1200,"session":1,"voice":1,"continues":false,"interrupted":false,"admitted":null,
            "text":"fixture","alternative":null,"check":"pending","changed":false,"expires_at":100,"older":false,
            "evaluation":{"status":"pending","text":null,"changed":false,"possible_miss":false,
                "first":{"named":false,"intent":"unknown","target":null,"percent":null},
                "second":null,"third":null}});
        let doc = json!({"rows":[row]});
        assert!(page(doc.clone(), "fixture", 0, 80).is_ok());
        assert!(page(doc.clone(), "fixture", 0, 86_450).is_err());
        let mut batch: Vec<_> = (1..=25)
            .rev()
            .map(|i| {
                let mut r = row.clone();
                r["index"] = json!(i);
                r
            })
            .collect();
        assert!(page(json!({"rows":batch}), "fixture", 0, 80).is_err());
        batch.pop();
        assert!(page(json!({"rows":batch}), "fixture", 26, 80).is_ok());
        batch.swap(0, 1);
        assert!(page(json!({"rows":batch}), "fixture", 0, 80).is_err());
        assert!(page(doc.clone(), "fixture", 0, 100).is_err());
        assert!(page(doc.clone(), "fixture", 2, 80).is_err());
        assert!(page(doc.clone(), "other", 0, 80).is_err());
        for (field, value) in [
            ("audio", json!("bytes")),
            ("id", json!(42)),
            ("profile", json!("name")),
            ("embedding", json!([0.0, 0.1])),
            ("voice", json!(11)),
            ("session", json!(3)),
            ("expires_at", json!(90_000_000)),
            ("kind", json!("command")),
            ("check", json!("done")),
            ("changed", json!(true)),
            ("text", json!(" ")),
            ("text", json!(" \u{feff}")),
        ] {
            let mut invalid = doc.clone();
            invalid["rows"][0][field] = value;
            assert!(page(invalid, "fixture", 0, 80).is_err(), "{field}");
        }
    }
}
