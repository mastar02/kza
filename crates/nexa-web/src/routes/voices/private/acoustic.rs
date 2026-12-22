//! AC9 has its own wire type. A full review must never become an acoustic
//! response by dropping the fields the caller did not ask to receive.
use super::{BAD_UPSTREAM, PageCursor, Panel, Result, Value, json};

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Trial<'a> {
    trial_state: &'a str,
    trial_signal: &'a str,
    trial_margin: &'a str,
}

impl Trial<'_> {
    fn has_levels(&self) -> bool {
        matches!(
            self.trial_signal,
            "levels" | "quiet" | "brief" | "sustained"
        )
    }

    fn present(&self) -> bool {
        self.trial_state != "absent"
    }

    fn valid(&self) -> bool {
        match self.trial_state {
            "absent" | "pending" => self.trial_signal == "none" && self.trial_margin == "unknown",
            // The text can fail independently of the acoustic observations.
            "done" | "unavailable" => {
                if self.has_levels() {
                    matches!(
                        self.trial_margin,
                        "rail" | "below_two" | "below_four" | "four"
                    )
                } else {
                    matches!(self.trial_signal, "none" | "detector")
                        && self.trial_margin == "unknown"
                }
            }
            _ => false,
        }
    }
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct ReadCoverage<'a> {
    second: &'a str,
    third: &'a str,
}

// Both panels order cells as neutral, other neutral, peak and HP100.
// Phase needs both edges of the same inner region. Onset only needs the first.
type PhaseContrast<'a> = [Option<[&'a str; 2]>; 4];
type OnsetContrast<'a> = [Option<&'a str>; 4];

fn inner_floor(label: &str) -> Option<bool> {
    match label {
        "both_floor" | "inner_floor" => Some(true),
        "outer_floor" | "below" | "under_two" | "under_four" | "under_eight" | "eight_up" => {
            Some(false)
        }
        _ => None,
    }
}

fn phase_pair_valid([before, after]: [&str; 2]) -> bool {
    // Both edges compare against the same inner RMS.
    matches!((inner_floor(before), inner_floor(after)), (Some(left), Some(right)) if left == right)
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Row<'a> {
    #[serde(skip_serializing)]
    room_id: &'a str,
    index: u64,
    older: bool,
    #[serde(skip_serializing)]
    at_ms: u64,
    expires_at: u64,
    kind: &'a str,
    channel_contrast: &'a str,
    rounding_contrast: &'a str,
    #[serde(borrow)]
    trial_coverage: [Trial<'a>; 4],
    pair_available: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    command_origin: Option<&'a str>,
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    read_coverage: Option<ReadCoverage<'a>>,
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    phase_contrast: Option<PhaseContrast<'a>>,
    #[serde(borrow, skip_serializing_if = "Option::is_none")]
    onset_contrast: Option<OnsetContrast<'a>>,
}

impl Row<'_> {
    // Serde allows positional structs and maps explicit null to None.
    // Require an object on every negotiated row and omission on older wires.
    fn coverage_valid(&self, raw: &Value, panel: Panel) -> bool {
        match (panel, raw.get("read_coverage"), &self.read_coverage) {
            (Panel::ReadCoverage, Some(Value::Object(_)), Some(read)) => [read.second, read.third]
                .into_iter()
                .all(|state| matches!(state, "pending" | "done" | "unavailable")),
            (
                Panel::AcousticOnly
                | Panel::CommandOrigin
                | Panel::PhaseContrast
                | Panel::OnsetContrast,
                None,
                None,
            ) => true,
            _ => false,
        }
    }

    fn contrasts_valid(&self, raw: &Value, panel: Panel) -> bool {
        // Only the active field may appear. Its array cannot be null,
        // though a cell can be absent when a measurement is unavailable.
        if raw.get("phase_contrast").is_some() != (panel == Panel::PhaseContrast)
            || raw.get("onset_contrast").is_some() != (panel == Panel::OnsetContrast)
            || self.phase_contrast.is_some() != (panel == Panel::PhaseContrast)
            || self.onset_contrast.is_some() != (panel == Panel::OnsetContrast)
        {
            return false;
        }
        match panel {
            Panel::PhaseContrast => self
                .phase_contrast
                .as_ref()
                .is_some_and(|cells| self.anchored(cells, phase_pair_valid)),
            Panel::OnsetContrast => self
                .onset_contrast
                .as_ref()
                .is_some_and(|cells| self.anchored(cells, |label| inner_floor(label).is_some())),
            _ => true,
        }
    }

    fn anchored<T: Copy>(&self, cells: &[Option<T>; 4], valid: fn(T) -> bool) -> bool {
        // A signal can lack a measurement. A measurement always needs its
        // own signal and the sustained neutral reference.
        if cells[0].is_none() {
            return cells.iter().all(Option::is_none);
        }
        self.trial_coverage[0].trial_signal == "sustained"
            && cells.iter().zip(&self.trial_coverage).all(|(cell, trial)| {
                cell.is_none_or(|labels| {
                    matches!(trial.trial_signal, "quiet" | "brief" | "sustained") && valid(labels)
                })
            })
    }

    // Origin is a stored delivery class. Neither trial availability nor
    // failure to obtain a pair can recover the original prefix decision.
    fn origin_valid(&self, negotiated: bool) -> bool {
        if !negotiated {
            return self.command_origin.is_none();
        }
        match (self.kind, self.command_origin) {
            ("command", Some("direct" | "ambiguous")) => true,
            ("command", Some("cut" | "secondary")) => {
                !self.pair_available && !self.trial_coverage[1].present()
            }
            ("command", _) => false,
            (_, origin) => origin == Some("not_command"),
        }
    }

    fn valid(&self) -> bool {
        // The S16 bound may withhold the observed sign, never reverse it
        // or break a tie. Neither indicator depends on trial availability.
        let channels = match (self.channel_contrast, self.rounding_contrast) {
            ("missing", "missing") => false,
            ("unclassified", "unclassified")
            | ("zero", "zero")
            | ("live", "live")
            | ("other", "other")
            | ("live" | "other" | "equal", "clipped" | "indeterminate") => true,
            _ => return false,
        };
        let [live, other, peak, hp100] = &self.trial_coverage;
        let series = live.present();
        let source_matches = if self.kind == "incomplete" {
            series && !channels
        } else {
            !series || channels
        };
        source_matches
            && self.trial_coverage.iter().all(Trial::valid)
            && peak.present() == series
            && hp100.present() == series
            && (!other.present() || (series && self.kind == "command" && channels))
            // Even two level observations do not guarantee a completed pair.
            && (!self.pair_available || (live.has_levels() && other.has_levels()))
    }
}

pub(super) fn page(raw: &Value, mut cursor: PageCursor<'_>, panel: Panel) -> Result<Value> {
    let with_origin = panel.supports_origin();
    let rows: Vec<Row<'_>> = serde::Deserialize::deserialize(raw).map_err(|_| BAD_UPSTREAM)?;
    for (i, row) in rows.iter().enumerate() {
        // Serde also accepts positional structs. Require named objects at every depth.
        if !raw[i].is_object()
            // An explicit null on an older contract is not an omitted field.
            || raw[i].get("command_origin").is_some() != with_origin
            || !row.origin_valid(with_origin)
            || !row.coverage_valid(&raw[i], panel)
            || !row.contrasts_valid(&raw[i], panel)
            || !raw[i]["trial_coverage"]
                .as_array()
                .is_some_and(|trials| trials.iter().all(Value::is_object))
            || !cursor.accept(
                row.room_id,
                row.index,
                row.kind,
                row.at_ms,
                row.expires_at,
                row.older,
            )
            || !row.valid()
        {
            return Err(BAD_UPSTREAM);
        }
    }
    Ok(json!({"rows": rows}))
}

#[cfg(test)]
mod tests;
