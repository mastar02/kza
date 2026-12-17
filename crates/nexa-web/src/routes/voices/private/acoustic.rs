//! AC9 has its own wire type. A full review must never become an acoustic
//! response by dropping the fields the caller did not ask to receive.
use super::{BAD_UPSTREAM, PageCursor, Result, Value, json};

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
}

impl Row<'_> {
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

pub(super) fn page(raw: &Value, mut cursor: PageCursor<'_>) -> Result<Value> {
    let rows: Vec<Row<'_>> = serde::Deserialize::deserialize(raw).map_err(|_| BAD_UPSTREAM)?;
    for (i, row) in rows.iter().enumerate() {
        // Serde also accepts positional structs. Require named objects at both depths.
        if !raw[i].is_object()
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
