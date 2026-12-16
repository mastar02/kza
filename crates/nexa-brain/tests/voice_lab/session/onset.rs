//! LP5-B only. Bind a complete grid before creating any simulated household.

use super::{Clip, Deserialize, HashSet, Result, Slot, Value, parse, v1};

const PAIRS: usize = 37;
const FRAME: usize = 1_280;
const INVALID: &str = "invalid synthetic onset session";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    method: String,
    index: usize,
    origin: String,
    pulse: usize,
    run: usize,
    pcm: String,
}

#[derive(Deserialize)]
struct Recording {
    start: usize,
    end: usize,
    paired_source: Source,
}

fn origin(id: &str, bank: &str) -> bool {
    let mut parts = id.split('-');
    let (Some(split), Some(voice), Some(phrase), Some(profile), None) = (
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
        parts.next(),
    ) else {
        return false;
    };
    let limit = if bank == "guard" { "048" } else { "035" };
    split == bank
        && (matches!(voice, "0" | "1") || (bank == "guard" && voice == "2"))
        && phrase.len() == 3
        && phrase.bytes().all(|b| b.is_ascii_digit())
        && phrase < limit
        && matches!(profile, "0" | "1" | "2" | "3")
}

fn clip(item: Option<(&str, Clip)>, index: usize, ordinal: usize) -> Result<(Slot, Source)> {
    let (line, row) = item.ok_or(INVALID)?;
    let [read] = row.reads.as_slice() else {
        return Err(INVALID.into());
    };
    // Deserialize directly from the same line as parse() to retain duplicate
    // field detection. A Value alone would silently keep the last occurrence.
    let Recording {
        start,
        end,
        paired_source: source,
    } = serde_json::from_str(line).map_err(|_| INVALID)?;
    let object: Value = serde_json::from_str(line).map_err(|_| INVALID)?;
    // Clip + Recording require every field except the legacy optional cut.
    // Require that flag explicitly, closed objects and no positional arrays.
    if object.as_object().is_none_or(|o| o.len() != 15)
        || !object["leading_speech_cut"].is_boolean()
        || !object["command_tail"].is_string()
        || !object["paired_source"].is_object()
        || object["reads"][0].as_object().is_none_or(|o| o.len() != 4)
    {
        return Err(INVALID.into());
    }

    let bank = if index < 18 { "guard" } else { "holdout" };
    if row.id != format!("{bank}-94-{index:03}")
        || row.clip != ordinal
        || row.kind != 1
        || !row.solo
        || !row.shadow.is_empty()
        || row.score < 0.40
        || read.compression_ratio < 0.0
        || !(0.0..=1.0).contains(&read.no_speech_prob)
        || end.checked_sub(start) != Some(row.samples)
        || !start.is_multiple_of(FRAME)
        || !end.is_multiple_of(FRAME)
        || source.method != "onset"
        || source.index != index
        || !origin(&source.origin, bank)
        || !(1..=6).contains(&source.run)
        || source.pulse == 0
        || source.pcm.len() != 64
        || !source
            .pcm
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(INVALID.into());
    }
    Ok((
        Slot {
            row,
            start_ms: u64::try_from(start / 16)?,
            end_ms: u64::try_from(end / 16)?,
        },
        source,
    ))
}

pub(super) fn sessions(raw: &str) -> Result<Vec<Vec<Slot>>> {
    if raw.lines().count() != 2 * PAIRS {
        return Err(INVALID.into());
    }
    let mut rows = raw.lines().zip(parse(raw)?);
    let mut groups = Vec::with_capacity(PAIRS);
    let mut runs = HashSet::new();
    let mut pulses = HashSet::new();
    let mut treatment = None;
    for index in 0..PAIRS {
        let (first, a) = clip(rows.next(), index, 0)?;
        let (second, b) = clip(rows.next(), index, 1)?;
        let tails =
            [first.row.command_tail, second.row.command_tail].map(v1::CommandTailState::from);
        if treatment.is_some_and(|prior| prior != tails)
            || second.start_ms < first.end_ms
            || a.origin != b.origin
            || a.pulse != b.pulse
            || a.run != b.run
            || a.pcm == b.pcm
            || u64::try_from(a.pulse)? >= second.end_ms / 80
            || !runs.insert((a.origin, a.run))
            || !pulses.insert((b.origin, b.pulse))
        {
            return Err(INVALID.into());
        }
        treatment = Some(tails);
        groups.push(vec![first, second]);
    }
    Ok(groups)
}
