//! FT57-S. Independent comparison against the pinned synthetic Python timeline.
//! Pipe the output of causal_stream.py to this ignored test with --nocapture.
//! No microphone, capture permission, model or action path is involved.
#![cfg(feature = "voice-lab")]

use std::fmt::Write;
use std::io::{self, Read};

use nexa_audiod::lab_intervals::{Interval, Intervals, PRESETS};
use ring::digest::{SHA256, digest};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Batch {
    bank: String,
    inventory: String,
    expected: String,
    scores: Vec<Option<Vec<u32>>>,
}

type Mark = (usize, usize, bool, usize);
type Timeline = Vec<Vec<Mark>>;

fn mark(value: Interval) -> Mark {
    (value.start, value.stop, value.closed, value.observed)
}

fn trace(scores: &[u32]) -> Result<Timeline, &'static str> {
    if scores.is_empty() || scores.len() > 512 {
        return Err("invalid frame count");
    }
    let mut out = Vec::new();
    for (lead, silence, keep) in PRESETS {
        let mut state = Intervals::new(lead, silence, keep).map_err(|_| "policy")?;
        let mut segments = Vec::new();
        for (index, &bits) in scores.iter().enumerate() {
            let maybe = state
                .push(f32::from_bits(bits))
                .map_err(|_| "invalid score")?;
            if let Some(value) = maybe {
                if value.observed != index + 1 {
                    return Err("delayed or premature decision");
                }
                segments.push(mark(value));
            }
        }
        if let Some(value) = state.finish() {
            if value.closed || value.observed != scores.len() {
                return Err("spurious EOF closure");
            }
            segments.push(mark(value));
        }
        out.push(segments);
    }
    Ok(out)
}

fn receipt(batch: &Batch) -> Result<(usize, usize), &'static str> {
    let key = |s: &str| {
        s.len() == 64
            && s.bytes()
                .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    };
    if !key(&batch.inventory) || !key(&batch.expected) {
        return Err("invalid digest");
    }
    let expected = match batch.bank.as_str() {
        "vd54" => (240, 236),
        "ba1" => (1204, 1204),
        _ => return Err("unknown population"),
    };
    let count = batch.scores.iter().flatten().count();
    if (batch.scores.len(), count) != expected {
        return Err("invalid population");
    }
    let rows = batch
        .scores
        .iter()
        .map(|row| row.as_deref().map(trace).transpose())
        .collect::<Result<Vec<_>, _>>()?;
    let mut payload = serde_json::to_vec(&(&batch.bank, &batch.inventory, PRESETS, &rows))
        .map_err(|_| "encoding")?;
    payload.push(b'\n');
    let mut pin = String::with_capacity(64);
    for b in digest(&SHA256, &payload).as_ref() {
        write!(&mut pin, "{b:02x}").map_err(|_| "hex")?;
    }
    if pin != batch.expected {
        return Err("interval mismatch");
    }
    Ok((count, rows.iter().flatten().flatten().map(Vec::len).sum()))
}

#[test]
#[ignore = "pipe a verified synthetic FT57-S schedule on stdin"]
fn synthetic_intervals() -> Result<(), &'static str> {
    const LIMIT: u64 = 8 * 1024 * 1024;
    let mut data = Vec::new();
    io::stdin()
        .lock()
        .take(LIMIT + 1)
        .read_to_end(&mut data)
        .map_err(|_| "read")?;
    if data.len() as u64 > LIMIT {
        return Err("oversized input");
    }
    let batch: Batch = serde_json::from_slice(&data).map_err(|_| "invalid input")?;
    let (waves, intervals) = receipt(&batch)?;
    println!(
        "FT57S {} {waves} {intervals} {} {}",
        batch.bank, batch.inventory, batch.expected
    );
    Ok(())
}

#[test]
fn every_trace_uses_the_decision_clock_and_fails_as_a_unit() -> Result<(), &'static str> {
    let mut scores = vec![0.5f32.to_bits(); 2];
    scores.extend([0; 14]);
    let rows = trace(&scores)?;
    assert_eq!(rows[0], vec![(0, 4, true, 8)]);
    assert_eq!(rows[5], vec![(0, 6, true, 16)]);
    assert_eq!(rows[7], vec![(0, 16, false, 16)]);
    scores.push(f32::NAN.to_bits());
    assert!(trace(&scores).is_err());
    assert!(trace(&[]).is_err());
    assert!(trace(&[0; 513]).is_err());
    Ok(())
}

#[test]
fn no_evidence_from_a_different_population_or_digest() {
    let mut batch = Batch {
        bank: "vd54".into(),
        inventory: "a".repeat(64),
        expected: "0".repeat(64),
        scores: vec![Some(vec![0; 5]); 240],
    };
    assert_eq!(receipt(&batch), Err("invalid population"));
    batch.scores[..4].fill(None);
    assert_eq!(receipt(&batch), Err("interval mismatch"));
    // Same fixed vector as test_python_and_rust_share_the_decision_digest.
    let mut votes = vec![0, 0.5_f32.to_bits(), 1.0_f32.to_bits()];
    votes.extend([0; 14]);
    batch.scores[4..].fill(Some(votes));
    batch.expected = "267d0b4eef2a33941fce9213a6bdaa1d1694a6787bf994679faa217abfdfcfef".into();
    assert_eq!(receipt(&batch), Ok((236, 1888)));
    batch.scores.swap(0, 4);
    assert_eq!(receipt(&batch), Err("interval mismatch"));
    batch.scores.swap(0, 4);
    batch.inventory = "b".repeat(64);
    assert_eq!(receipt(&batch), Err("interval mismatch"));
    batch.scores[60] = Some(vec![2.0f32.to_bits()]);
    assert_eq!(receipt(&batch), Err("invalid score"));
    batch.bank = "unknown".into();
    assert_eq!(receipt(&batch), Err("unknown population"));
}
