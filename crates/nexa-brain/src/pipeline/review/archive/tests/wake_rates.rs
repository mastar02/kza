//! RW2. No text, permission or possible-miss label can come from these peaks.

mod literal_probe;
mod spanish_pair;

use super::*;
use nexa_proto::v1::{WakeRates, WakeReplay};

fn fixture() -> WakeRates {
    WakeRates {
        recipe: "oww-tempo-v1".into(),
        peak_11: Some(0.0),
        frame_11: 38, // floor((25 + 10) * 11 / 10)
        peak_12: Some(1.0),
        frame_12: 42,
    }
}

fn answer() -> TranscribeResponse {
    TranscribeResponse {
        model_id: comparison::MODEL.to_owned(),
        wake_replay: Some(WakeReplay {
            recipe: "oww-p12-v1".into(),
            primary_peak: Some(0.1),
            probe_peak: Some(0.9),
            primary_frame: 1,
            probe_frame: 35,
            trial_voice: None,
            spanish_pair: None,
            literal_probe: None,
            rates: Some(fixture()),
        }),
        ..response("una prueba")
    }
}

#[allow(clippy::unwrap_used)]
pub(super) fn literal_answer(samples: u32) -> TranscribeResponse {
    let mut result = answer();
    let r = result.wake_replay.as_mut().unwrap();
    r.probe_frame = 1;
    let rates = r.rates.as_mut().unwrap();
    rates.frame_11 = 1;
    rates.frame_12 = 1;
    r.literal_probe = Some(nexa_proto::v1::LiteralProbe {
        recipe: "char-es-wn9-v1".into(),
        samples: Some(samples),
        label: Some(4),
        band: Some(3),
    });
    result
}

#[allow(clippy::unwrap_used)]
fn review() -> (Archive, u64) {
    let mut a = Archive::new().unwrap();
    let u = clip(1, 12_000, K::Command);
    assert!(a.insert(0, 1_000, &u, 14_000, None));
    let (id, r) = a.next("es").unwrap();
    assert!(!r.include_wake_rates);
    a.finish(id, Err(Failure::Operation));
    let (other, request) = a.comparison(20_000).unwrap();
    assert_eq!(id, other);
    assert_eq!(request.mode(), SttMode::Review);
    assert!(request.include_wake_rates);
    (a, id)
}

#[allow(clippy::unwrap_used)]
fn row_with(answer: &TranscribeResponse) -> Value {
    let (mut a, id) = review();
    a.finish_comparison(id, Ok(answer));
    let mut page = a.page(0, "living", 0, 15_000).unwrap();
    Archive::preview(&mut page, "living").unwrap();
    let row = page["rows"][0].clone();
    assert!(row["admitted"].is_null());
    assert_eq!(row["evaluation"]["possible_miss"], false);
    assert!(row.get("rate_replay").is_none());
    assert!(!row.to_string().contains("oww-"));
    row
}

#[test]
fn typed_peaks_survive_bad_text_without_reviving_a_command() {
    let mut r = answer();
    r.no_speech_prob = 0.99;
    let row = row_with(&r);
    let e = &row["evaluation"];
    assert_eq!(e["third_failure"], "quality");
    assert!(e["third"].is_null() && e["text"].is_null());
    assert_eq!(
        e["rate_replay"],
        json!({"peak_11":0.0,"frame_11":38,"peak_12":1.0,"frame_12":42})
    );
    assert_eq!(e["replay"]["probe_ms"], 2800);
}

#[test]
#[allow(clippy::unwrap_used)]
fn partial_unknown_nonfinite_and_late_peaks_preserve_the_base_and_text() {
    for i in 0..12 {
        let mut r = answer();
        let base = r.wake_replay.as_mut().unwrap();
        let rates = base.rates.as_mut().unwrap();
        match i {
            0 => rates.recipe.push('x'),
            1 => rates.peak_11 = None,
            2 => rates.peak_12 = None,
            3 => rates.peak_11 = Some(-0.001),
            4 => rates.peak_12 = Some(f32::NAN),
            5 => rates.peak_11 = Some(f32::INFINITY),
            6 => rates.peak_12 = Some(1.00001),
            7 => rates.frame_11 = 0,
            8 => rates.frame_11 = 39,
            9 => rates.frame_12 = 0,
            10 => rates.frame_12 = 43,
            _ => base.rates = None,
        }
        let row = row_with(&r);
        let e = &row["evaluation"];
        assert!(e.get("rate_replay").is_none());
        assert_eq!(e["replay"]["primary_ms"], 80);
        assert_eq!(e["text"], "una prueba");
    }
}

#[test]
#[allow(clippy::unwrap_used)]
fn wrong_model_or_invalid_base_cannot_supply_optional_peaks() {
    for i in 0..3 {
        let mut r = answer();
        match i {
            0 => r.model_id.push('x'),
            1 => r.wake_replay.as_mut().unwrap().recipe.push('x'),
            _ => r.wake_replay.as_mut().unwrap().primary_frame = 36,
        }
        let row = row_with(&r);
        let e = &row["evaluation"];
        assert!(e.get("rate_replay").is_none());
        assert!(e["replay"].is_null());
        assert_eq!(e["text"].is_null(), i == 0);
    }
}

#[test]
#[allow(clippy::unwrap_used)]
fn retired_rows_drop_both_results_even_on_late_delivery() {
    for finish_first in [true, false] {
        let (mut a, id) = review();
        if finish_first {
            a.finish_comparison(id, Ok(&answer()));
        }
        a.forget("clip-1");
        a.finish_comparison(id, Ok(&answer()));
        let page = a.page(0, "living", 0, 15_000).unwrap();
        assert_eq!(page["rows"], json!([]));
    }
}
