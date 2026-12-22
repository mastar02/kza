//! RC1. Reject unrequested, out-of-context and malformed indicators before projection.
use super::{Panel, Value, json, page_for_panel, query, take_panel};
use crate::routes::voices::filter_capture_query;

const CAPABILITIES: [&str; 13] = [
    "ambient_signals",
    "signal_windows",
    "paired_windows",
    "rate_replay",
    "quality_reasons",
    "channel_timing",
    "trial_voice",
    "turn_signals",
    "voice_bounds",
    "signal_bands",
    "acoustic_only",
    "command_origin",
    "read_coverage",
];
// Readers of the full page. Acoustic panels have disjoint response schemas.
pub(super) const PANELS: [Panel; 11] = [
    Panel::Legacy,
    Panel::Ambient,
    Panel::Windows,
    Panel::Paired,
    Panel::Rates,
    Panel::Quality,
    Panel::Timing,
    Panel::TrialVoice,
    Panel::TurnSignals,
    Panel::VoiceBounds,
    Panel::SignalBands,
];
const VIEWS: [&str; 4] = ["neutral", "peak", "hp100", "other_neutral"];

#[test]
fn quality_is_explicit_and_only_the_authorized_extension_reaches_brain() {
    let bare = json!({"view":"private_review","room_id":"fixture","revision":"rev","before":0});
    let negotiated: Vec<_> = PANELS
        .into_iter()
        .chain([
            Panel::AcousticOnly,
            Panel::CommandOrigin,
            Panel::ReadCoverage,
        ])
        .collect();
    for mask in 0u32..(1 << CAPABILITIES.len()) {
        let mut body = bare.clone();
        for (i, key) in CAPABILITIES.iter().enumerate() {
            if (mask >> i) & 1 != 0 {
                body[*key] = json!(true);
            }
        }
        // The literal branch has exactly one admissible prefix. Exercise it
        // against all subsets, including all incompatible acoustic options.
        let mut spanish = body.clone();
        spanish["spanish_pair"] = json!(true);
        for key in ["literal_probe", "cap_levels"] {
            let mut mixed = spanish.clone();
            mixed[key] = json!(true);
            assert!(take_panel(&mut mixed).is_err());
        }
        let mut literal = body.clone();
        literal["literal_probe"] = json!(true);
        let mut gap = body.clone();
        gap["cap_levels"] = json!(true);
        assert!(take_panel(&mut gap).is_err());
        let mut capped = literal.clone();
        capped["cap_levels"] = json!(true);
        if mask == (1 << 10) - 1 {
            for bad in [
                Value::Null,
                json!(false),
                json!(1),
                json!("true"),
                json!({}),
                json!([true]),
            ] {
                let mut invalid = spanish.clone();
                invalid["spanish_pair"] = bad.clone();
                assert!(take_panel(&mut invalid).is_err());
                let mut invalid = literal.clone();
                invalid["literal_probe"] = bad.clone();
                assert!(take_panel(&mut invalid).is_err());
                for key in ["literal_probe", "cap_levels"] {
                    let mut invalid = capped.clone();
                    invalid[key] = bad.clone();
                    assert!(take_panel(&mut invalid).is_err());
                }
            }
            assert_eq!(take_panel(&mut literal).ok(), Some(Panel::LiteralProbe));
            assert_eq!(literal, bare);
            assert!(query(&literal).is_ok());
            let mut expected = bare.clone();
            for key in &CAPABILITIES[4..10] {
                expected[*key] = json!(true);
            }
            assert_eq!(take_panel(&mut spanish).ok(), Some(Panel::SpanishPair));
            assert_eq!(spanish, bare);
            let mut closed = expected.clone();
            closed["spanish_pair"] = json!(true);
            assert_eq!(Panel::SpanishPair.rpc(&spanish), closed.to_string());
            expected["literal_probe"] = json!(true);
            assert_eq!(Panel::LiteralProbe.rpc(&literal), expected.to_string());
            assert_eq!(take_panel(&mut capped).ok(), Some(Panel::CapLevels));
            assert_eq!(capped, bare);
            expected["cap_levels"] = json!(true);
            assert_eq!(Panel::CapLevels.rpc(&capped), expected.to_string());
        } else {
            assert!(take_panel(&mut spanish).is_err());
            assert!(take_panel(&mut literal).is_err());
            assert!(take_panel(&mut capped).is_err());
        }
        let Ok(panel) = take_panel(&mut body) else {
            assert!(!(mask + 1).is_power_of_two());
            continue;
        };
        assert!((mask + 1).is_power_of_two());
        assert_eq!(panel, negotiated[mask.count_ones() as usize]);
        assert_eq!(body, bare);
        assert!(query(&body).is_ok());
        let mut expected = bare.clone();
        for (i, key) in CAPABILITIES.iter().enumerate().skip(4) {
            if (mask >> i) & 1 != 0 {
                expected[*key] = json!(true);
            }
        }
        assert_eq!(panel.rpc(&body), expected.to_string());
    }
    let mut complete = bare.clone();
    for k in CAPABILITIES {
        complete[k] = json!(true);
    }
    for value in [
        Value::Null,
        json!(0),
        json!(1),
        json!(false),
        json!("true"),
        json!({}),
        json!([true]),
    ] {
        for key in CAPABILITIES {
            let mut bad = complete.clone();
            bad[key] = value.clone();
            assert!(take_panel(&mut bad).is_err());
        }
    }
    // Private queries accept only scalar fields. An object in room_id
    // tests the type check, not detection of a private key at depth.
    for panel in [
        Panel::ReadCoverage,
        Panel::CommandOrigin,
        Panel::AcousticOnly,
        Panel::SignalBands,
    ] {
        if panel == Panel::CommandOrigin
            && let Some(fields) = complete.as_object_mut()
        {
            fields.remove("read_coverage");
        }
        if panel == Panel::AcousticOnly
            && let Some(fields) = complete.as_object_mut()
        {
            fields.remove("command_origin");
        }
        if panel == Panel::SignalBands
            && let Some(fields) = complete.as_object_mut()
        {
            fields.remove("acoustic_only");
        }
        let mut malformed = complete.clone();
        malformed["room_id"] = json!({"fixture":true});
        assert_eq!(take_panel(&mut malformed).ok(), Some(panel));
        assert!(query(&malformed).is_err());
        let mut unrecognized = complete.clone();
        unrecognized["bands"] = json!([100, 0, 0, 0]);
        assert_eq!(take_panel(&mut unrecognized).ok(), Some(panel));
        assert!(query(&unrecognized).is_err());
    }
    let mut positional = vec![
        json!("private_review"),
        json!("fixture"),
        json!("rev"),
        json!(0),
    ];
    positional.extend(CAPABILITIES.map(|_| Value::Bool(true)));
    assert!(take_panel(&mut Value::Array(positional)).is_err());
    let mut unknown = bare;
    unknown["second_quality"] = json!(1);
    assert!(take_panel(&mut unknown).is_ok());
    assert!(query(&unknown).is_err());
}

#[test]
fn phase_requires_exactly_the_origin_chain_and_forwards_only_brain_extensions() {
    contrast_negotiation("phase_contrast", Panel::PhaseContrast, "onset_contrast");
}

#[test]
fn onset_requires_exactly_the_origin_chain_and_forwards_only_brain_extensions() {
    contrast_negotiation("onset_contrast", Panel::OnsetContrast, "phase_contrast");
}

fn contrast_negotiation(key: &str, panel: Panel, sibling: &str) {
    let bare = json!({"view":"private_review","room_id":"fixture","revision":"rev","before":0});
    let origin = &CAPABILITIES[..12];
    for mask in 0u32..(1 << CAPABILITIES.len()) {
        let mut body = bare.clone();
        body[key] = json!(true);
        for (i, key) in CAPABILITIES.iter().enumerate() {
            if (mask >> i) & 1 != 0 {
                body[*key] = json!(true);
            }
        }
        if mask != (1 << origin.len()) - 1 {
            assert!(take_panel(&mut body).is_err());
            continue;
        }
        for name in [
            "literal_probe",
            "cap_levels",
            "spanish_pair",
            "read_coverage",
            sibling,
        ] {
            for value in [json!(true), json!(false), Value::Null] {
                let mut mixed = body.clone();
                mixed[name] = value;
                assert!(take_panel(&mut mixed).is_err());
            }
        }
        for value in [
            Value::Null,
            json!(false),
            json!(1),
            json!("true"),
            json!({}),
            json!([true]),
        ] {
            let mut bad = body.clone();
            bad[key] = value;
            assert!(take_panel(&mut bad).is_err());
        }
        assert_eq!(take_panel(&mut body).ok(), Some(panel));
        assert_eq!(body, bare);
        assert!(query(&body).is_ok());
        let mut expected = bare.clone();
        for key in &origin[4..] {
            expected[*key] = json!(true);
        }
        expected[key] = json!(true);
        assert_eq!(panel.rpc(&body), expected.to_string());
    }
}

#[test]
fn explicit_false_or_null_never_preserves_an_older_negotiation() {
    let mut request =
        json!({"view":"private_review","room_id":"fixture","revision":"rev","before":0});
    // Include the bare request, each partial prefix, and read coverage.
    for prefix in 0..=CAPABILITIES.len() {
        let mut old = request.clone();
        assert!(take_panel(&mut old).is_ok() && query(&old).is_ok());
        for key in ["phase_contrast", "onset_contrast"] {
            for value in [json!(false), Value::Null] {
                let mut invalid = request.clone();
                invalid[key] = value;
                assert!(take_panel(&mut invalid).is_err(), "{key} prefix {prefix}");
            }
        }
        if let Some(&next) = CAPABILITIES.get(prefix) {
            request[next] = json!(true);
        }
    }
}

#[test]
fn text_extensions_reject_even_disabled_contrast_flags() {
    for branch in [
        &["spanish_pair"][..],
        &["literal_probe"],
        &["literal_probe", "cap_levels"],
    ] {
        let mut request =
            json!({"view":"private_review","room_id":"fixture","revision":"rev","before":0});
        for &key in CAPABILITIES[..10].iter().chain(branch) {
            request[key] = json!(true);
        }
        assert!(take_panel(&mut request.clone()).is_ok());
        for key in ["phase_contrast", "onset_contrast"] {
            for value in [json!(true), json!(false), Value::Null] {
                let mut mixed = request.clone();
                mixed[key] = value;
                assert!(take_panel(&mut mixed).is_err());
            }
        }
    }
}

#[test]
fn ordinary_filters_reject_private_keys_even_in_otherwise_ignored_metadata() {
    // Unlike the private query, the ordinary filter accepts arbitrary
    // metadata here. Change just the key, keeping its value and nesting.
    let plain = json!({"room_id":"fixture", "extra":[{"diagnostic":true}]});
    assert_eq!(
        filter_capture_query(&plain).ok(),
        Some(json!({"room_id":"fixture"}))
    );
    for key in [
        "trial_voice",
        "turn_signals",
        "voice_bounds",
        "signal_bands",
        "acoustic_only",
        "command_origin",
        "read_coverage",
        "phase_contrast",
        "onset_contrast",
        "second",
        "third",
        "bands",
    ] {
        let mut nested = plain.clone();
        nested["extra"][0] = json!({(key):true});
        assert!(filter_capture_query(&nested).is_err(), "{key}");
    }
}

#[allow(clippy::unwrap_used)]
fn row() -> Value {
    let mut row: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../frontend/tests/privateSignalTrials.json"
    )))
    .unwrap();
    let channel: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../frontend/tests/privateReviewWire.json"
    )))
    .unwrap();
    row["channels"] = channel["channels"].clone();
    row["evaluation"]["status"] = json!("unavailable");
    for key in ["second_failure", "third_failure"] {
        row["evaluation"][key] = json!("quality");
    }
    for key in VIEWS {
        row["signal_trials"][key] =
            json!({"status":"unavailable","failure":"quality","text":null,"guess":null});
    }
    row
}

fn with_code(value: &Value) -> Value {
    let mut r = row();
    for key in ["second_quality", "third_quality"] {
        r["evaluation"][key] = value.clone();
    }
    for view in VIEWS {
        r["signal_trials"][view]["quality"] = value.clone();
    }
    r
}

fn project(r: &Value, panel: Panel) -> Option<Value> {
    page_for_panel(json!({"rows":[r]}), "fixture", 0, 80, panel).ok()
}

fn reject(r: &Value) {
    for panel in PANELS {
        assert!(project(r, panel).is_none(), "{panel:?}");
    }
}

#[test]
fn otherwise_valid_text_rows_reject_even_empty_acoustic_contrasts() {
    let original = row();
    for panel in PANELS
        .into_iter()
        .chain([Panel::LiteralProbe, Panel::CapLevels])
    {
        assert_eq!(project(&original, panel), Some(json!({"rows":[original]})));
        for onset in [
            Value::Null,
            json!([null, null, null, null]),
            json!(["both_floor", "below", "under_two", "eight_up"]),
        ] {
            let mut extra = original.clone();
            extra["onset_contrast"] = onset;
            assert!(project(&extra, panel).is_none(), "{panel:?}");
        }
        for phase in [
            Value::Null,
            json!([null, null, null, null]),
            json!([
                ["both_floor", "inner_floor"],
                ["below", "outer_floor"],
                ["under_two", "under_four"],
                ["under_eight", "eight_up"]
            ]),
        ] {
            let mut extra = original.clone();
            extra["phase_contrast"] = phase;
            assert!(project(&extra, panel).is_none(), "{panel:?}");
        }
    }
}

#[test]
fn quality_indicators_are_optional_and_only_exposed_to_the_asking_client() {
    let r = row();
    for panel in PANELS {
        assert_eq!(project(&r, panel), Some(json!({"rows":[r]})));
    }
    assert!(project(&r, Panel::AcousticOnly).is_none());
    assert!(project(&r, Panel::CommandOrigin).is_none());
    assert!(project(&r, Panel::ReadCoverage).is_none());
    assert!(project(&r, Panel::PhaseContrast).is_none());
    assert!(project(&r, Panel::OnsetContrast).is_none());
    for n in 1..=8 {
        let r = with_code(&json!(n));
        let doc = json!({"rows":[r]});
        for panel in PANELS {
            assert_eq!(
                project(&r, panel),
                matches!(
                    panel,
                    Panel::Quality
                        | Panel::Timing
                        | Panel::TrialVoice
                        | Panel::TurnSignals
                        | Panel::VoiceBounds
                        | Panel::SignalBands
                )
                .then_some(doc.clone())
            );
        }
    }
}

#[test]
fn quality_never_crosses_readers_or_swallows_an_invalid_failure() {
    for key in ["second", "third"] {
        for failure in [
            "busy",
            "operation",
            "storage",
            "empty",
            "interrupted",
            "timeout",
        ] {
            let mut r = with_code(&json!(3));
            r["evaluation"][format!("{key}_failure")] = json!(failure);
            reject(&r);
        }
        let mut r = with_code(&json!(1));
        if key == "second" {
            r["check"] = json!("pending");
        } else {
            r["evaluation"]["status"] = json!("pending");
        }
        reject(&r);
    }
    for view in VIEWS {
        let mut r = with_code(&json!(7));
        r["signal_trials"][view]["failure"] = json!("storage");
        reject(&r);
        r["signal_trials"][view] =
            json!({"status":"unavailable","quality":7,"text":null,"guess":null});
        reject(&r);
    }
}

#[test]
fn quality_rejects_missing_filter_type_nonintegers_and_unrelated_contexts() {
    for v in [
        Value::Null,
        json!(false),
        json!("1"),
        json!(-1),
        json!(0),
        json!(1.5),
        json!(1.0),
        json!(9),
        json!(256),
        json!([]),
        json!({"1":null}),
    ] {
        for key in ["second_quality", "third_quality"] {
            let mut r = row();
            r["evaluation"][key] = v.clone();
            reject(&r);
        }
        for view in VIEWS {
            let mut r = row();
            r["signal_trials"][view]["quality"] = v.clone();
            reject(&r);
        }
    }
    for k in [
        "quality_reasons",
        "quality",
        "second_quality",
        "third_quality",
    ] {
        let mut r = row();
        r[k] = json!(1);
        reject(&r);
        let mut doc = json!({"rows":[],"extra":[{}]});
        doc["extra"][0][k] = json!(1);
        assert!(page_for_panel(doc, "fixture", 0, 80, Panel::Quality).is_err());
    }
}
