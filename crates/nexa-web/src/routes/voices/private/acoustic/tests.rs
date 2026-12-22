//! Synthetic wire data only. Exercise the same branch that follows the
//! permission, consent revision, and active connection checks.
#![allow(clippy::unwrap_used)]

use super::super::{PAGE, Panel, SAFE_INTEGER, page_for_panel, quality::PANELS};
use super::{BAD_UPSTREAM, Result, Value, json};
use crate::routes::voices::projection;

mod coverage;
mod onset;
mod phase;

fn origin_page(doc: Value) -> Result<Value> {
    page_for_panel(doc, "fixture", 0, 80, Panel::CommandOrigin)
}

#[test]
fn origin_is_negotiated_on_every_row_and_never_inferred_from_a_missing_pair() {
    assert!(origin_page(json!({"rows": [row()]})).is_err());
    let mut r = row();
    for v in [
        Value::Null,
        json!(""),
        json!("not_command"),
        json!("direct "),
        json!(false),
        json!(["direct"]),
        json!("ambient"),
        json!("command"),
    ] {
        r["command_origin"] = v;
        reject(json!({"rows":[r]}));
        assert!(origin_page(json!({"rows":[r]})).is_err());
    }
    for paired in [true, false] {
        r["pair_available"] = json!(paired);
        for label in ["direct", "ambiguous", "secondary", "cut"] {
            r["command_origin"] = json!(label);
            let doc = json!({"rows":[r]});
            reject(doc.clone());
            assert_eq!(
                origin_page(doc).is_ok(),
                matches!(label, "direct" | "ambiguous")
            );
            for panel in PANELS {
                assert!(page_for_panel(json!({"rows":[r]}), "fixture", 0, 80, panel).is_err());
            }
        }
    }
    let mut unpaired = r.clone();
    unpaired["trial_coverage"][1] = trial("absent", "none", "unknown");
    for label in ["direct", "ambiguous", "secondary", "cut"] {
        unpaired["command_origin"] = json!(label);
        let mut expected = project(json!({"rows":[unpaired_without_label(&unpaired)]})).unwrap();
        expected["rows"][0]["command_origin"] = json!(label);
        assert_eq!(origin_page(json!({"rows":[unpaired]})).unwrap(), expected);
        let mut leak = unpaired.clone();
        leak["trial_coverage"][1] = trial("pending", "none", "unknown");
        assert_eq!(
            origin_page(json!({"rows":[leak]})).is_ok(),
            matches!(label, "direct" | "ambiguous")
        );
    }
}

fn unpaired_without_label(r: &Value) -> Value {
    let mut old = r.clone();
    old.as_object_mut().unwrap().remove("command_origin");
    old
}

#[test]
fn unrelated_deliveries_never_claim_a_primary_cut() {
    for kind in ["conversation", "follow_up", "recovered", "incomplete"] {
        let mut r = row();
        r["kind"] = json!(kind);
        r["pair_available"] = json!(false);
        r["trial_coverage"][1] = trial("absent", "none", "unknown");
        if kind == "incomplete" {
            r["channel_contrast"] = json!("missing");
            r["rounding_contrast"] = json!("missing");
        }
        for label in ["direct", "ambiguous", "secondary", "cut", "not_command"] {
            r["command_origin"] = json!(label);
            assert_eq!(
                origin_page(json!({"rows":[r]})).is_ok(),
                label == "not_command"
            );
        }
    }
}

#[test]
fn origin_rejects_mixed_versions_private_text_and_positional_or_duplicate_fields() {
    let mut a = row();
    a["command_origin"] = json!("direct");
    let mut b = a.clone();
    b["index"] = json!(40);
    assert!(origin_page(json!({"rows":[a,b]})).is_ok());
    let duplicate = json!({"rows":[a]}).to_string().replacen(
        "\"command_origin\":",
        r#""command_\u006frigin":"ambiguous","command_origin":"#,
        1,
    );
    assert!(projection(duplicate).is_err());
    assert!(origin_page(json!({"rows":[a,unpaired_without_label(&b)]})).is_err());
    for location in ["", "/trial_coverage/2"] {
        let mut leak = b.clone();
        leak.pointer_mut(location).unwrap()["text"] = json!("synthetic");
        assert!(origin_page(json!({"rows":[a,leak]})).is_err());
    }
    b["trial_coverage"][1] = json!(["unavailable", "quiet", "four"]);
    assert!(origin_page(json!({"rows":[a,b]})).is_err());
    assert!(origin_page(json!({"rows":[a],"extra":null})).is_err());
    assert!(origin_page(json!({"rows":[a, a]})).is_err());
}

#[test]
fn acoustic_only_round_trip_from_two_authenticated_synthetic_brain_rows() {
    use super::super::take_panel;
    let mut wire: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests-v2/voice_lab/acoustic_only_wire.json"
    )))
    .unwrap();
    let mut request = wire["request"].clone();
    for name in [
        "ambient_signals",
        "signal_windows",
        "paired_windows",
        "rate_replay",
    ] {
        request[name] = json!(true);
    }
    let which = take_panel(&mut request).unwrap();
    assert_eq!(which, Panel::AcousticOnly);
    assert_eq!(
        serde_json::from_str::<Value>(&which.rpc(&request)).unwrap(),
        wire["request"]
    );
    let raw = wire["response"].take();
    let mut out = raw.clone();
    assert_eq!(out["rows"].as_array().unwrap().len(), 2);
    for item in out["rows"].as_array_mut().unwrap() {
        assert_eq!(item["rounding_contrast"], "unclassified");
        let fields = item.as_object_mut().unwrap();
        fields.remove("room_id").unwrap();
        fields.remove("at_ms").unwrap();
    }
    let doc = projection(raw.to_string()).unwrap();
    assert_eq!(
        page_for_panel(doc.clone(), "living", 0, 14, which).unwrap(),
        out
    );
    assert!(page_for_panel(doc, "living", 0, 14, Panel::SignalBands).is_err());
}

fn trial(state: &str, signal: &str, margin: &str) -> Value {
    json!({"trial_state":state, "trial_signal":signal, "trial_margin":margin})
}

fn row() -> Value {
    json!({
        "room_id":"fixture", "index":41, "older":false, "at_ms":80_000,
        "expires_at":100, "kind":"command", "channel_contrast":"live",
        "rounding_contrast":"indeterminate",
        "trial_coverage":[
            trial("done","sustained","rail"), trial("unavailable","quiet","four"),
            trial("done","brief","below_two"), trial("done","levels","below_four")
        ],
        "pair_available":true
    })
}

fn project(doc: Value) -> Result<Value> {
    page_for_panel(doc, "fixture", 0, 80, Panel::AcousticOnly)
}

fn reject(doc: Value) {
    assert_bad_upstream(project(doc));
}

fn assert_bad_upstream(result: Result<Value>) {
    assert_eq!(
        result.err().map(|e| (e.0, e.1)),
        Some((BAD_UPSTREAM.0, BAD_UPSTREAM.1))
    );
}

#[test]
fn acoustic_is_disjoint_from_every_text_page_and_omits_room_and_time() {
    let empty = json!({"rows":[]});
    assert_eq!(project(empty.clone()).ok(), Some(empty));
    let doc = json!({"rows":[row()]});
    let expected = json!({"rows":[{
        "index":41, "older":false, "expires_at":100, "kind":"command",
        "channel_contrast":"live", "rounding_contrast":"indeterminate",
        "trial_coverage":doc["rows"][0]["trial_coverage"],
        "pair_available":true
    }]});
    assert_eq!(
        project(projection(doc.to_string()).unwrap()).ok(),
        Some(expected)
    );
    for reader in PANELS
        .into_iter()
        .chain([Panel::LiteralProbe, Panel::CapLevels])
    {
        assert!(page_for_panel(doc.clone(), "fixture", 0, 80, reader).is_err());
    }
    for panel in [
        Panel::AcousticOnly,
        Panel::CommandOrigin,
        Panel::ReadCoverage,
        Panel::PhaseContrast,
        Panel::OnsetContrast,
    ] {
        let mut valid = doc.clone();
        if panel != Panel::AcousticOnly {
            valid["rows"][0]["command_origin"] = json!("direct");
        }
        if panel == Panel::ReadCoverage {
            valid["rows"][0]["read_coverage"] = json!({"second":"done","third":"pending"});
        }
        if panel == Panel::PhaseContrast {
            valid["rows"][0]["phase_contrast"] = json!([null, null, null, null]);
        }
        if panel == Panel::OnsetContrast {
            valid["rows"][0]["onset_contrast"] = json!([null, null, null, null]);
        }
        assert!(page_for_panel(valid.clone(), "fixture", 0, 80, panel).is_ok());
        if panel == Panel::ReadCoverage {
            for (key, value) in [
                ("room_id", json!("fixture")),
                ("at_ms", json!(80_000)),
                ("index", json!(41)),
                ("text", json!("fixture")),
            ] {
                let mut leak = valid.clone();
                leak["rows"][0]["read_coverage"][key] = value;
                assert_bad_upstream(page_for_panel(leak, "fixture", 0, 80, panel));
            }
        }
        for path in ["/rows/0", "/rows/0/trial_coverage/0"] {
            for (field, value) in [
                ("literal_probe", json!({"label":1,"band":2})),
                (
                    "cap_levels",
                    json!({"live":0,"ch0_dbfs":-42,"ch1_dbfs":null}),
                ),
            ] {
                let mut leak = valid.clone();
                leak.pointer_mut(path).unwrap()[field] = value;
                assert!(page_for_panel(leak, "fixture", 0, 80, panel).is_err());
            }
        }
    }
    // The strict wire decoder rejects a duplicate key before projection,
    // including when its name is spelled with a JSON escape.
    let duplicate = doc.to_string().replacen(
        "\"trial_signal\":",
        r#""trial_\u0073ignal":"quiet","trial_signal":"#,
        1,
    );
    assert_eq!(serde_json::from_str::<Value>(&duplicate).unwrap(), doc);
    assert!(projection(duplicate).is_err());
    let duplicate = doc.to_string().replacen(
        "\"rounding_contrast\":",
        r#""rounding_\u0063ontrast":"other","rounding_contrast":"#,
        1,
    );
    assert_eq!(serde_json::from_str::<Value>(&duplicate).unwrap(), doc);
    assert!(projection(duplicate).is_err());
}

#[test]
fn rounding_can_only_withhold_the_observed_sign() {
    let expected: [(&str, &[&str]); 6] = [
        ("missing", &["missing"]),
        ("unclassified", &["unclassified"]),
        ("zero", &["zero"]),
        ("live", &["live", "clipped", "indeterminate"]),
        ("other", &["other", "clipped", "indeterminate"]),
        ("equal", &["clipped", "indeterminate"]),
    ];
    // A command without trials is a valid control for every contrast,
    // including a missing pair. Vary only the two fields under test.
    let mut r = row();
    r["pair_available"] = json!(false);
    r["trial_coverage"] = json!(vec![trial("absent", "none", "unknown"); 4]);
    for (contrast, allowed) in expected {
        r["channel_contrast"] = json!(contrast);
        for rounding in [
            "missing",
            "unclassified",
            "zero",
            "live",
            "other",
            "equal",
            "clipped",
            "indeterminate",
            "",
            "Live",
            "live ",
        ] {
            r["rounding_contrast"] = json!(rounding);
            let doc = json!({"rows":[r]});
            if allowed.contains(&rounding) {
                let out = project(doc).unwrap();
                assert_eq!(out["rows"][0]["channel_contrast"], contrast);
                assert_eq!(out["rows"][0]["rounding_contrast"], rounding);
            } else {
                reject(doc);
            }
        }
    }
}

#[test]
fn presence_and_pair_require_their_own_origin_and_matching_channels() {
    for kind in [
        "command",
        "conversation",
        "incomplete",
        "follow_up",
        "recovered",
    ] {
        for contrast in ["missing", "unclassified", "zero", "live", "other", "equal"] {
            // The bits identify neutral, other-neutral, peak and HP100 in wire order.
            let masks: &[u8] = match (kind, contrast) {
                ("incomplete", "missing") => &[0b1101],
                ("incomplete", _) => &[],
                (_, "missing") => &[0],
                ("command", _) => &[0, 0b1101, 0b1111],
                _ => &[0, 0b1101],
            };
            for mask in 0u8..16 {
                let mut r = row();
                r["kind"] = json!(kind);
                r["channel_contrast"] = json!(contrast);
                r["rounding_contrast"] = json!(if contrast == "equal" {
                    "indeterminate"
                } else {
                    contrast
                });
                for slot in 0usize..4 {
                    if mask & (1 << slot) == 0 {
                        r["trial_coverage"][slot] = trial("absent", "none", "unknown");
                    }
                }
                for pair in [false, true] {
                    r["pair_available"] = json!(pair);
                    assert_eq!(
                        project(json!({"rows":[r]})).is_ok(),
                        masks.contains(&mask) && (!pair || mask == 0b1111),
                        "{kind} {contrast} {mask} {pair}"
                    );
                }
            }
        }
    }
}

#[test]
fn terminal_reading_can_lack_detector_or_levels_but_the_pair_cannot() {
    for slot in [0usize, 1] {
        for state in ["pending", "done", "unavailable", "unknown"] {
            for signal in [
                "none",
                "detector",
                "levels",
                "quiet",
                "brief",
                "sustained",
                "unknown",
            ] {
                for margin in [
                    "unknown",
                    "rail",
                    "below_two",
                    "below_four",
                    "four",
                    "other",
                ] {
                    let valid = matches!(
                        (state, signal, margin),
                        ("pending", "none", "unknown")
                            | ("done" | "unavailable", "none" | "detector", "unknown")
                            | (
                                "done" | "unavailable",
                                "levels" | "quiet" | "brief" | "sustained",
                                "rail" | "below_two" | "below_four" | "four"
                            )
                    );
                    let mut r = row();
                    r["trial_coverage"][slot] = trial(state, signal, margin);
                    for pair in [false, true] {
                        r["pair_available"] = json!(pair);
                        assert_eq!(
                            project(json!({"rows":[r]})).is_ok(),
                            valid && (!pair || margin != "unknown"),
                            "{slot} {state} {signal} {margin} {pair}"
                        );
                    }
                }
            }
        }
    }
    let mut r = row();
    r["pair_available"] = json!(false);
    r["trial_coverage"][1] = trial("absent", "none", "unknown");
    assert!(project(json!({"rows":[r]})).is_ok());
    for invalid in [
        trial("absent", "quiet", "four"),
        trial("absent", "detector", "unknown"),
        trial("absent", "none", "four"),
    ] {
        r["trial_coverage"][1] = invalid;
        reject(json!({"rows":[r]}));
    }
}

#[test]
fn reject_partial_null_positional_or_extended_data_at_every_depth() {
    let doc = json!({"rows":[row()]});
    for path in ["", "/rows/0", "/rows/0/trial_coverage/3"] {
        for field in doc.pointer(path).unwrap().as_object().unwrap().keys() {
            let mut bad = doc.clone();
            bad.pointer_mut(path)
                .unwrap()
                .as_object_mut()
                .unwrap()
                .remove(field);
            reject(bad.clone());
            bad.pointer_mut(path).unwrap()[field] = Value::Null;
            reject(bad);
        }
        for key in [
            "text",
            "preview",
            "evaluation",
            "signal_trials",
            "acoustic_only",
            "extra",
        ] {
            let mut bad = doc.clone();
            bad.pointer_mut(path).unwrap()[key] = json!([{"text":"fixture"}]);
            reject(bad);
        }
    }
    let trials = &doc["rows"][0]["trial_coverage"];
    let positional = json!([
        "fixture",
        41,
        false,
        80_000,
        100,
        "command",
        "live",
        "indeterminate",
        trials,
        true
    ]);
    reject(json!({"rows":[positional]}));
    reject(json!([[row()]]));
    for (path, bad_value) in [
        ("/rows/0/kind", json!("ambient")),
        ("/rows/0/channel_contrast", json!("winner")),
        ("/rows/0/channel_contrast", json!({"live":null})),
        ("/rows/0/rounding_contrast", json!(true)),
        ("/rows/0/rounding_contrast", json!(1)),
        ("/rows/0/rounding_contrast", json!(["live"])),
        ("/rows/0/rounding_contrast", json!({"live":null})),
        ("/rows/0/pair_available", json!(1)),
        ("/rows/0/index", json!(41.0)),
        ("/rows/0/older", json!("false")),
        ("/rows/0/at_ms", json!(-1)),
        ("/rows/0/expires_at", json!("100")),
        (
            "/rows/0/trial_coverage",
            json!([trials[0], trials[1], trials[2]]),
        ),
        (
            "/rows/0/trial_coverage",
            json!([trials[0], trials[1], trials[2], trials[3], trials[3]]),
        ),
        (
            "/rows/0/trial_coverage/3",
            json!(["done", "levels", "below_four"]),
        ),
        ("/rows/0/trial_coverage/3/trial_state", json!({"done":null})),
        ("/rows/0/trial_coverage/3/trial_signal", json!(true)),
        ("/rows/0/trial_coverage/3/trial_margin", json!(["four"])),
    ] {
        let mut bad = doc.clone();
        *bad.pointer_mut(path).unwrap() = bad_value;
        reject(bad);
    }
    for path in ["", "/rows/0/trial_coverage/0"] {
        let mut misplaced = doc.clone();
        misplaced.pointer_mut(path).unwrap()["rounding_contrast"] = json!("live");
        reject(misplaced);
    }
}

#[test]
fn validate_the_last_row_and_order_before_any_projection() {
    let rows: Vec<_> = (2..=PAGE + 1)
        .rev()
        .map(|index| {
            let mut r = row();
            r["index"] = json!(index);
            r
        })
        .collect();
    let mut doc = json!({"rows":rows});
    let last = PAGE - 1;
    assert!(project(doc.clone()).is_ok());
    let mut oversized = doc.clone();
    let mut tail = row();
    tail["index"] = json!(1);
    oversized["rows"].as_array_mut().unwrap().push(tail);
    reject(oversized);
    let mut unordered = doc.clone();
    unordered["rows"]
        .as_array_mut()
        .unwrap()
        .swap(last - 1, last);
    reject(unordered);
    doc["rows"][last]["older"] = json!(true);
    assert_eq!(
        project(doc.clone()).unwrap()["rows"][last]["older"].as_bool(),
        Some(true)
    );
    let mut early = doc.clone();
    early["rows"][last - 1]["older"] = json!(true);
    reject(early);
    for (field, value) in [
        ("index", json!(0)),
        ("index", json!(3)), // duplicate
        ("room_id", json!("other")),
        ("at_ms", json!(0)),
        ("at_ms", json!(81_000)),
        ("expires_at", json!(80)),
        ("expires_at", json!(86_481)),
        ("rounding_contrast", json!("other")),
        ("text", json!("fixture")),
    ] {
        let mut bad = doc.clone();
        bad["rows"][last][field] = value;
        reject(bad);
    }
    doc["rows"][last]["trial_coverage"][3]["trial_state"] = json!("pending");
    reject(doc);
}

#[test]
fn exclusive_boundaries_for_cursor_and_expiration() {
    let mut r = row();
    r["expires_at"] = json!(86_480);
    let at = |r: &Value, before, now| {
        page_for_panel(
            json!({"rows":[r]}),
            "fixture",
            before,
            now,
            Panel::AcousticOnly,
        )
        .is_ok()
    };
    assert!(at(&r, 42, 86_479));
    assert!(!at(&r, 42, 86_480));
    assert!(!at(&r, 41, 86_479));
    r["index"] = json!(SAFE_INTEGER - 1);
    assert!(at(&r, 0, 80));
    r["index"] = json!(SAFE_INTEGER);
    assert!(!at(&r, 0, 80));
}

#[test]
fn no_acoustic_metadata_even_nested_in_an_older_panel_envelope() {
    let text_row: Value = serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../frontend/tests/privateSignalTrials.json"
    )))
    .unwrap();
    for panel in PANELS {
        let read = |doc| page_for_panel(doc, "fixture", 0, 80, panel).is_ok();
        assert!(read(json!({"rows":[text_row]})));
        for path in ["", "/evaluation", "/signal_trials/neutral"] {
            let mut bad = text_row.clone();
            bad.pointer_mut(path).unwrap()["rounding_contrast"] = json!("live");
            assert!(!read(json!({"rows":[bad]})));
            let mut bad = text_row.clone();
            bad.pointer_mut(path).unwrap()["read_coverage"] =
                json!({"second":"done","third":"done"});
            assert!(!read(json!({"rows":[bad]})));
            for key in ["phase_contrast", "onset_contrast"] {
                let mut bad = text_row.clone();
                bad.pointer_mut(path).unwrap()[key] = Value::Null;
                assert!(!read(json!({"rows":[bad]})));
            }
        }
        // The envelope accepts generic metadata. A single nested key
        // changes the result, even when the page has no rows.
        let mut doc = json!({"rows":[], "info":[{"nested":[{"diagnostic":"done"}]}]});
        assert!(read(doc.clone()));
        for name in [
            "read_coverage",
            "second",
            "third",
            "phase_contrast",
            "onset_contrast",
        ] {
            doc["info"][0]["nested"][0] = json!({(name):"done"});
            assert_bad_upstream(page_for_panel(doc.clone(), "fixture", 0, 80, panel));
        }
        assert!(read(json!({"rows":[], "info":[{"diagnostic":1}]})));
        for name in [
            "read_coverage",
            "phase_contrast",
            "onset_contrast",
            "command_origin",
            "acoustic_only",
            "channel_contrast",
            "rounding_contrast",
            "trial_coverage",
            "trial_state",
            "trial_margin",
            "trial_signal",
            "pair_available",
        ] {
            assert!(!read(json!({"rows":[], "info":[{(name):1}]})));
        }
    }
}
