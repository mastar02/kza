//! Synthetic observations only. No voice service or household state.
#![allow(clippy::unwrap_used)]

use super::{AudioUtterance, RouteChecks, UtteranceKind as Kind, should_drop_unverified_wake};
use serde_json::{Value, json};
use std::{
    io,
    sync::{Arc, Mutex},
};

const REASON: &str = "unverified_wake";

fn checks(evidence: bool, gate: Option<&'static str>) -> RouteChecks {
    RouteChecks {
        corroborated: false,
        multi_rate_gate: None,
        state_check: None,
        wake_evidence_veto: evidence,
        wake_gate: gate,
    }
}

#[test]
fn distinguishes_a_single_applied_veto_from_overlapping_vetoes() {
    let weak = should_drop_unverified_wake(true, 0.61, false, "prendé la luz", false);
    assert!(weak);
    let classify =
        |evidence, gate| checks(evidence, gate).rejected_wake(Kind::Command, false, REASON);
    let missing = Some("missing_initial_name");
    assert_eq!(classify(weak, None), (Some("evidence_only"), None));
    assert_eq!(
        classify(weak, missing),
        (Some("evidence_and_gate"), missing)
    );
    for veto in [
        should_drop_unverified_wake(true, 0.92, false, "prendé la luz", false),
        should_drop_unverified_wake(true, 0.61, true, "prendé la luz", false),
        should_drop_unverified_wake(true, 0.61, false, "prendé la luz Nexa", false),
    ] {
        assert_eq!(classify(veto, missing), (Some("gate_only"), missing));
        assert_eq!(classify(veto, None), (None, None));
    }
}

#[test]
fn every_known_gate_keeps_its_original_code() {
    for (kind, gate) in [
        (Kind::Command, "unverified_ring_stop"),
        (Kind::Command, "unverified_split_name"),
        (Kind::FollowUp, "unverified_followup"),
        (Kind::RecoveredCommand, "missing_initial_name"),
        (Kind::MultiRateWake, "conflicting_address"),
    ] {
        assert_eq!(
            checks(false, Some(gate)).rejected_wake(kind, false, REASON),
            (Some("gate_only"), Some(gate)),
        );
    }
}

#[test]
fn a_new_gate_or_unrelated_final_outcome_suppresses_both_fields() {
    for evidence in [false, true] {
        for unknown in [
            "",
            "missing_initial_name ",
            "MISSING_INITIAL_NAME",
            "unknown",
        ] {
            assert_eq!(
                checks(evidence, Some(unknown)).rejected_wake(Kind::Command, false, REASON),
                (None, None)
            );
        }
        for gate in [None, Some("conflicting_address")] {
            let observation = checks(evidence, gate);
            for prior in [
                "preceding_speech_cut",
                "unverified_recovery",
                "unverified_multi_rate_wake",
                "busy_recovery",
                "none",
            ] {
                assert_eq!(
                    observation.rejected_wake(Kind::Command, false, prior),
                    (None, None)
                );
            }
            assert_eq!(
                observation.rejected_wake(Kind::Command, true, REASON),
                (None, None)
            );
            for kind in [Kind::Ambient, Kind::Unspecified] {
                assert_eq!(observation.rejected_wake(kind, false, REASON), (None, None));
            }
        }
    }
}

#[derive(Clone, Default)]
struct Capture(Arc<Mutex<Vec<u8>>>);

impl io::Write for Capture {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn resolved_trace_omits_absent_fields_and_keeps_only_closed_diagnostics() {
    let buffer = Capture::default();
    let writer = buffer.clone();
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_target(false)
        .json()
        .with_writer(move || writer.clone())
        .finish();
    let mut u = AudioUtterance {
        room_id: "fixture".into(),
        utterance_id: "synthetic".into(),
        kind: Kind::Command.into(),
        wake_score: 0.61,
        parakeet_shadow_text: "SYNTHETIC_CANARY".into(),
        ..Default::default()
    };
    let path = "PATH_TYPE_REJECTED";
    let cases = [
        (
            true,
            None,
            REASON,
            false,
            json!({"wake_stage":"evidence_only"}),
        ),
        (
            false,
            Some("missing_initial_name"),
            REASON,
            false,
            json!({"wake_stage":"gate_only","wake_gate":"missing_initial_name"}),
        ),
        (
            true,
            Some("conflicting_address"),
            REASON,
            false,
            json!({"wake_stage":"evidence_and_gate","wake_gate":"conflicting_address"}),
        ),
        (
            true,
            Some("missing_initial_name"),
            "preceding_speech_cut",
            false,
            json!({}),
        ),
        (true, Some("conflicting_address"), REASON, true, json!({})),
        (true, Some("SYNTHETIC_CANARY"), REASON, false, json!({})),
    ];
    tracing::subscriber::with_default(subscriber, || {
        for (evidence, gate, reason, admitted, _) in &cases {
            checks(*evidence, *gate).trace(&u, path, *admitted, reason);
        }
        u.kind = i32::MAX;
        checks(true, Some("conflicting_address")).trace(&u, path, false, REASON);
    });
    let bytes = buffer.0.lock().unwrap();
    let rows = serde_json::Deserializer::from_slice(&bytes)
        .into_iter::<Value>()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(rows.len(), cases.len() + 1);
    let expected = |reason: &str, admitted: bool| {
        json!({
            "message":"NLU route resolved","room_id":"fixture","utterance_id":"synthetic",
            "path":path,"admitted":admitted,"reason":reason,"corroborated":false
        })
    };
    for (row, (_, _, reason, admitted, extra)) in rows.iter().zip(cases) {
        let mut fields = expected(reason, admitted);
        fields
            .as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        assert_eq!(row["fields"], fields);
    }
    assert_eq!(rows.last().unwrap()["fields"], expected(REASON, false));
}

#[test]
fn plain_formatter_keeps_the_prior_checks_and_omits_inapplicable_fields() {
    let buffer = Capture::default();
    let writer = buffer.clone();
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_target(false)
        .with_writer(move || writer.clone())
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let mut u = AudioUtterance {
            kind: Kind::Command.into(),
            ..Default::default()
        };
        let mut observation = checks(true, Some("missing_initial_name"));
        observation.state_check = Some("outside_pattern");
        observation.trace(&u, "PATH_TYPE_REJECTED", false, REASON);
        u.kind = Kind::MultiRateWake.into();
        let mut prior = checks(false, Some("conflicting_address"));
        prior.multi_rate_gate = Some("tokens_disagree");
        prior.trace(
            &u,
            "PATH_TYPE_REJECTED",
            false,
            "unverified_multi_rate_wake",
        );
    });
    let bytes = buffer.0.lock().unwrap();
    let text = std::str::from_utf8(&bytes).unwrap();
    let mut lines = text.lines();
    let rejected = lines.next().unwrap();
    assert!(rejected.contains("state_check=\"outside_pattern\""));
    assert!(rejected.contains("wake_stage=\"evidence_and_gate\""));
    assert!(rejected.contains("wake_gate=\"missing_initial_name\""));
    let earlier = lines.next().unwrap();
    assert!(earlier.contains("multi_rate_gate=\"tokens_disagree\""));
    assert!(!earlier.contains("wake_stage=") && !earlier.contains("wake_gate="));
    assert!(lines.next().is_none());
}
