//! HX895. Drive the same single opportunity and samples as HX883. The
//! queue acknowledgment is synthetic. No verifier or publication runs.
use super::*;
use serde_json::json;

const THREE: &[u64] = &[30, 31, 33, 34, 47];

fn observe(
    count: u64,
    tick: u64,
    enqueue: bool,
    mut edit: impl FnMut(u64, &mut Tick),
) -> (Arc<LabPulseStages>, Probe, Option<(u64, Recording)>) {
    let report = Arc::new(LabPulseStages::default());
    let mut probe = Probe::default();
    probe.observe_stages(Arc::clone(&report));
    let (probe, out, _) = simulate_probe(probe, enqueue, count, |i, t| {
        t.probe = Some(if i + 1 == tick { 0.90 } else { 0.0 });
        t.level = Some(level(i));
        t.voice = THREE.contains(&i);
        edit(i, t);
    });
    (report, probe, out)
}

#[test]
fn one_vote_changes_the_recorded_endpoint_without_changing_the_probe() {
    for tick in 43..=45 {
        let (report, probe, out) = observe(110, tick, true, |i, t| t.voice &= i != 34);
        assert!(matches!(probe.0, Stage::Stopped));
        assert!(out.is_none());
        let mut expected = json!({
            "pulse": tick, "prior": 31, "armed": tick, "due": 49, "expired": 49,
            "onset": true, "opened": 49, "preroll_votes": 2,
            "decision_at": 81, "endpoint": "no_speech", "voice_ms": 0,
            "tail": null, "submitted": null, "enqueued": null,
            "terminal": "no_speech", "terminal_at": 81,
            "revocation": null, "revoked_at": null,
        });
        assert_eq!(report.snapshot(), expected);

        let (report, probe, out) = observe(110, tick, true, |_, _| {});
        let (at, rec) = out.unwrap();
        let (_, plain, _) = run(110, tick, THREE);
        let (plain_at, plain) = plain.unwrap();
        assert_eq!((at, plain_at), (87, 87));
        assert_eq!(rec.endpoint, plain.endpoint);
        assert_eq!(rec.onset_samples, plain.onset_samples);
        assert_eq!(rec.samples, plain.samples);
        let permit = rec.lab_permit.unwrap();
        assert!(permit.upgrade().is_some());
        drop(probe);
        assert!(permit.upgrade().is_none());
        expected["preroll_votes"] = json!(3);
        expected["decision_at"] = json!(64);
        expected["endpoint"] = json!("complete");
        expected["tail"] = json!("quiet");
        expected["submitted"] = json!(88);
        expected["enqueued"] = json!(88);
        expected["terminal"] = json!("enqueued");
        expected["terminal_at"] = json!(88);
        assert_eq!(report.snapshot(), expected);
    }
}

#[test]
fn unproven_tail_is_neither_an_endpoint_failure_nor_a_submission() {
    let (report, _, out) = observe(110, 44, true, |i, t| {
        if i == 87 {
            t.voice = true;
            t.level = Some(66.0 / 32768.0);
        }
    });
    assert!(out.is_none());
    let v = report.snapshot();
    assert_eq!(v["endpoint"], "complete");
    assert_eq!(v["decision_at"], 64);
    assert_eq!(v["tail"], "unproven");
    assert_eq!(v["terminal"], "tail_unproven");
    assert_eq!(v["terminal_at"], 88);
    assert!(v["submitted"].is_null() && v["enqueued"].is_null());
}

#[test]
fn rival_before_pulse_at_expiry_or_on_last_tail_frame_spends_the_only_opportunity() {
    for hit in [20, 44, 49, 88] {
        for reason in ["bank", "unavailable_primary", "unavailable"] {
            let (report, mut probe, out) = observe(110, 44, true, |i, t| {
                if i + 1 == hit {
                    t.bank = Some(0.55);
                    t.available = reason == "bank";
                    if reason == "unavailable_primary" {
                        t.primary = 0.40;
                    }
                }
            });
            assert!(out.is_none());
            probe.veto();
            let v = report.snapshot();
            assert_eq!(v["pulse"], 44);
            assert_eq!(v["armed"], json!((hit > 44).then_some(44)));
            assert_eq!(v["expired"], json!((hit > 49).then_some(49)));
            assert_eq!(v["terminal"], reason);
            assert_eq!(v["terminal_at"], hit);
            assert!(v["tail"].is_null() && v["revocation"].is_null());
        }
    }
}

#[test]
fn explicit_revocation_does_not_erase_or_invent_enqueue() {
    for queued in [false, true] {
        for external in [false, true] {
            let (report, mut probe, out) = observe(110, 44, queued, |i, t| {
                if !external && i == 88 {
                    t.bank = Some(0.55);
                }
            });
            let permit = out.unwrap().1.lab_permit.unwrap();
            assert_eq!(permit.upgrade().is_some(), external);
            probe.veto();
            assert!(permit.upgrade().is_none());
            let v = report.snapshot();
            assert_eq!(v["submitted"], 88);
            assert_eq!(v["enqueued"], json!(queued.then_some(88)));
            assert_eq!(v["terminal"], if queued { "enqueued" } else { "submitted" });
            assert_eq!(v["terminal_at"], 88);
            assert_eq!(
                v["revocation"],
                if external { "external_veto" } else { "bank" }
            );
            assert_eq!(v["revoked_at"], json!((!external).then_some(89)));
        }
    }
}

#[test]
fn pending_is_not_expiry_and_missing_votes_are_not_onset_rejections() {
    for (count, tick, terminal) in [
        (110, 20, "no_prior_vote"),
        (48, 44, "unknown"),
        (110, 49, "onset_rejected"),
        (87, 44, "unknown"),
        (110, 0, "unknown"),
    ] {
        let (report, _, out) = observe(count, tick, true, |_, _| {});
        assert!(out.is_none());
        let v = report.snapshot();
        assert_eq!(v["terminal"], terminal);
        assert_eq!(v["pulse"], json!((tick > 0).then_some(tick)));
        assert_eq!(
            v["due"],
            match tick {
                49 => json!(52),
                44 => json!(49),
                _ => json!(null),
            }
        );
        assert_eq!(
            v["onset"],
            match (tick, count) {
                (49, _) => json!(false),
                (44, 87) => json!(true),
                _ => json!(null),
            }
        );
        assert_eq!(v["terminal_at"].is_null(), terminal == "unknown");
        assert!(v["tail"].is_null());
    }
}

#[test]
fn new_speech_can_complete_even_with_only_two_preroll_votes() {
    let (report, _, out) = observe(110, 44, true, |i, t| {
        t.voice &= i != 34;
        if (49..52).contains(&i) {
            t.voice = true;
            t.level = Some(0.04);
        }
    });
    let v = report.snapshot();
    assert_eq!(v["preroll_votes"], 2);
    assert_eq!(v["endpoint"], "complete");
    assert_eq!(v["decision_at"], 62);
    assert_eq!(v["voice_ms"], 240);
    let (at, rec) = out.unwrap();
    assert_eq!(rec.endpoint.unwrap().voice_ms, 240);
    assert_eq!(at + 1, 86);
    assert_eq!(v["enqueued"], 86);
}

#[test]
fn arbitration_distinguishes_denial_at_open_from_a_later_loss_of_proof() {
    for hit in [49, 50, 64, 65, 88] {
        let (report, _, out) = observe(110, 44, true, |i, t| t.rival = i + 1 == hit);
        let v = report.snapshot();
        assert!(out.is_none());
        assert_eq!(v["onset"], true);
        assert_eq!(v["opened"], json!((hit > 49).then_some(49)));
        assert_eq!(v["decision_at"], json!((hit > 64).then_some(64)));
        assert_eq!(
            v["terminal"],
            if hit == 49 {
                "no_quiet_proof"
            } else {
                "stale_proof"
            }
        );
        assert_eq!(v["terminal_at"], hit);
        assert!(v["tail"].is_null() && v["revocation"].is_null());
    }
}

#[test]
fn exhausted_budget_is_not_an_endpoint_decision() {
    let (report, _, out) = observe(125, 44, true, |i, t| {
        if i >= 49 {
            t.voice = true;
            t.level = Some(0.04);
        }
    });
    assert!(out.is_none());
    let v = report.snapshot();
    // After 62 accepted frames only 40 ms remain, less than the next 80.
    assert_eq!(v["terminal"], "budget");
    assert_eq!(v["terminal_at"], 112);
    assert!(v["endpoint"].is_null() && v["decision_at"].is_null());
    assert!(v["tail"].is_null() && v["submitted"].is_null());
}
