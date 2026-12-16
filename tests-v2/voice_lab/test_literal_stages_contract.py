"""BA10-L contract at the verified input boundary and at aggregation."""

from collections import Counter

import pytest

import literal_stages as report
import literal_stages_score as stages
from experiment import Invalid
from test_literal_stages import observe
from test_modal_score import bank as modal
from test_transition_score import bank, trial


@pytest.mark.parametrize("fault", ["control_text", "request", "far_segment"])
def test_lq1_checks_the_frozen_script_before_returning_paired_observations(fault):
    batch = modal()
    grid = report._focus(batch[0], "lq1")
    row = batch[0][grid["controls"][0, "far" if fault == "far_segment" else "pause"]]
    if fault == "far_segment":
        del row["first_end"]
    elif fault == "request":
        row["request"] = True
    else:
        row["text"] = "Nexa, no prendas la luz"
    with pytest.raises(ValueError, match="invalid_lq1_evidence"):
        report.base.sv.modal.modal_score.summarize(
            *batch, initial=report.INITIAL, profile=(4, None)
        )


@pytest.mark.parametrize("fault", [-1, 3, True, 1.0, "kind", "initial", "post"])
def test_tr1_preconditions_reject_ill_typed_or_wrong_cell(fault):
    batch = bank()
    k = next(iter(batch[0]))
    r = trial(batch, k, report.INITIAL)
    if fault == "kind":
        batch[1][k]["clips"][0]["kind"] = batch[2][k, 0]["kind"] = True
    elif fault == "initial":
        r["transition"]["before"]["light_on"] = False
    elif fault == "post":
        r["posts"][0]["extra"] = True
    else:
        r["reads_used"] = fault
    with pytest.raises(ValueError, match="invalid_tr1_evidence"):
        observe(batch, k)


@pytest.mark.parametrize("drops", [-1, True, 0.5])
def test_bad_drop_counts_rejected_before_aggregation(drops):
    batch = bank()
    k = next(iter(batch[0]))
    batch[1][k]["dropped"] = drops
    with pytest.raises(ValueError, match="invalid_tr1_evidence"):
        observe(batch, k)


@pytest.mark.parametrize("orphan", ["read", "receipt", "both"])
def test_no_clip_rejects_orphan_evidence_before_aggregation(orphan):
    batch = bank()
    k = next(iter(batch[0]))
    trial(batch, k, report.INITIAL)
    # Restore a clean capture, keeping the indicated evidence without a slot.
    batch[1][k] = bank()[1][k]
    if orphan == "read":
        batch[3].clear()
    elif orphan == "receipt":
        batch[2].clear()
    with pytest.raises(ValueError, match="invalid_tr1_evidence"):
        observe(batch, k)


def test_empty_wave_cannot_report_an_action_even_at_an_internal_boundary():
    cases, events, reads, rows = bank()
    k = next(iter(cases))
    summary = report.base.sv.score.summarize(
        cases, events, reads, rows, initial=report.INITIAL, profile=(4, None)
    )
    forged = summary["cases"][k] | dict(post=True)
    with pytest.raises(Invalid, match="tr1_omission"):
        report.base.sv.diff._validate_row(forged, cases[k], True)
    for contact in (({"post", "effect"}, Counter()), (set(), Counter(replies=1))):
        with pytest.raises(Invalid, match="ba10_absence"):
            stages.observe(cases[k], events[k], reads, rows, contact)


def test_no_receipt_splits_drop_counts_from_no_detection_without_assigning_a_reason():
    observations = []
    for detected, selected, drops, primary, secondary, crossing in [
        (0, 0, 0, 0.3999999, 0.5499999, {"no_threshold_crossing"}),
        (0, 0, 2, 0.40, 0.0, {"primary_crossing"}),
        (0, 0, 0, 0.0, 0.55, {"secondary_crossing"}),
        (1, 0, 0, 0.0, 0.55, {"secondary_crossing"}),
        (1, 0, 1, 0.40, 0.55, {"primary_crossing", "secondary_crossing"}),
        (1, 0, 3, 0.40, 0.0, {"primary_crossing"}),
        (1, 1, 0, 0.40, 0.0, {"primary_crossing"}),
        (1, 1, 3, 0.40, 0.55, {"primary_crossing", "secondary_crossing"}),
    ]:
        batch = bank()
        k = next(iter(batch[0]))
        event = batch[1][k]
        event.update(
            detected=detected,
            selected=selected,
            dropped=drops,
            peak=primary,
            secondary=secondary,
        )
        event["trace"][13] = [primary, secondary, 0.1]
        obs = observe(batch, k)
        assert (
            obs.markers
            & {"primary_crossing", "secondary_crossing", "no_threshold_crossing"}
            == crossing
        )
        assert obs.unpublished_drops == drops
        assert obs.lexical == "unpublished" and "published" not in obs.waves
        single = stages.histogram([obs])["without_publication"][obs.stage]
        assert single["waves_with_crossing"] == int(
            bool(crossing & {"primary_crossing", "secondary_crossing"})
        )
        observations.append(obs)
    hist = stages.histogram(observations)
    assert hist["stages"] == dict(no_detection=3, not_selected=3, not_published=2)
    assert not hist["first"] and not hist["totals"] and not hist["waves"]
    assert hist["without_publication"] == {
        "no_detection": dict(
            waves_with_drop=1, waves_without_drop=2, drops=2, waves_with_crossing=2
        ),
        "not_selected": dict(
            waves_with_drop=2, waves_without_drop=1, drops=4, waves_with_crossing=3
        ),
        "not_published": dict(
            waves_with_drop=1, waves_without_drop=1, drops=3, waves_with_crossing=2
        ),
    }
    with pytest.raises(Invalid, match="ba10_balance"):
        stages.histogram([observations[0]._replace(unpublished_drops=-1)])


def test_drop_alongside_a_publication_is_not_an_unpublished_wave():
    batch = bank()
    k = next(iter(batch[0]))
    trial(batch, k, report.INITIAL)
    batch[1][k]["dropped"] = 3
    obs = observe(batch, k)
    assert "dropped" in obs.markers and obs.unpublished_drops == 0
    assert "published" in obs.waves and obs.lexical == "exact"
    assert stages.histogram([obs])["without_publication"] == {}


@pytest.mark.parametrize(
    ("changes", "stage"),
    [
        ({}, "control_published_only"),
        (dict(playback="cancelled"), "control_response"),
        (dict(reply="fixture", llm_calls=1), "control_call"),
        (
            dict(admitted=True, llm_calls=1, path="PATH_TYPE_SLOW_LLM"),
            "control_admission",
        ),
    ],
)
def test_control_priority(changes, stage):
    batch = bank()
    k = next(k for k, c in batch[0].items() if c["pair"] == 0 and not c["request"])
    trial(batch, k, report.INITIAL, **changes)
    assert observe(batch, k).stage == stage


@pytest.mark.parametrize(
    ("label", "changes", "stage"),
    [
        ("room_off", {}, "post_count"),
        ("off", dict(posts=[], confirmed=False), "history_or_change_without_post"),
        ("none", dict(secondary=True, multi_rate_gate=None), "secondary_unverified"),
        ("none", dict(failure="fixture"), "other_rejection"),
    ],
)
def test_no_implicit_cause_for_incomplete_receipts(label, changes, stage):
    batch = bank()
    k = next(iter(batch[0]))
    trial(batch, k, report.INITIAL, label, **changes)
    obs = observe(batch, k)
    assert obs.stage == stage
    assert ("first_failure" in obs.markers) == ("failure" in changes)


def test_bad_truth_table_and_histogram_cannot_grant_credit():
    cases, events, reads, rows = batch = bank()
    k = next(iter(cases))
    trial(batch, k, report.INITIAL)
    ok = observe(batch, k)
    for dropped, code in [
        ({"first_full_transition"}, "ba10_hit"),
        ({"first_full_hit", "first_full_transition"}, "ba10_first"),
        ({"first_full"}, "ba10_evidence"),
        ({"published"}, "ba10_evidence"),
    ]:
        with pytest.raises(Invalid, match=code):
            stages.observe(
                cases[k], events[k], reads, rows, (ok.waves - dropped, ok.totals)
            )
    for field in ("kind", "primary_used", "reread_unused", "shadow"):
        details = ok.details.copy()
        del details[field]
        with pytest.raises(Invalid, match="ba10_balance"):
            stages.histogram([ok._replace(details=details)])
    with pytest.raises(Invalid, match="ba10_balance"):
        stages.histogram([ok._replace(lexical="unpublished")])


@pytest.mark.parametrize("fault", ["root_link", "out_link", "outside", "name"])
@pytest.mark.parametrize("verify", [False, True])
def test_target_boundary_for_write_and_verify(tmp_path, fault, verify):
    root = tmp_path.resolve() / "lab"
    root.mkdir()
    out = root / "ba10l-test.json"
    if fault == "root_link":
        link = root.parent / "other"
        link.symlink_to(root, target_is_directory=True)
        root, out = link, link / out.name
    elif fault == "out_link":
        out.symlink_to(root / "other")
    elif fault == "outside":
        out = root.parent / out.name
    else:
        out = root / "any.json"
    pin = None
    if verify:
        out.write_bytes(b"{}")
        pin = report.sha(b"{}")
    with pytest.raises(Invalid, match="ba10_target"):
        report.run(root, out, pin)
    if verify:
        assert out.read_bytes() == b"{}"
    else:
        assert not out.exists()


@pytest.mark.parametrize("fault", ["pin", "reference_link", "drift", "size"])
def test_publication_boundary(tmp_path, monkeypatch, fault):
    root = tmp_path.resolve() / "lab"
    root.mkdir()
    out = root / "ba10l-test.json"
    pin = None
    if fault == "pin":
        pin, code = "A" * 64, "ba10_pin"
    elif fault == "reference_link":
        data = root / "fixture"
        data.write_bytes(b"{}")
        (root / report.REFERENCE).symlink_to(data)
        monkeypatch.setattr(report, "source", lambda: {})
        code = "ea2_input"
    else:
        origins = iter((0, int(fault == "drift")))
        monkeypatch.setattr(report, "source", lambda: next(origins))
        monkeypatch.setattr(report, "payload", lambda *_: b"{}")
        if fault == "size":
            monkeypatch.setattr(report.base.sv.tr, "MAX", 1)
        code = "ba10_drift"
    with pytest.raises(Invalid, match=code):
        report.run(root, out, pin)
    assert not out.exists()


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("/sensitive/fixture"),
        ValueError("ba10_private_canary"),
        Invalid("ba10_private_canary"),
        Invalid("invalid_private_canary"),
    ],
)
def test_cli_never_echoes_exception_text(error, monkeypatch, capsys):
    def fail(*_):
        raise error

    monkeypatch.setattr(report, "run", fail)
    assert report.main(["lab", "out"]) == 2
    assert capsys.readouterr() == ("ba10_failed\n", "")


def test_cli_handles_verify_status_and_rejects_abbreviation(
    tmp_path, monkeypatch, capsys
):
    assert report.main([str(tmp_path.resolve()), "wrong-name"]) == 2
    assert capsys.readouterr() == ("ba10_target\n", "")
    pin = "a" * 64
    monkeypatch.setattr(report, "run", lambda _root, _out, p: p)
    assert report.main(["lab", "out", "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    with pytest.raises(SystemExit) as exc:
        report.main(["lab", "out", "--ver", "sensitive"])
    assert exc.value.code == 2
    stdout, stderr = capsys.readouterr()
    assert "sensitive" not in stdout + stderr
