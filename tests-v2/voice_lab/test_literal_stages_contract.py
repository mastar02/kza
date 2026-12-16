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
    batch = bank()
    k = next(iter(batch[0]))
    observations = []
    for updates in ({}, dict(dropped=1), dict(detected=1), dict(selected=1, dropped=2)):
        batch[1][k].update(updates)
        observations.append(observe(batch, k))
    hist = stages.histogram(observations)
    assert hist["stages"] == dict(no_detection=2, not_selected=1, not_published=1)
    assert not hist["first"] and not hist["totals"] and not hist["waves"]
    counts = hist["without_publication"]
    assert counts["no_detection"]["waves_with_drop"] == 1
    assert counts["no_detection"]["waves_without_drop"] == 1
    assert counts["not_selected"]["waves_with_drop"] == 1
    assert counts["not_published"]["waves_with_drop"] == 1
    assert counts["not_published"]["drops"] == 2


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
    ]:
        with pytest.raises(Invalid, match=code):
            stages.observe(
                cases[k], events[k], reads, rows, (ok.waves - dropped, ok.totals)
            )
    with pytest.raises(Invalid, match="ba10_balance"):
        stages.histogram([ok._replace(details={})])


@pytest.mark.parametrize(
    "fault",
    [
        "root_link",
        "out_link",
        "outside",
        "name",
        "pin",
        "reference_link",
        "drift",
        "size",
    ],
)
def test_publication_boundary(tmp_path, monkeypatch, fault):
    root = tmp_path.resolve() / "lab"
    root.mkdir()
    out = root / "ba10l-test.json"
    pin = None
    code = "ba10_target"
    if fault == "root_link":
        link = root.parent / "other"
        link.symlink_to(root, target_is_directory=True)
        root, out = link, link / out.name
    elif fault == "out_link":
        out.symlink_to(root / "missing")
    elif fault == "outside":
        out = root.parent / out.name
    elif fault == "name":
        out = root / "any.json"
    elif fault == "pin":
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
    assert "sensitive" not in capsys.readouterr().err
