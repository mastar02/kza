"""HV344 sealed-driver contracts, with generated FA1-shaped inputs only."""

from copy import deepcopy
import json
import os

import pytest

from experiment import Invalid
from hybrid_run import sha
import suggested_audit as runner
from test_factor_score import bank, cube


@pytest.fixture(scope="module")
def replay():
    cases, grid = bank("tune")
    for i, key in enumerate(cases):
        if i % 3:
            grid[key] = [cube(cases[key]["text"], "Nexa, apagá la luz")]
    summary = runner.fa.scorer.summarize(cases, grid)
    report = runner.span.report(cases, grid)
    return report, summary


def test_both_views_bound_to_historical_counters(replay):
    runner._validate(*replay)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("unknown", "hv344_groups"),
        ("scope", "hv344_scope_counts"),
        ("wrong", "hv344_coverage"),
        ("leak", "hv344_range"),
        ("total", "hv344_range"),
        ("bool", "hv344_range"),
        ("cohort", "hv344_counts"),
        ("impossible", "hv344_pair"),
        ("inverse", "hv344_pair"),
        ("partial", "hv344_fields"),
        ("missing", "hv344_suppress"),
        ("later", "hv344_cost"),
        ("extra", "hv344_cost"),
        ("lower", "hv344_cost"),
        ("axis", "hv344_edges"),
    ],
)
def test_final_cell_and_pair_cannot_change(replay, fault, code):
    result, summary = deepcopy(replay)
    panel = result["controls"]["filtered"]["first"]
    cell = panel["cells"]["111"]
    pairs = panel["pairs"]["110_111"]
    cost = cell["suppress"]["dense"]
    if fault == "unknown":
        result["synthetic-item-id"] = result["controls"]
    if fault == "scope":
        result["controls"]["coverage"]["waves"] += 1
    if fault == "wrong":
        result["controls"]["coverage"]["with_cut_words"] += 1
    if fault == "leak":
        cell["extra"] = "synthetic-marker"
    if fault == "total":
        cell["n"] -= 1
    if fault == "bool":
        cell["named_off"] = True
    if fault == "cohort":
        cell["exact_text"] = (
            1 - cell["exact_text"] if cell["exact_text"] in (0, 1) else 0
        )
    if fault == "impossible":
        pairs["dense"]["lost"] = cell["n"] + 1
    if fault == "inverse":
        pairs["identical"]["gained"] += 1
    if fault == "partial":
        del pairs["has_name"]
    if fault == "missing":
        del cell["suppress"]["dense"]
    if fault == "later":
        cost["any_exposed_remaining"] = -1
    if fault == "extra":
        cost["unexpected"] = 0
    if fault == "lower":
        cost["exact_lost"] = cell["n"] + 1
    if fault == "axis":
        summary["filtered"]["controls"]["initial_nexa"]["edges"][-1][0] += 1
    with pytest.raises(Invalid, match=code):
        runner._validate(result, summary)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(runner, "_source", lambda: {"driver": "b" * 40})
    monkeypatch.setattr(runner, "_historical", lambda root: ({}, {}))
    monkeypatch.setattr(runner, "_snapshot", lambda root: 7)
    monkeypatch.setattr(runner, "_split", lambda root, split, a, b: dict(count=1))
    return root


def test_rebuild_and_external_digest(workspace):
    p = workspace / runner.OUTPUT
    pin = runner.run(workspace)
    assert sha(p.read_bytes()) == pin == runner.run(workspace, pin)
    doc = json.loads(p.read_bytes())
    assert doc["synthetic_only"] and doc["retrospective"]
    assert doc["production_authorized_by_report"] is False
    assert doc["actions_measured"] is False
    assert set(doc["groups"]) == {"tune", "guard", "holdout"}
    with pytest.raises(Invalid, match="hv344_new"):
        runner.run(workspace)
    p.write_bytes(runner.fa.encoded(dict(doc, actions_measured=True)))
    with pytest.raises(Invalid, match="hv344_replay"):
        runner.run(workspace, sha(p.read_bytes()))


def test_no_publication_if_inputs_replaced_during_last_split(workspace, monkeypatch):
    seq = iter((7, 8))
    monkeypatch.setattr(runner, "_snapshot", lambda root: next(seq))
    with pytest.raises(Invalid, match="hv344_changed"):
        runner.run(workspace)
    assert not list(workspace.iterdir())


def test_link_and_missing_gpu_guard(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    dest = root / runner.OUTPUT
    os.symlink(root / "absent", dest)
    with pytest.raises(Invalid, match="hv344_new"):
        runner.run(root)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(Invalid, match="hv344_offline"):
        runner._source()


@pytest.mark.parametrize("kind", [ValueError, AssertionError, KeyboardInterrupt])
def test_failure_emits_no_data(capsys, monkeypatch, kind):
    def fail(*a):
        raise kind("escaped-synthetic-note")

    monkeypatch.setattr(runner, "run", fail)
    assert runner.main(["synthetic-folder"]) == 2
    assert capsys.readouterr() == ("", "HV344 failed\n")


@pytest.mark.parametrize(
    "group, field",
    [
        ("controls", "by_cut"),
        ("controls", "any_exposed"),
        ("quote", "exposed"),
        ("all", "initial_nexa"),
        ("off_here", "exact_text"),
    ],
)
def test_missing_historical_metric_must_not_disable_crosscheck(replay, group, field):
    result, summary = deepcopy(replay)
    del summary["filtered"][group][field]
    with pytest.raises(Invalid, match="hv344_anchors"):
        runner._validate(result, summary)


@pytest.mark.parametrize(
    "column,code", [("counts", "hv344_counts"), ("edges", "hv344_edges")]
)
def test_all_cut_history_is_checked_independently(replay, column, code):
    result, summary = deepcopy(replay)
    anchor = summary["raw"]["negated"]["by_cut"]["exposed"][column]
    if column == "counts":
        anchor[-1] += 1
    else:
        anchor[-1][1] += 1
    with pytest.raises(Invalid, match=code):
        runner._validate(result, summary)


@pytest.mark.parametrize(
    "fault, code",
    [
        ("unobserved", "hv344_scope_counts"),
        ("oversized", "hv344_literal"),
        ("exposure", "hv344_exposure"),
    ],
)
def test_literals_still_require_a_valid_subset(replay, fault, code):
    result, summary = deepcopy(replay)
    cohort = result["off_literal"]
    scope = cohort["coverage"]
    if fault == "unobserved":
        scope.update(no_cut=scope["waves"], with_cut=0, with_cut_words=0)
    elif fault == "oversized":
        scope["ref_words"] = summary["coverage"]["off_here"]["ref_words"] + 1
    else:
        cohort["raw"]["first"]["cells"]["000"].update(exposed=1, any_exposed=0)
    with pytest.raises(Invalid, match=code):
        runner._validate(result, summary)
