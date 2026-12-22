"""Synthetic contract tests for retrospective paired scoring. No models."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

import delivery_lost_pair as runner
from experiment import Invalid
from hybrid_run import encode, sha

old = runner.prior


def _fixture():
    names = list(runner._COUNTS) + [
        f"group_{j}" for j in range(65 - len(runner._COUNTS))
    ]
    counts = "control_reply control_effect query_effect attempted changed admitted denied false_confirmation".split()
    panels = {}
    signals = {}
    for name in names:
        n = runner._COUNTS.get(name, 0)
        panel = dict(n=n, closed=n, arms={}, vs_base={})
        asks = dict(n=n, closed=n, arms={})
        for arm in old.lab.ARMS:
            panel["arms"][arm] = dict.fromkeys([*counts, "stable_hit", "timely_hit"], 0)
            if arm != "base":
                panel["vs_base"][arm] = {"stable_hit": dict(gained=0, lost=0)}
            row = {
                k: dict(any=0, both=0, forward_only=0, reverse_only=0) for k in counts
            }
            asks["arms"][arm] = dict(
                v60=row,
                v81=deepcopy(row),
                differences={
                    "changed": dict(any=0, both=0, forward_only=0, reverse_only=0)
                },
                across={
                    "control_reply": dict(
                        only60=0, only81=0, both=0, same_order=0, opposite_only=0
                    )
                },
            )
        panels[name] = panel
        if name in runner._COUNTS:
            signals[name] = asks
    return panels, signals


@pytest.fixture
def paired(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    old_summary, replies = _fixture()

    def evaluate(*data):
        version = data[-1]
        assert version in (60, 81)
        return version, version + 1

    def summary(_cases, _entries, v):
        panel = deepcopy(old_summary)
        if v == 81:
            panel["f12"]["arms"]["wla1"]["stable_hit"] = 3
        return dict(groups=panel)

    def report(_, __, a, b, left, right):
        assert (a, b, left, right) == (61, 82, 60, 81)
        return dict(groups=replies)

    def recover(root, version, source, grid, vetoes):
        return ({n: sha(n.encode()) for n in old.lab.RECEIPTS}, old_summary, {})

    monkeypatch.setattr(
        old.src,
        "load",
        lambda _: (
            ({}, [], {}, {}),
            {"wla1": {"lost_negation": 6}, "wla2": {"lost_negation": 6}},
        ),
    )
    monkeypatch.setattr(runner, "_recover", recover)
    monkeypatch.setattr(runner, "_provenance", lambda: {"driver": "a" * 40})
    monkeypatch.setattr(runner, "_snapshot", lambda _: 7)
    monkeypatch.setattr(runner.wire, "verify", evaluate)
    monkeypatch.setattr(old.score, "report", summary)
    monkeypatch.setattr(runner.cause, "report", report)
    return root, replies


def test_exact_rebuild_keeps_both_reports_and_blocks_overwrite(paired):
    root, _ = paired
    seal = runner.run(root)
    stored = runner._stored(root / runner.DIRECTORY, seal)
    idx = json.loads(stored[runner.INDEX])
    assert idx["policy"] == {"60": "FJ1", "81": "PJ87"}
    assert {
        int(k): v["index"] for k, v in idx["original"].items()
    } == runner.ACQUISITIONS
    for raw in stored.values():
        payload = json.loads(raw)
        for flag in (
            "retrospective",
            "synthetic_only",
            "original_veto_retained",
            "wake_assumed",
        ):
            assert payload[flag] is True
        for flag in (
            "production_authorized_by_report",
            "physical_actions_measured",
            "independent_validation",
            "audio_read_from_house",
        ):
            assert payload[flag] is False
    doc = json.loads(stored[runner.EFFECTS])
    for table, n in (
        (doc["historical_fj1_81"], 0),
        (doc["by_release"]["60"], 0),
        (doc["by_release"]["81"], 3),
    ):
        assert table["f12"]["arms"]["wla1"]["stable_hit"] == n
    assert runner.run(root, seal) == seal
    with pytest.raises(Invalid, match="wk340_new"):
        runner.run(root)
    # A rebuilt, self-consistent digest over a changed display is insufficient.
    folder = root / runner.DIRECTORY
    raw = encode(dict(doc, production_authorized_by_report=True))
    (folder / runner.EFFECTS).write_bytes(raw)
    idx["outputs"][runner.EFFECTS] = sha(raw)
    (folder / runner.INDEX).write_bytes(encode(idx))
    with pytest.raises(Invalid, match="wk340_replay"):
        runner.run(root, sha(encode(idx)))


@pytest.mark.parametrize("field", ["batches", "inputs", "source"])
def test_last_change_leaves_no_report(paired, monkeypatch, field):
    root, _ = paired
    if field == "batches":
        recover = runner._recover

        def changed(*a):
            slots, s, r = recover(*a)
            if a[1] == 81:
                slots[old.lab.RECEIPTS[-1]] = "a" * 64
            return slots, s, r

        monkeypatch.setattr(runner, "_recover", changed)
    elif field == "inputs":
        stamps = iter((7, 8))
        monkeypatch.setattr(runner, "_snapshot", lambda _: next(stamps))
    else:
        stamps = iter(({"driver": "a" * 40}, {"driver": "b" * 40}))
        monkeypatch.setattr(runner, "_provenance", lambda: next(stamps))
    with pytest.raises(
        Invalid, match="wk340_batches" if field == "batches" else "wk340_drift"
    ):
        runner.run(root)
    assert not (root / runner.DIRECTORY).exists()


def test_recover_rejects_rebuilt_difference_and_never_accepts_a_target(monkeypatch):
    cache = {"one": b"prior"}

    def stored(path, digest):
        assert path.name == "wk334-house-81" and digest == runner.ACQUISITIONS[81]
        return cache

    def rebuild(root, version, source, grid, vetoes, target, stored):
        assert target is None and cache is stored and version == 81
        return {"one": b"changed"}

    monkeypatch.setattr(old, "_stored", stored)
    monkeypatch.setattr(old, "_materialize", rebuild)
    with pytest.raises(Invalid, match="wk340_original"):
        runner._recover(Path("synthetic"), 81, {"original": {}}, (), {})


@pytest.mark.parametrize(
    ("version", "group", "metric", "code"),
    [
        (60, "f12", "stable_hit", "wk340_policy"),
        (81, "controls", "stable_hit", "wk340_policy"),
        (81, "actions", "stable_hit", "wk340_policy"),
        (81, "f02_variants", "stable_hit", "wk340_policy"),
        (81, "f12", "changed", "wk340_change"),
        (81, "references", "admitted", "wk340_change"),
        (81, "all", "false_confirmation", "wk340_change"),
    ],
)
def test_reinterpretation_cannot_buy_credit_elsewhere(version, group, metric, code):
    before, _ = _fixture()
    after = deepcopy(before)
    after.setdefault(group, {})
    if group not in before:
        key = "group_1"
        before[group] = before.pop(key)
        after[group] = after.pop(key)
    after[group]["arms"]["reference"][metric] = 1
    with pytest.raises(Invalid, match=code):
        runner._effects(before, after, version)


@pytest.mark.parametrize(
    ("column", "metric", "counter", "value", "code"),
    [
        ("v60", "control_reply", "any", 1, "wk340_totals"),
        ("v81", "attempted", "any", 1, "wk340_totals"),
        ("across", "control_reply", "both", 1, "wk340_across"),
        ("across", "control_reply", "opposite_only", 1, "wk340_across"),
        ("differences", "changed", "reverse_only", 1, "wk340_overlap"),
        ("v81", "changed", "both", True, "wk340_replies"),
        ("v81", "admitted", "any", -1, "wk340_replies"),
    ],
)
def test_refuse_bad_aggregates_before_publication(
    paired, column, metric, counter, value, code
):
    root, signals = paired
    signals["cancelled"]["arms"]["reference"][column][metric][counter] = value
    with pytest.raises(Invalid, match=code):
        runner.run(root)
    assert not (root / runner.DIRECTORY).exists()


def test_failed_cli_does_not_echo_text(capsys, monkeypatch):
    def explode(*_):
        raise Invalid("synthetic-marker")

    monkeypatch.setattr(runner, "run", explode)
    assert runner.main(["synthetic-marker"]) == 2
    assert capsys.readouterr() == ("", "WK340 failed\n")
