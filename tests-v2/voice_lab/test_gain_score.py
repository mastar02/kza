"""AG350. Test the join independently of any CPU assets or transcriptions."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
import gain_score as score
from hybrid_run import encode, sha

g = score.capture


def _report():
    return dict(
        groups={k: dict(n=score.SIZES.get(k, 0)) for k in score._groups()},
        veto={"local": {}, "global": dict(native_added_control=1)},
    )


@pytest.fixture
def inventory(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    order = []

    def setup(*_):
        return (
            {"item": {}},
            dict(source=dict(driver=score.ACQUISITION)),
            dict(git="e" * 40),
        )

    def load(_, cases, identity, step, pin):
        order.append(step)
        folder = root / g._label(step)
        info = json.loads(g.stage.locked(folder / g.INDEX, pin))
        assert (
            set(cases) == {"item"} and identity["source"]["driver"] == score.ACQUISITION
        )
        return dict(
            item=dict(event={"sha256": info["manifest"]}, signal=2, stable="f" * 64)
        ), info

    def reduce(cases, runs):
        assert set(cases) == {"item"} and tuple(runs) == g.ORDERS
        for sub in runs.values():
            assert tuple(sub) == g.LEVELS
            for table in sub.values():
                assert tuple(table) == g.PROFILES and all(
                    "item" in x for x in table.values()
                )
        return _report()

    monkeypatch.setattr(score, "_basis", setup)
    monkeypatch.setattr(g, "_load", load)
    monkeypatch.setattr(score.gain_pairs, "report", reduce)
    pins = []
    for step in g.SCHEDULE:
        stream = encode(step)
        index = encode(
            dict(
                events=sha(stream), stable="f" * 64, signals="a" * 64, manifest="b" * 64
            )
        )
        g.stage.store_new(
            root, root / g._label(step), {g.INDEX: index, g.STREAM: stream}
        )
        pins.append(sha(index))
    return root, pins, order


def test_second_pass_must_be_complete_in_inverse_order(inventory):
    root, pins, order = inventory
    ticket = score.run(root, root, root, pins)
    assert order == list(g.SCHEDULE)
    assert len(order) == len(set(order)) == 12
    assert [step[1:] for step in order[:6]] == [
        step[1:] for step in reversed(order[6:])
    ]
    assert score.run(root, root, root, pins, ticket) == ticket
    raw = (root / score.RESULT / score.INDEX).read_bytes()
    doc = json.loads(raw)
    assert doc["report"] == _report() and sha(raw) == ticket
    assert [row["pin"] for row in doc["schedule"]] == pins
    assert doc["synthetic_only"] and not doc["production_authorized_by_report"]
    with pytest.raises(Invalid, match="ag350_existing"):
        score.run(root, root, root, pins)
    with pytest.raises(Invalid):
        score.run(root, root, root, pins, "f" * 64)


@pytest.mark.parametrize(
    "fault", ["pin", "repeat", "empty", "order", "file", "drift", "weak", "alter"]
)
def test_incomplete_inventory_is_never_published(inventory, fault, monkeypatch):
    root, pins, _ = inventory
    if fault == "pin":
        pins[8] = "x" * 64
    if fault == "repeat":
        pins[-1] = pins[1]
    if fault == "empty":
        pins.pop()
    if fault == "order":
        pins.reverse()
    if fault == "file":
        (root / g._label(g.SCHEDULE[-1]) / g.STREAM).write_bytes(b"changed")
    if fault == "alter":

        def changed(*_):
            (root / g._label(g.SCHEDULE[0]) / g.INDEX).write_bytes(b"0")
            return _report()

        monkeypatch.setattr(score.gain_pairs, "report", changed)
    if fault in ("drift", "weak"):
        original = g._load

        def alter(*args):
            table, meta = deepcopy(original(*args))
            if args[-2] == ("reverse", "weak", "local"):
                if fault == "drift":
                    table["item"]["signal"] = 1
                else:
                    meta["manifest"] = "c" * 64
            return table, meta

        monkeypatch.setattr(g, "_load", alter)
    reason = {
        "pin": "ag350_pins",
        "repeat": "ag350_pins",
        "empty": "ag350_pins",
        "order": "ac7_seal",
        "file": "ac7_seal",
        "alter": "ac7_seal",
        "drift": "ag350_rerender",
        "weak": "ag350_weak",
    }[fault]
    with pytest.raises(Invalid, match=reason):
        score.run(root, root, root, pins)
    assert not (root / score.RESULT).exists()


@pytest.mark.parametrize(
    "fault",
    [
        "not_mapping",
        "bad_groups",
        "bad_veto",
        "bad_reason",
        "no_reason",
        "unknown",
        "missing_group",
        "bad_group",
        "missing_count",
        "too_many",
        "no_members",
        "unknown_group",
    ],
)
def test_malformed_counts_fail_before_publishing(monkeypatch, fault):
    p = _report()
    groups = p["groups"]
    if fault == "not_mapping":
        p = 0
    elif fault == "bad_groups":
        p["groups"] = 1
    elif fault == "bad_veto":
        p["veto"] = 0
    elif fault == "bad_reason":
        p["veto"]["local"] = 1
    elif fault == "no_reason":
        p["veto"]["local"] = {"native_added_control": 0}
    elif fault == "unknown":
        p["veto"]["local"] = {"new_reason": 1}
    elif fault == "missing_group":
        del groups["all"]
    elif fault == "bad_group":
        groups["all"] = 0
    elif fault == "missing_count":
        groups["all"] = {}
    elif fault == "too_many":
        groups["holdout"]["n"] = 1205
    elif fault == "no_members":
        p["veto"] = {}
    elif fault == "unknown_group":
        groups["extra"] = {"n": 0}
    monkeypatch.setattr(score.gain_pairs, "report", lambda *_: p)
    with pytest.raises(Invalid, match="ag350_totals"):
        score._summary({}, {})


def test_full_grid_is_checked_against_fixed_denominators():
    assert len(score._groups()) == 36
    assert score.SIZES.keys() <= score._groups()


@pytest.mark.parametrize(
    "field,value", [("controls", -1), ("f02", 28.0), ("all", True), ("references", 79)]
)
def test_denominators_are_exact_integers(monkeypatch, field, value):
    panel = _report()
    panel["groups"][field]["n"] = value
    monkeypatch.setattr(score.gain_pairs, "report", lambda *_: panel)
    with pytest.raises(Invalid, match="ag350_totals"):
        score._summary({}, {})


@pytest.mark.parametrize("changed", [None, "line", "scope", "parent"])
def test_only_scoring_additions_are_allowed(monkeypatch, changed):
    head = "f" * 40
    empty = ({}, dict(source=dict(driver=head)))
    monkeypatch.setattr(g, "_basis", lambda *_: empty)

    def git(_, op, *args):
        if op == "merge-base":
            return head if changed == "parent" else score.ACQUISITION
        assert op == "diff"
        files = [
            f"A\ttests-v2/voice_lab/{prefix}gain_{name}.py"
            for prefix in ("", "test_")
            for name in ("pairs", "score")
        ]
        if changed == "line":
            files.append("M\ttests-v2/voice_lab/gain_frames.py")
        if changed == "scope":
            files[-1] = files[-1].replace("score", "capture")
        return "\n".join(files)

    monkeypatch.setattr(g.fj, "git", git)
    if changed:
        with pytest.raises(Invalid, match="ag350_producer"):
            score._basis(None, None, None)
    else:
        _, producer, scorer = score._basis(None, None, None)
        assert producer["source"]["driver"] == score.ACQUISITION
        assert scorer["git"] == head == empty[1]["source"]["driver"]
