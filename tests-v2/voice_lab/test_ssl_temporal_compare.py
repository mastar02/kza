"""KS849. Fail closed on mixed masks, missing receipts and reordered outcomes."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import ssl_temporal_compare as lab


def _inputs():
    old = dict(n=10, reference=4, union=5)
    new = dict(n=10, reference=4, union=7)
    pair = dict(n=10, both=4, lost=1, gained=3, neither=2)
    return [dict(ba1={"requests": row}) for row in (old, new, pair)]


def test_paired_masks_allow_an_extra_slice():
    a, b, p = _inputs()
    p["ba1"]["f02"] = {}
    lab._crosscheck(a, b, p)


@pytest.mark.parametrize(
    "index,key",
    [
        (0, "n"),
        (0, "reference"),
        (0, "union"),
        (1, "union"),
        (2, "both"),
        (2, "lost"),
        (2, "gained"),
        (2, "neither"),
    ],
)
def test_pair_cannot_silently_disagree_with_published_coverage(index, key):
    args = _inputs()
    args[index]["ba1"]["requests"][key] += 1
    with pytest.raises(Invalid, match="counts"):
        lab._crosscheck(*args)


@pytest.mark.parametrize("missing", ["group", "bank"])
def test_omission_is_not_an_empty_cell(missing):
    a, b, p = _inputs()
    (p if missing == "bank" else p["ba1"]).clear()
    with pytest.raises(Invalid, match=missing):
        lab._crosscheck(a, b, p)


def test_never_relabel_an_old_acquisition(tmp_path):
    with pytest.raises(Invalid, match="inputs"):
        lab.compare(tmp_path.resolve(), lab.run._BASE, {})


@pytest.mark.parametrize("mutation", ["order", "previous", "neither", "original"])
def test_rebuild_previous_panel_and_bind_every_pair(monkeypatch, mutation):
    a, b, p = _inputs()
    old = dict(threshold=1.0, coverage=a)
    actions = []
    prior = dict(order={"a": "a"}, trace="previous")
    obs = dict(order={"a": "a"}, trace="new", reverse=True)
    fit = dict(fitted=dict(cut=2.0, loose=0.5))
    if mutation == "order":
        obs["order"]["a"] = "b"
    if mutation == "neither":
        p["ba1"]["requests"]["neither"] = 0

    def validate(root, targets, trace, order, reverse):
        assert trace == "new" and reverse
        actions.append("validate")
        return {"a": "b"}

    def score(cases, trace, threshold, guard):
        assert cases == {"a": "b"}
        actions.append(threshold)
        out = (
            deepcopy(old)
            if trace == "previous"
            else dict(threshold=threshold, coverage=b)
        )
        if mutation == "previous" and trace == "previous":
            out["threshold"] = 1
        return out

    def compare(cases, previous, candidate, base, cut):
        assert (previous, candidate, base, cut) == ("previous", "new", 1.0, 2.0)
        actions.append("pair")
        return p

    monkeypatch.setattr(lab.transfer.ssl_traces, "validate", validate)
    monkeypatch.setattr(lab.transfer, "_score", score)
    monkeypatch.setattr(lab.deltas, "compare", compare)
    args = (None, prior, obs, fit, old, {}, {})
    if mutation == "original":
        assert lab._panel(*args)["paired"] == p
        assert actions == ["validate", 1.0, 2.0, 0.5, "pair"]
    else:
        with pytest.raises(
            Invalid, match={"neither": "counts"}.get(mutation, mutation)
        ):
            lab._panel(*args)


@pytest.mark.parametrize("fault", [None, "changed", "different", "calibration", "io"])
def test_two_directions_and_rejections_are_always_audited(monkeypatch, tmp_path, fault):
    root = tmp_path.resolve()
    flags = []
    raw = b"synthetic"
    pin = sha(raw)
    (root / "rc832mh1.json").write_bytes(raw)
    fit = dict(fitted=dict(cut=2.0))
    iterations = {
        d: dict(trace={}, order={}, resources=d) for d in ("forward", "inverse")
    }
    labels = {"classes": [0] * 9}
    monkeypatch.setattr(lab, "_REPORT", pin)
    monkeypatch.setattr(lab.run, "_source", lambda: {})
    monkeypatch.setattr(lab.run.acq.net, "inventory", lambda *_: None)
    monkeypatch.setattr(lab.run.acq, "_targets", lambda *_: {})
    monkeypatch.setattr(lab.transfer, "_corpus", lambda *_: (set(),))
    monkeypatch.setattr(lab.run, "_reference", lambda *_: {})
    monkeypatch.setattr(lab.seals, "read", lambda *_: (fit, iterations))
    monkeypatch.setattr(lab.phases, "verify", lambda *_: labels)
    monkeypatch.setattr(lab.cuts, "passes", lambda *_: fault != "calibration")
    monkeypatch.setattr(
        lab, "_previous", lambda *_: (dict(pins={}, strict={}), iterations)
    )
    monkeypatch.setattr(lab.transfer.ssl_guard, "prepare", lambda *_: None)
    monkeypatch.setattr(lab.transfer, "_paths", lambda *_: {})
    monkeypatch.setattr(
        lab.transfer.ssl_timing,
        "report",
        lambda d, trace: dict(veto=["budget"] if d == "inverse" else []),
    )

    def panel(root, prior, obs, *args):
        flags.append(obs["resources"])
        if len(flags) == 2:
            if fault == "changed":
                (root / "rc832mh1.json").write_bytes(b"other")
            if fault == "io":
                raise OSError("detail")
        return dict(
            strict=dict(veto=["safety"]),
            diagnostic=dict(veto=["diagnostic_only"]),
            paired={"value": int(fault == "different" and len(flags) > 1)},
        )

    monkeypatch.setattr(lab, "_panel", panel)
    if fault in ("changed", "different", "io"):
        reason = {"changed": "drift", "different": "repeat", "io": "file"}[fault]
        with pytest.raises(Invalid, match="ks849_" + reason):
            lab.compare(root, "new", {})
    else:
        report = lab.compare(root, "new", {})
        assert encode(report["training"]) == encode(labels)
        assert report["veto"] == (
            ["internal_coverage"] if fault == "calibration" else []
        ) + ["safety", "inverse_budget"]
        assert report["internal_pass"] is (fault != "calibration")
        assert report["synthetic_only"] is True
        assert report["production_authorized_by_report"] is False
    assert flags == ["forward", "inverse"]
