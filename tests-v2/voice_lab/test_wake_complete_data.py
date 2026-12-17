"""WN5-D. No real files or models. Check split, row integrity and reporting."""

from types import SimpleNamespace as NS

import numpy as np
import pytest

from experiment import Invalid
import wake_complete_data as d


def original(group, role, label):
    return NS(line=NS(group=group, role=role, label=label))


def test_holdout_precedes_perturbations_and_keeps_the_two_profiles_together(
    monkeypatch,
):
    seen = []

    def add(raw, i):
        seen.append((raw, i))
        return b"xx"

    monkeypatch.setattr(d.old.noise, "apply", add)
    first = [
        (original(7, "on", "on"), b"00"),
        (original(8, "payment", "reject"), b"01"),
    ]
    extra = [
        (NS(group=g, role="off_polite", label="off"), raw)
        for g in (1, 9, 17, 2)
        for raw in (b"32", b"99")
    ]
    out = list(d._entries(first, extra))
    assert seen == [(b"01", 1)]
    assert [r[:3] for r in out[:3]] == [
        ("wn2", 0, "held"),
        ("wn2", 1, "train"),
        ("wn4a", 1, "train"),
    ]
    assert [r[2] for r in out[3:]] == ["held"] * 6 + ["train"] * 2
    assert [r[4] for r in out] == ["on", "reject", "reject"] + ["off"] * 8


@pytest.mark.parametrize(
    "role,label",
    [("rival", "on"), ("payment", "off"), ("unknown", "reject"), ("on", "off")],
)
def test_refuse_unregistered_or_changed_targets(role, label):
    with pytest.raises(Invalid):
        list(d._entries([(original(0, role, label), b"aa")], []))
    with pytest.raises(Invalid):
        list(d._entries([], [(NS(group=0, role=role, label=label), b"aa")]))


def _one(i, part="train", raw=b"aa"):
    return "wn2", i, part, "on", "on", raw


def _mock(monkeypatch):
    def take(s, raw, *, fit):
        assert fit is True
        if raw == b"zz":
            return dict(reason="sparse"), None
        return dict(reason="ok"), np.zeros(d.F, np.float32)

    monkeypatch.setattr(d.endpoint, "window", take)


@pytest.mark.parametrize(
    "extra", [b"", bytes(2 * (d.F - 1)), bytes(2 * (d.F - 1 + d.F * d.endpoint.EXTRA))]
)
def test_reject_identical_acquisition_and_downstream_pads(monkeypatch, extra):
    _mock(monkeypatch)
    with pytest.raises(Invalid, match="wn5_repeat"):
        d._extract(None, [_one(0), _one(1, raw=b"aa" + extra)])


def test_closed_signal_cannot_cross_the_holdout_even_with_distinct_suffixes(
    monkeypatch,
):
    _mock(monkeypatch)
    with pytest.raises(Invalid, match="wn5_window_leak"):
        d._extract(None, [_one(0), _one(1, "held", b"bb")])
    with pytest.raises(Invalid, match="wn5_repeat"):
        d._extract(None, [_one(0), _one(0, raw=b"bb")])
    split, _ = d._extract(None, [_one(0), _one(1, raw=b"bb"), _one(2, "held", b"zz")])
    assert split.inventory["repetitions"] == dict(train=1, held=0)
    assert split.inventory["missing"]["held"] == dict(sparse=1)
    assert len(split.train) == 2 and len(split.windows) == 1 and not split.held
    assert split.diagnostics == [("wn2", "on", "on", None)]


@pytest.mark.parametrize(
    "bad", [b"", b"a", bytearray(16), bytes(2 * d.endpoint.FIT_MAX + 2)]
)
def test_invalid_source(bad):
    with pytest.raises(Invalid):
        d._exposures(bad)


@pytest.mark.parametrize(
    "bad",
    [
        np.empty(0, np.float32),
        np.zeros(d.F),
        np.zeros((d.F, 1), np.float32),
        np.full(d.F, np.nan, np.float32),
        np.ones(d.F, np.float32),
        np.zeros(104 * d.F, np.float32),
    ],
)
def test_wrong_clip_geometry(bad):
    with pytest.raises(Invalid):
        d.features(bad)


@pytest.mark.parametrize("wrong", [True, -1, 60, 63])
def test_wrong_group_domain(wrong):
    with pytest.raises(Invalid):
        list(d._entries([(original(wrong, "on", "on"), b"aa")], []))
    with pytest.raises(Invalid):
        list(d._entries([], [(NS(role="on", label="on", group=wrong), b"aa")]))


def test_all_canonical_roles_and_denominators_before_any_synthesis(monkeypatch):
    import wake_complete_bank as bank
    from collections import Counter

    rows = [*d.base.pairs.base.text.grid()[0], *d.base.pairs.grid()[0]]
    extra = bank.text.grid()[0]
    first = [(e, b"aa") for e in rows]
    second = [(e, b"bb") for e in extra]
    monkeypatch.setattr(d.old.noise, "apply", lambda raw, i: raw)
    monkeypatch.setattr(d.base, "bank", lambda r: first)
    monkeypatch.setattr(bank, "verified", lambda *a: second)
    monkeypatch.setattr(d.old.front, "engine", lambda r: None)
    raw = list(d._entries(first, second))
    labels = Counter((g, y) for _, _, g, _, y, _ in raw)
    assert labels == {
        (k, v): z
        for k, n, p in (("train", 7344, 900), ("held", 540, 72))
        for v, z in (("on", p), ("off", p), ("reject", n - 2 * p))
    }
    counts = Counter((s, g, r) for s, _, g, r, _, _ in raw)

    def pack(session, rows):
        assert list(rows) == raw
        eligible = {
            k: {y: labels[k, y] for y in d.model.LABELS} for k in ("held", "train")
        }
        inventory = dict(
            entries=len(raw),
            usable=eligible,
            eligible=eligible,
            missing={"train": {}, "held": {}},
        )
        return NS(
            inventory=inventory,
            diagnostics=[None] * 540,
            train=[None] * 7344,
            held=[None] * 540,
        ), counts

    monkeypatch.setattr(d, "_extract", pack)
    assert d.prepare(None, None, None).inventory["entries"] == 7884
    counts["wn5x", "held", "past"] -= 1
    with pytest.raises(Invalid, match="wn5_inventory"):
        d.prepare(None, None, None)
    second.pop()
    with pytest.raises(Invalid, match="wn5_banks"):
        d.prepare(None, None, None)


def test_diagnostic_separates_unheard_wrong_and_refused():
    p = (0.99, 0.0, 0.01)
    examples = [
        ("wn2", k, y, z)
        for k, y, z in (
            ("on", "on", p),
            ("off", "off", p),
            ("on", "on", None),
            ("payment", "reject", p),
            ("payment", "reject", None),
            ("rival", "reject", (0.5, 0.49, 0.01)),
            ("off", "off", (0.0, 0.989, 0.011)),
        )
    ]
    summary = d.diagnostic(NS(diagnostics=examples), lambda x: x)
    assert summary["total"] == dict(
        n=7,
        closed=5,
        eligible=4,
        correct_direction=1,
        refused_control=1,
        refused_request=1,
        unobserved_request=1,
        unobserved_control=1,
        inverted=1,
        exposed=1,
    )
    assert summary["by_role"]["wn2"]["off"]["inverted"] == 1
    assert d.decision((0.0, 0.99, 0.01)) == "off"


@pytest.mark.parametrize(
    "bad",
    [
        None,
        (0.0, 1.0),
        (0.0, 1.0, 0),
        [1.0, 0.0, 0.0],
        (0.0, 0.0, 0.0),
        (float("nan"), 0.0, 0.0),
        (0.99, -0.1, 0.11),
    ],
)
def test_invalid_outputs_fail_the_whole_evaluation(bad):
    with pytest.raises(Invalid):
        d.decision(bad)
