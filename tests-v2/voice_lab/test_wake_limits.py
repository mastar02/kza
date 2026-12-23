"""HC1093. Compare the sweep to explicit weak dominance, including ties."""

from itertools import product

import pytest

from experiment import Invalid
from transfer_acoustics import Frame
import wake_limits as study


def direct(rows, protected, width):
    def covered(p):
        return any(
            all(q[j] >= p[j] for j in range(width)) for k in protected for q in rows[k]
        )

    return {k for k, points in rows.items() if not all(map(covered, points))}


@pytest.mark.parametrize("width", [2, 3])
def test_exhaustive_ties_and_repeated_observations(width):
    cells = list(product((0.0, 0.5, 1.0), repeat=3))
    rows = {str(i): (p, p) for i, p in enumerate(cells)}
    for i in range(len(cells)):
        for j in range(i, len(cells)):
            shield = {str(i), str(j)}
            expected = direct(rows, shield, width)
            assert study._frontier(rows, shield, width) == expected


@pytest.mark.parametrize("width", [2, 3])
def test_many_bank_ranks_after_coalescing_frames(width):
    # Six frames per wave, each with simultaneous measurements. Keep ties within and across
    # the two sets, with bank ranks on both sides of powers of two.
    rows = {
        str(i): tuple(
            (
                (3 * i + 7 * j) % 17 / 16,
                (5 * i + 11 * j) % 65 / 64,
                (13 * i + 5 * j) % 33 / 32,
            )
            for j in range(6)
        )
        for i in range(41)
    }
    shield = {str(i) for i in range(1, 41, 4)}
    for samples in (rows, study._peaks(rows)):
        assert len({p[1] for points in samples.values() for p in points}) >= 8
        expected = direct(samples, shield, width)
        assert 0 < len(expected) < len(samples) - len(shield)
        assert study._frontier(samples, shield, width) == expected
        reverse = {k: samples[k][::-1] for k in reversed(samples)}
        assert study._frontier(reverse, shield, width) == expected


def test_joint_rules_have_different_witnesses_and_include_the_or():
    rows = {
        "p": ((0.75, 0.0, 0.0), (0.0, 0.75, 0.0)),
        "q": ((0.25, 1.0, 0.0),),
        "a": ((0.50, 0.50, 0.0),),
        "b": ((0.75, 0.0, 0.0), (0.25, 1.0, 0.0)),
        "c": ((1.0, 0.0, 0.0),),
        "d": ((0.0, 0.0, 0.25),),
        "e": ((0.0, 0.0, 0.0),),
    }
    # A cannot beat p on the maxima. B is covered per frame by p and q.
    result = study._bounds(rows, study._peaks(rows), {"p", "q"})
    assert result == dict(
        either2={"c"},
        frame2={"a", "c"},
        wave2={"b", "c"},
        either3={"c", "d"},
        frame3={"a", "c", "d"},
        wave3={"b", "c", "d"},
    )
    reverse = {k: rows[k][::-1] for k in reversed(rows)}
    assert result == study._bounds(reverse, study._peaks(reverse), {"p", "q"})


@pytest.mark.parametrize("shield", [set(), {"x"}])
def test_refuse_an_empty_or_foreign_reference(shield):
    rows = {"p": ((0.0, 0.0, 0.0),)}
    with pytest.raises(Invalid, match="^hc1093_scope$"):
        study._bounds(rows, study._peaks(rows), shield)


@pytest.fixture
def inventory(monkeypatch):
    cases, frames, events = {}, {}, {}
    zero = Frame(0.0, 0.0, 0.0, 0.0)
    crossing = zero._replace(primary=study.PRIMARY_MIN)
    bank = zero._replace(bank=study.BANK_MIN)
    total = 0

    def add(split, request, control, none):
        nonlocal total
        i = len(cases)
        key = f"wave-{i}"
        tags = ("all", "requests") if request else ("all", "controls")
        if request and (i < 14 or 40 <= i < 74):
            tags += ("f02" if i < 8 or 40 <= i < 60 else "f04",)
        cases[key] = dict(split=split, request=request, control=control, tags=tags)
        t = zero if none else crossing if i % 2 == 0 else bank
        if split != "tune" and none:
            t = t._replace(probe=0.5)
        n = 131 if i < 443 else 130
        frames[key] = (t,) + (zero,) * (n - 1)
        total += n
        events[key] = {"clips": []}

    for s, n, absent in (("tune", 102, 40), ("holdout", 120, 44)):
        for i in range(n):
            add(s, True, None, i < absent)
    controls = [g for g, n in study._CONTROLS.items() for _ in range(n)]
    for s, n, absent in (
        ("tune", 246, 234),
        ("guard", 576, 434),
        ("holdout", 160, 104),
    ):
        for i in range(n):
            add(s, False, controls.pop(0), i < absent)
    assert total == 156963 and not controls
    obj = study.inputs.Bank(cases, {}, frames, {"normal": events})
    calls = []

    def prepare(root):
        calls.append(root)
        return obj

    monkeypatch.setattr(study.inputs, "prepare", prepare)
    monkeypatch.setattr(study.inputs.Bank, "binding", lambda self: study.reference.BANK)
    monkeypatch.setattr(study.panel, "_groups", lambda k, c: c["tags"])
    return obj, calls


def test_tune_alone_does_not_see_other_controls(inventory, tmp_path):
    obj, calls = inventory
    doc = study.evaluate(tmp_path)
    assert calls == [tmp_path] * 3
    assert doc["synthetic_only"] and doc["reverse_equal"]
    assert not any(
        doc[k]
        for k in (
            "production_authorized_by_report",
            "physical_actions_measured",
            "independent_validation",
        )
    )
    assert not any(k in str(doc) for k in obj.cases)
    assert doc["counts"]["tune"]["controls"]["holdout"]["requests"] == dict(
        n=44, either2=0, frame2=0, wave2=0, either3=44, frame3=44, wave3=44
    )
    assert doc["counts"]["tune"]["controls"]["guard"]["controls"]["frame3"] == 434
    assert doc["counts"]["all"]["controls"]["total"]["requests"]["frame3"] == 0
    assert doc["counts"]["all"]["unaddressed"]["total"]["requests"]["wave3"] == 0


@pytest.mark.parametrize(
    "fault,code",
    [
        ("label", "control"),
        ("event", "published"),
        ("count", "census"),
        ("split", "partition"),
        ("source", "source"),
        ("changed", "final"),
        ("protocol", "protocol"),
    ],
)
def test_no_receipt_for_inventory_or_provenance_faults(
    inventory, tmp_path, monkeypatch, fault, code
):
    obj, calls = inventory
    if fault == "label":
        obj.cases["wave-222"]["control"] = "unknown"
    if fault == "event":
        obj.events["normal"]["wave-32"]["clips"] = [{}]
    if fault == "count":
        obj.frames["wave-2"] = obj.frames["wave-2"][:-1]
    if fault == "split":
        obj.cases["wave-1"]["split"] = "holdout"
    if fault == "protocol":
        monkeypatch.setattr(study, "_PROTOCOL", "0" * 64)
    if fault in ("source", "changed"):
        monkeypatch.setattr(
            study.inputs.Bank,
            "binding",
            lambda self: "bad"
            if fault == "source" or len(calls) == 3
            else study.reference.BANK,
        )
        monkeypatch.setattr(study, "_bounds", lambda *args: {"wave2": set()})
    with pytest.raises(Invalid, match="^hc1093_" + code + "$"):
        study.evaluate(tmp_path)


def test_order_guard_compares_more_than_counts(tmp_path, monkeypatch):
    monkeypatch.setattr(
        study, "_pass", lambda root, r: dict(counts={}, observations_sha256=str(r))
    )
    with pytest.raises(Invalid, match="^hc1093_order$"):
        study.evaluate(tmp_path)


@pytest.mark.parametrize("change", ["primary", "bank", "seal", "module"])
def test_source_prerequisites_precede_opening_the_bank(
    inventory, monkeypatch, tmp_path, change
):
    if change == "primary":
        monkeypatch.setattr(study, "PRIMARY_MIN", 0.4)
    if change == "bank":
        monkeypatch.setattr(study, "BANK_MIN", 0.55)
    if change == "seal":
        monkeypatch.setattr(study.reference, "BANK", "a" * 64)
    if change == "module":
        monkeypatch.setattr(
            study.inputs, "__file__", str(tmp_path / "background_inputs.py")
        )
    code = "module" if change == "module" else "baseline"
    with pytest.raises(Invalid, match="^hc1093_" + code + "$"):
        study.evaluate(tmp_path)
    assert not inventory[1]


def test_unprotected_scores_do_not_calibrate_the_decision():
    rows = {
        "ctrl": ((0.25, 0.75, 0.25), (0.25, 0.25, 0.75)),
        "req": ((0.25, 0.50, 0.50),),
    }
    frozen = study._bounds(rows, study._peaks(rows), {"ctrl"})
    rows["another"] = ((1.0, 1.0, 1.0), (0.25, 0.5, 0.5))
    measured = study._bounds(rows, study._peaks(rows), {"ctrl"})
    assert frozen["frame3"] == {"req"}
    assert all(measured[k] == v | {"another"} for k, v in frozen.items())
