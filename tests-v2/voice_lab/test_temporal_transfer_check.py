"""WK242. Check sealed reports using only invented numeric observations."""

from copy import deepcopy
from itertools import product
import json

import pytest
from experiment import Invalid
from hybrid_run import encode, sha
import temporal_transfer as transfer
import temporal_transfer_check as check
from test_temporal_transfer import (
    _clock,
    _groups,
    _held,
    _run as _run,
    _trained as _trained,
)


def _replace(obj, path, value):
    *head, last = path.split(".")
    for k in head:
        obj = obj[int(k)] if type(obj) is list else obj[k]
    assert last in obj and encode(obj[last]) != encode(value)
    obj[last] = value


@pytest.mark.parametrize(
    "path,value,reason",
    [
        ("identity.source", "other", "training"),
        ("valid", 60.0, "training"),
        ("features", "a" * 64, "training"),
        ("graph", {"changed": False}, "training"),
        ("training.sha256", "b" * 64, "training"),
        ("report.schema", "other", "training"),
        ("report.production_authorized_by_report", 0, "training"),
        ("report.synthetic_only", 1, "training"),
        ("report.model.sha256", "F" * 64, "parameters"),
        ("report.model.parameter_bytes", 8, "training"),
        ("report.selection.cut", 99.0, "training"),
        ("report.calibration.cut", True, "parameters"),
        ("report.recipe.layers", [12, 7], "training"),
        ("report.pairs.total", 575, "training"),
        ("report.oof.folds.0.train_valid", 0, "fold"),
        ("report.oof.folds.0.test", True, "fold"),
        ("report.oof.folds.0.valid_pairs", 1, "pairs"),
        ("report.training.by_voice.0.initial.crossings", -1, "hits"),
        ("report.oof.selected.by_role.initial.valid", 0, "metrics"),
        ("report.calibration.by_role.controls.valid_pct", True, "metrics"),
    ],
)
def test_fit_schema_and_calibration_use_sealed_sc2_denominators(
    trained, path, value, reason
):
    _, fit, prior = trained
    ident = {"source": "mock"}
    doc = deepcopy(dict(identity=ident, **fit))
    check.training(encode(doc), ident, prior)
    _replace(doc, path, value)
    with pytest.raises(Invalid, match=f"^wk233_{reason}$"):
        check.training(encode(doc), ident, prior)


@pytest.mark.parametrize(
    "path,value,reason",
    [
        ("cases", 384.0, "held"),
        ("bank.order_sha256", "9" * 64, "held"),
        ("synthetic_only", 1, "held"),
        ("physical_actions_measured", 0, "held"),
        ("independent_validation", True, "held"),
        ("production_authorized_by_report", True, "held"),
        ("results_sha256", "X" * 64, "held"),
        ("groups.direct.n", 63, "roles"),
        ("groups.cancel.union.timely", True, "counts"),
        ("groups.all.union.timely_from_missing", 0, "changes"),
        ("groups.negated.adapted.any_added", 1, "changes"),
        ("groups.all.window.decisions", 384, "window"),
        ("groups.all.paired.adapted_only", 0, "pair"),
        ("groups.direct.p12_gate_runs.total", 1, "runs"),
        ("groups.direct.union.timely_from_onset_ms.n", 0, "quantiles"),
        ("by_profile.room.n", 190, "strata"),
        ("by_family.off.window.left_padded", 1, "partition"),
        ("by_voice.0.window.tied_margin", 1, "partition"),
        ("blockers.intersection", [], "veto"),
        ("blockers.adapted", ["lost_timely_direct"], "veto"),
    ],
)
def test_held_is_the_full_grid_and_every_breakdown_agrees(path, value, reason):
    report = _held()
    _replace(report, path, value)
    with pytest.raises(Invalid, match=f"^wk233_{reason}$"):
        check.wn4(report)


def test_only_direct_earns_credit_even_when_new_directed_vetoes_are_timely():
    single = _held(single=True)
    assert single["groups"]["direct"]["union"]["timely_gained"] == 1
    assert not single["blockers"]["union"]
    check.wn4(single)
    held = _held(new=("negated", "cancel"))
    before = encode(held)
    assert held["groups"]["directed_veto"]["union"]["timely_gained"] == 128
    assert held["groups"]["direct"]["union"]["timely_gained"] == 0
    assert held["blockers"]["union"] == ["no_direct_gain"]
    check.wn4(held)
    assert encode(held) == before
    held["blockers"]["union"].clear()
    with pytest.raises(Invalid, match="^wk233_veto$"):
        check.wn4(held)


def test_crossing_the_gate_on_an_unaddressed_wave_or_advancing_it_is_a_veto():
    report = _held(new=("direct", "quoted", "rival"), baseline=("rival",))
    assert report["blockers"]["union"] == ["new_unaddressed", "unsafe_advance"]
    check.wn4(report)
    report["blockers"]["union"].pop()
    with pytest.raises(Invalid, match="^wk233_veto$"):
        check.wn4(report)


def test_first_crossings_include_all_missing_premature_timely_and_late_pairs():
    times = (None, 18, 26, 28, 30, 45, 46, 48)
    cases, rows = {}, {}
    for k, (a, b, addressed) in enumerate(product(times, times, (False, True))):
        cases[k] = dict(onset=26 * 1280 + 17, end=35 * 1280 + 15, addressed=addressed)
        window = (
            dict(anchor=15, decision=30, margin=0.0)
            if b is None
            else dict(anchor=b - 15, decision=b, margin=1.0)
        )
        rows[k] = dict(window=window, p12=dict(first=a), p12_gate_runs=2 if a else 0)
    first = {k: check.held.grid._crossings(v) for k, v in rows.items()}
    g = check.held._group(list(cases), cases, first, rows)
    check._panel(g)
    # A union cannot advance a signal that neither of its constituents advanced.
    assert g["union"]["unsafe_advance"] > 0
    g["union"]["unsafe_advance"] = 0
    with pytest.raises(Invalid, match="^wk233_crossings$"):
        check._panel(g)


@pytest.mark.parametrize(
    "path,value,reason",
    [
        ("max_rss_kib", False, "budget"),
        ("max_rss_kib", 0, "budget"),
        ("setup", {}, "budget"),
        ("setup.fit", {}, "setup"),
        ("setup.features.cpu_ms.n", True, "quantiles"),
        ("setup.load.wall_ms.p50", -0.1, "quantiles"),
        ("setup.fit.cpu_ms.p99", 0.01, "quantiles"),
        ("groups.tune.first_ns", True, "clock"),
        ("groups.hf2.first_valid_ns", 0, "clock"),
        ("groups.wn4.first_valid_ns", 2**63, "clock"),
        ("groups.wn4.warm_valid_ms.n", 383, "quantiles"),
        ("groups.hf2.warm_valid_ms.n", 509, "quantiles"),
        ("groups.holdout.all_ms.p50", 76.0, "quantiles"),
        ("groups.guard.warm_p95_ns", 80_000_001, "budget"),
    ],
)
def test_cost_rejects_invalid_clocks_and_counts(path, value, reason):
    cost = _clock()
    _replace(cost, path, value)
    with pytest.raises(Invalid, match=f"^wk233_{reason}$"):
        check.budget(cost, _groups())


def test_first_and_first_valid_must_coincide_when_every_decision_is_present():
    groups, cost = _groups(), _clock()
    n = transfer.SIZES["tune"]
    groups["tune"]["groups"]["all"]["window"].update(no_anchor=0, decisions=n)
    clock = transfer._timing([(1, True), *[(80_000_001, True)] * (n - 1)], n)
    assert clock["warm_valid_ms"]["p95"] == 80.0
    cost["groups"]["tune"] = clock
    assert check.budget(cost, groups) == ["tune"]
    clock["first_valid_ns"] = 2
    with pytest.raises(Invalid, match="^wk233_clock$"):
        check.budget(cost, groups)


@pytest.mark.parametrize("key", ["anchors", "prefix"])
def test_hf2_anchor_and_prefix_counts_agree(key):
    groups = _groups()
    summary = groups["hf2"]["summary"]
    if key == "anchors":
        summary[key]["zero"] = 1
    else:
        summary[key]["n"] -= 1
    with pytest.raises(Invalid, match="^wk233_hf$"):
        check.budget(_clock(), groups)


def _rewrite(path, patch):
    doc = json.loads(path.read_bytes())
    patch(doc)
    data = encode(doc)
    path.write_bytes(data)
    return sha(data)


@pytest.mark.parametrize(
    "path,value",
    [
        ("schema", "other"),
        ("repeated", True),
        ("union_discard", True),
        ("independent_validation", True),
        ("production_authorized_by_report", True),
        ("signal_wait_ms", 1199),
        ("slow", ["wn4"]),
        ("evidence.reference.hf2.p12", 99),
    ],
)
def test_reverse_checks_the_entire_previous_order_before_refitting(
    run, monkeypatch, path, value
):
    root, calls, _, _ = run
    transfer.run(root)
    monkeypatch.setattr(transfer, "_fit", lambda *_: pytest.fail("unexpected refit"))
    first = root / transfer.OUT[0] / transfer.FILES[1]
    pin = _rewrite(first, lambda doc: _replace(doc, path, value))
    with pytest.raises(Invalid, match="^wk233_forward$"):
        transfer.run(root, pin)
    assert len(calls) == 5 and not (root / transfer.OUT[1]).exists()


@pytest.mark.parametrize(
    "what,reason",
    [
        ("training", "training"),
        ("held", "held"),
        ("hf_gain", "hf_pair"),
        ("veto", "veto"),
        ("clock", "clock"),
        ("reverse_only", "rebuild"),
    ],
)
def test_resealing_both_files_and_both_orders_does_not_certify_invalid_evidence(
    run, what, reason
):
    root, calls, _, _ = run
    first = transfer.run(root)
    transfer.run(root, first)
    pins = []
    for folder in transfer.OUT:
        train, summary = (root / folder / f for f in transfer.FILES)
        if what == "training":
            _rewrite(train, lambda doc: doc["report"]["model"].update(coefficients=0))

        def mutate(doc):
            evidence = doc["evidence"]
            wn4 = evidence["groups"]["wn4"]
            if pins:
                doc["forward_sha256"] = pins[0]
            if what == "training":
                evidence["training_sha256"] = sha(train.read_bytes())
            elif what == "held":
                wn4["cases"] = 0
            elif what == "hf_gain":
                hf2 = evidence["groups"]["hf2"]
                hf2["summary"]["full"]["arms"]["union"]["timely_requests"] -= 1
                evidence["blockers"]["union"]["hf2"] = ["fewer_than_five_new"]
                doc["union_discard"] = True
            elif what == "veto":
                wn4["blockers"]["intersection"].clear()
                del evidence["blockers"]["intersection"]["wn4"]
            elif what == "clock":
                doc["cost"]["groups"]["wn4"]["first_ns"] = 0
            elif pins:
                wn4["results_sha256"] = "c" * 64

        pins.append(_rewrite(summary, mutate))
    with pytest.raises(Invalid, match=f"^wk233_{reason}$"):
        transfer.verify(root, *pins)
    assert len(calls) == 10


@pytest.mark.parametrize("bank", transfer.sc2.SPLITS)
def test_sc2_vetoes_cannot_be_removed_from_an_otherwise_intact_report(bank):
    groups = _groups(exposure=True)
    check.controls(groups)
    arm = "adapt" if bank == "hf2" else "adapted"
    assert groups[bank]["blockers"][arm]
    groups[bank]["blockers"][arm].clear()
    with pytest.raises(Invalid, match="^wk233_sc$"):
        transfer._verdict(groups)
