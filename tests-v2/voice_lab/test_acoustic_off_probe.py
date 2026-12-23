"""AP955. Invented vectors, synthetic OFF identities and the frozen WE1 oracle."""

from copy import deepcopy
import json

import numpy as np
import pytest

import acoustic_off_probe as probe
import encoded_off_score as we1
from experiment import Invalid
from test_encoded_off_score import CASES, REGIMES, TWIN, inputs

VIEWS = (("mean", 768), ("thirds", 4608), ("eighths", 6144))


@pytest.fixture(scope="module")
def mean():
    x, rows = inputs()
    features = x[:, :768].copy()
    features.setflags(write=False)
    return features, rows


@pytest.mark.parametrize("view,width", VIEWS)
def test_all_margins_and_gates_match_we1_in_every_fold(mean, view, width):
    _, rows = mean
    rng = np.random.default_rng(955)
    x = rng.standard_normal((960, width), dtype=np.float32)
    x[:, 0] = 5
    x[:, 1] *= 1e-8
    # A control collides with four targets in this view only. This forces
    # an informative positive gate even with more columns than fit rows.
    x[[1, 2, 4, 6]] = x[0]
    for i, c in enumerate(CASES):
        if c.group == "removed_quote" and not c.target:
            x[i] = x[i - 1]
    x.setflags(write=False)
    cases, _ = probe._inputs(view, x, rows, x)
    expected = we1._predictions(x, cases)
    order = np.r_[rng.permutation(960), 7, 7, 3]
    observed, margins, cut = probe._predictions(x, cases, x[order])
    assert tuple(observed) == REGIMES
    for regime in REGIMES:
        for actual, reference in zip(observed[regime], expected[regime], strict=True):
            assert actual.dtype == np.float64
            np.testing.assert_array_equal(actual, reference)
    scores, gates = expected["all_fit"]
    assert type(cut) is float and cut > 0 and np.all(gates == cut)
    np.testing.assert_array_equal(margins, scores[order])
    assert not np.shares_memory(margins, scores)


@pytest.mark.parametrize("view,width", VIEWS)
def test_complete_pairs_and_alarm_on_a_twin_are_both_visible(view, width):
    x, rows = inputs()
    before = deepcopy(rows)
    features = x[:, :width]
    transfer = features[:4][::-1]
    features.setflags(write=False)
    transfer.setflags(write=False)
    settings = we1.SHAPE
    report, margins, cutoff = probe.evaluate(view, features, rows, transfer)
    assert rows == before and we1.SHAPE == settings
    assert type(cutoff) is float and cutoff == 0.0
    assert margins.shape == (4,) and margins.dtype == np.float64
    np.testing.assert_array_equal(margins > cutoff, [False, True, False, True])
    assert report["settings"]["columns"] == width and report["view"] == view
    assert report["production_authorized_by_report"] is False
    assert report["independent_validation"] is False
    for regime in REGIMES:
        assert report["veto"][regime]["strict"] == [
            "fit_false_alarm",
            "validation_false_alarm",
        ]
        for split, n in (("fit", 12), ("validation", 8)):
            parts = report[regime][split]
            main = parts["primary"]
            assert main["pairs"] == 17 * n and parts["extras"]["pairs"] == 7 * n
            for name in ("margin", "strict"):
                counts = main["methods"][name]
                assert counts["true_positives"] == counts["true_negatives"] == 17 * n
                assert counts["false_positives"] == counts["false_negatives"] == 0
                assert counts["complete_pairs"] == 17 * n
                assert main["changes"][name + "_vs_turbo"] == dict(
                    pairs_gained=3 * 17 * n // 4,
                    pairs_lost=0,
                    target_gained=17 * n // 2,
                    target_lost=0,
                    contrast_added=0,
                    contrast_removed=17 * n // 2,
                )
                twin = parts["extras"]["by_group"]["removed_quote"]["methods"][name]
                assert (
                    twin["both"]
                    == twin["false_positives"]
                    == twin["true_positives"]
                    == n
                )
                assert twin["complete_pairs"] == twin["true_negatives"] == 0
                assert parts["extras"]["methods"][name]["false_alarms"] == n
            for group in ("state", "why", "intonation", "papa", "no_apagues"):
                cell = (main["by_group"] | parts["extras"]["by_group"])[group]
                turbo = cell["methods"]["turbo"]
                assert cell["pairs"] == n
                assert turbo["false_positives"] == turbo["false_negatives"] == n // 2
                assert turbo["complete_pairs"] == n // 4
                assert cell["methods"]["strict_and_turbo"]["complete_pairs"] == n // 2
    payload = json.dumps(report, allow_nan=False)
    assert report == json.loads(payload)
    assert all(t not in payload for t in (rows[0]["wave"], rows[0]["id"], "weights"))


def test_transfer_never_fits_validation_extras_or_turbo_and_keeps_ties(mean):
    x, original = mean
    x = x.copy()
    x[1, 0] = 1  # An in-fit control now shares the target's vector.
    transfer = x[[0, 1, 3, 0]]
    _, scores, gate = probe.evaluate("mean", x, original, transfer)
    assert gate > 0 and gate == scores[0] == scores[1] == scores[-1]
    assert not (scores > gate).any()
    rows = deepcopy(original)
    for i, c in enumerate(CASES):
        if c.split != "fit" or not c.primary:
            x[i] = 1000
        rows[i]["turbo"] = not rows[i]["turbo"]
    report, changed, cutoff = probe.evaluate("mean", x, rows, transfer[::-1])
    assert cutoff == gate
    np.testing.assert_array_equal(changed, scores[::-1])
    assert report["all_fit"]["fit"]["primary"]["methods"]["strict"]["both"] == 0


def test_template_embargo_and_veto_on_abstention_even_with_no_transfer(mean):
    base, rows = mean
    x = np.zeros_like(base)
    for i, c in enumerate(CASES):
        x[i, c.pair] = base[i, 0]
    report, margins, gate = probe.evaluate("mean", x, rows, x[:0])
    assert margins.shape == (0,) and margins.dtype == np.float64 and gate == 0.0
    for split in ("fit", "validation"):
        held = report["leave_one_template_out"][split]["primary"]
        full = report["all_fit"][split]["primary"]
        assert held["methods"]["strict"]["neither"] == held["pairs"]
        assert full["methods"]["strict"]["complete_pairs"] == full["pairs"]
    assert report["veto"]["leave_one_template_out"]["strict"] == [
        "fit_no_detection",
        "validation_no_detection",
    ]


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("wrong_view", "ap955_view"),
        ("view_subclass", "ap955_view"),
        ("layout", "ap955_features"),
        ("columns", "ap955_features"),
        ("double", "ap955_features"),
        ("nan", "ap955_features"),
        ("extra_axis", "ap955_transfer"),
        ("infinite", "ap955_transfer"),
        ("wrong_width", "ap955_transfer"),
        ("dtype", "ap955_transfer"),
        ("metadata", "ap955_transfer"),
        ("tuple", "ap955_size"),
        ("short", "ap955_size"),
        ("order", "we1_row"),
        ("integer", "we1_row"),
        ("extra", "we1_row"),
        ("digest", "we1_row"),
        ("reuse", "we1_duplicate_wave"),
        ("twin_wave", "we1_twin"),
        ("twin_bytes", "we1_twin"),
        ("twin_turbo", "we1_twin"),
    ],
)
def test_invalid_inputs_fail_before_any_training(mean, monkeypatch, fault, reason):
    x, rows = mean[0].copy(), deepcopy(mean[1])
    transfer, view = x[:3].copy(), "mean"
    if fault == "wrong_view":
        view = "fourths"
    elif fault == "view_subclass":
        view = np.str_("mean")
    elif fault == "layout":
        view = "eighths"
    elif fault == "columns":
        x = x[:, :-1]
    elif fault == "double":
        x = x.astype(float)
    elif fault == "nan":
        x[-1, -1] = np.nan
    elif fault == "extra_axis":
        transfer = transfer[None]
    elif fault == "infinite":
        transfer[-1, -1] = np.inf
    elif fault == "wrong_width":
        transfer = transfer[:, :-1]
    elif fault == "dtype":
        transfer = transfer.astype(float)
    elif fault == "metadata":
        transfer = transfer.view(np.dtype("f4", metadata={"hidden": True}))
    elif fault == "tuple":
        rows = tuple(rows)
    elif fault == "short":
        x = x[:-1]
    elif fault == "order":
        rows[-1], rows[-2] = rows[-2], rows[-1]
    elif fault == "integer":
        rows[-1]["turbo"] = 1
    elif fault == "extra":
        rows[-1]["label"] = "synthetic"
    elif fault == "digest":
        rows[-1]["wave"] = "X" * 64
    elif fault == "reuse":
        rows[-1]["wave"] = rows[0]["wave"]
    elif fault == "twin_wave":
        rows[TWIN + 1]["wave"] = "f" * 64
    elif fault == "twin_bytes":
        x[TWIN + 1, -1] = -0.0
    else:
        rows[TWIN + 1]["turbo"] = not rows[TWIN]["turbo"]
    monkeypatch.setattr(probe, "_predictions", lambda *_: pytest.fail("fit"))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        probe.evaluate(view, x, rows, transfer)


@pytest.mark.parametrize("side", ["hits", "both", "empty"])
def test_vetoes_when_only_extra_templates_fire_or_nothing_does(side):
    # Extras never rescue an unusable primary detector.
    hit = np.array(
        [
            not c.primary
            and c.group != we1.TWIN
            and side != "empty"
            and (c.target or side == "both")
            for c in CASES
        ],
        dtype=np.bool_,
    )
    margins = hit.astype(float)
    summary, veto = probe._summary(CASES, hit, margins, np.zeros_like(margins))
    for split, parts in summary.items():
        assert parts["primary"]["methods"]["strict"]["target_hits"] == 0
        assert bool(parts["extras"]["methods"]["strict"]["target_hits"]) == (
            side != "empty"
        )
        for reasons in veto.values():
            assert f"{split}_no_detection" in reasons
            assert (f"{split}_false_alarm" in reasons) == (side == "both")
