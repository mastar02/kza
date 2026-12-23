"""KS843. Synthetic logits and OOF values, without an encoder or model."""

from dataclasses import replace
import math
import struct

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import ssl_temporal_cuts as cuts
import ssl_transfer as transfer
import test_ssl_probe
import test_ssl_transfer

# Reuse the synthetic WN3 fixtures used by the KS819 and KS825 contracts.
training = test_ssl_probe.training
learned = test_ssl_transfer.learned

FOLDS = [sha(bytes([i])) for i in range(9)]
FINAL = sha(b"final")
NEGATIVE = ("rival", "bare", "quote")


def test_margin_single_row_matches_all_eight_competitors():
    row = np.array([2, 3, -2, 0, 1, -4, 2, 0, 5], dtype=np.float32)
    row.setflags(write=False)
    expected = 2.0 - math.log(sum(math.exp(v) for v in row[1:]))
    result = cuts.margin(row)
    assert type(result) is float
    assert result == pytest.approx(expected, rel=1e-15)
    assert cuts.margin(row + np.float32(1200)) == result
    assert cuts.margin(np.r_[row[:1], row[:0:-1]]) == result


@pytest.mark.parametrize("sign", [-1, 1])
def test_margin_extremes_and_tied_logits_stay_finite(sign):
    x = float(np.finfo(np.float32).max) * sign
    row = np.full(9, x, dtype=np.float32)
    with np.errstate(all="raise"):
        assert cuts.margin(row) == -math.log(8)
        row[0] = -x
        assert cuts.margin(row) == -2 * x
    # A single tied competitor with seven very small contributions.
    row[:] = [0, 0, *([-60] * 7)]
    assert cuts.margin(row) == pytest.approx(-math.log1p(7 * math.exp(-60)), abs=0)


def test_arrays_require_exact_dtype_shape_and_finite_values(training):
    for dtype, n in ((np.float32, 9), (np.float64, 2916)):
        data = np.zeros(n, dtype=dtype)

        def check(x):
            return (
                cuts.margin(x) if n == 9 else cuts.summarize(training, x, FOLDS, FINAL)
            )

        for item in (
            None,
            data.tolist(),
            data[:-1],
            data[None, :],
            data.astype(np.float64 if n == 9 else np.float32),
            data.view(np.dtype(dtype, metadata={"x": 1})),
            np.ma.array(data),
        ):
            with pytest.raises(Invalid, match="^ks843_(logits|oof)$"):
                check(item)
        for bad in (np.inf, -np.inf, np.nan):
            data[-1] = bad
            with pytest.raises(Invalid, match="^(ks843_logits|ks819_coverage)$"):
                check(data)


def test_fit_receipt_binds_wn3_order_cut_ties_and_original_pins(learned):
    rows, exposures = learned
    scores = np.zeros(2916 * 2, dtype=np.float64)[::2]
    roles = [e.line.role for e, _, _ in rows]
    controls = [i for i, r in enumerate(roles) if r in NEGATIVE]
    positives = [i for i, r in enumerate(roles) if r not in NEGATIVE]
    scores[controls[:12]] = [2, 2, *([1.5] * 7), 1, 1, 1]
    scores[positives[:4]] = [2, math.nextafter(2, 3), 1, math.nextafter(1, 2)]
    scores[positives[-1]] = -0.0
    scores.setflags(write=False)
    raw = struct.pack("<2916d", *scores)
    result = cuts.summarize(rows, scores, FOLDS, FINAL)
    assert result["oof_sha256"] == sha(raw)
    assert result["model_sha256"] == FINAL
    assert result["cut"] == 2.0 and result["loose"] == 1.0
    assert [f["model_sha256"] for f in result["folds"]] == FOLDS
    assert result["by_role"] == {
        r: dict(
            n=324,
            strict=sum(
                v > 2 for v, t in zip(scores.tolist(), roles, strict=True) if t == r
            ),
            loose=sum(
                v > 1 for v, t in zip(scores.tolist(), roles, strict=True) if t == r
            ),
        )
        for r in set(roles)
    }
    assert not cuts.passes(result)
    assert encode(cuts.summarize(rows, scores.copy(), FOLDS, FINAL)) == encode(result)
    source = dict(model=dict(width=768))
    receipt = dict(
        schema=transfer.acq.SCHEMA,
        **transfer.acq.FLAGS,
        source=source,
        tones=FOLDS[:2],
        feature_order=FINAL,
        fitted=result,
        exposures=sha(encode(sorted(exposures))),
    )
    transfer._fit(receipt, source, transfer._corpus(None))


def test_same_predictions_give_byte_identical_ks819_receipt(training, monkeypatch):
    # Only the solver and predictor are doubles. Each test fold receives
    # its own held values, so KS819 also rebuilds the full OOF row order.
    probe = cuts.probe
    scores = np.linspace(-2, 3, 2916, dtype=np.float32)
    features = np.broadcast_to(scores[:, None, None], (2916, 6, 768))
    heads = iter(bytes([i]) for i in range(10))
    monkeypatch.setattr(probe, "_solve", lambda x, y: next(heads))
    monkeypatch.setattr(probe, "_scores", lambda p, x: x[:, 0, 0].astype(np.float64))
    fitted, expected = probe.fit(training, features)
    actual = cuts.summarize(training, scores.astype(np.float64), FOLDS, fitted.digest())
    assert encode(actual) == encode(expected)


@pytest.mark.parametrize("count, passes", [(570, False), (571, True)])
def test_strict_named_target_does_not_veto_or_count_controls(training, count, passes):
    # All three of these roles are class zero, without implying intent.
    named = [
        i
        for i, (e, _, _) in enumerate(training)
        if e.line.role in ("negative", "payment", "retract_off")
    ]
    scores = np.zeros(2916)
    scores[named[:count]] = 0.125
    fitted = cuts.summarize(training, scores, [FINAL] * 9, FINAL)
    assert fitted["cut"] == fitted["loose"] == 0.0
    assert cuts.passes(fitted) is passes
    assert all(f["model_sha256"] == FINAL for f in fitted["folds"])
    for r in NEGATIVE:
        row = fitted["by_role"][r]
        row["strict"] = 1
        assert cuts.passes(fitted) is False
        row["strict"] = 0


def test_diagnostic_recoveries_alone_do_not_meet_the_goal(training):
    scores = np.ones(2916)
    controls = [i for i, (e, _, _) in enumerate(training) if e.line.role in NEGATIVE]
    scores[controls] = 0.0
    scores[controls[-1]] = 1.0
    fitted = cuts.summarize(training, scores, FOLDS, FINAL)
    assert fitted["cut"] == 1.0 and fitted["loose"] == 0.0
    assert sum(r["loose"] for r in fitted["by_role"].values()) == 1945
    assert cuts.passes(fitted) is False


def test_identity_order_is_stricter_than_strata_alone(training):
    e, raw, parts = training[0]
    changed = replace(e, line=replace(e.line, text="modified"))
    other = next(
        i for i, (x, _, _) in enumerate(training) if i and x.line.role == e.line.role
    )
    swapped = training.copy()
    swapped[0], swapped[other] = swapped[other], swapped[0]
    for rows, code in (
        (training[:-1], "ks819_population"),
        ([training[1], *training[1:]], "ks819_strata"),
        (swapped, "ks843_order"),
        ([(changed, raw, parts), *training[1:]], "ks843_order"),
    ):
        with pytest.raises(Invalid, match=f"^{code}$"):
            cuts.summarize(rows, np.zeros(2916), FOLDS, FINAL)


def test_pins_are_nine_ordered_heads_and_one_final_digest(training):
    for folds, pin in (
        (FOLDS[:-1], FINAL),
        (FOLDS + [FINAL], FINAL),
        (tuple(FOLDS), FINAL),
        ([*FOLDS[:-1], True], FINAL),
        ([*FOLDS[:-1], FINAL.upper()], FINAL),
        (FOLDS, None),
        (FOLDS, FINAL + "\n"),
        (FOLDS, "z" * 64),
    ):
        with pytest.raises(Invalid, match="^ks843_pins$"):
            cuts.summarize(training, np.zeros(2916), folds, pin)


def test_missing_or_noninteger_counts_cannot_decide(training):
    fitted = cuts.summarize(training, np.ones(2916), FOLDS, FINAL)
    for count in (True, 0.0, -1, 325):
        fitted["by_role"]["bare"]["strict"] = count
        with pytest.raises(Invalid, match="^ks843_roles$"):
            cuts.passes(fitted)
    del fitted["by_role"]["bare"]
    with pytest.raises(Invalid, match="^ks843_roles$"):
        cuts.passes(fitted)
