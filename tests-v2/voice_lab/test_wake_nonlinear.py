"""Numerical tests on generated arrays, without voices, checkpoints or WAVs."""

import json
import math
from dataclasses import replace

import experiment as exp
import pytest
import wake_contrast as lab
import wake_contrast_fit as fit
import wake_nonlinear_export as export
import wake_nonlinear_fit as net
import wake_nonlinear_seal as seal

np = pytest.importorskip("numpy")


def tracks():
    return [
        fit.Track(voice, i, item.role, profile, 30 * fit.FRAME + 23, 1.0)
        for voice in range(3)
        for i, item in enumerate(fit.inventory())
        for profile in fit.PROFILES
    ]


def small_set():
    grid = tracks()
    pairs, extra = net.groups(grid)
    return [grid[i] for i in [*pairs[::3][:16].flatten(), *extra[:11]]]


def fresh():
    return net.Head(
        np.linspace(-1, 1, fit.WIDTH),
        np.linspace(0.1, 3, fit.WIDTH),
        net.initialize(np.random.default_rng(2)),
    )


def test_pair_partition_is_complete_matched_and_invariant_to_order():
    grid = tracks()[::-1]
    pairs, extra = net.groups(grid)
    assert len(pairs) == 576 and len(extra) == 396
    assert sorted([*pairs.ravel(), *extra]) == list(range(1548))
    inventory = fit.inventory()
    for a, b in pairs:
        left, right = grid[a], grid[b]
        assert (left.role, right.role) == ("initial", "rival")
        assert (left.voice, left.profile) == (right.voice, right.profile)
        assert inventory[left.item].pair == inventory[right.item].pair
    with pytest.raises(exp.Invalid, match="incomplete_pairs"):
        net.groups(grid[:-1])
    with pytest.raises(exp.Invalid, match="duplicate_pair"):
        net.groups([*grid, grid[-1]])


def test_locked_dropout_is_shared_by_pair_only():
    mask = net.batch_mask(np.random.default_rng(8))
    assert mask.shape == (43, 1, 96)
    assert np.array_equal(mask[:16], mask[16:32])
    assert not np.array_equal(mask[0], mask[32])
    assert set(np.unique(mask)) == {0.0, 1 / (1 - net.DROPOUT)}


def test_causal_predictions_equal_independent_windows_even_with_clipping():
    x = np.random.default_rng(4).normal(size=(1, fit.STEPS, fit.WIDTH))
    head = fresh()
    before = net.predict(x, head)
    assert before.shape == (1, 65)
    w, b, v, c, out, bias = head.params
    for k, window in enumerate(fit.windows(x)[0]):
        z = np.clip((window - head.center) / head.scale, -6, 6)
        h = np.tanh(z @ w + b)
        expected = np.tanh(h.ravel() @ v + c) @ out + bias
        assert before[0, k] == pytest.approx(expected.item(), abs=1e-12)
    x[:, 36:] = -1e5
    after = net.predict(x, head)
    assert np.array_equal(before[:, :25], after[:, :25])
    assert not np.array_equal(before[:, 25:], after[:, 25:])


def test_loss_ignores_transitions_and_targets_the_hard_negative():
    anchors, tails = net.support([small_set()[0]])
    assert np.all(~(anchors & tails))
    scores = np.zeros((3, net.BINS))
    baseline, _ = net.objective(scores, anchors, tails)
    scores[0, ~(anchors | tails)[0]] = 2000
    loss, grad = net.objective(scores, anchors, tails)
    assert loss == baseline
    assert not grad[0, ~(anchors | tails)[0]].any()
    assert np.all(grad[0, anchors[0]] < 0)
    assert np.all(grad[0, tails[0]] > 0)
    scores[1, -1] = 5000
    high, grad = net.objective(scores, anchors, tails)
    assert math.isfinite(high) and high > baseline
    assert grad[1, -1] > grad[2].sum() and grad[1, 0] == 0
    with pytest.raises(exp.Invalid, match="empty_support"):
        net.pooling(scores, np.zeros_like(scores, bool))


def test_exact_gradients_through_all_overlapping_contexts_and_layers():
    rng = np.random.default_rng(17)
    z = rng.normal(size=(5, fit.STEPS, fit.WIDTH))
    params = net.initialize(rng)
    valid, outside = net.support(small_set()[:4:2])
    _, gradients = net.differentiate(z, valid, outside, params)
    for j, (w, g) in enumerate(zip(params, gradients, strict=True)):
        direction = rng.normal(size=w.shape)
        direction /= np.linalg.norm(direction)
        losses = []
        for step in (-1e-5, 1e-5):
            moved = list(params)
            moved[j] = w + step * direction
            losses.append(net.differentiate(z, valid, outside, moved)[0])
        assert (losses[1] - losses[0]) / 2e-5 == pytest.approx(
            float((direction * g).sum()), abs=1e-8
        )


def test_deterministic_training_on_one_toy_batch_and_floor_on_constant_input():
    rows = small_set()
    x = (
        np.random.default_rng(913)
        .normal(0, 0.35, (len(rows), fit.STEPS, fit.WIDTH))
        .astype("f4")
    )
    x[:, :, -1] = 12
    for i, row in enumerate(rows):
        if row.role == "initial":
            x[i, 30:34, :24] += 1
    head, trace = net.estimate(x, rows)
    assert trace["updates"] == 32
    assert trace["epoch_losses"][0] > trace["epoch_losses"][-1]
    assert head.scale[-1] == net.MIN_SCALE
    assert np.allclose(head.center, x.mean(axis=(0, 1), dtype=np.float64))
    assert trace == net.estimate(x, rows)[1]
    x[0, 0, 0] = math.inf
    with pytest.raises(exp.Invalid, match="bad_vectors"):
        net.estimate(x, rows)


def test_no_training_or_normalization_on_excluded_voice(monkeypatch):
    grid = tracks()
    x = np.arange(len(grid))[:, None]
    seen = []

    def estimate(vectors, rows):
        assert [grid[i] for i in vectors[:, 0]] == rows
        voices = {r.voice for r in rows}
        seen.append(voices)
        return fresh(), {"voices": sorted(voices), "training_tracks": len(rows)}

    def predict(vectors, _):
        ids = vectors[:, 0]
        assert {grid[i].voice for i in ids} == set(range(3)) - seen[-1]
        return np.array(
            [[4.0 if grid[i].role == "initial" else -4.0, -8.0] for i in ids]
        )

    monkeypatch.setattr(net, "estimate", estimate)
    monkeypatch.setattr(net, "predict", predict)
    head, report = net.calibrate(x, grid)
    assert seen == [{1, 2}, {0, 2}, {0, 1}, {0, 1, 2}]
    assert head.params[-1].item() == pytest.approx(
        math.log(9) - report["held_out_logit_cut"]
    )
    assert report["calibration_tracks"] == 1548
    seal.verify_cut(json.loads(json.dumps(report)))


def test_corrupt_grid_or_fold_fails_before_estimation(monkeypatch):
    grid = tracks()
    x = np.arange(len(grid))[:, None]
    monkeypatch.setattr(net, "estimate", lambda *_: pytest.fail("leaked voice"))
    with pytest.raises(exp.Invalid, match="incomplete_training_grid"):
        net.calibrate(x, [replace(grid[0], voice=1), *grid[1:]])
    train, test = next(fit.folds(grid))
    train[0], test[0] = test[0], train[0]
    monkeypatch.setattr(fit, "folds", lambda _: [(train, test)])
    with pytest.raises(exp.Invalid, match="speaker_leakage"):
        net.calibrate(x, grid)


@pytest.mark.parametrize(
    "offset,reason", [(1e-4, "onnx_score_drift"), (2e-7, "onnx_gate_drift")]
)
def test_even_a_single_export_error_at_an_interior_window_is_fatal(
    monkeypatch, offset, reason
):
    p = lab.GATE_F32 - 1e-7
    x = np.zeros((2, fit.STEPS, fit.WIDTH), dtype="f4")
    logits = np.full((2, net.BINS), math.log(p / (1 - p)))
    monkeypatch.setattr(net, "predict", lambda *_: logits)
    values = iter([p] * 79 + [p + offset] + [p] * 50)
    monkeypatch.setattr(lab, "detector", lambda _: lambda w: next(values))
    with pytest.raises(exp.Invalid, match=reason):
        export.verify_export(None, x, None)


def test_tiny_real_onnx_roundtrip_without_assets(tmp_path):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime").disable_telemetry_events()
    x = np.random.default_rng(41).normal(size=(2, fit.STEPS, fit.WIDTH)).astype("f4")
    path = tmp_path / export.HEAD
    head = fresh()
    export.export(path, head)
    check = export.verify_export(path, x, head)
    assert check["windows"] == 130 and check["crossing_changes"] == 0
    assert check["max_abs_error"] <= 1e-5
    with pytest.raises(FileExistsError):
        export.export(path, head)
