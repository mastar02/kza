"""LM1 fit checks using generated arrays and the frozen track metadata only."""

import hashlib
import math
from dataclasses import replace
from importlib import import_module
from pathlib import Path

import pytest

import wake_contrast_fit as base
import wake_nonlinear_fit as net
from experiment import Invalid

np = pytest.importorskip("numpy")
lm = import_module("mel_causal")
training = import_module("mel_causal_fit")


def tracks():
    return [
        base.Track(voice, index, item.role, profile, 30 * lm.FRAME + 83, 1.0)
        for voice in range(3)
        for index, item in enumerate(base.inventory())
        for profile in base.PROFILES
    ]


def signal(rng):
    return (
        rng.integers(-8000, 8000, base.STEPS * lm.FRAME, dtype=np.int16).astype(
            np.float32
        )
        / 32768
    )


def test_frozen_recipe_and_voice_whitelist(monkeypatch):
    recipe = lm.recipe()
    assert recipe["seed"] == 20261216 and recipe["voices"] == [
        "es_AR-daniela-high",
        "es_MX-ald-medium",
        "es_ES-sharvard-medium",
    ]
    assert recipe["profiles"] == ["direct", "reflected", "media"]
    assert recipe["model"]["export"] == "fixed_f64le"
    assert recipe["threshold"] == 0.9 and recipe["training"]["epochs"] == 32
    names = training.name_controls.voice_hashes().keys()
    # A local text file stands in for all six assets. No real model is opened.
    fixture = Path(__file__).resolve()
    paths = dict.fromkeys(names, fixture)
    with pytest.raises(Invalid, match="mel_voice_changed"):
        training._voices(paths)
    pins = dict.fromkeys(names, hashlib.sha256(fixture.read_bytes()).hexdigest())
    monkeypatch.setattr(training.name_controls, "voice_hashes", lambda: pins)
    selected, checked, _ = training._voices({**paths, "unused": object()})
    assert selected == paths and checked == pins and len(selected) == 6
    paths.pop(next(iter(paths)))
    with pytest.raises(Invalid, match="mel_voice_inventory"):
        training._voices(paths)


def test_capture_hashes_quantized_pcm_and_checks_chunking(monkeypatch):
    pcm = signal(np.random.default_rng(7))
    record = training._Capture()
    assert np.array_equal(record(pcm), lm.features(pcm))
    assert record.pcm.hexdigest() == hashlib.sha256(pcm.astype("<f4")).hexdigest()
    assert len(record.examples) == len(record.hashes) == 1
    with pytest.raises(Invalid, match="mel_training_audio"):
        record(np.zeros_like(pcm))
    with pytest.raises(Invalid, match="mel_training_audio"):
        record(pcm[: -lm.FRAME])
    monkeypatch.setattr(
        lm, "_extract", lambda frames: np.zeros((len(frames), lm.WIDTH))
    )
    with pytest.raises(Invalid, match="mel_frontend_mismatch"):
        record(pcm)


def test_no_pcm_leakage_or_displaced_pairs():
    grid = tracks()
    shape = (len(grid), base.STEPS, lm.WIDTH)
    signals = np.broadcast_to(np.ones(1, dtype=np.float32), shape)
    record = training._Capture()
    record.hashes = [hashlib.sha256(str(i).encode()).digest() for i in range(len(grid))]
    record.examples = [None] * 9
    pin = record.pcm.hexdigest()
    training._check_training(signals, grid, pin, record)
    moved = grid.copy()
    moved[0] = replace(moved[0], onset=moved[0].onset + 1)
    with pytest.raises(Invalid, match="mel_pair_alignment"):
        training._check_training(signals, moved, pin, record)
    with pytest.raises(Invalid, match="incomplete_training_grid"):
        training._check_training(signals, grid[:-1], pin, record)
    with pytest.raises(Invalid, match="mel_training_grid"):
        training._check_training(signals, grid, "0" * 64, record)
    record.hashes[516] = record.hashes[0]
    with pytest.raises(Invalid, match="mel_cross_voice_pcm"):
        training._check_training(signals, grid, pin, record)


def test_full_optimizer_is_repeatable_on_one_batch_of_generated_mels(monkeypatch):
    rng = np.random.default_rng(27)
    grid = tracks()
    pairs, others = net.groups(grid)
    batch = [grid[i] for i in [*pairs[::3][:16].ravel(), *others[:11]]]
    pcms = [signal(rng) for _ in batch]
    features = np.stack([lm.features(pcm) for pcm in pcms])
    features.flags.writeable = False
    head, report = net.estimate(features, batch)
    repeat, second = net.estimate(features, batch)
    assert report == second and report["updates"] == 32
    model = lm._pack(head.center, head.scale, *head.params)
    raw = lm.dumps(model)
    assert raw == lm.dumps(lm._pack(repeat.center, repeat.scale, *repeat.params))
    loaded = lm.loads(raw, hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(training, "WINDOWS", len(batch) * 65)
    check = training._verify_model(loaded, features, head, pcms[:1])
    assert check["windows"] == 43 * 65 and check["stream_frames"] == 76
    assert check["crossing_mismatches"] == 0 and check["max_error"] <= 1e-6


def test_held_out_speaker_is_never_seen_before_calibration(monkeypatch):
    # The first column encodes voice *only* for this estimator double.
    grid = tracks()
    markers = np.array([t.voice for t in grid]).reshape(-1, 1, 1)
    events = []
    real_cut = training.v2.cutoff

    def estimate(x, rows):
        seen = np.unique(x).tolist()
        assert seen == sorted({t.voice for t in rows})
        events.append(seen)
        mean, scale = np.zeros(96), np.ones(96)
        head = net.Head(mean, scale, net.initialize(np.random.default_rng(1)))
        return head, {
            "voices": seen,
            "training_tracks": len(rows),
            "normalization_sha256": net.fingerprint(mean, scale),
        }

    def predict(x, _head):
        assert x.shape == (516, 1, 1)
        voice = np.unique(x).item()
        assert voice not in events[-1] and len(events[-1]) == 2
        return np.full((len(x), 65), voice + 0.5)

    def calibrate(rows, peaks):
        assert events == [[1, 2], [0, 2], [0, 1]]
        np.testing.assert_array_equal(peaks, markers[:, 0, 0] + 0.5)
        events.append("calibrated")
        return real_cut(rows, peaks)

    monkeypatch.setattr(net, "estimate", estimate)
    monkeypatch.setattr(net, "predict", predict)
    monkeypatch.setattr(training.v2, "cutoff", calibrate)
    head, fit = net.calibrate(markers, grid)
    assert events == [[1, 2], [0, 2], [0, 1], "calibrated", [0, 1, 2]]
    monkeypatch.setattr(training.v2, "cutoff", real_cut)
    training._verify_calibration(head, grid, fit)
    with pytest.raises(Invalid, match="mel_cut_changed"):
        training._verify_calibration(head, grid, {**fit, "held_out_logit_cut": 0})
    fit["folds"][0]["fit"]["voices"] = [0, 1]
    with pytest.raises(Invalid, match="mel_fold_changed"):
        training._verify_calibration(head, grid, fit)
    fit["held_out_peaks"][0] += 1
    with pytest.raises(Invalid, match="mel_incomplete_calibration"):
        training._verify_calibration(head, grid, fit)


def test_reject_one_crossing_change_even_with_tiny_absolute_error(monkeypatch):
    arrays = [np.zeros(shape) for shape in lm._SHAPES]
    arrays[1][:] = 1
    arrays[-1][:] = math.log(9)
    model = lm._pack(*arrays)
    head = net.Head(*arrays[:2], tuple(arrays[2:]))
    x = np.zeros((1, 76, 96), dtype=np.float32)
    monkeypatch.setattr(training, "WINDOWS", 65)
    actual = lm._complete_scores(model, x[0])
    assert np.all(actual == lm.GATE)
    actual[23] = np.nextafter(np.float32(lm.GATE), np.float32(0))
    assert 0 < lm.GATE - actual[23] < 1e-6
    monkeypatch.setattr(lm, "_complete_scores", lambda *_: actual)
    with pytest.raises(Invalid, match="mel_reload_mismatch"):
        training._verify_model(model, x, head, [])
