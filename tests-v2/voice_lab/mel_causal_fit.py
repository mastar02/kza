"""Training side of LM1. No evaluation manifest, P12 or embedding model inputs."""

from __future__ import annotations

import hashlib
import json
import math
import platform
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path

import numpy as np

import corpus
import experiment as exp
import mel_causal as lm
import name_controls
import wake_contrast_fit as base
import wake_contrast_v2 as v2
import wake_nonlinear_fit as net
from experiment import require

TRACKS = 1548
WINDOWS = 100620
SOURCES = (
    "MEL_CAUSAL.md",
    "mel_causal.py",
    "mel_causal_fit.py",
    "wake_contrast_fit.py",
    "wake_contrast_v2.py",
    "wake_nonlinear_fit.py",
    "corpus.py",
    "experiment.py",
    "name_controls.py",
    "measure.py",
)


def recipe():
    original = net.recipe()
    require(
        (base.FRAME, base.HZ, base.WIDTH, base.WINDOW, base.STEPS)
        == (lm.FRAME, lm.HZ, lm.WIDTH, lm.WINDOW, 76)
        and (net.HIDDEN, net.CONTEXT, net.MIN_SCALE, net.CLIP)
        == (lm.HIDDEN, lm.CONTEXT, lm.MIN_SCALE, lm.CLIP)
        and float(np.float32(base.GATE)) == lm.GATE
        and original["voices"] == [name for name, _, _ in corpus.VOICES["tune"]]
        and original["utterances"] == 172,
        "mel_recipe_changed",
    )
    return {
        **original,
        "schema": lm.SCHEMA,
        "frontend": lm._frontend_recipe(),
        "model": {**original["model"], "export": "fixed_f64le", "score": "f32"},
        "abi_sha256": lm._abi().hex(),
    }


def _dependencies():
    root = Path(__file__).resolve().parent
    return {name: corpus.digest(root / name) for name in SOURCES}


def _versions():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        **{name: version(name) for name in ("scipy", "piper-tts", "onnxruntime")},
    }


def _voices(paths):
    # Deliberately do not stat unrelated paths supplied by a shared launcher.
    expected = name_controls.voice_hashes()
    require(
        isinstance(paths, Mapping)
        and expected.keys() <= paths.keys()
        and all(isinstance(paths[name], (Path, str)) for name in expected)
        and expected.keys()
        == {
            name + ext for name, _, _ in base.VOICES for ext in (".onnx", ".onnx.json")
        },
        "mel_voice_inventory",
    )
    selected = {name: Path(paths[name]) for name in expected}
    for name, path in selected.items():
        require(
            path.resolve() == path
            and path.is_file()
            and corpus.digest(path) == expected[name],
            "mel_voice_changed",
        )
    return selected, expected, exp.stamps(selected)


class _Capture:
    """Verify frame-by-frame and batch extraction without retaining the bank."""

    def __init__(self):
        self.pcm = hashlib.sha256()
        self.hashes = []
        self.examples = []

    def __call__(self, pcm):
        frames = lm._frames(pcm)
        require(
            len(frames) == base.STEPS and (np.ptp(frames, axis=1) > 0).all(),
            "mel_training_audio",
        )
        raw = pcm.astype("<f4", copy=False)
        self.pcm.update(raw)
        self.hashes.append(hashlib.sha256(raw).digest())
        # Replay one signal per voice and profile through the serialized model.
        if (len(self.hashes) - 1) % (TRACKS // 3) < 3:
            self.examples.append(pcm.copy())
        vectors = lm._extract(frames)
        front = lm._Front()
        streaming = np.concatenate([front.consume(frame[None]) for frame in frames])
        require(np.array_equal(vectors, streaming), "mel_frontend_mismatch")
        return vectors


def _check_training(vectors, tracks, pcm_hash, capture):
    v2.check_tracks(tracks)
    require(
        len(tracks) == len(capture.hashes) == TRACKS
        and capture.pcm.hexdigest() == pcm_hash
        and len(capture.examples) == 9
        and vectors.shape == (TRACKS, base.STEPS, lm.WIDTH)
        and vectors.dtype == np.float32
        and np.isfinite(vectors).all()
        and all(
            30 * lm.FRAME <= t.onset < 31 * lm.FRAME
            and math.isfinite(t.rate)
            and 0 < t.rate < 2
            for t in tracks
        ),
        "mel_training_grid",
    )
    owners = {}
    for row, digest in zip(tracks, capture.hashes, strict=True):
        require(
            owners.setdefault(digest, row.voice) == row.voice, "mel_cross_voice_pcm"
        )
    pairs, _ = net.groups(tracks)
    require(
        all(
            (tracks[a].rate, tracks[a].onset) == (tracks[b].rate, tracks[b].onset)
            for a, b in pairs
        ),
        "mel_pair_alignment",
    )


def _verify_calibration(head, tracks, fit):
    peaks = np.asarray(fit["held_out_peaks"], dtype=np.float64)
    require(
        peaks.shape == (TRACKS,)
        and np.isfinite(peaks).all()
        and fit["held_out_peaks_sha256"] == net.fingerprint(peaks)
        and fit["shifted_weights_sha256"] == net.fingerprint(*head.params)
        and fit["final"]["normalization_sha256"]
        == net.fingerprint(head.center, head.scale)
        and fit["final"]["voices"] == [0, 1, 2]
        and fit["final"]["training_tracks"] == TRACKS,
        "mel_incomplete_calibration",
    )
    cut, replay = v2.cutoff(tracks, peaks)
    require(
        cut == fit["held_out_logit_cut"]
        and fit["intercept_shift"] == math.log(base.GATE / (1 - base.GATE)) - cut
        and len(fit["folds"]) == 3,
        "mel_cut_changed",
    )
    for expected, fold in zip(replay["folds"], fit["folds"], strict=True):
        voice = expected["held_out"]
        require(
            fold == {**expected, "fit": fold["fit"]}
            and fold["fit"]["voices"] == [v for v in range(3) if v != voice]
            and fold["fit"]["training_tracks"] == 1032,
            "mel_fold_changed",
        )


def _verify_model(model, vectors, head, examples):
    logits = net.predict(vectors, head)
    reference = np.exp(-np.logaddexp(0, -logits))
    actual = np.stack([lm._complete_scores(model, row) for row in vectors])
    require(
        actual.shape == reference.shape
        and actual.size == WINDOWS
        and np.isfinite(actual).all(),
        "mel_score_shape",
    )
    error = float(np.max(np.abs(actual - reference)))
    mismatches = int(
        np.count_nonzero(
            (actual >= lm.GATE) != (reference.astype(np.float32) >= lm.GATE)
        )
    )
    require(error <= 1e-6 and not mismatches, "mel_reload_mismatch")
    checked = 0
    for pcm in examples:
        stream = lm.Stream(model)
        batch = lm.scores(model, pcm)
        direct = [stream.push(frame) for frame in pcm.reshape(-1, lm.FRAME)]
        require(np.array_equal(batch, direct), "mel_stream_mismatch")
        checked += len(direct)
    return {
        "windows": int(actual.size),
        "max_error": error,
        "crossing_mismatches": mismatches,
        "stream_frames": checked,
        "scores_sha256": hashlib.sha256(actual.astype("<f4", copy=False)).hexdigest(),
    }


def train(paths, session):
    """Synthesize exactly the tune inventory. Freeze calibration before final fit."""
    config, source = recipe(), _dependencies()
    selected, pins, stamps = _voices(paths)
    require(callable(session), "mel_piper_session")
    runtime = _versions()
    capture = _Capture()
    vectors, tracks, pcm_hash = base.training_set(selected, session, capture)
    _check_training(vectors, tracks, pcm_hash, capture)
    vectors.flags.writeable = False
    head, fit = net.calibrate(vectors, tracks)
    _verify_calibration(head, tracks, fit)
    raw = lm.dumps(lm._pack(head.center, head.scale, *head.params))
    pin = hashlib.sha256(raw).hexdigest()
    model = lm.loads(raw, pin)
    check = _verify_model(model, vectors, head, capture.examples)
    require(
        _voices(paths) == (selected, pins, stamps)
        and source == _dependencies()
        and config == recipe(),
        "mel_inputs_changed",
    )
    report = {
        "schema": lm.SCHEMA,
        "synthetic_only": True,
        "production_authorized_by_report": False,
        "recipe": config,
        "dependencies": source,
        "versions": runtime,
        "assets": pins,
        "training_pcm_sha256": pcm_hash,
        "training_vectors_sha256": hashlib.sha256(
            vectors.astype("<f4", copy=False)
        ).hexdigest(),
        "training_tracks": len(tracks),
        "distinct_pcm": len(set(capture.hashes)),
        "model_sha256": pin,
        "model_bytes": len(raw),
        "fit": fit,
        "check": {**check, "frontend_frames": len(tracks) * base.STEPS},
    }
    json.dumps(report, allow_nan=False)
    return model, report
