"""Compare the private CPU wake replay with native scores. Frozen synthetic banks only."""

from __future__ import annotations

import json
import math
import os
import signal
import sys
import time
import wave
from datetime import UTC, datetime
from pathlib import Path

import corpus
import experiment
import recognize
from experiment import Invalid, require

TOLERANCE = 1e-5
HEADS = {"primary": 0.40, "probe": 0.90}
LIMIT = 12 * corpus.HZ
EDGES = (1, 640, 1280, 1281, 1920, LIMIT - 1, LIMIT)


def compare(native, replay, samples):
    """Both heads must agree on absolute score, threshold and first maximum."""
    require(len(native) == len(replay) == len(HEADS), "missing_head")
    deltas = {}
    for (label, gate), a, b in zip(HEADS.items(), native, replay, strict=True):
        for score, frame in (a, b):
            require(
                type(score) in (int, float)
                and 0 <= score <= 1
                and type(frame) is int
                and 1 <= frame <= math.ceil(samples / corpus.FRAME) + 10,
                "invalid_peak",
            )
        require(a[1] == b[1], "peak_position_changed")
        require((a[0] >= gate) == (b[0] >= gate), "threshold_changed")
        error = abs(a[0] - b[0])
        require(error <= TOLERANCE, "score_changed")
        deltas[label] = error
    return deltas


def check_peaks(row, result, recipe, samples):
    require(row["blocks"] == math.ceil(samples / corpus.FRAME), "wrong_block_count")
    require(result is not None and result.recipe == recipe, "missing_replay")
    return compare(
        row["peaks"],
        (
            (result.primary_peak, result.primary_frame),
            (result.probe_peak, result.probe_frame),
        ),
        samples,
    )


def replay_bank(bank, models, cases, rows, recipe):
    import numpy as np
    from nexa_ml.wake_replay import WakeReplay

    require(cases.keys() == rows.keys(), "different_cases")
    elapsed = []
    worst = dict.fromkeys(HEADS, 0.0)
    worker = WakeReplay(models)
    for key, case in cases.items():
        row = rows[key]
        samples = min(case["samples"], LIMIT)
        path = bank / (key + ".wav")
        require(
            row["samples"] == samples
            and row["sha256"] == case["sha256"] == corpus.digest(path),
            "different_input",
        )
        with wave.open(str(path), "rb") as wav:
            pcm = np.frombuffer(wav.readframes(samples), dtype="<i2").astype(np.float32)
        require(pcm.size == samples, "short_input")
        pcm /= 32768.0
        start = time.monotonic()
        result = worker.evaluate(pcm)
        elapsed.append((time.monotonic() - start) * 1000)
        for label, delta in check_peaks(row, result, recipe, samples).items():
            worst[label] = max(worst[label], delta)
    edges = next(iter(rows.values()))["edges"]
    require(set(edges) == {str(n) for n in EDGES}, "missing_boundary")
    for size in EDGES:
        signal = ((np.arange(size) * 997 % 16384) - 8192).astype(np.float32)
        signal /= 32768.0
        signal[-1] = 0.875
        check_peaks(edges[str(size)], worker.evaluate(signal), recipe, size)
    return {
        "pairs": len(elapsed),
        "boundary_samples": EDGES,
        "peak_max_abs_error": worst,
        "replay_ms_p50_p95_p99": np.percentile(elapsed, [50, 95, 99]).tolist(),
        "first_ms": elapsed[0],
    }


def run_check(args, run):
    sys.path.insert(0, str(experiment.ROOT / "workers/nexa-ml/src"))
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import onnxruntime as ort
    from nexa_ml.wake_replay import RECIPE, _PINS

    bank = experiment.outside(args.bank)
    assets = experiment.outside(args.assets)
    models = assets / "models"
    lib = experiment.outside(args.ort)
    run["source"] = experiment.source()
    run["stage"] = "bank"
    cases, run["bank"] = experiment.validate_bank(bank)
    run["recipe"] = RECIPE
    run["ort_python"] = ort.__version__
    run["tolerance"] = TOLERANCE
    run["thresholds"] = HEADS
    run["stage"] = "weights"
    paths = {name: models / "wakeword" / name for name in _PINS}
    paths["review"] = assets / "review-models/probe-12.onnx"
    for name, path in paths.items():
        pin = "probe-12.onnx" if name == "review" else name
        require(
            path.resolve() == path and corpus.digest(path) == _PINS[pin],
            "model_changed",
        )
    paths["ort_native"] = lib
    run["artifacts"] = {name: corpus.digest(p) for name, p in paths.items()}
    snapshot = experiment.stamps(paths)
    ref = args.output / "native.jsonl"
    experiment.rust(
        run,
        "synthetic_replay_reference",
        ref,
        {"BANK": bank, "MODELS": models, "REFERENCE": ref},
        lib,
    )
    run["stage"] = "replay"
    rows = recognize.indexed(ref)
    run["metrics"] = replay_bank(bank, models, cases, rows, RECIPE)
    require(
        experiment.stamps(paths) == snapshot
        and corpus.digest(ref) == run["artifacts"][ref.name]
        and experiment.validate_bank(bank)[1] == run["bank"]
        and experiment.source() == run["source"],
        "changed_during_run",
    )


def main(argv=None):
    parser = experiment.Parser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--ort", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        args.output = experiment.outside(args.output)
        args.output.mkdir(mode=0o700)
    except (OSError, Invalid):
        parser.error("invalid_output")
    run = {
        "schema": "nexa-replay-parity-v1",
        "started_utc": datetime.now(UTC).isoformat(),
        "stage": "setup",
        "steps": [],
        "status": "failed",
    }
    try:
        run_check(args, run)
        run.update(stage="done", status="passed")
    except Invalid as e:
        run["reason"] = str(e)
    except KeyboardInterrupt:
        run["reason"] = "interrupted"
    except Exception:
        run["reason"] = "invalid_or_unavailable_input"
    run["ended_utc"] = datetime.now(UTC).isoformat()
    with (args.output / "run.json").open("x") as f:
        json.dump(run, f, sort_keys=True, indent=2, allow_nan=False)
    print(run["status"], run["stage"], run.get("reason", ""))
    return 0 if run["status"] == "passed" else 2


if __name__ == "__main__":
    os.umask(0o077)
    signal.signal(signal.SIGTERM, experiment.terminate)
    raise SystemExit(main())
