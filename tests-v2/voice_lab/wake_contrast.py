"""Ajuste sintético y comparación congelada de una cabeza acústica experimental."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import resource
import signal
import struct
import sys
import time
import wave
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import experiment as exp
import measure
import name_controls
import wake_contrast_fit as fit
import wake_training
from corpus import FRAME, digest
from experiment import Invalid, require

SCHEMA = "nexa-wake-contrast-v1"
HEAD = "wake-contrast.onnx"
REFERENCE = "probe-12.onnx"
FRONT = {
    "melspectrogram.onnx": "ba2b0e0f8b7b875369a2c89cb13360ff53bac436f2895cced9f479fa65eb176f",
    "embedding_model.onnx": "70d164290c1d095d1d4ee149bc5e00543250a7316b59f31d056cff7bd3075c1f",
}
P12 = "9085e274c6232e4c0467ff44ed3675bd0319f0cb3460a482388ab2048d2e2184"
# Match Rust's comparison against a scalar f32, including an exact tie.
GATE_F32 = struct.unpack("f", struct.pack("f", fit.GATE))[0]
SPLITS = ("tune", "guard", "holdout")
RUNNERS = (
    "wake_contrast.py",
    "wake_contrast_fit.py",
    "wake_training.py",
    "name_controls.py",
    "corpus.py",
    "measure.py",
    "experiment.py",
    "WAKE_CONTRAST.md",
)


def source():
    src = exp.source()
    src["contrast"] = {name: digest(exp.LAB / name) for name in RUNNERS}
    return src


def fixed_inputs(assets, training):
    """Whitelist only the frontend, then either three training voices or P12."""
    folder = assets / "models/wakeword"
    paths = {k: folder / k for k in FRONT}
    pins = dict(FRONT)
    if training:
        voices = name_controls.voice_hashes()
        require(
            set(voices)
            == {n + ext for n, _, _ in fit.VOICES for ext in (".onnx", ".onnx.json")},
            "unexpected_voice_inventory",
        )
        paths.update({k: assets / "voices" / k for k in voices})
        pins.update(voices)
    else:
        paths[REFERENCE] = folder / REFERENCE
        pins[REFERENCE] = P12
    snapshot = exp.stamps(paths)
    for key, path in paths.items():
        require(
            path.resolve() == path and path.is_file() and digest(path) == pins[key],
            "input_changed",
        )
    return paths, pins, snapshot


def session(path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    opts.log_severity_level = 4
    opts.enable_profiling = False
    obj = ort.InferenceSession(
        str(path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    require(obj.get_providers() == ["CPUExecutionProvider"], "unexpected_provider")
    return obj


class Stream:
    """Causal OWW history reset per signal, matching audiod's 480-sample overlap."""

    def __init__(self, paths):
        self.mel = session(paths["melspectrogram.onnx"])
        self.embed = session(paths["embedding_model.onnx"])

    def __call__(self, pcm):
        import numpy as np

        require(
            pcm.ndim == 1
            and pcm.dtype == np.float32
            and len(pcm) % FRAME == 0
            and len(pcm) >= fit.WINDOW * FRAME
            and np.isfinite(pcm).all(),
            "invalid_pcm",
        )
        signal = np.pad(np.trunc(np.clip(pcm, -1, 1) * 32767), (480, 0))
        history = np.ones((76, 32), dtype=np.float32)
        vectors = np.empty((len(pcm) // FRAME, fit.WIDTH), dtype=np.float32)
        for i in range(len(vectors)):
            start = i * FRAME
            frame = signal[None, start : start + 480 + FRAME]
            (mel,) = self.mel.run(None, {"input": frame})
            require(
                mel.dtype == np.float32
                and mel.shape[-1] == 32
                and mel.size == 256
                and np.isfinite(mel).all(),
                "bad_mel",
            )
            history[:-8] = history[8:]
            history[-8:] = mel.reshape(8, 32) / 10 + 2
            (embedding,) = self.embed.run(None, {"input_1": history[None, ..., None]})
            require(
                embedding.size == fit.WIDTH and embedding.dtype == np.float32,
                "bad_embedding",
            )
            vectors[i] = embedding.reshape(-1)
        require(np.isfinite(vectors).all(), "invalid_vectors")
        return vectors


def detector(path):
    import numpy as np

    model = session(path)
    (node,) = model.get_inputs()
    require(
        list(node.shape) == [1, fit.WINDOW, fit.WIDTH] and node.type == "tensor(float)",
        "head_shape",
    )

    def score(window):
        (value,) = model.run(None, {node.name: window[None]})
        require(
            value.size == 1 and value.dtype == np.float32 and 0 <= value.item() <= 1,
            "head_score",
        )
        return float(value.item())

    return score


def verify_export(path, vectors, head):
    """Compare ONNX against the independent double-precision decision function."""
    import numpy as np

    score = detector(path)
    view = fit.windows(vectors)
    logits = fit.predict(view, head)
    # Include the closest gate boundary, signal peaks and quiet windows.
    boundary = math.log(fit.GATE / (1 - fit.GATE))
    picks = (
        np.abs(logits - boundary).argmin(axis=1),
        logits.argmax(axis=1),
        np.zeros(len(view), dtype=int),
    )
    worst = 0.0
    for ends in picks:
        for i, step in enumerate(ends):
            p = 1.0 / (1.0 + math.exp(-float(np.clip(logits[i, step], -80, 80))))
            worst = max(worst, abs(p - score(view[i, step])))
    require(worst <= 1e-5, "onnx_score_drift")
    return {"windows": len(view) * len(picks), "max_abs_error": worst}


def train(output, paths, run):
    run["stage"] = "synthesis"
    x, tracks, pcm_hash = fit.training_set(paths, session, Stream(paths))
    require(
        len(tracks) == len(fit.inventory()) * len(fit.VOICES) * len(fit.PROFILES),
        "incomplete_training",
    )
    run.update(
        stage="calibrate",
        training_pcm_sha256=pcm_hash,
        training_vectors_sha256=hashlib.sha256(x.astype("<f4", copy=False)).hexdigest(),
    )
    head, run["fit"] = fit.calibrate(x, tracks)
    run["stage"] = "export"
    path = output / HEAD
    wake_training.export_head(*head, path, fit.WINDOW)
    run["check"] = verify_export(path, x, head)
    # Rust OpenWakeWord::open resolves these siblings of --wake or --probe.
    for name in FRONT:
        with (output / name).open("xb") as target:
            target.write(paths[name].read_bytes())
        require(digest(output / name) == FRONT[name], "frontend_copy")
    run["artifacts"] = {**FRONT, HEAD: digest(path)}


def pinned(args, operation, source_info):
    path, pin = Path(args[0]), args[1]
    require(path.name == "run.json" and not path.is_symlink(), "invalid_reference")
    path = exp.outside(path)
    require(digest(path) == pin, "reference_sha256")
    run = exp.read_json(path)
    require(
        run["schema"] == SCHEMA
        and run["operation"] == operation
        and run["state"] == "complete"
        and run["production_authorized_by_report"] is False
        and run["stage"] == "done"
        and run["source"]["contrast"] == source_info["contrast"]
        and run["recipe"] == fit.recipe()
        and run["blockers"] == []
        and digest(path) == pin,
        "unqualified_reference",
    )
    return path, run


def qualify(args, run, split):
    """A reservation can only consume the exact head that passed tune."""
    index, frozen = pinned(args.fit, "fit", run["source"])
    candidate = index.with_name(HEAD)
    sha = frozen["artifacts"][HEAD]
    require(
        not candidate.is_symlink()
        and digest(candidate) == sha
        and frozen["artifacts"] == {**FRONT, HEAD: sha}
        and all(
            frozen["runtime"][k] == run["runtime"][k] for k in ("numpy", "onnxruntime")
        ),
        "candidate_changed",
    )
    run.update(fit_sha256=args.fit[1], head_sha256=sha)
    require((split == "tune") == (args.qualified is None), "qualification_required")
    if args.qualified:
        _, accepted = pinned(args.qualified, "compare", run["source"])
        require(
            accepted["bank"]["split"] == "tune"
            and accepted["fit_sha256"] == args.fit[1]
            and accepted["head_sha256"] == sha
            and accepted["runtime"] == run["runtime"]
            and not blockers("tune", accepted["metrics"]),
            "qualification_mismatch",
        )
        run["qualified_sha256"] = args.qualified[1]
    return candidate


def scan(vectors, head):
    """No labels or offsets enter the search. Positions are one-based end frames."""
    first, peak, position = None, -1.0, None
    for end in range(fit.WINDOW, len(vectors) + 1):
        score = head(vectors[end - fit.WINDOW : end])
        require(0 <= score <= 1, "invalid_score")
        if first is None and score >= GATE_F32:
            first = end
        if score > peak:
            peak, position = score, end
    require(position is not None, "short_signal")
    return {"first": first, "peak": peak, "peak_frame": position}


def metrics(cases, rows):
    """Pair whole utterances; distinguish true invocations from named nonorders."""
    require(list(rows) == list(cases), "case_order")

    def group(keys):
        before = {k for k in keys if rows[k]["reference"]["first"] is not None}
        after = {k for k in keys if rows[k]["candidate"]["first"] is not None}
        return {
            "reference": measure.rate(len(before), len(keys)),
            "candidate": measure.rate(len(after), len(keys)),
            "gained": sorted(after - before),
            "lost": sorted(before - after),
        }

    positive = [k for k, c in cases.items() if c["request"]]
    timing = {}
    for label in ("reference", "candidate"):
        delays = [
            (rows[k][label]["first"] * FRAME - cases[k]["onset"]) / 16
            for k in positive
            if rows[k][label]["first"] is not None
        ]
        timing[label] = {
            "first_from_onset_ms": measure.percentiles(delays, signed=True),
            "premature": sum(v <= 0 for v in delays),
        }
    deltas = [
        (rows[k]["candidate"]["first"] - rows[k]["reference"]["first"]) * 80
        for k in positive
        if rows[k]["reference"]["first"] and rows[k]["candidate"]["first"]
    ]
    return {
        "requests": group(positive),
        "unnamed": group([k for k, c in cases.items() if not c["named"]]),
        "named_nonorders": group(
            [k for k, c in cases.items() if c["named"] and not c["request"]]
        ),
        "timing": timing,
        "paired_first_delta_ms": measure.percentiles(deltas, signed=True),
    }


def blockers(split, report):
    requests, unnamed, timing = report["requests"], report["unnamed"], report["timing"]
    blocked = []
    if split == "tune" and (
        requests["candidate"]["n"] != 102 or requests["candidate"]["hits"] < 98
    ):
        blocked.append("tune_floor")
    if requests["candidate"]["hits"] < requests["reference"]["hits"]:
        blocked.append("request_regression")
    if timing["candidate"]["premature"] > timing["reference"]["premature"]:
        blocked.append("premature_crossings")
    false = unnamed["candidate"]["hits"]
    if false > unnamed["reference"]["hits"]:
        blocked.append("unnamed_regression")
    if split == "guard" and (
        unnamed["candidate"]["n"] != 288
        or false >= min(15, unnamed["reference"]["hits"])
    ):
        blocked.append("guard_no_gain")
    return blocked


def compare(args, paths, run):
    import numpy as np

    bank, pin = Path(args.bank[0]), args.bank[1]
    require(not bank.is_symlink(), "invalid_bank_path")
    bank = exp.outside(bank)
    split = bank.name
    require(split in SPLITS, "unknown_bank")
    run["stage"] = "qualification"
    candidate = qualify(args, run, split)
    run["stage"] = "bank"
    manifest = bank / "manifest.jsonl"
    require(not manifest.is_symlink() and digest(manifest) == pin, "bank_sha256")
    cases, info = exp.validate_bank(bank)
    require(info["split"] == split and info["manifest_sha256"] == pin, "bank_changed")
    run.update(stage="evaluate", bank=info)
    frontend = Stream(paths)
    heads = {"reference": detector(paths[REFERENCE]), "candidate": detector(candidate)}
    rows = {}
    inference = {k: [] for k in heads}
    for i, (key, case) in enumerate(cases.items()):
        path = bank / (key + ".wav")
        require(not path.is_symlink() and digest(path) == case["sha256"], "wav_changed")
        with wave.open(str(path), "rb") as wav:
            pcm = np.frombuffer(wav.readframes(case["samples"]), dtype="<i2").astype(
                np.float32
            )
        require(len(pcm) == case["samples"], "short_input")
        vectors = frontend(pcm / 32768.0)
        row = rows[key] = {"sha256": case["sha256"]}
        for label in reversed(heads) if i % 2 else heads:
            started = time.perf_counter()
            row[label] = scan(vectors, heads[label])
            inference[label].append(1000 * (time.perf_counter() - started))
    report = metrics(cases, rows)
    require(
        digest(candidate) == run["head_sha256"]
        and qualify(args, run, split) == candidate
        and exp.validate_bank(bank)[1] == info,
        "comparison_changed",
    )
    run.update(
        metrics=report,
        cases=rows,
        blockers=blockers(split, report),
        head_only_ms_per_wav={k: measure.percentiles(v) for k, v in inference.items()},
    )


def execute(args, run):
    import onnxruntime as ort

    ort.disable_telemetry_events()
    training = args.operation == "fit"
    assets = exp.outside(args.assets)
    packages = ["numpy", "onnxruntime"]
    if training:
        packages.extend(("scipy", "piper-tts", "scikit-learn", "onnx"))
    run.update(
        source=source(),
        recipe=fit.recipe(),
        runtime={
            "python": platform.python_version(),
            "arch": platform.machine(),
            "os": platform.system(),
            "ort_threads": 1,
            "blas_threads": 2,
            **{p: version(p) for p in packages},
        },
        stage="assets",
    )
    paths, run["inputs"], snapshot = fixed_inputs(assets, training)
    if training:
        train(args.output, paths, run)
    else:
        compare(args, paths, run)
    run["stage"] = "verify"
    require(
        exp.stamps(paths) == snapshot
        and source() == run["source"]
        and all(
            digest(args.output / k) == sha
            for k, sha in run.get("artifacts", {}).items()
        ),
        "changed_during_run",
    )
    run.update(stage="done", state="blocked" if run["blockers"] else "complete")


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="operation", required=True)
    for operation in ("fit", "compare"):
        cmd = sub.add_parser(operation, allow_abbrev=False)
        cmd.add_argument("assets", type=Path)
        cmd.add_argument("output", type=Path)
        if operation == "compare":
            cmd.add_argument(
                "--fit", nargs=2, required=True, metavar=("FIT_JSON", "SHA256")
            )
            cmd.add_argument(
                "--bank", nargs=2, required=True, metavar=("BANK", "MANIFEST_SHA256")
            )
            cmd.add_argument("--qualified", nargs=2, metavar=("TUNE_JSON", "SHA256"))
    args = parser.parse_args(argv)
    old = os.umask(0o077)
    env = os.environ.copy()
    try:
        try:
            require(not args.output.is_symlink(), "existing_output")
            args.output = exp.outside(args.output)
            args.output.mkdir(mode=0o700)
        except (Invalid, OSError):
            print("Se requiere una carpeta nueva fuera de Git.", file=sys.stderr)
            return 2
        started = time.perf_counter()
        cpu = time.process_time()
        run = {
            "schema": SCHEMA,
            "operation": args.operation,
            "state": "error",
            "scope": "synthetic_acoustics_only",
            "blockers": [],
            "production_authorized_by_report": False,
            "started_utc": datetime.now(UTC).isoformat(),
            "stage": "environment",
        }
        try:
            clean = exp.environment()
            os.environ.clear()
            os.environ.update(
                clean,
                OMP_NUM_THREADS="2",
                OMP_THREAD_LIMIT="2",
                OPENBLAS_NUM_THREADS="2",
                MKL_NUM_THREADS="2",
                BLIS_NUM_THREADS="2",
                NUMEXPR_NUM_THREADS="2",
                VECLIB_MAXIMUM_THREADS="2",
            )
            execute(args, run)
        except (Exception, KeyboardInterrupt) as error:
            run["error"] = (
                error.args[0]
                if isinstance(error, Invalid)
                else "invalid_or_missing_evidence"
            )
            where = error.__traceback__
            while where:
                file = Path(where.tb_frame.f_code.co_filename).name
                if file in ("wake_contrast.py", "wake_contrast_fit.py"):
                    run["location"] = [file, where.tb_lineno]
                where = where.tb_next
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        run.update(
            finished_utc=datetime.now(UTC).isoformat(),
            elapsed_s=round(time.perf_counter() - started, 3),
            cpu_s=round(time.process_time() - cpu, 3),
            peak_rss_mib=round(
                rss / (1024**2 if platform.system() == "Darwin" else 1024), 2
            ),
        )
        with (args.output / "run.json").open("x", encoding="utf8") as handle:
            json.dump(run, handle, sort_keys=True, indent=2, allow_nan=False)
        print(run["state"], run["stage"], run.get("error", run["blockers"]))
        return {"complete": 0, "error": 2, "blocked": 3}[run["state"]]
    finally:
        os.environ.clear()
        os.environ.update(env)
        os.umask(old)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
