"""Contraste sintético de una cabeza causal no lineal con P12, v1 y v2."""

from __future__ import annotations

import json
import os
import platform
import resource
import signal
import sys
import time
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import experiment as exp
import measure
import wake_contrast as lab
import wake_contrast_v2 as v2
import wake_nonlinear_export as export
import wake_nonlinear_seal as seal
from corpus import digest
from experiment import Invalid, require


def compare(args, paths, run):
    bank = args.operation == "compare"
    path, pin = args.bank if bank else args.controls
    raw = Path(path)
    split = raw.name if bank else "controls"
    if bank:
        require(split in lab.SPLITS and pin == seal.BANKS[split], "unknown_bank")
    else:
        require(
            raw.name not in (*lab.SPLITS, "blind") and pin == seal.CONTROLS,
            "unknown_controls",
        )
    # Do not inspect a reserved directory before checking all prior evidence.
    run["stage"] = "qualification"
    head = seal.qualify(args, split, run)
    run["stage"] = split
    root = exp.outside(raw)
    require(not raw.is_symlink() and root.name == raw.name, "invalid_path")
    pair = v2.Pair(paths, head)
    if bank:
        v2.evaluate_bank(pair, root, pin, run)
        # Keep only the pinned synthetic manifest for future qualification.
        manifest = args.output / "manifest.jsonl"
        source = root / "manifest.jsonl"
        require(not source.is_symlink() and digest(source) == pin, "bank_changed")
        with manifest.open("xb") as out:
            out.write(source.read_bytes())
        labels = seal.read_labels(manifest, split)
        state = "blocked" if run["blockers"] else "complete"
        seal.replay({**run, "state": state}, split, labels)
        run.update(
            artifacts={manifest.name: pin},
            improved_vs_p12=seal.improved(run["metrics"]),
        )
    else:
        v2.evaluate_controls(pair, root, pin, run)
        require(len(run["cases"]) == 528, "incomplete_controls")
    require(seal.qualify(args, split, run) == head, "changed_head")
    run["head_only_ms_per_wav"] = {
        k: measure.percentiles(v) for k, v in pair.times.items()
    }


def execute(args, run):
    training = args.operation == "fit"
    packages = ["numpy", "onnxruntime"]
    if training:
        packages.extend(("piper-tts", "onnx", "scipy"))
    run.update(
        stage="assets",
        source=seal.source(),
        recipe=seal.recipe(),
        runtime={
            "python": platform.python_version(),
            "arch": platform.machine(),
            "os": platform.system(),
            "ort_threads": 1,
            "blas_threads": 2,
            **{p: version(p) for p in packages},
        },
    )
    if args.operation == "history":
        run["stage"] = "history"
        seal.history(args, run)
    else:
        import onnxruntime as ort

        ort.disable_telemetry_events()
        assets = exp.outside(args.assets)
        paths, run["inputs"], snapshot = lab.fixed_inputs(assets, training)
        if training:
            export.train(args.output, paths, run)
        else:
            compare(args, paths, run)
        require(exp.stamps(paths) == snapshot, "changed_inputs")
    run["stage"] = "verify"
    require(
        seal.source() == run["source"]
        and all(
            not (args.output / name).is_symlink() and digest(args.output / name) == pin
            for name, pin in run.get("artifacts", {}).items()
        ),
        "changed_during_run",
    )
    run.update(stage="done", state="blocked" if run["blockers"] else "complete")


def arguments(argv):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="operation", required=True)
    for op in ("fit", "compare", "controls", "history"):
        cmd = sub.add_parser(op, allow_abbrev=False)
        if op != "history":
            cmd.add_argument("assets", type=Path)
        cmd.add_argument("output", type=Path)
        cmd.set_defaults(qualified=None, guard=None)
        if op != "fit":
            cmd.add_argument(
                "--fit", nargs=2, required=True, metavar=("FIT_JSON", "SHA256")
            )
        if op in ("compare", "controls"):
            cmd.add_argument(
                "--bank" if op == "compare" else "--controls",
                nargs=2,
                required=True,
                metavar=("FOLDER", "MANIFEST_SHA256"),
            )
        if op == "compare":
            cmd.add_argument("--qualified", nargs=2, metavar=("TUNE_JSON", "SHA256"))
            cmd.add_argument("--guard", nargs=2, metavar=("GUARD_JSON", "SHA256"))
        if op == "history":
            cmd.add_argument(
                "--tune", nargs=2, required=True, metavar=("TUNE_JSON", "SHA256")
            )
            cmd.add_argument("--v1", required=True, type=Path)
            cmd.add_argument("--v2", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv=None):
    args = arguments(argv)
    old, env = os.umask(0o077), os.environ.copy()
    try:
        try:
            require(not args.output.is_symlink(), "existing_output")
            args.output = exp.outside(args.output)
            args.output.mkdir(mode=0o700)
        except (Invalid, OSError):
            print("Se requiere una carpeta nueva fuera de Git.", file=sys.stderr)
            return 2
        started, cpu = time.perf_counter(), time.process_time()
        run = {
            "schema": seal.SCHEMA,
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
                if file in (*seal.FILES, *v2.V1, "wake_contrast_v2.py"):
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
