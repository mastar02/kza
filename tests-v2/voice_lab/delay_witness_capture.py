"""Re-run the registered paired schedules, observing levels only in the array test."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import array_delay as delay
import array_delay_native as native
import array_validation as validation
import array_validation_plan as grid
import experiment as exp
from experiment import require

BASE = "81a73dedfe3017fbcf4d159dbd72b6a6f6b4aa43"
PREREGISTRATION = "ad236af33a3118c81ebd658892cbaabbac0bd394"
DOC = "tests-v2/voice_lab/DELAY_WITNESS.md"
SCRIPT = "tests-v2/voice_lab/delay_witness_capture.py"
SCHEMA = "nexa-delay-witness-capture-v1"


def reference(bank, paths):
    info = delay.context(bank, paths)
    runners = info["source"]["runners"]
    require(
        exp.version(["git", "rev-parse", PREREGISTRATION + "^"]) == BASE
        and not exp.version(
            ["git", "diff", "--name-only", BASE, "--", *sorted(runners)]
        )
        and not exp.version(["git", "diff", "--name-only", PREREGISTRATION, "--", DOC]),
        "changed_references",
    )
    for path in (SCRIPT, DOC):
        runners[path] = exp.digest(exp.ROOT / path)
    return info | dict(
        schema=SCHEMA,
        preregistration=PREREGISTRATION,
        base=BASE,
        observer="sustained-v1",
        levels="strength-v1",
    )


def capture(directory, copies, transport, paths):
    models, ort, head = paths
    directory.mkdir(mode=0o700)
    config = directory / "plan.json"
    with config.open("x", encoding="utf8") as f:
        json.dump(transport, f, sort_keys=True, allow_nan=False)
    env = exp.environment()
    env.update(
        NEXA_ARRAY_BANK=str(copies),
        NEXA_ARRAY_PLAN=str(config),
        NEXA_ARRAY_RESULTS=str(directory / "observed.jsonl"),
        NEXA_ARRAY_TRACES=str(directory / "trace.jsonl"),
        NEXA_ARRAY_MODELS=str(models),
        NEXA_ARRAY_RECOVERY="pair",
        NEXA_ARRAY_PROBE=str(head),
        NEXA_ARRAY_WITNESS="sustained-v1",
        KZA_LAB_ARRAY_PERSISTENCE="strength-v1",
        ORT_DYLIB_PATH=str(ort),
    )
    command = native.lab.CARGO.copy()
    index = command.index("--test")
    command[index:index] = ["--features", "hardware"]
    command[command.index("synthetic_array_election")] = "synthetic_array_onnx"
    require(exp.invoke(command, env) == 0, "witness_capture_failed")


def check_counts(directory, transport):
    receipt = validation._pins(directory, transport)
    collector = validation.Collector()
    events = 0
    saved = native.records(directory / "observed.jsonl")
    for i, (_, row) in enumerate(zip(transport["trials"], saved, strict=True)):
        require(type(row["index"]) is int and row["index"] == i, "wrong_order")
        collector(row)
        events += sum(len(series) for series in collector.series[-1].values())
    require(
        events > 0 and validation._pins(directory, transport) == receipt,
        "missing_levels",
    )
    return dict(pins=receipt, publications=events, trials=len(collector.series))


def run(args):
    bank = exp.outside(args.bank)
    dest = exp.outside(args.output)
    paths = tuple(exp.outside(p) for p in args.onnx)
    require(
        not args.bank.is_symlink()
        and args.bank.name == "holdout"
        and not args.output.is_symlink()
        and not dest.exists()
        and dest.parent.is_dir()
        and not any(
            dest.is_relative_to(p) for p in (bank, paths[0], paths[1], paths[2].parent)
        ),
        "invalid_destination",
    )
    before = reference(bank, paths)
    plan = before["plan"]
    transport = grid.transport(plan)
    dest.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        copies = Path(tmp) / "bank"
        grid.copy_batch(bank, plan, copies)
        grid.check_batch(plan, copies)
        capture(dest / "paired", copies, transport, paths)
        grid.check_batch(plan, copies)
    counts = check_counts(dest / "paired", transport)
    require(reference(bank, paths) == before, "changed_sources")
    output = dest / "run.json"
    with output.open("x", encoding="utf8") as f:
        json.dump(
            before | counts, f, sort_keys=True, allow_nan=False, separators=(",", ":")
        )
        f.write("\n")
    return dict(
        status="measured",
        trials=counts["trials"],
        publications=counts["publications"],
        report_sha256=exp.digest(output),
    )


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("bank", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--onnx", type=Path, nargs=3, required=True)
    args = p.parse_args(argv)
    previous = os.umask(0o077)
    try:
        print(json.dumps(run(args), sort_keys=True))
    except (
        exp.Invalid,
        OSError,
        ValueError,
        TypeError,
        LookupError,
        RuntimeError,
        EOFError,
        subprocess.SubprocessError,
    ):
        print("incomplete_synthetic_capture", file=sys.stderr)
        return 2
    finally:
        os.umask(previous)
    return 0


if __name__ == "__main__":
    sys.exit(main())
