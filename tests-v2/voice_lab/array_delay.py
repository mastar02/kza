"""Contrastar retardos y sala publicada solo con el banco sintético registrado."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

import array_delay_native as native
import array_delay_score as score
import array_onnx as engine
import array_persistence as previous
import array_validation as validation
import array_validation_plan as grid
import experiment as exp
import nbest
import rebind_reads as binder
from experiment import require

BASE = "22271c27b77657e788e8fa58438113ed933ff6e0"
PREREGISTRATION = "4adc8844d34ca79ffa5cddf877746c47a242fa49"
RUNNERS = "cee94ef7c6742a9b9b5b840d82be375e5412fef546101351909debe5fbd03415"
MODELS = "d21608bebcac0936c9a1b66e4b30cd4d1288203eaba75e4a34facf55c945e30e"
DOCUMENT = "tests-v2/voice_lab/ARRAY_DELAY.md"
SCHEMA = "nexa-synthetic-array-delay-v1"


def source() -> dict:
    src = previous.source()
    require(nbest.fingerprint(src["runners"]) == RUNNERS, "changed_frozen_sources")
    registered = exp.version(["git", "show", f"{PREREGISTRATION}:{DOCUMENT}"])
    require(
        exp.version(["git", "rev-parse", PREREGISTRATION + "^"]) == BASE
        and (exp.ROOT / DOCUMENT)
        .read_text(encoding="utf8")
        .startswith(registered + "\n"),
        "changed_registration",
    )
    src["tree"] = exp.version(["git", "rev-parse", "HEAD^{tree}"])
    extra = ("array_validation", "array_validation_plan", "nbest", "ablate_transcript")
    inherited = [exp.LAB / (name + ".py") for name in extra]
    require(
        not exp.version(
            ["git", "diff", "--name-only", BASE, "--", *map(str, inherited)]
        ),
        "changed_readers",
    )
    for path in (*inherited, exp.ROOT / DOCUMENT, *exp.LAB.glob("array_delay*.py")):
        require(path.is_file() and not path.is_symlink(), "missing_runner")
        src["runners"][path.relative_to(exp.ROOT).as_posix()] = exp.digest(path)
    return src


def context(bank, paths) -> dict:
    require(previous.FLAG not in os.environ, "unexpected_opt_in")
    models = grid.model_pins(paths)
    require(nbest.fingerprint(models) == MODELS, "different_model_pins")
    source_info = source()
    inputs = grid.plans(bank)
    plan = native.design(inputs.pop("plans")["near"])
    return dict(
        schema=SCHEMA,
        preregistration=PREREGISTRATION,
        source=source_info,
        inputs=inputs,
        plan=plan,
        models=models,
        threshold_f32=binder.THRESHOLD,
        probe_min_f32=binder.PROBE_MIN,
        rooms=list(native.lab.ROOMS),
        seed=native.lab.SEED,
        frame_ms=80,
        recovery="pair",
        provider="cpu",
        blind=False,
        service_secondary_policy=False,
        service_latency_measured=False,
        actions_measured=False,
        asr_measured=False,
        production_authorized_by_report=False,
        rollout_eligible=False,
    )


def _stages(root, bank, plan, paths, archive):
    transport = grid.transport(plan)
    evidence, pins = None, {}
    with tempfile.TemporaryDirectory(dir=root) if paths else nullcontext() as scratch:
        if paths:
            copies = Path(scratch) / "bank"
            grid.copy_batch(bank, plan, copies)
        for name in validation.STAGES:
            folder = root / name
            if paths:
                require(grid.model_pins(paths) == grid.model_pins(), "changed_models")
                grid.check_batch(plan, copies)
                native.capture(folder, copies, transport, paths, name == "paired")
                grid.check_batch(plan, copies)
            pins[name] = validation._pins(folder, transport)
            if archive is not None:
                require(archive["pins"][name] == pins[name], "changed_stage")
            evidence = native.analyze(plan, folder, evidence)
            print(
                json.dumps(dict(complete=name, trials=len(evidence["results"]))),
                file=sys.stderr,
                flush=True,
            )
    return evidence, pins


def run(args: argparse.Namespace) -> dict:
    output = exp.outside(args.output)
    require(
        not args.output.is_symlink()
        and not output.exists()
        and not output.is_relative_to(exp.outside(args.bank)),
        "bad_output",
    )
    archive, paths = None, None
    if args.reuse:
        previous_dir, pin = args.reuse
        base = exp.outside(Path(previous_dir))
        receipt = base / "run.json"
        require(
            not Path(previous_dir).is_symlink()
            and not output.is_relative_to(base)
            and engine.SHA.fullmatch(pin)
            and receipt.is_file()
            and not receipt.is_symlink()
            and exp.digest(receipt) == pin,
            "invalid_archive",
        )
        with receipt.open(encoding="utf8") as f:
            archive = json.load(f, object_pairs_hook=native.unique)
        require(archive["reuse_sha256"] is None, "not_original")
    else:
        paths = tuple(exp.outside(Path(p)) for p in args.onnx)
        require(
            not any(
                output.is_relative_to(p) for p in (paths[0], paths[1], paths[2].parent)
            ),
            "output_inside_models",
        )
        base = output
    spec = context(args.bank, paths)
    if archive is not None:
        require(
            all(binder.same(archive[k], v) for k, v in spec.items()), "changed_context"
        )
    output.mkdir(mode=0o700)
    plan = spec["plan"]
    result, pins = _stages(base, args.bank, plan, paths, archive)
    cache = result["trace_summary"]["observations"]
    report = spec | dict(
        pins=pins,
        distinct_mixtures=len(cache),
        frames_per_pass=sum(t["frames"] for t in cache.values()),
        trials_per_arm=len(plan["trials"]),
        summary=score.summarize(plan, result["results"]),
        reuse_sha256=None,
    )
    transport = grid.transport(plan)
    require(
        binder.same(spec, context(args.bank, paths))
        and all(
            validation._pins(base / name, transport) == pins[name]
            for name in validation.STAGES
        ),
        "inputs_changed",
    )
    if archive is not None:
        require(
            binder.same(report, archive) and exp.digest(receipt) == pin,
            "changed_report",
        )
        report["reuse_sha256"] = pin
    target = output / "run.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")
    return dict(
        status="verified" if archive is not None else "measured",
        report_sha256=exp.digest(target),
        trials_per_arm=report["trials_per_arm"],
        distinct_mixtures=len(cache),
    )


def main(argv: list[str] | None = None) -> int:
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("bank", "output"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--onnx", nargs=3, metavar=("MODELS", "ORT", "P12"))
    mode.add_argument("--reuse", nargs=2, metavar=("DIRECTORY", "RUN_SHA256"))
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        message = run(args)
    except (
        exp.Invalid,
        KeyboardInterrupt,
        OSError,
        ValueError,
        TypeError,
        LookupError,
        RuntimeError,
        EOFError,
        subprocess.SubprocessError,
    ) as error:
        reason = error.args[0] if isinstance(error, exp.Invalid) else "invalid_evidence"
        print(json.dumps(dict(status="error", reason=reason)), file=sys.stderr)
        return 2
    finally:
        os.umask(mask)
    print(json.dumps(message, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
