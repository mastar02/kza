"""Evaluate fixed good reads against a pinned synthetic array, never a live house."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import array_decisions_plan as plan
import array_decisions_receipts as results
import array_decisions_score as score
import array_onnx as engine
import array_persistence as tune
import array_validation_plan as grid
import experiment as exp
from experiment import require
from rebind_reads import same

SCHEMA = "nexa-synthetic-array-decisions-v1"
ARTIFACTS = ("inputs.jsonl", "occurrences.jsonl", "receipts.jsonl")
COMMAND = [
    "cargo",
    "test",
    "--offline",
    "--locked",
    "-p",
    "nexa-brain",
    "--test",
    "array_brain",
    "--",
    "--ignored",
    "--exact",
    "synthetic_array_brain",
]


def _write(path: Path, rows) -> str:
    with path.open("x", encoding="utf8") as f:
        for row in rows:
            f.write(
                json.dumps(
                    row,
                    sort_keys=True,
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                )
                + "\n"
            )
    return exp.digest(path)


def _pins(directory: Path) -> dict:
    pins = {}
    for name in ARTIFACTS:
        path = directory / name
        require(path.is_file() and not path.is_symlink(), "missing_artifact")
        pins[name] = exp.digest(path)
    return pins


def _execute(inputs: Path, output: Path) -> None:
    if not inputs.stat().st_size:
        output.touch(mode=0o600, exist_ok=False)
        return
    env = exp.environment()
    env.update(NEXA_ARRAY_INPUT=str(inputs), NEXA_ARRAY_OUTPUT=str(output))
    require(exp.invoke(COMMAND, env) == 0, "simulation_failed")


def run(args: argparse.Namespace) -> dict:
    """Verify both array stages, run the isolated cases and bind the scored map."""
    dest = exp.outside(args.output)
    require(
        not args.output.is_symlink()
        and not dest.exists()
        and not any(
            dest.is_relative_to(exp.outside(p)) for p in (args.bank, args.validation)
        )
        and engine.SHA.fullmatch(args.pin),
        "invalid_destination_or_pin",
    )
    previous = None
    if args.reuse:
        prior, sha = args.reuse
        raw = exp.outside(Path(prior))
        require(
            not Path(prior).is_symlink()
            and not dest.is_relative_to(raw)
            and engine.SHA.fullmatch(sha),
            "invalid_decision_archive",
        )
        previous = tune.checked(raw / "run.json", sha)
        require(
            previous["reuse_sha256"] is None and previous["pins"] == _pins(raw),
            "changed_decision_archive",
        )
    src = plan.source()
    ledger, archive = plan.recover(args.bank, args.tuning, args.validation, args.pin)
    print(
        json.dumps(dict(elections=len(ledger.rows), sessions=len(ledger.inputs))),
        file=sys.stderr,
        flush=True,
    )
    dest.mkdir(mode=0o700)
    inputs, occurrences, receipts = [dest / k for k in ARTIFACTS]
    input_sha = _write(inputs, ledger.inputs.values())
    links_sha = _write(occurrences, ledger.rows)
    if previous is None:
        _execute(inputs, receipts)
    else:
        require(
            previous["pins"][inputs.name] == input_sha
            and previous["pins"][occurrences.name] == links_sha,
            "different_cases",
        )
        with receipts.open("xb") as f:
            f.write((raw / receipts.name).read_bytes())
    pins = _pins(dest)
    require(
        pins[inputs.name] == input_sha and pins[occurrences.name] == links_sha,
        "modified_simulation",
    )
    answers = results.load(receipts, ledger.inputs, input_sha)
    summary = score.summarize(ledger, answers)
    plan.check_after(args.bank, args.tuning, args.validation, args.pin, archive)
    require(src == plan.source() and pins == _pins(dest), "changed_inputs")
    report = dict(
        schema=SCHEMA,
        preregistration=plan.PROTOCOL,
        source=src,
        validation_git=plan.BASE,
        validation_sha256=args.pin,
        tuning_sha256=grid.TUNING,
        manifest_sha256=grid.MANIFEST,
        array_decision=archive["decision"],
        scenarios=plan.SCENARIOS,
        versions=plan.VERSIONS,
        pins=pins,
        command=COMMAND,
        fixed_reads=True,
        simulated_house=True,
        deduplicated=True,
        measured_service_latency=False,
        asr_measured=False,
        production_authorized_by_report=False,
        rollout_eligible=False,
        summary=summary,
        reuse_sha256=None,
    )
    if previous is not None:
        require(
            same(previous, report)
            and exp.digest(raw / "run.json") == sha
            and _pins(raw) == pins,
            "changed_simulation_report",
        )
        report["reuse_sha256"] = sha
    target = dest / "run.json"
    with target.open("x", encoding="utf8") as f:
        json.dump(report, f, sort_keys=True, separators=(",", ":"), allow_nan=False)
        f.write("\n")
    return dict(
        status="verified" if previous is not None else "measured",
        report_sha256=exp.digest(target),
        elections=len(ledger.rows),
        positions=summary["positions"],
        sessions=summary["sessions"]["n"],
    )


def main(argv: list[str] | None = None) -> int:
    """Return only fixed-size counters, receipt fingerprints and closed failure labels."""
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("bank", "tuning", "validation"):
        parser.add_argument(name, type=Path)
    parser.add_argument("pin", metavar="VALIDATION_SHA256")
    parser.add_argument("output", type=Path)
    parser.add_argument("--reuse", nargs=2, metavar=("DIRECTORY", "DECISIONS_SHA256"))
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        report = run(args)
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
        reason = (
            error.args[0] if isinstance(error, exp.Invalid) else "incomplete_evidence"
        )
        print(json.dumps(dict(status="error", reason=reason)), file=sys.stderr)
        return 2
    finally:
        os.umask(mask)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
