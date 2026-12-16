"""Sellar, comparar o volver a verificar la simulación de avance de emisores."""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import producer_progress_score as score
from producer_progress_score import Invalid, encoded, require

LAB = Path(__file__).resolve().parent
ROOT = LAB.parents[1]
PREREG = "23ee3ebfd904a9a18c1f07b19acb9d2fd8b0516a"
CONTROL = "583bcf52d494d3a5bbaf0de60f6afa45c0e6202e"
DOC = "PRODUCER_PROGRESS.md"
NAMES = (
    DOC,
    "producer_progress_model.py",
    "producer_progress_cases.py",
    "producer_progress_score.py",
    "producer_progress.py",
    "test_producer_progress.py",
)
REFERENCE = {
    "preregistered_text": "06bb6b373f3c0eda15e8725caeb91a21defddf132ef89e6cd11f0ea678f3773c",
    "producer_progress_model.py": "8d86e7f57aca9c348022f4855b16e91becc2c8e02aaaf2ded233770c8412e805",
    "producer_progress_cases.py": "866c1e18bf6c4059190488059fe723b5f46c627cb283ac61d89611099a096b31",
}


def pin(path):
    require(path.is_file() and not path.is_symlink(), "invalid_file")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source():
    def git(*args):
        return subprocess.run(
            ["git", *args],
            cwd=ROOT,
            text=True,
            check=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=30,
        ).stdout.strip()

    require(not git("status", "--porcelain", "--untracked-files=all"), "dirty_tree")
    files = {name: pin(LAB / name) for name in NAMES}
    first = (LAB / DOC).read_bytes().split(b"\n## Reproduc", 1)[0]
    files["preregistered_text"] = hashlib.sha256(first).hexdigest()
    require(REFERENCE.items() <= files.items(), "changed_frozen_experiment")
    return dict(
        git=git("rev-parse", "HEAD"),
        files=files,
        preregistration=PREREG,
        model_and_scenarios=CONTROL,
        python=sys.version.split()[0],
    )


def directory(path):
    require(not path.is_symlink(), "invalid_path")
    item = path.resolve()
    require(
        not item.is_relative_to(ROOT)
        and not any((p / ".git").exists() for p in (item, *item.parents)),
        "path_inside_git",
    )
    return item


def manifest(src, design):
    return dict(
        schema="nexa-synthetic-producer-progress-plan-v1",
        source=src,
        design=design,
        synthetic_time_only=True,
        service_latency_measured=False,
        audio_used=False,
        blind=False,
        actions_measured=False,
        production_authorized_by_report=False,
        rollout_eligible=False,
    )


def measure(plan_file, plan_pin, src, emit):
    require(pin(plan_file) == plan_pin, "changed_plan")
    observer = score.Audit(emit)
    design = score.scan(observer)
    planned = manifest(src, design)
    require(
        hashlib.sha256(encoded(planned)).hexdigest() == plan_pin
        and pin(plan_file) == plan_pin,
        "not_the_registered_design",
    )
    return (
        planned
        | observer.finish()
        | dict(
            schema="nexa-synthetic-producer-progress-v1",
            plan_sha256=plan_pin,
        )
    )


def create(args):
    dest = directory(args.out)
    require(not dest.exists() and dest.parent.is_dir(), "new_output_required")
    src = source()
    with tempfile.TemporaryDirectory(dir=dest.parent) as name:
        tmp = Path(name)
        if args.task == "plan":
            report = manifest(src, score.scan())
        else:
            config = directory(args.plan) / "run.json"
            with (tmp / "rows.jsonl").open("xb") as handle:
                report = measure(config, args.plan_sha256, src, handle.write)
            require(
                pin(tmp / "rows.jsonl") == report["observations_sha256"],
                "write_failure",
            )
        require(source() == src, "changed_source")
        (tmp / "run.json").write_bytes(encoded(report))
        dest.mkdir(mode=0o700)
        for item in tmp.iterdir():
            os.link(item, dest / item.name)
    print(report.get("state", "sealed"), pin(dest / "run.json"))
    return 3 if report.get("blockers") else 0


def verify(args):
    plan = directory(args.plan) / "run.json"
    results = directory(args.out)
    report, rows = results / "run.json", results / "rows.jsonl"
    require(pin(report) == args.report_sha256, "changed_report")
    observed = pin(rows)
    src = source()
    with rows.open("rb") as handle:

        def check(line):
            require(handle.readline(len(line) + 1) == line, "different_observation")

        expected = measure(plan, args.plan_sha256, src, check)
        require(not handle.read(1), "extra_observations")
    require(
        observed == expected["observations_sha256"] == pin(rows)
        and hashlib.sha256(encoded(expected)).hexdigest()
        == args.report_sha256
        == pin(report)
        and source() == src,
        "different_report",
    )
    print("verified", expected["state"], args.report_sha256)
    return 3 if expected["blockers"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="task", required=True)
    for task in ("plan", "run", "verify"):
        command = commands.add_parser(task, allow_abbrev=False)
        if task != "plan":
            command.add_argument("plan", type=Path)
            command.add_argument("plan_sha256")
        command.add_argument("out", type=Path)
        if task == "verify":
            command.add_argument("report_sha256")
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        return verify(args) if args.task == "verify" else create(args)
    except Invalid as error:
        print(error.args[0], file=sys.stderr)
    except (
        OSError,
        ValueError,
        TypeError,
        LookupError,
        RuntimeError,
        subprocess.SubprocessError,
    ):
        print("invalid_synthetic_evidence", file=sys.stderr)
    finally:
        os.umask(mask)
    return 2


if __name__ == "__main__":
    sys.exit(main())
