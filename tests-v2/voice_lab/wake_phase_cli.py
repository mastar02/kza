"""SF-W1. Match the sealed MA1 inventory to the forward and reverse traces."""

from pathlib import Path
import os
import re
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import ma1_reads as ma
import profile_stage as stage
import wake_phase as phase

PIN = re.compile(r"[0-9a-f]{64}")
PLAN = "d54b9b0c238b9516b1085d51f799d52489a2d1db6551cc2618ff1b9f76e6ed35"
PRODUCERS = (
    "4fd3adb7b37bf96e9ab377dc7e1a7300c01a407a",
    "a3959d49cdedd3dd88dde794986ac14f41cc8c23",
)
NATIVE = "crates/nexa-audiod/tests/wake_phase.rs"


def source(producer):
    def git(*args):
        return exp.version(["git", *args])

    require(producer in PRODUCERS, "sfw_producer")
    head = git("rev-parse", "--verify", "HEAD")
    require(
        re.fullmatch("[a-f0-9]{40}", head)
        and not git("status", "--porcelain", "--untracked-files=all")
        and Path(__file__).resolve().parent == exp.LAB
        and Path(phase.__file__).resolve().parent == exp.LAB,
        "sfw_source",
    )
    lab = exp.LAB
    files = {}
    for name in (
        "WAKE_PHASE.md",
        "wake_phase.py",
        "wake_phase_cli.py",
        "ma1_reads.py",
        "ma1_reserve.py",
        "phase_repeat_inputs.py",
        "profile_stage.py",
    ):
        file = lab / name
        relative = file.relative_to(exp.ROOT).as_posix()
        require(
            not file.is_symlink()
            and git("hash-object", "--", relative)
            == git("rev-parse", head + ":" + relative),
            "sfw_path",
        )
        files[name] = exp.digest(file)
    require(files["WAKE_PHASE.md"] == PLAN, "sfw_plan")
    return dict(
        analysis=head,
        producer=producer,
        native=git("rev-parse", producer + ":" + NATIVE),
        files=files,
    )


def inventory(root):
    _, full = ma._bank(root)
    cases = {k: v for k, v in full.items() if v["pair"] == 0}
    require(
        len(cases) == 32 and sum(c["request"] for c in cases.values()) == 16,
        "sfw_cases",
    )
    return cases


def execute(root, label, producer, forward, reverse, verify=None):
    require(
        re.fullmatch("[a-z0-9]{1,24}", label)
        and all(PIN.fullmatch(x) for x in (forward, reverse))
        and forward != reverse
        and (verify is None or PIN.fullmatch(verify)),
        "sfw_args",
    )
    stage.private(root, folder=True)
    out = root / ("sfw1-score-" + label)
    if verify is None:
        require(not os.path.lexists(out), "sfw_new")
    identity = source(producer)
    cases = inventory(root)
    pins = dict(forward=forward, reverse=reverse)
    files = {d: root / f"sfw1-{label}-{d}.jsonl" for d in pins}

    def collect(d):
        return phase.rows(
            stage.locked(files[d], pins[d]), cases, reverse=d == "reverse"
        )

    analysis = phase.summarize(cases, collect("forward"), collect("reverse"))
    report = encode(
        dict(
            schema="nexa-synthetic-wake-phase-v1",
            source=identity,
            manifest_sha256=ma.MANIFEST,
            inventory_sha256=ma.PINS,
            traces=pins,
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            detection_measured=False,
            acoustic_crossings_measured=True,
            **analysis,
        )
    )
    seal = sha(report)
    for key, path in files.items():
        stage.locked(path, pins[key])
    require(cases == inventory(root) and identity == source(producer), "sfw_changed")
    if verify is None:
        stage.store_new(root, out, {"index.json": report})
    else:
        require(seal == verify, "sfw_verify")
    before = stage.private(out, folder=True)
    require(
        {p.name for p in out.iterdir()} == {"index.json"}
        and stage.locked(out / "index.json", seal) == report
        and before.st_ctime_ns == stage.private(out, folder=True).st_ctime_ns,
        "sfw_report",
    )
    return seal


def main(argv):
    os.umask(0o077)
    try:
        parser = exp.Parser(allow_abbrev=False, add_help=False)
        parser.add_argument("root", type=Path)
        parser.add_argument("label")
        parser.add_argument("producer", choices=PRODUCERS)
        parser.add_argument("forward")
        parser.add_argument("reverse")
        parser.add_argument("--verify")
        pin = execute(**vars(parser.parse_args(argv)))
        print(pin)
        return 0
    except (Exception, SystemExit):
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
