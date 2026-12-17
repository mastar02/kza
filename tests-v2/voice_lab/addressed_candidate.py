"""BA22 and BA23. Replay BA16 before and after the last .52 changes."""

import argparse
from pathlib import Path
import sys

import addressed_release_run as prior
from experiment import Invalid, require
from frozen_transitions import identity
from hybrid_run import encode, sha
import paired_house as house
import profile_stage as stage

BASELINE = "542742d9fac90ee01fd083e9c79f6dcbf5d5df6be8a9aa89ebffea781eca6664"
PRODUCER = "ab4f2965c2ab9583a2555e4c57eba4fa71462c62"


def load(root):
    plan = prior.load(root)
    folder = root / "ba16-r1"
    stage.private(folder, folder=True)
    report = stage.record(stage.locked(folder / house.INDEX, BASELINE), "ba22_prior")
    names = {step[0] for step in plan.schedule}
    pins = report["output_sha256"]
    require(
        report["schema"] == "nexa-synthetic-paired-house-v1"
        and report["suite"] == "ba16"
        and report["version"] == "51"
        and report["source"]["git"] == PRODUCER
        and report["synthetic_only"] is True
        and report["physical_actions_measured"] is False
        and report["production_authorized_by_report"] is False
        and report["independent_validation"] is False
        and encode(report["simulation"]) == encode(identity("51"))
        and encode(report["schedule"]) == encode(plan.schedule)
        and encode(report["evidence"]) == encode(plan.metadata)
        and report["input_sha256"] == {n: sha(c) for n, c in plan.columns.items()}
        and pins.keys() == names
        and all(type(p) is str and house.PIN.fullmatch(p) for p in pins.values())
        and {p.name for p in folder.iterdir()}
        == names | plan.columns.keys() | {house.INDEX},
        "ba22_origin",
    )
    for name, body in plan.columns.items():
        require(stage.locked(folder / name, sha(body)) == body, "ba22_column")
    before = {name: stage.locked(folder / name, pin) for name, pin in pins.items()}
    # Revalidate the previous release against its own predecessor, including
    # inherited exposure. A zero delta must never be mistaken for zero risk.
    outcome = plan.score(before)
    require(encode(outcome) == encode(report["outcome"]), "ba22_receipts")
    columns = {
        a: plan.columns[n] for a, n in prior.m.base._files(prior.m.order())[0].items()
    }

    def score(after):
        result = prior.compare.summarize(columns, before, after)
        return dict(
            comparison=result,
            blockers=sorted(set(outcome["blockers"]) | set(result["blockers"])),
        )

    return house.Batch(
        plan.columns,
        plan.schedule,
        dict(
            baseline=BASELINE,
            baseline_git=identity("51")["commit"],
            baseline_outputs=pins,
            original=plan.metadata,
            prior_blockers=outcome["blockers"],
        ),
        score,
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument("--brain", type=Path)
    modes.add_argument("--verify")
    p.add_argument("--producer")
    p.add_argument(
        "--corrected",
        action="store_true",
        help="use only the corrected BA23 executable",
    )
    a = p.parse_args(argv)
    suite, version = ("ba23", "52f") if a.corrected else ("ba22", "52")
    try:
        print(
            house.run(
                a.root,
                a.out,
                suite,
                version,
                lambda: load(a.root),
                ("addressed_candidate.py", *prior.DEPS),
                brain=a.brain,
                verify=a.verify,
                producer=a.producer,
            )
        )
    except Invalid:
        print(suite + "_comparison_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
