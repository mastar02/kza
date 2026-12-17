"""BA16. Compare BA15's frozen decisions with a second pinned mock build only.

No decoder, home service, or real microphone. The authenticated BA15 matrix
remains the authority for capture coverage and cannot be promoted here.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import addressed_matrix as m
import addressed_release as compare
import paired_house as house
import profile_stage as stage
from experiment import Invalid, require
from frozen_transitions import identity

MATRIX = "e652f9b41cb88ff0258474ed9bb948e05e7c8508c34da162ae1bf774d85d2c6e"
SUMMARY = "b99c1836dbeea472d63755b33ed1ba6ebead1c785bf759cfaff2f59d06bafe53"
COUNTS = dict(current=342, observe=521, veto=361)
BLOCKS = ["internal_control", "new_control_publication", "unaddressed_check"]
DEPS = (
    "addressed_release_run.py",
    "addressed_release.py",
    "addressed_matrix.py",
    "addressed_consistency.py",
    "addressed_effects.py",
    "addressed_bank.py",
    "live_consistency.py",
    "live_matrix.py",
    "pair_safety_observe.py",
    "transition_diff.py",
    "measure.py",
    "rebind_reads.py",
    "bridge_admission_inputs.py",
    "bridge_proof_inputs.py",
)


def load(root):
    folder = root / "ba15-house-50"
    stage.private(folder, folder=True)
    names, results = m.base._files(m.order())
    require(
        names.keys() == COUNTS.keys()
        and len(results) == 72
        and {p.name for p in folder.iterdir()}
        == {m.REPORT, *names.values(), *results.values()},
        "ba16_files",
    )
    record = stage.record(stage.locked(folder / m.REPORT, MATRIX), "ba16_index")
    require(
        record["schema"] == "nexa-synthetic-addressed-matrix-v1"
        and record["suite"] == "ba15"
        and record["version"] == "50"
        and record["brain"] == identity("50")["commit"]
        and record["synthetic_only"] is True
        and all(
            record[k] is False
            for k in (
                "independent_validation",
                "production_authorized_by_report",
                "physical_actions_measured",
            )
        )
        and record["schedule"] == list(results.values())
        and record["source"]["summary_sha256"] == SUMMARY
        and record["prior_blockers"] == ["internal_control", "unaddressed_check"]
        and record["blockers"] == BLOCKS
        and record["input_sha256"].keys() == set(names.values())
        and record["output_sha256"].keys() == set(results.values()),
        "ba16_origin",
    )

    def read(group, filename):
        pin = record[group + "_sha256"][filename]
        require(type(pin) is str and m.HEX.fullmatch(pin), "ba16_pin")
        return stage.locked(folder / filename, pin)

    columns = {a: read("input", n) for a, n in names.items()}
    require(
        {a: len(m.repeat._column(col)) for a, col in columns.items()} == COUNTS,
        "ba16_counts",
    )
    before = {name: read("output", name) for name in results.values()}
    require(
        all(
            before[name].count(b"\n") == COUNTS[arm]
            for (*_, arm), name in results.items()
        ),
        "ba16_baseline",
    )

    def score(after):
        report = compare.summarize(columns, before, after)
        require(
            report["schema"] == "nexa-synthetic-addressed-release-v1"
            and report["waves"] == 1152
            and report["synthetic_only"] is True
            and all(
                report[k] is False
                for k in (
                    "independent_validation",
                    "production_authorized_by_report",
                    "physical_actions_measured",
                    "internal_checks_measured",
                    "free_text_stream_tested",
                    "full_speech_coverage_measured",
                )
            ),
            "ba16_scope",
        )
        return dict(
            comparison=report,
            blockers=sorted(set(report["blockers"]) | set(BLOCKS)),
        )

    return house.Batch(
        {n: columns[a] for a, n in names.items()},
        tuple((n, names[a], i, s) for (_, i, s, a), n in results.items()),
        dict(
            baseline=MATRIX,
            baseline_git=record["brain"],
            summary=SUMMARY,
            prior_blockers=BLOCKS,
            publications=COUNTS,
            baseline_outputs=record["output_sha256"],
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
    a = p.parse_args(argv)
    try:
        print(
            house.run(
                a.root,
                a.out,
                "ba16",
                "51",
                lambda: load(a.root),
                DEPS,
                brain=a.brain,
                verify=a.verify,
                producer=a.producer,
            )
        )
    except Invalid:
        print("ba16_comparison_failed", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
