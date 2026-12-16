"""Auditar las ondas distintas de LP1 sin unir audio de publicaciones distintas."""

import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import late_pressure as sealed
import late_pressure_inputs as lp
import late_pressure_score as score
from experiment import Invalid, require

PLAN = "8c46976e8342befda45e5882396608514a7b1fdd379bed0350bf34977eda7d0f"
REPORT = "8e635891ebf96bc5095de5b8a2dd5dedcc127916bb4c121d0c009e6500921579"
A = (
    "f593acd6279a52b8c38caef605c5613d7640a9e5e95197436d759c4081815b17",
    "9d74becdaadb6b1366dd940e5dff9adcdef2a21b",
)
B = (
    "b6f08e20b50c8785055c027e5b03279363028b947b4752b1ad6ab3bdfe09fec5",
    "df00a93aa1dd460bd7927929308d1e090fb2a030",
)
CHECK = {
    "eligible": "n",
    "published": "after_published",
    "single_complete": "after_complete",
    "two": "after_multiple",
    "coverage_loss": "coverage_loss",
    "coverage_gain": "coverage_gain",
    "lost_complete": "loss_complete",
    "gained_complete": "gain_complete",
    "lost_publication": "loss_published",
    "early_end": "after_early_end",
    "incomplete": "after_incomplete",
}


def flags(row, control, run):
    """Every two-clip flag refers to both clips in ONE trial on this wave."""
    onset = lp.PREFIX * lp.FRAME + row["onset"]
    end = lp.PREFIX * lp.FRAME + row["end"]

    def overlap(c):
        return max(0, min(end, c["end"]) - max(onset, c["start"]))

    def first(clips):
        return overlap(clips[0]) if clips else 0

    def whole(c):
        return overlap(c) == end - onset and not c["cut"]

    before, after = control["clips"], run["clips"]
    require(len(before) <= 1 and len(after) <= 2, "unexpected_multiplicity")
    base = bool(before and whole(before[0]))
    single = len(after) == 1 and whole(after[0])
    tests = dict(
        eligible=True,
        published=bool(after),
        single_complete=single,
        coverage_loss=first(after) < first(before),
        coverage_gain=first(after) > first(before),
        lost_complete=base and not single,
        gained_complete=single and not base,
        lost_publication=bool(before and not after),
        early_end=bool(after and after[0]["end"] < end),
        incomplete=bool(run["timeline"]["incomplete"]),
        any_whole=any(map(whole, after)),
    )
    if len(after) == 2:
        a, b = after
        tests.update(
            two=True,
            two_first_whole=whole(a),
            two_second_whole=whole(b),
            two_either_whole=whole(a) or whole(b),
            two_both_whole=whole(a) and whole(b),
            two_neither_whole=not whole(a) and not whole(b),
            two_first_early=a["end"] < end,
            two_second_late=b["start"] > onset,
            two_second_covers=overlap(b) == end - onset,
            two_second_marked=b["cut"],
        )
    return {key for key, value in tests.items() if value}


def aggregate(pairs):
    output = {
        split: {
            group: dict(
                waves=Counter(),
                any_gap=Counter(),
                all_gaps=Counter(),
                by_gap={str(i): Counter() for i in lp.GAPS},
            )
            for group in score.GROUPS
        }
        for split in lp.SPLITS
    }
    seen = set()
    for row, record in pairs:
        require(row["id"] == record["id"] and row["id"] not in seen, "wave_order")
        seen.add(row["id"])
        runs = record["runs"]
        require(
            [s["gap"] for s in lp.arms(row)] == [r["gap"] for r in runs]
            and lp.binder.same(runs[0], runs[-1]),
            "unpaired_run",
        )
        outcomes = {str(r["gap"]): flags(row, runs[0], r) for r in runs[1:-1]}
        any_gap = set().union(*outcomes.values())
        all_gaps = (
            set.intersection(*outcomes.values())
            if len(outcomes) == len(lp.GAPS)
            else set()
        )
        for group in score.groups(row):
            cell = output[row["split"]][group]
            cell["waves"].update(n=1, crossing=int(row["first"] is not None))
            cell["any_gap"].update(any_gap)
            cell["all_gaps"].update(all_gaps)
            for gap, events in outcomes.items():
                cell["by_gap"][gap].update(events)
    return output


def reconcile(report, summary):
    require(not report["changes"] and not report["issues"], "sources_diverge")
    for x in report["cells"]:
        if x["contrast"] in ("A_pressure", "B_pressure") and x["stratum"] == "all":
            y = summary[x["split"]][x["group"]]["by_gap"][str(x["gap"])]
            require(
                all(y[k] == x.get(v, 0) for k, v in CHECK.items()), "pressure_mismatch"
            )


def audit(args):
    root = sealed.external(args.root)
    a, b = (str(args.a), *A), (str(args.b), *B)
    expected = sealed.pinned(args.report, REPORT)
    # This recomputes the original report, including both producers, all
    # wave fingerprints, placements, guards, repeated controls and clips.
    report = sealed.compare(root, args.plan, PLAN, a, b)
    require(sealed.encode(report) == expected, "unexpected_report")
    frozen = sealed.parse(sealed.pinned(args.plan, PLAN))
    observations = sealed.observations(a, report["producers"]["A"])
    result = aggregate(zip(frozen["rows"], observations, strict=True))
    reconcile(report, result)
    return dict(
        schema="nexa-lp1-distinct-waves-v1",
        report=REPORT,
        plan=PLAN,
        script=lp.exp.digest(Path(__file__)),
        groups=result,
        production_authorized=False,
    )


def main(argv=None):
    parser = lp.exp.Parser(description=__doc__, allow_abbrev=False)
    for name in ("root", "plan", "a", "b", "report", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--verify", metavar="SHA256")
    args = parser.parse_args(argv)
    os.umask(0o077)
    try:
        result = audit(args)
        if args.verify:
            require(
                sealed.pinned(args.output, args.verify) == sealed.encode(result),
                "union_mismatch",
            )
            print(args.verify)
        else:
            print(sealed.save(args.output, result))
        return 0
    except Invalid as e:
        print(str(e), file=sys.stderr)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        RuntimeError,
        OverflowError,
        subprocess.SubprocessError,
    ):
        print("invalid_evidence", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
