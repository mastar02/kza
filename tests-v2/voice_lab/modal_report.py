"""LQ1-C. Pair both sealed modal simulations, including missed requests."""

import experiment as exp
import modal_reads as reader
import modal_reserve
import modal_score
import transition_diff as diff
import transition_report as tr
from experiment import require

# This report cannot switch to another bank or accept arbitrary recordings.
FIXTURE = tr.Fixture(
    name="lq1",
    bank="lq1",
    run_prefix="rc40lqtr",
    reader="lq1-rc40lq1r1",
    producer="1dc0911993e43113893c8efbd78a86426fc89f6b",
    capture=(
        "rc40lq1b1",
        "c8073123fe1f306e6862765298b903278681e407fd0f9b37370289a1372b95ba",
    ),
    seal="cea5a5258866357d85b4b14b0f2e548cdf10d28209773ac64689a79833ad2b02",
    manifest=reader.MANIFEST,
    inputs=reader._inputs,
)


def source():
    return dict(
        tr.source(),
        modal={
            f: exp.digest(exp.LAB / f)
            for f in (
                "modal_report.py",
                "modal_score.py",
                "modal_reads.py",
                "modal_reserve.py",
                "MODAL_REPORT.md",
                "MODAL_SCORE.md",
                "MODAL_READS.md",
                "MODAL_RESERVE.md",
            )
        },
    )


def _design():
    grid = {row["id"]: row for row in modal_reserve.grid()}
    requests = {k for k, row in grid.items() if row["request"]}
    require(len(grid) == 288 and len(requests) == 144, "lq1_request_count")
    groups = {
        name: {k for k in requests if grid[k]["pair"] in pairs}
        for name, pairs in {
            "modal": range(6),
            "local_imperative": (6, 7),
            "polite_room": (8, 9),
            "direct_room": (10, 11),
            "off_modal": (0, 3, 4),
            "off_literal": (6,),
            "queries": (),
        }.items()
    }
    return diff._targets(grid, groups, requests)


def compare(reports):
    return diff._compare(reports, _design(), FIXTURE.name)


def run(root, label, homes, verify=None):
    return tr._paired(
        root, label, homes, verify, FIXTURE, source, modal_score.summarize, compare
    )


def main(argv=None):
    return tr._cli(argv, run, "LQ1", __doc__)


if __name__ == "__main__":
    raise SystemExit(main())
