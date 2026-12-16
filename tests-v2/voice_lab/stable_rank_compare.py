"""Contrastar dos políticas del árbitro en la misma matriz sintética ya auditada."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import experiment as exp
from experiment import require
from rebind_reads import same
import stable_rank as audit

N = 6960
# Independent readers and producers. Neither result can stand in for the other.
RECIPES = (
    (
        "5bc1d508d1ba441390f530f6b74f97384232dbcc",
        "1c8a4dacb9397b5bcfec7a08200fa9caf9e3f6706f8f3865454b8c0b559b738c",
        "053a9787f3b06dbca612f78816f27c925e871127c0f74d8d3f3fcf234448bf49",
    ),
    (
        "823b436c4400b7254d1f3d9b3792e0dfbf6e4af2",
        "c07e1a7b1e63f2627ead6f8a4945e25a20938ef245efb472f535695cf1f10993",
        "d997e1458e5862e9b8c89eb4c4726469579e03780421d02ce46339d97aa50049",
    ),
)
PINS = {
    "plan.json": "fc260f712f95a3464da1f7b04bf3dee63519d508d79557dc931315c91fa56d23",
    "trace.jsonl": "42ae05f7d054fd35e067e878a0f1c45b9603f4fd9063a7a35822efd481326ba5",
    "observed.jsonl": "6bb99cd6a35fb2e8890b218c3b834dcc61c5f4f12f2e94ba304112d7bc0736b5",
}


def receipt(version, root, seal, candidate):
    data = audit.witness.archive(root, seal)
    producer, files, reader = RECIPES[version - 1]
    require(
        data["schema"] == f"nexa-synthetic-stable-rank-v{version}"
        and data["expected_producer_git"] == producer
        and data["expected_native_sources_sha256"] == files
        and data["source"]["runners"]["tests-v2/voice_lab/stable_rank.py"] == reader
        and data["source"]["dirty"] is False
        and data["inputs"] == PINS
        and data["baseline_sha256"] == audit.REFERENCE
        and data["trials_per_arm"] == N
        and data["synthetic_recordings"] == 30
        and data["synthetic_only"] is True
        and data["rollout_eligible"] is data["production_authorized_by_report"] is False
        and data["state"] == ("blocked" if data["blockers"] else "complete")
        and set(data["arms"]) == set(audit.ARMS)
        and all(
            b[k]["totals"]["n"] == N
            for b in data["arms"].values()
            for k in audit.OPERATIONS
        )
        and candidate.is_file()
        and exp.digest(candidate) == data["candidate_sha256"],
        "mismatched_election_receipt",
    )
    return data


def compare(first, second, n):
    """Check every field, including counters and evidence after the chosen clip."""
    changes = {arm: [] for arm in audit.ARMS}
    count = 0
    for i, (old, new) in enumerate(zip(first, second, strict=True)):
        audit.check_record(i, old)
        audit.check_record(i, new)
        a, b = old["observed"], new["observed"]
        require(same(a["pcm"], b["pcm"]), "different_pcm")
        for arm in audit.ARMS:
            one, two = a["arms"][arm], b["arms"][arm]
            require(
                set(one)
                == set(two)
                == {"scores_sha256", "signals", "counts", "publications"}
                and all(same(one[k], two[k]) for k in ("signals", "scores_sha256")),
                "different_input",
            )
            fields = [k for k in ("counts", "publications") if not same(one[k], two[k])]
            if fields:
                changes[arm].append({"row": i, "fields": fields})
        count += 1
    require(count == n, "incomplete_comparison")
    return changes


def run(args):
    paths = [args.first, args.second, args.one, args.two, args.output]
    require(not any(p.is_symlink() for p in paths), "invalid_path")
    first, second, one, two, output = map(exp.outside, paths)
    require(
        not output.exists()
        and output.parent.is_dir()
        and first != second
        and not one.samefile(two),
        "distinct_experiments_required",
    )

    def inputs():
        return [
            receipt(1, first, args.first_sha256, one),
            receipt(2, second, args.second_sha256, two),
        ]

    def sources():
        data = exp.source()
        for name in (
            "stable_rank.py",
            "stable_rank_compare.py",
            "array_delay_native.py",
            "delay_witness.py",
            "rebind_reads.py",
        ):
            data["runners"]["tests-v2/voice_lab/" + name] = exp.digest(exp.LAB / name)
        return data

    sources_before = sources()
    reports = inputs()
    changes = compare(audit.native.records(one), audit.native.records(two), N)
    require(
        sources() == sources_before and same(reports, inputs()), "changed_comparison"
    )
    equal = same(reports[0]["arms"], reports[1]["arms"])
    blocked = not equal or any(changes.values()) or any(r["blockers"] for r in reports)
    data = dict(
        schema="nexa-synthetic-stable-rank-comparison-v1",
        source=sources_before,
        state="blocked" if blocked else "equal_on_matrix",
        arms_changed=changes,
        equal_audited_outcomes=equal,
        checked_elections=N * len(audit.ARMS),
        recipes=[
            dict(
                audit_sha256=pin,
                audit_git=report["source"]["git"],
                producer_git=report["expected_producer_git"],
                candidate_sha256=report["candidate_sha256"],
                blockers=report["blockers"],
            )
            for pin, report in zip(
                (args.first_sha256, args.second_sha256), reports, strict=True
            )
        ],
        adversarial_cases_in_matrix=False,
        synthetic_only=True,
        blind=False,
        production_authorized_by_report=False,
        rollout_eligible=False,
    )
    output.mkdir(mode=0o700)
    with (output / "run.json").open("x", encoding="utf8") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False)
    print(data["state"], exp.digest(output / "run.json"))
    return 3 if blocked else 0


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for side, rows in (("first", "one"), ("second", "two")):
        parser.add_argument(side, type=Path)
        parser.add_argument(side + "_sha256")
        parser.add_argument(rows, type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        return run(args)
    except exp.Invalid as error:
        print(error.args[0], file=sys.stderr)
    except (
        OSError,
        TypeError,
        LookupError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    ):
        print("invalid_comparison", file=sys.stderr)
    finally:
        os.umask(mask)
    return 2


if __name__ == "__main__":
    sys.exit(main())
