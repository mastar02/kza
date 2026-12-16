"""QD9-P. Verify and compare three sealed synthetic house scenarios offline."""

import re
from pathlib import Path

import boundary_proof as proof
import endpoint_report as endpoint
import experiment as exp
import quiet_decisions
import quiet_reads
from boundary_audit import read
from endpoint_reads import DIGEST
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

DEPENDENCIES = """
quiet_report.py quiet_decisions.py QUIET_DECISIONS.md quiet_reads.py
quiet_follow.py quiet_follow_score.py word_context_score.py third_vote_report.py
rate_views.py rebind_reads.py phase_repeat_inputs.py fresh_bank.py hybrid_run.py
""".split()


def source():
    return dict(
        endpoint._source(), quiet={k: exp.digest(exp.LAB / k) for k in DEPENDENCIES}
    )


def _inputs(root, arms, reader, house):
    directory, seal = reader
    folder, pin = house
    cases, events, reads, report = quiet_reads.verified(root, directory, arms, seal)
    names = [a[0] for a in arms]
    require(
        sha(encode(report)) == seal
        and report["order"] == list(reads) == names
        and all(reads.values()),
        "qd9_columns",
    )
    # Read only the fixed names. A house receipt cannot choose its own reader.
    bodies = proof.receipt_files(folder, names, pin, report["source"]["git"], seal)
    require(
        {p.name for p in folder.iterdir()}
        == {*bodies, "commit", "input", "output.pins"},
        "qd9_inventory",
    )
    return cases, events, reads, report, bodies


def _score(root, arms, reader, house, origin):
    cases, events, reads, report, bodies = _inputs(root, arms, reader, house)
    decisions = {}
    for mode, suggestion in proof.MODES.items():
        receipts = {
            v: endpoint._slots(bodies[f"{v}-{mode}.jsonl"], keys)
            for v, keys in reads.items()
        }
        decisions[mode] = quiet_decisions.summarize(
            cases, events, reads, receipts, report["files"], suggestion
        )
    return encode(
        dict(
            schema="nexa-quiet-report-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            source=origin,
            producer=report["source"]["git"],
            reads_sha256=reader[1],
            receipts_sha256=house[1],
            arms=report["arms"],
            files=report["files"],
            decisions=decisions,
        )
    )


def run(root, out, arms, reader, house, verify=None):
    names = [a[0] for a in arms]
    require(
        root.is_dir()
        and root == exp.outside(root)
        and out.parent == root
        and out.suffix == ".json"
        and out == exp.outside(out)
        and not out.is_symlink()
        and 2 <= len(names) <= 4
        and len(set(names)) == len(names)
        and {"a", "b"} <= set(names)
        and all(re.fullmatch("[a-z]", k) for k in names),
        "qd9_arguments",
    )
    reader, house = [(root / folder, pin) for folder, pin in (reader, house)]
    require(
        reader[0] != house[0]
        and all(
            path.parent == root
            and path == exp.outside(path)
            and path.is_dir()
            and re.fullmatch(DIGEST, seal)
            for path, seal in (reader, house)
        ),
        "qd9_locations",
    )
    if verify is None:
        require(not out.exists(), "qd9_exists")
    else:
        require(
            re.fullmatch(DIGEST, verify) and sha(read(out, proof.MAX)) == verify,
            "qd9_verify",
        )
    origin = source()
    data = _score(root, arms, reader, house, origin)
    # Keep no second copy of the full grid while rechecking the original pins.
    _inputs(root, arms, reader, house)
    require(len(data) <= proof.MAX and source() == origin, "qd9_drift")
    if verify is None:
        publish(out, data)
    require(
        read(out, proof.MAX) == data and (verify is None or sha(data) == verify),
        "qd9_output",
    )
    return sha(data)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--arm",
        nargs=4,
        action="append",
        required=True,
        metavar=("VERSION", "CAMPAIGN", "COMMIT", "SHA256"),
    )
    p.add_argument("--reads", nargs=2, required=True, metavar=("DIR", "REPORT_SHA256"))
    p.add_argument("--house", nargs=2, required=True, metavar=("DIR", "PINS_SHA256"))
    p.add_argument("--verify", metavar="OUTPUT_SHA256")
    a = p.parse_args(argv)
    try:
        print(run(a.root, a.out, a.arm, a.reads, a.house, a.verify))
    except Exception:
        print("qd9_report_failed")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
