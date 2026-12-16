"""KS2. Recompute paired, sealed, synthetic home comparisons without device access."""

from pathlib import Path
import re

import boundary_proof as proof
import endpoint_report as ep
import experiment as exp
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

ARMS = ("cur", "h90")
BRAINS = {
    "before": "8e0e72dfeac3d3bb3fd39c483c6e642d5480f7a6",
    "after": "83c67025af1997df0420eb64fb1499b7d70f61f0",
}
PINS = re.compile(r"[0-9a-f]{64}")
MAX = 64 * 2**20


def source():
    return dict(
        ep._source(),
        speaker={
            name: exp.digest(exp.LAB / name)
            for name in (
                "speaker_reserve.py",
                "speaker_reads.py",
                "speaker_score.py",
                "speaker_diff.py",
                "speaker_report.py",
                "SPEAKER_RESERVE.md",
                "SPEAKER_CAPTURE.md",
                "SPEAKER_READS.md",
                "SPEAKER_SCORE.md",
                "SPEAKER_DIFF.md",
                "SPEAKER_REPORT.md",
            )
        },
    )


def _houses(root, homes, reads_pin):
    files = {
        "commit",
        "input",
        "output.pins",
        *(f"{arm}-{mode}.jsonl" for arm in ARMS for mode in proof.MODES),
    }
    require(homes.keys() == BRAINS.keys(), "ks2_versions")
    results = {}
    for name, producer in BRAINS.items():
        label, digest = homes[name]
        require(
            re.fullmatch("rc40ks2[a-z0-9-]{1,40}", label) and PINS.fullmatch(digest),
            "ks2_receipt_path",
        )
        path = root / label
        require(
            path.resolve() == path
            and path.is_dir()
            and {p.name for p in path.iterdir()} == files,
            "ks2_inventory",
        )
        results[name] = proof.receipt_files(path, ARMS, digest, producer, reads_pin)
    return results


def _matrix(verified, bodies, score):
    cases, events, columns, context = verified
    require(
        set(events) == set(columns) == set(ARMS)
        and context["files"] == {k: sha(data) for k, data in columns.items()},
        "ks2_columns",
    )
    reports = {version: {} for version in BRAINS}
    for arm in ARMS:
        capture = events[arm]
        require([r["id"] for r in capture] == list(cases), "ks2_order")
        native = {event["id"]: event for event in capture}
        keys = [
            (key, i)
            for key, event in native.items()
            for i in range(len(event["clips"]))
        ]
        raw = columns[arm]
        bound = ep._slots(raw, keys)
        for version in BRAINS:
            modes = reports[version][arm] = {}
            for mode, suggestion in proof.MODES.items():
                receipts = ep._slots(bodies[version][f"{arm}-{mode}.jsonl"], keys)
                proof.bind_receipts(raw, receipts.values(), suggestion)
                modes[mode] = score(
                    cases, native, bound, receipts, profile=(4, suggestion)
                )
    return reports


def run(root, label, capture, reader, homes, verify=None):
    # No fallback to newly recorded inputs, local services or model calls.
    from speaker_diff import compare
    from speaker_reads import load_verified
    from speaker_score import summarize

    require(
        root == exp.outside(root)
        and root.is_dir()
        and re.fullmatch(r"ks2-report-[a-z0-9-]{1,40}", label)
        and re.fullmatch(r"rc40ks2a[0-9]{1,3}", capture[0])
        and re.fullmatch(r"ks2-[a-z0-9-]{1,48}", reader[0])
        and PINS.fullmatch(reader[1])
        and PINS.fullmatch(capture[1]),
        "ks2_arguments",
    )
    output = root / (label + ".json")
    require(
        not output.is_symlink()
        and (
            (verify is None and not output.exists())
            or (verify is not None and sha(read(output, MAX)) == verify)
        ),
        "ks2_target",
    )
    src = source()
    reads_dir = root / reader[0]
    verified = load_verified(root, reads_dir, tuple(capture), reader[1])
    require(
        verified[3]["source"]["git"] == src["git"]
        and verified[3]["schema"] == "nexa-ks2-reads-v1"
        and verified[3]["synthetic_only"] is True
        and verified[3]["production_authorized_by_report"] is False,
        "ks2_reader_commit",
    )
    bodies = _houses(root, homes, reader[1])
    reports = _matrix(verified, bodies, summarize)
    data = encode(
        dict(
            schema="nexa-ks2-report-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            source=src,
            capture_sha256=capture[1],
            reads_sha256=reader[1],
            brain=BRAINS,
            receipts_sha256={k: homes[k][1] for k in BRAINS},
            reports=reports,
            differences=compare(reports),
        )
    )
    require(
        0 < len(data) <= MAX
        and _houses(root, homes, reader[1]) == bodies
        and load_verified(root, reads_dir, tuple(capture), reader[1]) == verified
        and source() == src,
        "ks2_drift",
    )
    if verify is None:
        publish(output, data)
    require(
        read(output, MAX) == data and (verify is None or sha(data) == verify),
        "ks2_result",
    )
    return sha(data)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("label")
    p.add_argument("--capture", nargs=2, required=True)
    p.add_argument("--reader", nargs=2, required=True)
    for name in BRAINS:
        p.add_argument("--" + name, nargs=2, required=True)
    p.add_argument("--verify")
    try:
        args = p.parse_args(argv)
        homes = {k: getattr(args, k) for k in BRAINS}
        print(run(args.root, args.label, args.capture, args.reader, homes, args.verify))
        return 0
    except (ImportError, RuntimeError):
        print("KS2 unavailable")
        return 3
    except (exp.Invalid, ValueError, OSError):
        print("KS2 rejected")
        return 2
    except Exception:
        # Surface a distinct internal failure without copying a path,
        # record or third-party diagnostic to an operator's shell.
        print("KS2 internal error")
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
