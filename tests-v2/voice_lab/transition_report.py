"""Verify two TR1 simulations against one independently sealed KS2 recording bank."""

from pathlib import Path
import re

import boundary_proof as proof
import endpoint_reads as reads
import endpoint_report as ep
import experiment as exp
import speaker_reads as ks
import speaker_report
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha

# An immutable fixture from the original blind campaign. Only the decision
# layer varies. Reconstruct every WAV interval and check both deliveries
# against this reader, even when the new program uses a newer publisher.
CAPTURE = (
    "rc40ks2a1",
    "11e24c357d2ffe004cdafb4014b1005612e0f57fe4841c26e81ac47ba0f1c3ac",
)
READER = "ks2-rc40ks2r1"
PRODUCER = "8bf65690f4f22f7cb4e1458bdef355efcab8c1b5"
SEAL = "dcbadb83651327620f83da06ef3cb5ba26398a0e7203885023289b4e2ac4fec7"
VERSIONS = ("before", "after")
ARMS = ("cur", "h90")
MAX = 64 * 2**20
PIN = re.compile(r"[0-9a-f]{64}")


def source():
    return dict(
        speaker_report.source(),
        transitions={
            f: exp.digest(exp.LAB / f)
            for f in (
                "transition_report.py",
                "transition_score.py",
                "transition_diff.py",
                "TRANSITION_REPORT.md",
                "TRANSITIONS.md",
                "TRANSITION_DIFF.md",
                "TRANSITION_SCORE.md",
            )
        },
    )


def _frozen(root):
    folder = root / READER
    require(folder.resolve() == folder, "tr1_reader_path")
    identity = ks._inventory(folder)
    body = read(folder / ks.REPORT, 2**20)
    require(sha(body) == SEAL, "tr1_reader_seal")
    record = reads.parse(body)
    require(
        record["schema"] == "nexa-ks2-reads-v1"
        and record["source"]["git"] == PRODUCER
        and record["synthetic_only"] is True
        and record["production_authorized_by_report"] is False
        and record["manifest"] == ks.MANIFEST,
        "tr1_origin",
    )
    columns = {arm: ks._column(folder, arm) for arm in ARMS}
    require(
        record["files"] == {k: sha(v) for k, v in columns.items()},
        "tr1_columns",
    )
    bank, cases, events, meta = ks._inputs(root, CAPTURE)
    require(
        encode(record["capture"]) == encode(meta)
        and set(events) == set(ARMS)
        and all([e["id"] for e in events[a]] == list(cases) for a in ARMS),
        "tr1_capture",
    )
    # No inference and no attempt to mint new provenance for old reads.
    _, counts = reads.compare(cases, events, bank, inputs=columns)
    require(
        all(encode(record[k]) == encode(x) for k, x in counts.items()),
        "tr1_population",
    )
    ks._check_output(folder, identity, columns, body)
    return cases, events, columns


def _receipts(root, homes, initials):
    require(set(homes) == set(VERSIONS), "tr1_versions")
    arms = tuple(f"{initial}-{arm}" for initial in initials for arm in ARMS)
    inventory = {"input", "output.pins", "commit"} | {
        f"{arm}-{mode}.jsonl" for arm in arms for mode in proof.MODES
    }
    result = {}
    for version in VERSIONS:
        folder, commit, pin = homes[version]
        require(
            re.fullmatch(r"rc40trks[a-z0-9-]{1,36}", folder)
            and re.fullmatch(r"[0-9a-f]{40}", commit)
            and PIN.fullmatch(pin),
            "tr1_contract",
        )
        path = root / folder
        require(
            path.is_dir()
            and path.resolve() == path
            and {p.name for p in path.iterdir()} == inventory,
            "tr1_inventory",
        )
        result[version] = proof.receipt_files(path, arms, pin, commit, SEAL)
    require(homes["before"][0] != homes["after"][0], "tr1_same_run")
    return result


def _matrix(inputs, bodies, score, initials):
    cases, events, columns = inputs
    reports = {version: {} for version in VERSIONS}
    for arm in ARMS:
        native = {e["id"]: e for e in events[arm]}
        keys = [(k, i) for k, e in native.items() for i in range(len(e["clips"]))]
        raw = columns[arm]
        bound = ep._slots(raw, keys)
        for version in VERSIONS:
            states = reports[version][arm] = {}
            for initial in initials:
                modes = states[initial] = {}
                for mode, suggestion in proof.MODES.items():
                    data = bodies[version][f"{initial}-{arm}-{mode}.jsonl"]
                    receipts = ep._slots(data, keys)
                    proof.bind_receipts(raw, receipts.values(), suggestion)
                    modes[mode] = score(
                        cases,
                        native,
                        bound,
                        receipts,
                        initial=initial,
                        profile=(4, suggestion),
                    )
    return reports


def run(root, label, homes, verify=None):
    from transition_score import INITIALS, summarize
    from transition_diff import compare

    require(
        root == exp.outside(root)
        and root.is_dir()
        and re.fullmatch(r"tr1-report-[a-z0-9-]{1,40}", label),
        "tr1_arguments",
    )
    output = root / (label + ".json")
    require(
        not output.is_symlink()
        and (
            (verify is None and not output.exists())
            or (
                verify is not None
                and PIN.fullmatch(verify)
                and sha(read(output, MAX)) == verify
            )
        ),
        "tr1_target",
    )
    src = source()
    bodies = _receipts(root, homes, INITIALS)
    frozen = _frozen(root)
    reports = _matrix(frozen, bodies, summarize, INITIALS)
    data = encode(
        dict(
            schema="nexa-tr1-report-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            source=src,
            capture_sha256=CAPTURE[1],
            reads_sha256=SEAL,
            reader_git=PRODUCER,
            brain={k: homes[k][1] for k in VERSIONS},
            receipts_sha256={k: homes[k][2] for k in VERSIONS},
            reports=reports,
            differences=compare(reports),
        )
    )
    require(
        0 < len(data) <= MAX
        and _receipts(root, homes, INITIALS) == bodies
        and _frozen(root) == frozen
        and source() == src,
        "tr1_drift",
    )
    if verify is None:
        publish(output, data)
    require(
        read(output, MAX) == data and (verify is None or sha(data) == verify),
        "tr1_result",
    )
    return sha(data)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("label")
    for name in VERSIONS:
        p.add_argument(
            "--" + name, nargs=3, required=True, metavar=("RUN", "COMMIT", "SHA256")
        )
    p.add_argument("--verify")
    try:
        a = p.parse_args(argv)
        print(run(a.root, a.label, {k: getattr(a, k) for k in VERSIONS}, a.verify))
        return 0
    except (ImportError, RuntimeError):
        print("TR1 unavailable")
        return 3
    except (exp.Invalid, OSError, ValueError, KeyError, TypeError):
        print("TR1 rejected")
        return 2
    except Exception:
        print("TR1 internal error")
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
