"""AR226. Replay the fixed acoustic cohort through three frozen CT2 readers.

One mode and traversal per acquisition. Neither the dry pass nor verification
decodes. The VD54 receipt is a weight integrity dependency of WT102 only.
All 263 waveforms come from the 174 near sources of the synthetic tune bank.
"""

import os
from pathlib import Path
import subprocess
import sys

import array_alternate as capture
import array_alternate_score as score
import ct2_report
import ct2_run as reader
import experiment as exp
from experiment import require
from hybrid_run import encode, sha

PRODUCER = "1af0b4044adebcf9e5c946a2444fe18b873c7ce2"
ACOUSTIC = "212332d78b669a8fc4280c64202a31f4af17c08ff98cde898b68c790c698bb63"
BINARY = "31defaa988e102282d53712437b437a7dfc8ad015efa042d2f839e9d93fa4f2a"
TAPE = "a11d6f2567c86194861d91b41d335efbee7efe404071f6b5f993ad5f0ad9e460"
EXPORTED = "3568e1b9891c79baa7642d98b76c02fa07eb054d5f5fca485c35961ade03be6f"
ANCHOR = "50312cad0ba2af2ee88b26ba6bc92fc1d72240b67314718a7ebf610a1ea86c7f"
PREFIX = "ar226-ct2"
STORE = reader.store
SEALED = reader.ft97._sealed
FLAGS = dict(**reader.FLAGS, authorization_measured=False, source_room_inferred=False)


def _source(root):
    STORE.private(root, folder=True)
    git = exp.version
    # Only additive commits can replay this receipt. Check every path in
    # the recorded tree, including Rust, and check the live hashes again.
    require(
        git(["git", "merge-base", PRODUCER, "HEAD"]) == PRODUCER
        and not git(
            [
                "git",
                "diff",
                "--no-renames",
                "--name-only",
                "--diff-filter=a",
                PRODUCER,
                "HEAD",
                "--",
            ]
        )
        and git(["git", "rev-parse", "--show-toplevel"]) == str(exp.ROOT),
        "ar228_parent",
    )
    folder = root / capture.OUTPUT
    stamp = capture.bank._snapshot(folder)
    require(
        set(stamp[1]) == set(capture.ARTIFACTS) | {"summary.json"}, "ar228_inventory"
    )
    receipt = STORE.locked(folder / "summary.json", ACOUSTIC)
    state, cases = capture._scope(root)
    ident = state["source"]
    require(
        capture.ct2_reads is score.ct2_reads is reader.reads
        and ct2_report.read is reader
        and capture.exp is reader.exp is exp
        and score.measure is exp.measure
        and score.ARMS == reader.ARMS
        and score.ORDERS == reader.ORDERS,
        "ar228_code",
    )
    files = {
        Path(m.__file__).name: Path(m.__file__)
        for m in (
            sys.modules[__name__],
            score,
            score.ct2_cost,
            score.measure,
            score.corpus,
        )
    }
    require(
        len(files) == 5
        and all(
            p == p.resolve(strict=True) and p.parent == exp.LAB for p in files.values()
        ),
        "ar228_local",
    )
    weights, meta = reader._scope(root, "vd54", ANCHOR, EXPORTED)
    require(
        meta["source"]["checkout"] == ident["git"]
        and meta["source"]["options"] == reader.reads._WORKER,
        "ar228_reader",
    )
    provenance = dict(
        acoustic=ACOUSTIC,
        native=BINARY,
        producer=PRODUCER,
        tape=TAPE,
        scorer=ident["git"],
        protocol=capture.PROTOCOL,
        weights=meta,
        files={k: exp.digest(v) for k, v in files.items()},
    )
    original = dict(state, source=dict(ident, git=PRODUCER))
    return (
        (stamp, receipt, state, cases, weights, exp.stamps(files)),
        original,
        provenance,
    )


def _inventory(root):
    snaps, original, info = _source(root)
    _, receipt, _, cases, *_ = snaps
    rebuilt, slots, pcm = capture._inspect(
        root, root / capture.OUTPUT, original, cases, BINARY
    )
    require(
        rebuilt == receipt
        and len(pcm) == 263
        and len(slots) == 1392
        and sha(encode(list(pcm))) == TAPE,
        "ar228_bank",
    )
    return snaps, original, info, (cases, slots, pcm)


def _path(root, cell):
    require(type(cell) is tuple and cell in reader.SCHEDULE, "ar228_cell")
    return root / f"{PREFIX}-{cell[0]}-{cell[1]}"


def _body(info, pcm, cell, rows, telemetry):
    order, arm = cell
    reader._check(rows, telemetry, pcm, order)
    return encode(
        dict(
            schema="nexa-synthetic-ar226-ct2-v1",
            **FLAGS,
            source=info,
            order=order,
            arm=arm,
            model=info["weights"]["binaries"][arm],
            rows=rows,
            telemetry=telemetry,
        )
    )


def _read(info, pcm, cell, raw):
    d = STORE.record(raw, "ar228_read")
    require(type(d) is dict and {"rows", "telemetry"} <= d.keys(), "ar228_missing")
    rows = d["rows"]
    require(_body(info, pcm, cell, rows, d["telemetry"]) == raw, "ar228_tape")
    return rows


def _comparison(root, info, data, pins):
    ordered = ct2_report._pins(pins)

    def gather():
        return {k: SEALED(_path(root, k), v) for k, v in ordered.items()}

    cohort = gather()
    tapes = {
        (a, o): _read(info, data[2], (o, a), raw) for (o, a), (_, raw) in cohort.items()
    }
    result = score.report(*data, tapes)
    require(cohort == gather(), "ar228_drift")
    return encode(
        dict(
            schema="nexa-synthetic-ar226-results-v1",
            **FLAGS,
            source=info,
            runs={"-".join(k): pin for k, pin in ordered.items()},
            results=result,
        )
    )


def _preview(info, pcm):
    # Check the ordered inventory without opening a model.
    reader.reads._plan(pcm, "forward")
    reader.reads._plan(pcm, "reverse")
    return encode(
        dict(
            schema="nexa-synthetic-ar226-layout-v1",
            **FLAGS,
            source=info,
            sizes=[p.size for p in pcm.values()],
            schedule=reader.SCHEDULE,
        )
    )


def run(root, args, verify=None):
    require(type(args) is list and len(args) in (0, 2, 6), "ar228_args")
    STORE.private(root, folder=True)
    if len(args) == 2:
        cell = tuple(args)
        out = _path(root, cell)
    else:
        out = root / (PREFIX + ("-results" if args else "-layout"))
    if verify is not None:
        previous = SEALED(out, reader.bank._pin(verify))
    else:
        require(not os.path.lexists(out), "ar228_exists")
    if verify is not None or len(args) != 2:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "ar228_cpu")
    full = _inventory(root)
    _, _, info, data = full
    pcm = data[2]
    if not args:
        raw = _preview(info, pcm)
    elif len(args) == 6:
        raw = _comparison(root, info, data, args)
    elif verify is not None:
        raw = previous[1]
        _read(info, pcm, cell, raw)
    else:
        raw = _body(info, pcm, cell, *reader._acquire(root, pcm, *cell))
    reader.reads._plan(pcm, "forward")
    require(
        sha(encode(list(pcm))) == TAPE and _source(root) == full[:3], "ar228_changed"
    )
    pin = sha(raw)
    if verify is None:
        STORE.store_new(root, out, {"summary.json": raw})
        require(SEALED(out, pin)[1] == raw, "ar228_publish")
    else:
        require(
            pin == verify and previous[1] == raw and previous == SEALED(out, pin),
            "ar228_verify",
        )
    return pin


def main(argv=None):
    p = exp.Parser(allow_abbrev=False, description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("args", nargs="*")
    p.add_argument("--verify", action="append")
    a = p.parse_args(argv)
    try:
        require(not a.verify or len(a.verify) == 1, "ar228_options")
        pin = run(a.root, a.args, a.verify[0] if a.verify else None)
    except (
        exp.Invalid,
        ValueError,
        TypeError,
        OSError,
        OverflowError,
        KeyError,
        RuntimeError,
        subprocess.SubprocessError,
    ):
        print("ar228_invalid", file=sys.stderr)
        return 1
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
