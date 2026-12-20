"""VD86-V. Reconstruct the complete synthetic acquisition from five external seals.

The launcher checks the test executable, environment and assets before and
after each run. This reader authenticates the declaration, not the process.
Nothing here transcribes, authorizes, synthesizes, or contacts a service.
"""

import os
from pathlib import Path
import sys

from boundary_audit import read
import experiment as exp
from experiment import Invalid, require
import fresh_acoustic as audio
import fresh_detection as detection
from hybrid_run import encode, sha
import profile_stage as store
import voice_design_bank as bank

REVISION = "d32e6ea456f6402a0a3a295907f4c492d6e8b526"
BINARY = "9432a540e0ab9ebf8984cac906c99b882cec613c1b93a770977398a5ed79d485"
BUILD = f"{REVISION} {BINARY}\n".encode()
FOLDER = "vd86-capture"
OUT = "vd86-measure"
ORDERS = ("forward", "reverse")
# Unlike a single JSON document each stream can contain 1,536 complete
# frame traces. Bound even malformed files before reading any one of them.
LIMIT = 64 << 20


def _inputs(pins):
    require(type(pins) in (list, tuple) and len(pins) == 5, "vd86v_pins")
    a, b, c, d, e = map(bank._pin, pins)
    return dict(
        native=dict(forward=a, reverse=b),
        adapter=c,
        captures=dict(forward=d, reverse=e),
    )


def _snapshot(root, state, native):
    require(os.path.samestat(store.private(root, folder=True), state), "vd86v_root")
    folder = root / FOLDER
    stamp, files = bank._snapshot(folder)
    require(
        files.keys() == {"build", *(k + ".jsonl" for k in ORDERS)}
        and store.locked(folder / "build") == BUILD,
        "vd86v_build",
    )
    return (
        stamp,
        files,
        audio._sources(root, state, native),
        audio.blind._snapshot(root / audio.FOLDER),
        {
            f: exp.digest(exp.LAB / (f + ".py"))
            for f in (
                "fresh_measure",
                "fresh_detection",
                "voice_design_capture",
                "voice_design_intervals",
                "boundary_audit",
                "dual_phase_events",
                "boundary_trace",
                "bridge_proof_inputs",
                "rebind_reads",
                "measure",
                "phase_repeat_inputs",
                "profile_stage",
                "hybrid_run",
                "bridge_proof",
                "ablate_transcript",
                "name_cover",
                "experiment",
            )
        },
    )


def _read(root, pins):
    sources = _inputs(pins)
    state = store.private(root, folder=True)
    before = _snapshot(root, state, sources["native"])
    slots = audio.load(root, **sources["native"], pin=sources["adapter"])
    streams = []
    for k in ORDERS:
        path = root / FOLDER / (k + ".jsonl")
        info = store.private(path)
        raw = read(path, LIMIT) if info.st_size else b""
        require(sha(raw) == sources["captures"][k], "vd86v_seal")
        streams.append(raw)
    rows, result = detection.validated(slots, *streams)
    require(before == _snapshot(root, state, sources["native"]), "vd86v_changed")
    receipt = dict(
        schema="nexa-synthetic-vd86-measure-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        executable_declared_by_launcher=dict(revision=REVISION, sha256=BINARY),
        inputs=sources,
        source=before[-1],
        result=result,
    )
    return slots, rows, receipt


def evaluate(root: Path, pins, verify=None):
    """Verify an existing report or publish the first complete one."""
    try:
        folder = root / OUT
        if verify is not None:
            bank._pin(verify)
            snapshot = bank._snapshot(folder)
            store.locked(folder / "summary.json", verify)
        _, _, receipt = _read(root, pins)
        body = encode(receipt)
        pin = sha(body)
        if verify is None:
            store.store_new(root, folder, {"summary.json": body})
            snapshot = bank._snapshot(folder)
        require(
            (verify is None or verify == pin)
            and snapshot[1].keys() == {"summary.json"}
            and store.locked(folder / "summary.json", pin) == body
            and bank._snapshot(folder) == snapshot,
            "vd86v_report",
        )
        return pin
    except detection.capture.BAD:
        raise Invalid("vd86v_invalid") from None


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("pins", nargs=5)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    try:
        pin = evaluate(a.root, a.pins, a.verify)
    except (Invalid, OSError):
        print("VD86-V invalid", file=sys.stderr)
        return 2
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
