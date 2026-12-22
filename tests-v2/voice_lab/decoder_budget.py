"""RW286. One fresh CPU process per arm and order on CP216's 22 synthetic cuts.

Use CP216's two-checkout environment (WT102 reader before this driver).
The private receipt retains the synthetic rows. cold_ns sums model load and
first transcription wall time, excluding queueing, process startup and I/O
outside those two clocks. Verification checks the original observations and
recomputes their aggregates without loading a recognizer or timing a replay.
"""

import os
from pathlib import Path
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import read_capacity as cap

ARMS = ("base", "wla1", "wla2")
THREADS = 4
SCHEMA = "nexa-synthetic-rw286-v1"
# Canonical [CP216 module digests, LP200 replay file digests] at b9fc0dbc.
SOURCES = "917ecd8888a09e08296eb0e9a015c3c7fb22f38761b778eba7fdb534a0f09a8b"


def _source(root, binary):
    here = Path(__file__)
    require(
        here == cap.bank.replay.LAB / "decoder_budget.py"
        and here == here.resolve(strict=True),
        "rw286_module",
    )
    files = {here.name: here}
    before = exp.stamps(files)
    state, info = cap._source(root, binary, THREADS)
    modules = info["modules"]
    require(
        sha(encode([modules, info["replay"]["files"]])) == SOURCES
        and cap.edge.reader.ARMS == ARMS
        and info["binaries"].keys() == set(ARMS),
        "rw286_source",
    )
    updated = {**modules, here.name: exp.digest(here)}
    require(exp.stamps(files) == before, "rw286_changed")
    return (state, before), dict(info, modules=updated)


def run(root, binary, arm, threads, order, verify=None):
    """Publish exactly one new receipt or authenticate and replay its summary."""
    require(
        type(arm) is str
        and arm in ARMS
        and type(threads) is int
        and threads == THREADS
        and type(order) is str
        and order in cap.ORDERS,
        "rw286_args",
    )
    folder = root / f"rw286-{arm}-{threads}-{order}"
    sealed = cap.bank.replay.ft97._sealed
    if verify is None:
        require(not os.path.lexists(folder), "rw286_exists")
    else:
        cap.edge.reader.bank._pin(verify)
    initial = _source(root, binary)
    source = initial[1]
    if verify is not None:
        previous = sealed(folder, verify)
        payload = cap.cpu._field(previous[1], "payload")
    inventory = cap.bank.inventory(root)
    pcm = cap._eligible(*inventory)
    header = dict(
        schema=SCHEMA,
        **cap.FLAGS,
        source=source,
        model_sha256=source["binaries"][arm],
        inventory=inventory[2],
        grid_sha256=cap.edge.GRID,
        arm=arm,
        threads=threads,
        order=order,
    )
    if verify is None:
        payload = cap._measure(root, pcm, arm, threads, order)
    receipt = cap.edge.reader.store.record(
        cap._receipt(header, pcm, payload), "rw286_receipt"
    )
    cold_ns = payload["load_ns"] + receipt["first"]["wall_ns"]["total"]
    raw = encode(dict(receipt, cold_ns=cold_ns))
    require(
        _source(root, binary) == initial
        and tuple(cap._eligible(*inventory)) == tuple(pcm),
        "rw286_changed",
    )
    pin = sha(raw)
    if verify is not None:
        require(
            pin == verify and previous[1] == raw and sealed(folder, pin) == previous,
            "rw286_receipt",
        )
    else:
        cap.edge.reader.store.store_new(root, folder, {cap.bank.replay.SUMMARY: raw})
        require(sealed(folder, pin)[1] == raw, "rw286_written")
    return pin


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("threads", choices=(str(THREADS),))
    p.add_argument("order", choices=cap.ORDERS)
    p.add_argument("--verify", action="append")
    args = p.parse_args(argv)
    try:
        [verify] = args.verify or [None]
        pin = run(
            args.root, args.binary, args.arm, int(args.threads), args.order, verify
        )
    except Exception:
        print("rw286_invalid", file=sys.stderr)
        return 1
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
