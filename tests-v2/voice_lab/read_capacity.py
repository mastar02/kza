"""CP216. Bound the cost of a local, passive read on synthetic LP200 cuts.

Only material in the length range of the private Spanish probe is used.
Lengths do not imply consent or eligibility. This lab reads no live archive.
One fresh process per cell. A verification reconstructs the receipt without
loading a recognizer. A second traversal uses a new model in reverse order.
"""

import gc
import os
from pathlib import Path
import resource
import sys
import time

import edge_reads as edge
import experiment as exp
from experiment import require
from hybrid_run import encode, sha

cpu = edge.cpu
bank = edge.bank
ARMS = ("base", "wla2")
THREADS = (1, 2, 4, 8)
ORDERS = ("forward", "reverse")
COMPUTE = "int8_float32"
FLAGS = dict(**edge.FLAGS, length_matched_only=True, queue_cost_measured=False)
SCHEMA = "nexa-synthetic-cp216-v1"


def _source(root, binary, threads):
    stamp, info = edge._source(root, binary, COMPUTE)
    here = Path(__file__)
    require(
        here == (bank.replay.LAB / "read_capacity.py").resolve(strict=True)
        and here.resolve(strict=True) == here,
        "cp216_module",
    )
    engine = dict(info["engine"], cpu_threads=threads)
    modules = dict(info["modules"], **{here.name: exp.digest(here)})
    return (stamp, exp.stamps({here.name: here})), dict(
        info, engine=engine, modules=modules
    )


def _eligible(groups, all_pcm, grid):
    require(
        sha(encode(grid)) == edge.GRID and bank.fingerprint(groups, all_pcm) == grid,
        "cp216_grid",
    )
    pcm = {key: x for key, x in all_pcm.items() if 5120 <= x.size <= 64000}
    require(len(pcm) == 22, "cp216_filter")
    cpu.ct.reads._plan(pcm, "forward")
    return pcm


def _measure(root, pcm, arm, threads, order):
    directory = (
        root / "assets/models" / cpu.ct.nbest.MODEL
        if arm == "base"
        else root / cpu.ct.export.OUT / arm
    )
    start = time.perf_counter_ns()
    model = cpu.cpu.open_model(directory, COMPUTE, threads=threads)
    loaded = time.perf_counter_ns() - start
    try:
        rows = cpu.cpu.read(model, pcm, order, COMPUTE)
        return dict(
            load_ns=loaded,
            rows=rows,
            rss_kib=cpu._kib(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, sys.platform
            ),
        )
    finally:
        del model
        gc.collect()


def _receipt(header, pcm, payload):
    cpu._validate(payload, pcm, header["order"])
    rows = payload["rows"]

    def timing(items):
        result = cpu.cost._times(items)
        # Ratio of cumulative process CPU time to wall time, in milli-cores.
        # This is an observation, independent of the requested CT2 pool size.
        result["milli_cores"] = round(
            1000 * result["cpu_ns"]["total"] / result["wall_ns"]["total"]
        )
        return result

    require(len(rows) >= 2, "cp216_count")
    return encode(
        dict(
            **header,
            payload=payload,
            all=timing(rows),
            first=timing(rows[:1]),
            rest=timing(rows[1:]),
        )
    )


def run(root, binary, arm, threads, order, verify=None):
    require(
        type(arm) is str
        and arm in ARMS
        and type(order) is str
        and order in ORDERS
        and type(threads) is int
        and threads in THREADS,
        "cp216_args",
    )
    if verify is not None:
        edge.reader.bank._pin(verify)
    folder = root / f"cp216-{arm}-{threads}-{order}"
    sealed = bank.replay.ft97._sealed
    if verify is None:
        require(not os.path.lexists(folder), "cp216_exists")
    initial = _source(root, binary, threads)
    groups, all_pcm, grid = bank.inventory(root)
    pcm = _eligible(groups, all_pcm, grid)
    header = dict(
        schema=SCHEMA,
        **FLAGS,
        source=initial[1],
        inventory=grid,
        arm=arm,
        threads=threads,
        order=order,
    )
    if verify is not None:
        previous = sealed(folder, verify)
        payload = cpu._field(previous[1], "payload")
    else:
        payload = _measure(root, pcm, arm, threads, order)
    raw = _receipt(header, pcm, payload)
    require(
        _source(root, binary, threads) == initial
        and bank.fingerprint(groups, all_pcm) == grid,
        "cp216_changed",
    )
    pin = sha(raw)
    if verify is not None:
        require(
            pin == verify and previous[1] == raw and sealed(folder, pin) == previous,
            "cp216_receipt",
        )
    else:
        edge.reader.store.store_new(root, folder, {bank.replay.SUMMARY: raw})
        require(sealed(folder, pin)[1] == raw, "cp216_written")
    return pin


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("threads", choices=tuple(map(str, THREADS)))
    p.add_argument("order", choices=ORDERS)
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        pin = run(
            args.root, args.binary, args.arm, int(args.threads), args.order, args.verify
        )
    except Exception:
        print("cp216_invalid", file=sys.stderr)
        return 1
    print(pin)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
