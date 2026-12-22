"""LP236. Acquire one synthetic CUDA pair or replay all six cells offline.

The launcher owns the GPU lease. Verification never initializes CT2. Only the
sealed synthetic cells retain reader text. The report contains aggregates
and LP206 position indices, with no authorization or language claim.
"""

import gc
import os
from pathlib import Path
import sys
import time

import edge_gpu_source as bind
from experiment import Parser, require
from hybrid_run import encode, sha

compare = bind.compare
margin = bind.margin
lp = bind.lp
reader = bind.reader
prior = bind.fixture.prior
sealed = reader.ft97._sealed
POSITIONS = 33
CATALOGS = ("outer", "inner")
SEPARATION = 2


def _check(data):
    for name, grid in zip(CATALOGS, (lp.GRID, margin.GRID), strict=True):
        margin._check(data[name], grid)
        require(
            sum(len(rows) for rows in data[name][0].values()) == POSITIONS,
            "lp236_count",
        )


def _header(source, data):
    return dict(
        **lp.FLAGS,
        native_output=False,
        authorization_measured=False,
        repeats_are_independent=False,
        results_are_proposals=True,
        added_ms=dict(s0=0, s1=80, s2=160, s3=240),
        separation_s=SEPARATION,
        source=source,
        outer_grid=data["outer"][2],
        inner_grid=data["inner"][2],
    )


def _folder(root, cell):
    return root / f"lp236-{cell[0]}-{cell[1]}"


def _catalogs(order):
    return CATALOGS if order == "forward" else CATALOGS[::-1]


def _cell(header, data, cell, parts):
    order, arm = cell
    require(type(parts) is list and len(parts) == 2, "lp236_parts")
    for name, part in zip(_catalogs(order), parts, strict=True):
        require(
            type(part) is dict
            and part.keys() == {"catalog", "rows", "telemetry"}
            and part["catalog"] == name,
            "lp236_catalog",
        )
        reader._check(part["rows"], part["telemetry"], data[name][1], order)
    return encode(
        dict(
            schema="nexa-synthetic-lp236-cell-v1",
            **header,
            order=order,
            arm=arm,
            model=header["source"]["weights"]["binaries"][arm],
            parts=parts,
        )
    )


def _acquire(root, header, data, cell):
    order, arm = cell
    parts = []
    for name in _catalogs(order):
        if parts:
            # Separate WT102 loads. Let the previous model go before the
            # next real resource check. No polling until the gate passes.
            gc.collect()
            time.sleep(SEPARATION)
        pcm = data[name][1]
        rows, telemetry = reader._acquire(root, pcm, order, arm)
        reader._check(rows, telemetry, pcm, order)
        parts.append(dict(catalog=name, rows=rows, telemetry=telemetry))
        if len(parts) == 1:
            first = sha(encode(parts[0]))
    require(first == sha(encode(parts[0])), "lp236_mutated")
    return _cell(header, data, cell, parts)


def _read(header, data, cell, raw):
    doc = reader.store.record(raw, "lp236_json")
    require(type(doc) is dict and "parts" in doc, "lp236_shape")
    parts = doc["parts"]
    require(_cell(header, data, cell, parts) == raw, "lp236_cell")
    return parts


def _cohort(root, pins):
    return {k: sealed(_folder(root, k), pin) for k, pin in pins.items()}


def _report(root, binary, header, data, pins, snapshots):
    tapes = {n: {o: {} for o in reader.ORDERS} for n in CATALOGS}
    telemetry = {n: {o: {} for o in reader.ORDERS} for n in CATALOGS}
    for cell, (_, raw) in snapshots.items():
        order, arm = cell
        for part in _read(header, data, cell, raw):
            name = part["catalog"]
            tapes[name][order][arm] = part["rows"]
            telemetry[name][order][arm] = part["telemetry"]

    def proof():
        return [prior._proof(tapes[n], telemetry[n], pins) for n in CATALOGS]

    def clocks(name, key):
        return {
            o: {a: r[key] for a, r in arms.items()}
            for o, arms in telemetry[name].items()
        }

    before = proof()
    outer, inner = data["outer"], data["inner"]
    a, b = tapes["outer"], tapes["inner"]
    # Recompute LP200 from the same CUDA cells. Pass the observed load
    # clocks and process peaks, never historical CPU readings or results.
    original = lp._evaluate(
        root,
        binary,
        outer[0],
        outer[1],
        a,
        clocks("outer", "load_ns"),
        clocks("outer", "process_maxrss_kib"),
    )
    cost = lp.cpu.cost.report(inner[1], b, clocks("inner", "load_ns"))
    result = compare._score(root, binary, outer, inner, a, b, original)
    require(before == proof(), "lp236_drift")
    return encode(
        dict(
            schema="nexa-synthetic-lp236-results-v1",
            **header,
            inputs=[dict(order=o, arm=a, tape=p) for (o, a), p in pins.items()],
            outer_cost=original["cost"],
            inner_cost=cost,
            rss_scope="cumulative_process_peak_within_cell",
            telemetry=telemetry,
            **result,
        )
    )


def _environment(acquiring):
    if acquiring:
        reader.factor._environment()
    else:
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "lp236_cpu")


def run(root, binary, args, verify=None):
    require(
        type(args) is list
        and len(args) in (2, 6)
        and all(type(v) is str for v in args),
        "lp236_args",
    )
    reader.store.private(root, folder=True)
    if len(args) == 2:
        cell = tuple(args)
        require(cell in reader.SCHEDULE, "lp236_schedule")
        out = _folder(root, cell)
    else:
        cell = None
        pins = prior._pins(args)
        out = root / "lp236-results"
    acquiring = cell is not None and verify is None
    _environment(acquiring)
    if verify is None:
        require(not os.path.lexists(out), "lp236_exists")
    else:
        previous = sealed(out, reader.bank._pin(verify))
    start, source = bind.scope(root, binary, Path(__file__), acquiring)
    evidence = encode(source)
    data = dict(zip(CATALOGS, margin.inventory(root), strict=True))
    _check(data)
    header = _header(source, data)
    if cell is None:
        snapshots = _cohort(root, pins)
        raw = _report(root, binary, header, data, pins, snapshots)
    elif acquiring:
        raw = _acquire(root, header, data, cell)
    else:
        raw = previous[1]
        _read(header, data, cell, raw)
    require(len(raw) < reader.store.LIMIT, "lp236_size")
    _check(data)
    _environment(acquiring)
    end, checked = bind.scope(root, binary, Path(__file__), acquiring)
    require(
        start == end and evidence == encode(source) == encode(checked), "lp236_changed"
    )
    if cell is None:
        # A cell replaced during the final model/source recheck is stale too.
        require(snapshots == _cohort(root, pins), "lp236_drift")
    pin = sha(raw)
    if verify is None:
        reader.store.store_new(root, out, {bind.replay.SUMMARY: raw})
        require(sealed(out, pin)[1] == raw, "lp236_written")
    else:
        require(
            pin == verify and previous[1] == raw and previous == sealed(out, pin),
            "lp236_verify",
        )
    return pin


def main(argv=None):
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("args", nargs="+", metavar="ORDER_ARM_OR_PINS")
    parser.add_argument("--verify", action="append")
    args = parser.parse_args(argv)
    mask = os.umask(0o077)
    try:
        [pin] = args.verify or [None]
        print(run(args.root, args.binary, args.args, pin))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("lp236_invalid", file=sys.stderr)
        return 2
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())
