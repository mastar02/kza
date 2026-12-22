"""CR195. Isolated, synthetic CPU inference and offline routing on CR192 cuts."""

import gc
import os
from pathlib import Path
import resource
import sys
import time

import ct2_run as ct
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import resume_catalog as catalog
import resume_cost as cost
import resume_counts as counts
import resume_cpu as cpu
import resume_run as base

PLAN = "34ef501d46c94274b6618a5fca9f284d60f280248b4b1da346c4443c4b4b2115"
GRID = "5d227cadbf568f6b3b0dbd5ac6d958542100de1d0297ccbfcb3fae07db7e1f2e"
COMPUTE = ("int8_float32", "float32")
ORDERS = ("forward", "reverse")
ARMS = ("base", "wla1", "wla2")
SCHEDULE = tuple(("forward", k) for k in ARMS) + tuple(
    ("reverse", k) for k in reversed(ARMS)
)
FLAGS = dict(
    synthetic_only=True,
    independent_validation=False,
    physical_actions_measured=False,
    functional_success_measured=False,
    production_authorized_by_report=False,
    room_scored=False,
    eos_observed=False,
)


def _source(root, binary, compute):
    cpu._cpu(compute)
    require(
        os.environ.get("OMP_NUM_THREADS") == "1"
        and os.environ.get("MKL_NUM_THREADS") == "1"
        and os.environ.get("OPENBLAS_NUM_THREADS") == "1",
        "cr195_threads",
    )
    state, plan = base._source(root)
    target, identity = base.cs._source(root, binary)
    here = Path(__file__).resolve(strict=True).parent
    recipe = here / "RESUME_READS.md"
    require(
        recipe == recipe.resolve(strict=True)
        and exp.digest(recipe) == PLAN
        and base.cs.reader is ct
        and catalog.base is base
        and cpu.reads is ct.reads
        and catalog.outcome is base.cs.prior.observer
        and catalog.VIEWS == base.scoring.VIEWS
        and ct.SCHEDULE == SCHEDULE
        and ct.ORDERS == ORDERS
        and ct.ARMS == ARMS
        and identity["reader"] == plan["reader"]
        and identity["runner"] == plan["runner"]
        and sha is ct.sha
        and encode is ct.encode,
        "cr195_recipe",
    )
    modules = (
        sys.modules[__name__],
        base,
        cpu,
        cost,
        counts,
        catalog,
        base.rule,
        base.scoring,
    )
    files = {Path(m.__file__).name: Path(m.__file__) for m in modules}
    require(
        len(files) == len(modules)
        and all(
            p.parent == here and p == p.resolve(strict=True) for p in files.values()
        ),
        "cr195_modules",
    )
    files[recipe.name] = recipe
    start = exp.stamps(files)
    signatures = {key: exp.digest(path) for key, path in files.items()}
    anchors = tuple(
        base.ft97._sealed(root / ("cr192-" + suite), pin)
        for suite, pin in catalog.PINS.items()
    )
    weights, reference = ct._scope(
        root, "vd54", base.cs.BASELINES["vd54"], base.cs.EXPORTED
    )
    stock = reference["source"]
    require(
        stock["checkout"] == identity["reader"]
        and stock["options"] == ct.reads._WORKER
        and start == exp.stamps(files),
        "cr195_reader",
    )
    return (state, target, start, anchors, weights), dict(
        runner=plan["runner"],
        reader=plan["reader"],
        plan=PLAN,
        modules=signatures,
        binary=identity["binary"],
        geometry=catalog.PINS.copy(),
        original=base.cs.BASELINES.copy(),
        exported=base.cs.EXPORTED,
        binaries=reference["binaries"],
        options=stock["options"],
        packages=stock["packages"],
        worker=stock["worker"],
        engine=dict(
            device="cpu",
            compute_type=compute,
            device_index=0,
            cpu_threads=1,
            num_workers=1,
            local_files_only=True,
        ),
    )


def _kib(peak, platform):
    require(platform in ("linux", "darwin"), "cr195_platform")
    return (peak + 1023) // 1024 if platform == "darwin" else peak


def _field(raw, key):
    row = base.store.record(raw, "cr195_record")
    require(type(row) is dict and key in row, "cr195_record")
    return row[key]


def _read(root, pcm, compute, order, arm):
    require((order, arm) in SCHEDULE, "cr195_schedule")
    directory = (
        root / "assets/models" / ct.nbest.MODEL
        if arm == "base"
        else root / ct.export.OUT / arm
    )
    start = time.perf_counter_ns()
    model = cpu.open_model(directory, compute)
    loaded = time.perf_counter_ns() - start
    try:
        # Use the same batch of immutable arrays. Only the traversal reverses.
        rows = cpu.read(model, pcm, order, compute)
        return dict(
            load_ns=loaded,
            rows=rows,
            rss_kib=_kib(
                resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, sys.platform
            ),
        )
    finally:
        del model
        gc.collect()


def _validate(payload, pcm, order):
    require(
        type(payload) is dict
        and payload.keys() == {"load_ns", "rows", "rss_kib"}
        and all(
            type(payload[k]) is int and 0 < payload[k] < 2**63
            for k in ("load_ns", "rss_kib")
        ),
        "cr195_clock",
    )
    ct.reads.validate(payload["rows"], pcm, order)


def _traverse(root, header, pcm, folder, pins):
    tapes = {o: {} for o in ORDERS}
    loads = {o: {} for o in ORDERS}
    peaks = {o: {} for o in ORDERS}
    receipts = {}
    for order, arm in SCHEDULE[len(pins) :]:
        destination = folder.with_name(f"{folder.name}-{order}-{arm}")
        require(not os.path.lexists(destination), "cr195_exists")
    for i, (order, arm) in enumerate(SCHEDULE):
        name = f"{order}-{arm}"
        destination = folder.with_name(f"{folder.name}-{name}")
        col = dict(schema="nexa-synthetic-cr195-cpu-v1", **header, order=order, arm=arm)
        if i < len(pins):
            seal = ct.bank._pin(pins[i])
            old = base.ft97._sealed(destination, seal)
            payload = _field(old[1], "payload")
            require(encode(dict(**col, payload=payload)) == old[1], "cr195_column")
        else:
            require(not os.path.lexists(destination), "cr195_exists")
            payload = _read(
                root, pcm, header["source"]["engine"]["compute_type"], order, arm
            )
            _validate(payload, pcm, order)
            raw = encode(dict(**col, payload=payload))
            seal = sha(raw)
            base.store.store_new(root, destination, {base.ft97.SUMMARY: raw})
            old = base.ft97._sealed(destination, seal)
            require(old[1] == raw, "cr195_publish")
        _validate(payload, pcm, order)
        receipts[name] = seal
        tapes[order][arm] = payload["rows"]
        peaks[order][arm] = payload["rss_kib"]
        loads[order][arm] = payload["load_ns"]
    return tapes, loads, peaks, receipts


def _check_files(folder, receipts):
    for name, seal in receipts.items():
        base.ft97._sealed(folder.with_name(f"{folder.name}-{name}"), seal)


def _evaluate(root, binary, groups, pcm, tapes, loads, peaks):
    before = sha(encode((tapes, loads, peaks)))
    stats = cost.report(pcm, tapes, loads)
    link = base.cs.prior.link
    receipts = link.inspect(root, binary, base.cs.BINARY, pcm, tapes)
    columns = catalog.outcome._columns(pcm, tapes, receipts)
    result = {suite: {order: {} for order in ORDERS} for suite in groups}
    for suite, items in groups.items():
        for order, arm in SCHEDULE:
            rows = tuple(
                catalog.observe(item, columns[order][arm], receipts) for item in items
            )
            result[suite][order][arm] = counts.report(rows)
    require(before == sha(encode((tapes, loads, peaks))), "cr195_changed")
    return dict(
        cost=stats,
        # Process high water at each observation. A resumed process starts
        # with a new high water mark. Never attribute it to a single model.
        process_peak_kib=peaks,
        rss_scope="cumulative_process_peak_at_read_in_acquiring_process",
        panels=result,
        receipt_sha256=sha(encode(receipts)),
        distinct_texts=len(receipts),
    )


def run(root, binary, compute, verify=None, prefix=()):
    require(
        type(compute) is str
        and compute in COMPUTE
        and type(prefix) is tuple
        and len(prefix) <= len(SCHEDULE)
        and (not prefix or verify is None),
        "cr195_args",
    )
    initial = _source(root, binary, compute)
    folder = root / ("cr195-" + compute)
    if verify is not None:
        previous = base.ft97._sealed(folder, ct.bank._pin(verify))
        seals = _field(previous[1], "seals")
        require(
            type(seals) is dict and seals.keys() == {f"{o}-{a}" for o, a in SCHEDULE},
            "cr195_seals",
        )
        prefix = tuple(seals[f"{o}-{a}"] for o, a in SCHEDULE)
    else:
        require(not os.path.lexists(folder), "cr195_exists")
    groups, pcm, grid = catalog.inventory(root)
    require(sha(encode(grid)) == GRID, "cr195_grid")
    header = dict(**FLAGS, source=initial[1], inventory=grid)
    tapes, loads, peaks, seals = _traverse(root, header, pcm, folder, prefix)
    result = _evaluate(root, binary, groups, pcm, tapes, loads, peaks)
    _check_files(folder, seals)
    require(
        catalog.fingerprint(groups, pcm) == grid
        and _source(root, binary, compute) == initial,
        "cr195_recheck",
    )
    raw = encode(
        dict(schema="nexa-synthetic-cr195-v1", **header, seals=seals, **result)
    )
    seal = sha(raw)
    if verify is not None:
        require(
            seal == verify
            and previous == base.ft97._sealed(folder, seal)
            and previous[1] == raw,
            "cr195_verify",
        )
    else:
        base.store.store_new(root, folder, {base.ft97.SUMMARY: raw})
        require(base.ft97._sealed(folder, seal)[1] == raw, "cr195_written")
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("compute", choices=COMPUTE)
    parser.add_argument("--verify")
    parser.add_argument("--prefix", nargs="+", default=[])
    args = parser.parse_args(argv)
    try:
        print(
            run(args.root, args.binary, args.compute, args.verify, tuple(args.prefix))
        )
    except Invalid as exc:
        known = {
            "cr195_threads",
            "cr195_schedule",
            "cr195_clock",
            "cr195_record",
            "cr195_seals",
            "cr195_written",
            "cr195_platform",
            "cr195_disjoint",
            "cr195_grid",
            "cr195_column",
            "cr195_publish",
            "cr195_verify",
            "cr195_changed",
            "cr195_args",
            "cr195_recipe",
            "cr195_modules",
            "cr195_recheck",
            "cr195_exists",
            "cr195_device",
            "cr195_read",
            "cr195_open",
            "cr195_engine",
            "cr195_reader",
            "cr195_geometry",
            "cr195_population",
            "cr195_values",
            "cr195_words",
            "cr195_proposal",
            "cr195_window",
        }
        print(str(exc) if str(exc) in known else "cr195_input", file=sys.stderr)
        return 1
    except Exception:
        print("cr195_failure", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
