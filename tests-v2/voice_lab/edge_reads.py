"""Read both verified synthetic starts without any household service."""

import os
from pathlib import Path
import sys

import ct2_rescue_run as fixture
import ct2_run as reader
import edge_bank as bank
import edge_outcomes as scoring
import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import measure
import resume_reads as cpu
from voice_design_capture import BAD

PLAN = "3e3bc58c3dcd48608c440c5c8bb6b3e53b8464881206c01a108e0ab859ccfd03"
GRID = "33daf3491272a003ebac95e46d0009085e5548a5612a2ed6082393f9d20dfabf"
FLAGS = dict(
    **cpu.FLAGS, changed_native_starts_only=True, native_closure_observed=False
)


def _source(root, binary, compute):
    cpu.cpu._cpu(compute)
    require(
        all(
            os.environ.get(k) == "1"
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        ),
        "lp200_threads",
    )
    target, identity = fixture._source(root, binary)
    replay = bank.replay
    source = replay._sources()
    require(
        source["driver"] == identity["runner"]
        and source["archive"] == identity["reader"]
        and replay.PINS == fixture.BASELINES
        and fixture.reader is reader is cpu.ct
        and cpu.ARMS == reader.ARMS == ("base", "wla1", "wla2")
        and cpu.SCHEDULE == reader.SCHEDULE
        and cpu.cpu.reads is bank.ct2_reads is reader.reads
        and fixture.prior.observer is cpu.catalog.outcome
        and fixture.prior.observer.measure is measure
        and fixture.prior.observer.catalog.ft97 is replay.ft97
        and fixture.prior.link.outcome.FIELDS == scoring.counts.FIELDS,
        "lp200_reader",
    )
    here = replay.LAB
    plan = here / "EDGE_READS.md"
    modules = (
        sys.modules[__name__],
        bank,
        bank.selector,
        scoring,
        scoring.counts,
        cpu,
        cpu.cpu,
        cpu.cost,
        fixture,
    )
    files = {Path(m.__file__).name: Path(m.__file__) for m in modules}
    files[plan.name] = plan
    require(
        len(files) == len(modules) + 1
        and all(
            p.parent == here and p == p.resolve(strict=True) for p in files.values()
        )
        and exp.digest(plan) == PLAN,
        "lp200_files",
    )
    stamps = exp.stamps(files)
    digests = {k: exp.digest(p) for k, p in files.items()}
    captures = bank.snapshot(root)
    weights, reference = reader._scope(
        root, "vd54", fixture.BASELINES["vd54"], fixture.EXPORTED
    )
    stock = reference["source"]
    require(
        stock["checkout"] == fixture.READER
        and stock["options"] == reader.reads._WORKER
        and exp.stamps(files) == stamps,
        "lp200_model",
    )
    metadata = dict(
        **identity,
        protocol=PLAN,
        original=replay.PINS,
        exported=fixture.EXPORTED,
        binaries=reference["binaries"],
        stock=stock,
        modules=digests,
        capture_producer=bank.DRIVER,
        replay=source,
        targets=bank.TARGETS,
        contrasts=bank.BANKS,
        engine=dict(
            device="cpu",
            device_index=0,
            compute_type=compute,
            cpu_threads=1,
            num_workers=1,
            local_files_only=True,
        ),
    )
    return (target, stamps, captures, weights), metadata


def _score(item, column, receipts):
    i, slot, tags, parts = item
    case, _, bounds = slot
    ref = measure.words(case["text"])
    cells = {}
    for name, part in parts.items():
        full = part["start"] <= bounds["onset"] and bounds["end"] <= part["end"]
        cells[name] = fixture.prior.observer._cell(
            slot, ref, part, column, receipts, full, not full
        )
    return i, tags, cells


def _evaluate(root, binary, groups, pcm, tapes, loads, peaks):
    before = sha(encode((tapes, loads, peaks)))
    costs = cpu.cost.report(pcm, tapes, loads)
    receipts = fixture.prior.link.inspect(root, binary, fixture.BINARY, pcm, tapes)
    columns = fixture.prior.observer._columns(pcm, tapes, receipts)
    contrasts = {}
    changes = {arm: stats["any_changed"] for arm, stats in costs["stability"].items()}
    veto = {arm: bool(count) for arm, count in changes.items()}
    for suite, items in groups.items():
        result = {o: {} for o in reader.ORDERS}
        for order, arm in reader.SCHEDULE:
            col = columns[order][arm]
            rows = tuple(_score(item, col, receipts) for item in items)
            panel = scoring.report(rows) if rows else None
            if panel is not None:
                veto[arm] |= panel["veto"]
            result[order][arm] = panel
        contrasts[suite] = result
    require(before == sha(encode((tapes, loads, peaks))), "lp200_changed")
    return dict(
        contrasts=contrasts,
        cost=costs,
        order_changes=changes,
        veto=veto,
        veto_any=any(veto.values()),
        distinct_texts=len(receipts),
        receipt_sha256=sha(encode(receipts)),
        process_peak_kib=peaks,
        rss_scope="cumulative_process_peak_at_read_in_acquiring_process",
    )


def run(root, binary, compute, verify=None, prefix=()):
    schedule = reader.SCHEDULE
    require(
        type(compute) is str
        and compute in cpu.COMPUTE
        and type(prefix) is tuple
        and len(prefix) <= len(schedule)
        and not (prefix and verify is not None),
        "lp200_args",
    )
    initial = _source(root, binary, compute)
    folder = root / ("lp200-" + compute)
    sealed = bank.replay.ft97._sealed
    if verify is not None:
        previous = sealed(folder, reader.bank._pin(verify))
        pins = cpu._field(previous[1], "seals")
        names = tuple(f"{o}-{a}" for o, a in schedule)
        require(type(pins) is dict and pins.keys() == set(names), "lp200_seals")
        prefix = tuple(pins[name] for name in names)
    else:
        require(not os.path.lexists(folder), "lp200_exists")
    groups, pcm, grid = bank.inventory(root)
    require(
        sha(encode(grid)) == GRID and bank.fingerprint(groups, pcm) == grid,
        "lp200_grid",
    )
    header = dict(**FLAGS, source=initial[1], inventory=grid, experiment="lp200")
    tapes, loads, peaks, seals = cpu._traverse(root, header, pcm, folder, prefix)
    result = _evaluate(root, binary, groups, pcm, tapes, loads, peaks)
    cpu._check_files(folder, seals)
    require(
        bank.fingerprint(groups, pcm) == grid
        and _source(root, binary, compute) == initial,
        "lp200_recheck",
    )
    raw = encode(
        dict(schema="nexa-synthetic-lp200-v1", **header, seals=seals, **result)
    )
    seal = sha(raw)
    if verify is not None:
        require(
            verify == seal and previous == sealed(folder, seal) and previous[1] == raw,
            "lp200_verify",
        )
    else:
        reader.store.store_new(root, folder, {bank.replay.SUMMARY: raw})
        require(sealed(folder, seal)[1] == raw, "lp200_written")
    return seal


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("compute", choices=cpu.COMPUTE)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--verify")
    group.add_argument("--prefix", nargs="+", default=[])
    args = p.parse_args(argv)
    try:
        print(
            run(args.root, args.binary, args.compute, args.verify, tuple(args.prefix))
        )
    except Invalid as exc:
        # Only protocol labels from this module may reach stderr.
        allowed = {
            "lp200_threads",
            "lp200_reader",
            "lp200_files",
            "lp200_model",
            "lp200_changed",
            "lp200_args",
            "lp200_seals",
            "lp200_exists",
            "lp200_grid",
            "lp200_recheck",
            "lp200_verify",
            "lp200_written",
        }
        label = exc.args[0] if len(exc.args) == 1 else None
        print(
            label if type(label) is str and label in allowed else "lp200_invalid",
            file=sys.stderr,
        )
        return 2
    except (*BAD, RuntimeError, OSError, ImportError):
        print("lp200_invalid", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
