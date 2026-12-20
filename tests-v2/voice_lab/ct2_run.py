"""WT102-R. One local CT2 model and one complete FT97 traversal per process.

The launcher reserves CUDA 0 for generation. Reopening a receipt does not load
a GPU, the live worker, or a microphone. No partial traversal is published.
"""

import os
from pathlib import Path
import resource
import sys
import time

import ct2_catalog as catalog
import ct2_export as export
import ct2_reads as reads
import experiment as exp
from experiment import require
import factor_reads as factor
import hybrid_run
from hybrid_run import encode, sha
import nbest
import onset_evidence as ft97
import profile_stage as store
import transfer_project as project
import voice_design_bank as bank
import whisper_edges_words as words

PLAN = "cbdf9e38b509a75e8ff2ba1219565be5738d81e78f5bf11eab7a62124f400fe3"
ORDERS = ("forward", "reverse")
ARMS = ("base", "wla1", "wla2")
SCHEDULE = tuple(("forward", a) for a in ARMS) + tuple(
    ("reverse", a) for a in ARMS[::-1]
)
BLOCK = 32
FLAGS = dict(
    synthetic_only=True,
    independent_validation=False,
    physical_actions_measured=False,
    production_authorized_by_report=False,
    eos_observed=False,
)
ENGINE = dict(
    device="cuda",
    device_index=0,
    compute_type="float16",
    cpu_threads=2,
    num_workers=1,
    local_files_only=True,
)


def _source():
    require(
        exp.digest(exp.LAB / "CT2_TRANSFER.md") == PLAN
        and Path(__file__).resolve().parent == exp.LAB
        and encode is hybrid_run.encode
        and sha is hybrid_run.sha
        and words.ORDERS == ORDERS
        and export.ARMS == ARMS == words.ARMS
        and nbest.MODEL == "whisper-v3-turbo"
        and BLOCK == 32
        and nbest.fingerprint(reads.dt.WORKER) == reads._WORKER
        and all(
            type(m.__file__) is str and Path(m.__file__).resolve().parent == exp.LAB
            for m in (
                catalog,
                export,
                reads,
                reads.dt,
                exp,
                factor,
                hybrid_run,
                nbest,
                ft97,
                store,
                project,
                bank,
                words,
            )
        ),
        "wt102r_source",
    )
    return dict(
        checkout=exp.source()["git"],
        project=sha(encode(project._source())),
        packages=factor._packages(),
        plan=PLAN,
        worker=exp.digest(exp.ROOT / nbest.WORKER),
        options=reads._WORKER,
        engine=ENGINE.copy(),
        block=BLOCK,
    )


def _scope(root, suite, baseline, exported):
    require(
        isinstance(root, Path)
        and type(suite) is str
        and suite in ("ba1", "vd54", "vd86"),
        "wt102r_suite",
    )
    info = store.private(root, folder=True)
    baseline, exported = bank._pin(baseline), bank._pin(exported)
    stock = root / "assets" / "models" / nbest.MODEL
    folder = root / export.OUT
    start = bank._snapshot(stock)
    before = export._top(folder)
    record, stamps = export._check(folder, exported)
    hashes = store.record(record, "wt102r_weights")["binaries"]
    require(
        start[1].keys() == export.STOCK.keys()
        and all(exp.digest(stock / name) == pin for name, pin in export.STOCK.items())
        and bank._snapshot(stock) == start
        and export._top(folder) == before,
        "wt102r_weights",
    )
    anchor = ft97._sealed(root / ("ft97-" + suite), baseline)
    scope = info.st_dev, info.st_ino, start, before, stamps, anchor
    return scope, dict(
        suite=suite,
        baseline=baseline,
        exported=exported,
        binaries=hashes,
        source=_source(),
    )


def _columns(suite, slots, pcm, layout, overlap):
    require(
        len(slots) == len(layout) == ft97.COUNTS[suite] and 1 <= len(pcm) <= 4608,
        "wt102r_grid",
    )
    return dict(
        unique=len(pcm),
        slots=len(slots),
        positions=sha(
            encode(
                [
                    (case, None if x is None else sha(x), marks)
                    for case, x, marks in slots
                ]
            )
        ),
        order_sha=sha(encode(list(pcm))),
        layout=sha(encode(layout)),
        overlap=sha(encode(overlap)),
    )


def inventory(root, suite, baseline, exported):
    stamp, metadata = _scope(root, suite, baseline, exported)
    data = catalog.load(root, suite, baseline)
    return (stamp, metadata), _columns(suite, *data), data


def destination(root, suite, order, arm):
    require(
        type(suite) is str
        and suite in ("ba1", "vd54", "vd86")
        and type(order) is type(arm) is str
        and (order, arm) in SCHEDULE,
        "wt102r_schedule",
    )
    return root / f"wt102-{suite}-{order}-{arm}"


def _header(metadata, columns, order, arm):
    return dict(
        schema="nexa-synthetic-wt102-tape-v1",
        **FLAGS,
        **metadata,
        **columns,
        order=order,
        arm=arm,
        model=metadata["binaries"][arm],
    )


def _open(directory):
    from nexa_ml import offline

    factor._environment()
    offline.enforce_offline_env()
    offline.assert_offline_effective()
    import faster_whisper as fw

    offline.assert_offline_effective()
    require(
        exp.digest(Path(fw.__file__).parent / "assets/silero_vad_v6.onnx")
        == factor.VAD,
        "wt102r_vad",
    )
    model = fw.WhisperModel(str(directory), **ENGINE)
    reads._engine(model)
    offline.assert_offline_effective()
    return model


def _acquire(root, pcm, order, arm):
    directory = (
        root / "assets" / "models" / nbest.MODEL
        if arm == "base"
        else root / export.OUT / arm
    )
    plan = reads._plan(pcm, order)
    before = factor._sample(loading=True)
    start = time.perf_counter_ns()
    model = _open(directory)
    load_ns = time.perf_counter_ns() - start
    samples = [factor._sample()]
    rows = []
    engine = reads._engine(model)
    for offset in range(0, len(plan), BLOCK):
        part = plan[offset : offset + BLOCK]
        # read() owns traversal order. Give it the original relative order.
        catalog_block = dict(part if order == "forward" else part[::-1])
        require(reads._engine(model) is engine, "wt102r_engine")
        rows.extend(reads.read(model, catalog_block, order))
        samples.append(factor._sample())
    require(reads._engine(model) is engine, "wt102r_engine")
    telemetry = dict(
        before=before,
        load_ns=load_ns,
        samples=samples,
        process_maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return rows, telemetry


def _check(rows, telemetry, pcm, order):
    reads.validate(rows, pcm, order)
    require(
        type(telemetry) is dict
        and telemetry.keys() == {"before", "load_ns", "samples", "process_maxrss_kib"}
        and all(
            type(telemetry[k]) is int and 0 < telemetry[k] < 2**63
            for k in ("load_ns", "process_maxrss_kib")
        )
        and type(telemetry["samples"]) is list
        and len(telemetry["samples"]) == 1 + (len(rows) + BLOCK - 1) // BLOCK,
        "wt102r_telemetry",
    )
    factor._budget(telemetry["before"], True)
    for values in telemetry["samples"]:
        factor._budget(values, False)


def readback(root, metadata, columns, pcm, order, arm, pin):
    folder = destination(root, metadata["suite"], order, arm)
    stamp, raw = ft97._sealed(folder, bank._pin(pin))
    doc = store.record(raw, "wt102r_tape")
    require(type(doc) is dict and {"rows", "telemetry"} <= doc.keys(), "wt102r_tape")
    rows, telemetry = doc.pop("rows"), doc.pop("telemetry")
    wanted = _header(metadata, columns, order, arm)
    require(
        encode(wanted | dict(rows=rows, telemetry=telemetry)) == raw, "wt102r_binding"
    )
    _check(rows, telemetry, pcm, order)
    return stamp, rows, telemetry


def run(root: Path, suite, baseline, exported, order, arm, verify=None):
    folder = destination(root, suite, order, arm)
    if verify is None:
        require(not os.path.lexists(folder), "wt102r_exists")
    else:
        bank._pin(verify)
    context, columns, data = inventory(root, suite, baseline, exported)
    pcm = data[1]
    metadata = context[1]
    if verify is None:
        rows, telemetry = _acquire(root, pcm, order, arm)
        _check(rows, telemetry, pcm, order)
        raw = encode(
            _header(metadata, columns, order, arm)
            | dict(rows=rows, telemetry=telemetry)
        )
        require(len(raw) < store.LIMIT, "wt102r_size")
        seal = sha(raw)
    else:
        seal = verify
        first, _, _ = readback(root, metadata, columns, pcm, order, arm, seal)
    require(
        columns == _columns(suite, *data)
        and context == _scope(root, suite, baseline, exported),
        "wt102r_drift",
    )
    if verify is None:
        store.store_new(root, folder, {ft97.SUMMARY: raw})
    stamp, _, _ = readback(root, metadata, columns, pcm, order, arm, seal)
    require(verify is None or first == stamp, "wt102r_changed")
    return seal


def main(argv=None):
    mask = os.umask(0o077)
    try:
        p = exp.Parser(description=__doc__, allow_abbrev=False)
        p.add_argument("root", type=Path)
        for name in ("suite", "baseline", "exported", "order", "arm"):
            p.add_argument(name)
        p.add_argument("--verify", action="append")
        args = p.parse_args(argv)
        [args.verify] = args.verify or [None]
        print(run(**vars(args)))
        return 0
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("wt102r_invalid", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)


if __name__ == "__main__":
    raise SystemExit(main())
