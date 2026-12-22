"""RV394. Offline overlap experiment. Never supply audio or select an external service."""

import asyncio
from pathlib import Path
import os
import re
import resource
import sys
import time

import ct2_export as ct
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import parallel_score as score
import private_spanish_run as rt
import profile_stage as store

PLAN = "b5a96eeb90bbf797a23af33a80e32f2dcb0ffa0be4ce03246dc4d4714a8446d2"
EXPORT = "3568e1b9891c79baa7642d98b76c02fa07eb054d5f5fca485c35961ade03be6f"
PREVIOUS = "010528f5cfe914ad73772fd0a0e0b8dbb0fec155a7eaffdfcdf87b206bb5c2d4"
PRIOR_SOURCE = "ba0cfb7b18d375e269bbd666ee70097b12c80ef1"
NATIVE = {"offset_ns", "ns", "returned"}
COST = {"wall_ns", "cpu_ns", "load_ns", "load_cpu_ns", "max_rss_kib"}


def _reference(raw, samples, binaries):
    require(sha(raw) == PREVIOUS, "rv394_reference")
    runs = [store.record(line, "rv394_saved") for line in raw.splitlines()]
    arms = [
        ("base", "forward"),
        ("wla1", "forward"),
        ("wla1", "reverse"),
        ("base", "reverse"),
    ]
    require(len(runs) == len(arms), "rv394_runs")
    saved = {}
    for (arm, direction), r in zip(arms, runs, strict=True):
        require(
            r["synthetic"] is True
            and r["source"] == PRIOR_SOURCE
            and (r["arm"], r["direction"]) == (arm, direction)
            and r["threads"] == 4
            and r["selection"] == rt.SELECTION
            and r["weights"] == binaries[arm]
            and r["backend"] == "int8_float32"
            and len(r["calls"]) == 24,
            "rv394_history",
        )
        x = samples if direction == "forward" else samples[::-1]
        signs = {}
        for s, row in zip(x, r["calls"], strict=True):
            require(
                (row["i"], row["group"], row["duration"])
                == (s.slot, s.group, s.samples // 16)
                and row["request"] is s.request
                and s.slot not in signs,
                "rv394_selection",
            )
            signs[s.slot] = row["projection"]
        require(arm not in saved or saved[arm] == signs, "rv394_unstable")
        saved[arm] = signs
    return saved["wla1"]


def _identity(root, paths):
    import parallel_probe
    import parallel_uds

    samples, inputs = rt.select(root, paths)
    body, weights = ct._check(root / ct.OUT, EXPORT)
    binaries = store.record(body, "rv394_export")["binaries"]
    raw = store.locked(root / "rc377n4-run.log", PREVIOUS)
    expected = _reference(raw, samples, binaries)
    worker, stamps = rt.context(root)
    runners = [
        Path(m.__file__) for m in (parallel_uds, score, parallel_probe, ct, rt)
    ] + [Path(__file__)]
    require(
        all(p.resolve().parent == exp.LAB and not p.is_symlink() for p in runners)
        and exp.digest(exp.LAB / "PARALLEL_REVIEW.md") == PLAN,
        "rv394_driver",
    )
    context = dict(
        worker=worker,
        inputs=inputs,
        export=EXPORT,
        previous=PREVIOUS,
        plan=PLAN,
        files={p.name: exp.digest(p) for p in runners},
        source=exp.source()["git"],
        backend="int8_float32",
        device="cpu",
        threads=4,
    )
    return samples, expected, context, (stamps, weights)


def _clocks(rows, native):
    require(type(native) is list and len(native) == len(rows), "rv394_count")
    values = []
    late = empty = 0
    for row, tick in zip(rows, native, strict=True):
        if tick is None:
            require(row["marks"] is None, "rv394_missing_clock")
            empty += int(row["started"])
            continue
        require(
            row["started"]
            and type(tick) is dict
            and tick.keys() == NATIVE
            and type(tick["returned"]) is bool
            and type(tick["ns"]) is int
            and tick["ns"] > 0
            and type(tick["offset_ns"]) is int
            and 0 <= tick["offset_ns"] <= row["probe_ns"],
            "rv394_clock",
        )
        lag = tick["offset_ns"] + tick["ns"] > row["probe_ns"]
        late += int(lag)
        require(row["marks"] is None or (not lag and tick["returned"]), "rv394_late")
        values.append(tick["ns"])
    values.sort()
    percentiles = {
        str(p): values[(len(values) * p + 99) // 100 - 1] if values else None
        for p in (50, 95, 99)
    }
    return dict(n=len(values), ns=percentiles, late=late, never_entered=empty)


def _receipt(bound, replica, rows, native, cost):
    samples, expected, identity, _ = bound
    metric = score.report(samples, rows, replica, expected)
    clocks = _clocks(rows, native)
    require(
        type(cost) is dict
        and cost.keys() == COST
        and all(type(v) is int and v > 0 for v in cost.values())
        and sum(row[k]["ns"] for row in rows for k in "AB") <= cost["wall_ns"],
        "rv394_resources",
    )
    return dict(
        schema="rv394-synthetic-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        identity=identity,
        replica=replica,
        rows=rows,
        native=native,
        cost=cost,
        report=metric,
        clocks=clocks,
    )


def _offline():
    require(
        sys.platform == "linux"
        and all(
            os.environ.get(k) == v
            for k, v in {
                "CUDA_VISIBLE_DEVICES": "",
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "OMP_NUM_THREADS": "2",
                "OPENBLAS_NUM_THREADS": "1",
            }.items()
        ),
        "rv394_env",
    )
    # Both flags must already be set, including on return. Do not repair
    # missing state or import a worker before checking the CPU environment.
    from nexa_ml import offline

    offline.assert_offline_effective()


def _measure(root, samples, replica, target=None, *, locality=None):
    require(
        locality is None or (type(locality) is bool and target is None),
        "rv461_lane",
    )
    _offline()
    from faster_whisper import WhisperModel
    import parallel_uds

    folder = root / ct.OUT / "wla1"
    require(
        folder.resolve(strict=True) == folder and folder.is_absolute(), "rv394_local"
    )

    def factory():
        return WhisperModel(
            str(folder),
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            num_workers=1,
            local_files_only=True,
        )

    t, c = time.monotonic_ns(), time.process_time_ns()
    if locality is not None:
        import locality_probe

        model, audit = locality_probe.load(factory, locality)
    elif target is None:
        model = factory()
    else:
        import priority_probe

        model, audit = priority_probe.load(factory, target)
    try:
        load = time.monotonic_ns() - t
        load_cpu = time.process_time_ns() - c
        require(
            model.model.device == "cpu" and model.model.compute_type == "int8_float32",
            "rv394_cpu",
        )
        t, c = time.monotonic_ns(), time.process_time_ns()
        lane = dict(target=target) if locality is None else dict(locality=locality)
        rows, native = asyncio.run(
            parallel_uds.worker(root, samples, replica, model, **lane)
        )
        cost = dict(
            load_ns=load,
            load_cpu_ns=load_cpu,
            wall_ns=time.monotonic_ns() - t,
            cpu_ns=time.process_time_ns() - c,
            max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        if target is None and locality is None:
            return rows, native, cost
        return rows, native, cost, audit
    finally:
        model.model.unload_model()


def _contrast(first, second):
    require(
        first["identity"] == second["identity"]
        and (first["replica"], second["replica"]) == (1, 2),
        "rv394_contrast",
    )
    counts = {k: 0 for k in ("same", "changed", "only_first", "only_second", "absent")}
    for a, b in zip(first["rows"], reversed(second["rows"]), strict=True):
        require(
            a["slot"] == b["slot"] and a["order"] == b["order"][::-1], "rv394_align"
        )
        left, right = a["marks"], b["marks"]
        if left is None:
            label = "absent" if right is None else "only_second"
        elif right is None:
            label = "only_first"
        else:
            label = "same" if left == right else "changed"
        counts[label] += 1
    return dict(
        counts=counts,
        veto=[r["report"]["veto"] for r in (first, second)],
        drift=counts["changed"] > 0,
    )


def run(root, paths, series, replica, pins, *, target=None, locality=None):
    old = os.umask(0o077)
    try:
        _offline()
        policy = {} if locality is None else dict(locality=locality)
        result = _run(root, paths, series, replica, pins, target, **policy)
        _offline()
        return result
    finally:
        os.umask(old)


def _run(root, paths, series, replica, pins, target=None, *, locality=None):
    require(
        type(series) is str
        and re.fullmatch("[a-z][a-z0-9]{0,23}", series)
        and len(paths) == 4
        and (target is None or (type(target) is int and target in (13, 19)))
        and (locality is None or (type(locality) is bool and target is None))
        and all(type(p) is str and re.fullmatch("[0-9a-f]{64}", p) for p in pins)
        and (
            (type(replica) is int and replica in (1, 2) and len(pins) <= 1)
            or (replica is None and len(pins) == 2)
        ),
        "rv394_arguments",
    )
    audit = None
    folder = root / f"rv394-{series}"
    if locality is not None:
        import locality_result as audit

        folder = root / f"rv461-{series}-{'local' if locality else 'control'}"
    elif target is not None:
        import priority_result as audit

        folder = root / f"rv416-{series}-{target}"
    nodes = {p: store.private(p, folder=True) for p in (root, folder)}

    def location(i):
        require(
            all(
                os.path.samestat(store.private(p, folder=True), node)
                for p, node in nodes.items()
            ),
            "rv394_directory",
        )
        return folder / f"pass-{i}.json"

    def bind():
        held = _identity(root, paths)
        if audit is None:
            return held
        return audit.bind(held, locality if locality is not None else target)

    current = bind()

    def verify(i, pin):
        raw = store.locked(location(i), pin)
        doc = store.record(raw, "rv394_json")
        require(
            type(doc) is dict and doc.keys() >= {"rows", "native", "cost"}, "rv394_json"
        )
        new = _receipt(current, i, doc["rows"], doc["native"], doc["cost"])
        if audit is not None:
            new = audit.augment(new, doc.get("audit"))
        require(encode(new) == raw, "rv394_verify")
        return new

    if replica is None:
        first, second = verify(1, pins[0]), verify(2, pins[1])
        contrast = _contrast(first, second)
        if audit is not None:
            contrast = audit.pair(contrast, first, second)
        result = encode(contrast).decode().strip()
    elif pins:
        verify(replica, pins[0])
        result = pins[0]
    else:
        require(not os.path.lexists(location(replica)), "rv394_existing")
        if audit is not None:
            if locality is not None:
                measured = _measure(root, current[0], replica, locality=locality)
            else:
                measured = _measure(root, current[0], replica, target)
            rows, native, cost, census = measured
            saved = _receipt(current, replica, rows, native, cost)
            raw = encode(audit.augment(saved, census))
        else:
            raw = encode(
                _receipt(current, replica, *_measure(root, current[0], replica))
            )
        require(
            len(raw) <= store.LIMIT and current == bind(),
            "rv394_source_drift",
        )
        store.publish(location(replica), raw)
        result = sha(raw)
        verify(replica, result)
    location(1)
    return result


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("--paths", type=Path, nargs=4, required=True)
    parser.add_argument("--series", required=True)
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--priority", type=int, choices=(13, 19))
    policy.add_argument("--affinity", choices=("control", "local"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--replica", type=int, choices=(1, 2))
    group.add_argument("--compare", nargs=2)
    parser.add_argument("--verify", action="append")
    try:
        args = parser.parse_args(argv)
        require(not (args.compare and args.verify), "rv394_env")
        result = run(
            args.root,
            args.paths,
            args.series,
            args.replica,
            args.compare or args.verify or [],
            target=args.priority,
            locality=None if args.affinity is None else args.affinity == "local",
        )
        print(result)
        return 0
    except exp.Invalid:
        print("RV394 rejected", file=sys.stderr)
        return 2
    except Exception:
        print("RV394 unsuccessful", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
