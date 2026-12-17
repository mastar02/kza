"""WN13-R. CPU-only literal probe on the two orders of the frozen GR5 deliveries."""

import os
from pathlib import Path
import re
import resource
import signal
import sys
import time

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import literal_delivery_inputs as inputs
import measure

store = inputs.store
LAB = Path(__file__).resolve().parent
ML = LAB.parents[1] / "workers/nexa-ml/src/nexa_ml"
INDEX_SHA = "04674dbe628ad72a15fe27eaa39531c12c3d8c044247c250f218f4213718899d"
DIRECT = "90c2b40115a3e119009b4307527fcce63fce377ca4b392857381373ae817386b"
FILES = ("wn13-review1.json", "wn13-review2.json")
ORDERS = ("forward", "reverse")
MIN, MAX = 5120, 112000
RUNTIME = dict(
    ort="1.32.0",
    numpy="2.5.5",
    python="3.13.18",
    provider="CPUExecutionProvider",
    intra=2,
    inter=1,
)
CHAR = {
    "model_int8.onnx": (
        355016210,
        "1eb8a34dd7373b48b57c924db5c5a54c3bbf58f5cc8e9cf2631820e01e393244",
    ),
    "vocab.json": (
        465,
        "f73651195659898d08dbeda085d13b249701b83a6731a96213597457cf6cf53f",
    ),
}
_THRESHOLDS = (900, 1600)


def _index(root, pin):
    store.private(root, folder=True)
    require(type(pin) is str and pin == INDEX_SHA, "wn13r_pin")
    raw = store.locked(root / inputs.INDEX, pin)
    return store.record(raw, "wn13r_inputs")


def _identity(root, pin, keys, pcm, producer):
    # The scoring process can have the old BA15 checkout first on PYTHONPATH.
    # Bind actual bytes instead of attributing its Git HEAD to this reader.
    require(
        type(producer) is str and re.fullmatch("[a-f0-9]{40}", producer),
        "wn13r_producer",
    )
    index = _index(root, pin)
    manifest = inputs.manifest(keys, pcm)
    origin = index["source"]
    require(
        encode(
            dict(
                schema="nexa-synthetic-wn13-inputs-v1",
                synthetic_only=True,
                production_authorized=False,
                independent_validation=False,
                source=origin,
                manifest=manifest,
            )
        )
        == store.locked(root / inputs.INDEX, pin)
        and origin["catalog"] == inputs.gr.INTERVALS
        and origin["producer"] == inputs.gr.PRODUCER,
        "wn13r_manifest",
    )
    for module in (
        inputs,
        inputs.gr,
        inputs.wla.inputs,
        inputs.wla,
        store,
        exp,
        measure,
        sys.modules[encode.__module__],
        sys.modules[store.read.__module__],
        sys.modules[store.parse.__module__],
    ):
        p = Path(module.__file__)
        require(
            p.is_file()
            and not p.is_symlink()
            and exp.digest(p) == origin["modules"][p.name],
            "wn13r_dependency",
        )
    paths = [
        Path(__file__),
        LAB / "LITERAL_DELIVERY_RUN.md",
        LAB / "private_literal_run.py",
    ]
    paths.extend(
        ML / (n + ".py")
        for n in ("literal_probe", "literal_mass", "trial_voice", "offline")
    )
    require(all(p.is_file() and not p.is_symlink() for p in paths), "wn13r_files")
    return dict(
        producer=producer,
        inputs=pin,
        keys_sha256=manifest["keys_sha256"],
        rows_sha256=manifest["rows_sha256"],
        catalog=inputs.gr.INTERVALS,
        files={p.name: exp.digest(p) for p in paths},
        worker_source=DIRECT,
        runtime=RUNTIME,
        weights=CHAR,
        minimum=MIN,
        maximum=MAX,
        budgets_ms=_THRESHOLDS,
    ), manifest["rows"]


def _eligible(n):
    return MIN <= n <= MAX


def _order(n, i):
    require(type(i) is int and i in (1, 2), "wn13r_copy")
    return range(n) if i == 1 else reversed(range(n))


def _vote(v):
    require(
        type(v) is list
        and len(v) == 2
        and all(type(k) is int for k in v)
        and 0 <= v[0] <= 4
        and 0 <= v[1] <= 3
        and bool(v[0]) == bool(v[1]),
        "wn13r_vote",
    )
    return tuple(v)


def _cost(values):
    result = dict(
        ms=measure.percentiles([t / 1e6 for t in values]),
        maximum_ns=max(values, default=None),
    )
    for limit in _THRESHOLDS:
        ns = limit * 1_000_000
        result[f"over_{limit}"] = sum(t > ns for t in values)
        result[f"at_least_{limit}"] = sum(t >= ns for t in values)
    return result


def _report(identity, slots, rows, i, rss):
    """Reconstruct every summary in acquisition order and votes in GR5 order."""
    require(
        type(rows) is list
        and len(rows) == len(slots) == inputs.gr.COUNT
        and type(rss) is int
        and 0 < rss < 2**53,
        "wn13r_shape",
    )
    votes = [None] * len(slots)
    measured = []
    for k, row in zip(_order(len(slots), i), rows, strict=True):
        key, n = slots[k]
        require(
            type(row) is list
            and len(row) == 6
            and encode(row[:3]) == encode([k, key, n]),
            "wn13r_order",
        )
        vote, elapsed, cpu = row[3:]
        if not _eligible(n):
            require(vote is elapsed is cpu is None, "wn13r_excluded")
            continue
        votes[k] = _vote(vote)
        require(
            type(elapsed) is type(cpu) is int
            and 0 < elapsed < 2**53
            and 0 <= cpu < 2**53,
            "wn13r_cost",
        )
        measured.append((k, elapsed, cpu))
    valid = [v for v in votes if v is not None]
    times = [w for _, w, _ in measured]
    usage = [c for _, _, c in measured]
    return dict(
        schema="nexa-synthetic-wn13-review-v1",
        synthetic_only=True,
        production_authorized=False,
        independent_validation=False,
        physical_actions_measured=False,
        identity=identity,
        replica=i,
        order=ORDERS[i - 1],
        rows=rows,
        semantic_sha256=sha(
            encode([[*s, v] for s, v in zip(slots, votes, strict=True)])
        ),
        counts=dict(
            slots=len(slots),
            eligible=len(valid),
            too_short=sum(n < MIN for _, n in slots),
            too_long=sum(n > MAX for _, n in slots),
            by_label=[sum(v[0] == j for v in valid) for j in range(5)],
            by_band=[sum(v[1] == j for v in valid) for j in range(4)],
        ),
        cold_slot=measured[0][0] if measured else None,
        cold_ns=times[0] if times else None,
        cold_cpu_ns=usage[0] if usage else None,
        total=_cost(times),
        warm=_cost(times[1:]),
        warm_cpu_ms=measure.percentiles([c / 1e6 for c in usage[1:]]),
        rss_kib=rss,
    ), votes


def _run(root, pcm, slots, i):
    # Keep all ORT and worker imports on the producer side. The real probe
    # loads and authenticates the two pinned buffers in the first eligible call.
    import private_literal_run as direct

    require(
        direct.ML == ML
        and Path(direct.__file__) == LAB / "private_literal_run.py"
        and sha(encode(direct._source())) == DIRECT,
        "wn13r_worker",
    )
    ml, runtime = direct._worker()
    require(
        encode(runtime) == encode(RUNTIME)
        and (ml._MIN, ml._MAX) == (MIN, MAX)
        and (ml._MODEL, ml._TOKENS) == tuple(CHAR.values()),
        "wn13r_runtime",
    )
    reader = ml.LiteralProbe(root / "assets" / "char")
    rows = []
    for k in _order(len(slots), i):
        key, n = slots[k]
        vote = elapsed = cpu = None
        if _eligible(n):
            start = time.perf_counter_ns()
            cost = time.process_time_ns()
            value = reader.evaluate(pcm[k], stop=lambda: False)
            cpu = time.process_time_ns() - cost
            elapsed = time.perf_counter_ns() - start
            vote = direct._decode(ml, value, n)
        require(len(pcm[k]) == n and sha(pcm[k]) == key, "wn13r_mutated")
        rows.append([k, key, n, vote, elapsed, cpu])
    require(sha(encode(direct._source())) == DIRECT, "wn13r_changed_worker")
    return rows


def produce(root, pin, i):
    _order(0, i)
    path = root / FILES[i - 1]
    require(not os.path.lexists(path), "wn13r_new")
    _index(root, pin)
    git = exp.source()
    keys, pcm = inputs.verified(root, pin)
    identity, slots = _identity(root, pin, keys, pcm, git["git"])
    rows = _run(root, pcm, slots, i)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report, _ = _report(identity, slots, rows, i, rss)
    require(
        git == exp.source()
        and (identity, slots) == _identity(root, pin, keys, pcm, git["git"]),
        "wn13r_changed",
    )
    raw = encode(report)
    require(len(raw) <= store.LIMIT, "wn13r_size")
    store.publish(path, raw)
    seal = sha(raw)
    require(store.locked(path, seal) == raw, "wn13r_write")
    return seal


def _pair(root, pin, seals, keys, pcm, producer):
    require(
        type(seals) in (list, tuple)
        and len(seals) == 2
        and all(type(s) is str and re.fullmatch("[a-f0-9]{64}", s) for s in seals)
        and seals[0] != seals[1],
        "wn13r_seals",
    )
    identity, slots = _identity(root, pin, keys, pcm, producer)
    passes = []
    records = []
    for i, (name, seal) in enumerate(zip(FILES, seals, strict=True), 1):
        raw = store.locked(root / name, seal)
        data = store.record(raw, "wn13r_record")
        require(
            type(data) is dict and {"rows", "rss_kib"} <= data.keys(), "wn13r_record"
        )
        expected, votes = _report(identity, slots, data["rows"], i, data["rss_kib"])
        require(encode(expected) == raw, "wn13r_rebuild")
        passes.append(votes)
        records.append(expected)
    require(
        (identity, slots) == _identity(root, pin, keys, pcm, producer)
        and all(
            encode(r) == store.locked(root / name, seal)
            for r, name, seal in zip(records, FILES, seals, strict=True)
        ),
        "wn13r_replaced",
    )
    forward, reverse = passes
    changed = [
        dict(slot=k, forward=a, reverse=b)
        for k, (a, b) in enumerate(zip(forward, reverse, strict=True))
        if a != b
    ]
    require(
        (not changed)
        == (records[0]["semantic_sha256"] == records[1]["semantic_sha256"]),
        "wn13r_pair",
    )
    summary = dict(
        schema="nexa-synthetic-wn13-pair-v1",
        synthetic_only=True,
        production_authorized=False,
        independent_validation=False,
        physical_actions_measured=False,
        producer=producer,
        inputs=pin,
        seals=list(seals),
        changes=changed,
        blocked_by=["order_drift"] if changed else [],
        passes={
            r["order"]: {k: v for k, v in r.items() if k not in ("rows", "identity")}
            for r in records
        },
    )
    return (forward, reverse), summary


def verified(root, inputs_pin, seals, bank, *, producer):
    """No ML imports. Caller supplies the original authenticated BA15 GR5 bank."""
    _index(root, inputs_pin)

    def check_catalog():
        require(
            type(bank) is inputs.gr.Bank
            and inputs.wla.inputs.catalog(bank)
            == store.locked(root / inputs.wla.CATALOG, inputs.gr.INTERVALS),
            "wn13r_bank",
        )

    check_catalog()
    votes, _ = _pair(root, inputs_pin, seals, bank.keys, bank.pcm, producer)
    check_catalog()
    return votes


def verify(root, pin, seals):
    before = exp.source()
    _index(root, pin)
    keys, pcm = inputs.verified(root, pin)
    _, summary = _pair(root, pin, seals, keys, pcm, before["git"])
    require(before == exp.source(), "wn13r_changed")
    return summary


def main(argv=None):
    p = exp.Parser(allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--inputs", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--replica", type=int, choices=(1, 2))
    g.add_argument("--verify", nargs=2, metavar=("PIN1", "PIN2"))
    args = p.parse_args(argv)
    try:
        if args.verify is None:
            print(produce(args.root, args.inputs, args.replica))
        else:
            summary = verify(args.root, args.inputs, args.verify)
            print(encode(summary).decode("ascii"), end="")
    except KeyboardInterrupt:
        return 130
    except Exception:
        print("wn13_measure_invalid", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
