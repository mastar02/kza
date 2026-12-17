"""LP5-Q replay. Four pinned views per batch, no inference or dispatch."""

import os
from pathlib import Path
import re
import signal
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_inputs as src
import journey_onset as onset
import journey_pool as pool
import journey_run
import journey_score as score
import journey_times as clocks
import late_prefix_pair as paired
import late_prefix_residual as residual
import profile_stage as storage

PRODUCER = "dc7c34d236f3d8eb683e6dbefe4f65991f791d2b"
SOURCE = "352dacdd589d5511ceeba99f3556b35483608ceadd64069f2b7ba6a066ef1066"
ARMS = ("variant", "reference", "control")
SIZES = (142, 80, 982)
BLOCKS = tuple(
    (arm, b) for arm, n in zip(ARMS, SIZES, strict=True) for b in range((n + 79) // 80)
)
LENGTHS = (2, 3, 16)


def _specs(blocks):
    require(type(blocks) is list and len(blocks) in LENGTHS, "lp5_cohorts")
    names = set()
    pins = set()
    result = []
    for spec in blocks:
        require(
            type(spec) is str and re.fullmatch("[a-z0-9-]{1,48}=[a-f0-9]{64}", spec),
            "lp5_spec",
        )
        name, pin = spec.split("=")
        require(name not in names and pin not in pins, "lp5_repeat")
        names.add(name)
        pins.add(pin)
        result.append((name, pin))
    return result


def _triples(root, cases, rows, calls, index):
    require(
        index["source"]["git"] == PRODUCER and sha(encode(index["source"])) == SOURCE,
        "lp5_source",
    )
    items = score.analyze(root, cases, rows, calls)
    return [(r, i, onset._wave(root, r, i)) for r, i in zip(rows, items, strict=True)]


def _collect(root, cases, specs):
    data = {k: [] for k in pool.LANES}
    runs = []
    for (arm, batch), (name, pin) in zip(BLOCKS[: len(specs)], specs, strict=True):
        meta, lanes = pool.verified(root, root / ("lp5-" + name), pin, cases)
        require(
            (meta["arm"], meta["batch"]) == (arm, batch)
            and lanes.keys() == data.keys(),
            "lp5_order",
        )
        metrics = {}
        for k in pool.LANES:
            rows, calls, index = lanes[k]
            data[k].extend(_triples(root, cases, rows, calls, index))
            metrics[k] = dict(native=index["native"], calls=calls["counts"])
        samples = meta["samples"]
        runs.append(
            dict(
                arm=arm,
                batch=batch,
                pin=pin,
                legs=metrics,
                model_load_ns=lanes["af"][1]["load_ns"],
                probes=len(samples),
                peak_c=max(x["temp_c"] for x in samples),
                min_gpu_mib=min(x["free_mib"] for x in samples),
                min_ram_mib=min(x["mem_available_mib"] for x in samples),
            )
        )
    return data, runs


def _cohort(root, cases, triples, expected):
    rows, items, _ = map(list, zip(*triples, strict=True))
    stats, _ = score.summarize(cases, items)
    require(encode(stats["total"]["bits"]) == encode(expected), "lp5_bits")
    times = clocks.summarize(
        rows, [x["clock"] for x in items], [x["signal"] for x in items]
    )
    extra = residual.analyze(root, cases, triples)
    return dict(counts=stats, performance=times, residual=extra)


def _analysis(root, cases, data, n):
    require(n in LENGTHS, "lp5_cohorts")
    views = [
        {order: data[side + order[0]] for order in src.ORDERS} for side in ("a", "b")
    ]
    contrast = paired.compare(cases, *views)
    complete = n == len(BLOCKS)
    totals = {
        a: size if j <= LENGTHS.index(n) else 0
        for j, (a, size) in enumerate(zip(ARMS, SIZES, strict=True))
    }
    require(
        contrast["complete"] is complete
        and encode(contrast["population"]) == encode(totals)
        and (
            complete
            or (contrast["discard"] is True and contrast["credited_rescues"] == 0)
        ),
        "lp5_coverage",
    )
    details = {}
    for key, triples in data.items():
        which = "before" if key.startswith("a") else "after"
        order = "forward" if key.endswith("f") else "reverse"
        sections = contrast["orders"][order]
        details[key] = {}
        for arm, size in totals.items():
            if not size:
                continue
            group = [t for t in triples if t[1]["case"]["cohort"] == arm]
            require(len(group) == size, "lp5_coverage")
            details[key][arm] = _cohort(
                root, cases, group, sections[arm][which]["bits"]
            )
    return contrast, details


def source():
    return dict(
        origin=journey_run.source(),
        modules={
            Path(m.__file__).name: exp.digest(Path(m.__file__))
            for m in (paired, residual, sys.modules[__name__])
        },
    )


def build(root, specs):
    before = source()
    cases = src.bank(root)
    data, runs = _collect(root, cases, specs)
    contrast, details = _analysis(root, cases, data, len(specs))
    require(
        encode(cases) == encode(src.bank(root)) and source() == before, "lp5_changed"
    )
    for name, pin in specs:
        storage.locked(root / ("lp5-" + name) / pool.REPORT, pin)
    return encode(
        dict(
            schema="nexa-synthetic-lp5-score-v1",
            source=before,
            producer=PRODUCER,
            producer_source=SOURCE,
            engine=pool.ENGINE,
            native=pool.NATIVE,
            binary=pool.BINARY,
            matrix=src.MATRIX,
            synthetic_only=True,
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            contention=True,
            runs=runs,
            contrast=contrast,
            details=details,
        )
    )


def execute(root, out, blocks, verify):
    specs = _specs(blocks)
    storage.private(root, folder=True)
    require(
        out.parent == root
        and re.fullmatch("lp5-result-[a-z0-9-]{1,36}[.]json", out.name),
        "lp5_result",
    )
    if verify is None:
        require(not os.path.lexists(out), "lp5_new")
    else:
        require(type(verify) is str and re.fullmatch("[0-9a-f]{64}", verify), "lp5_pin")
        storage.locked(out, verify)
    report = build(root, specs)
    require(0 < len(report) <= storage.LIMIT, "lp5_size")
    if verify is None:
        storage.publish(out, report)
        verify = sha(report)
    require(storage.locked(out, verify) == report, "lp5_rebuild")
    return verify


def main(argv=None):
    p = exp.Parser(allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--block", action="append", required=True)
    p.add_argument("--verify")
    a = p.parse_args(argv)
    os.umask(0o077)
    try:
        print(execute(a.root, a.out, a.block, a.verify))
    except KeyboardInterrupt:
        print("lp5_interrupted", file=sys.stderr)
        return 130
    except Exception as e:
        labels = {
            "lp5_" + k
            for k in "spec repeat cohorts order coverage bits changed source result new pin rebuild size invalid_pair".split()
        } | {"lp6_invalid", "ac7_seal"}
        print(
            str(e) if type(e) is exp.Invalid and str(e) in labels else "lp5_invalid",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
