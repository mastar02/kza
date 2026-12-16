"""AC4-S. Integer parity and separate, strictly validated variable costs."""

from __future__ import annotations

import hashlib
import os
import resource
import time
from pathlib import Path

from experiment import require
from hybrid_run import encode

LENGTHS = (1, 13, 26, 50, 87)
WINDOWS = {**{f"prefix_{n}": n for n in LENGTHS}, "tail_87": 87}
FIELDS = ("frames", "voiced", "strong", "longest")
QUANTILES = ("p50", "p95", "p99", "max")
CLOCKS = ("wall_ns", "cpu_ns")
MEMORY = ("before", "after_first", "end")
LIMIT_NS = 80_000_000


def counts(value):
    require(value is not None, "ac4_empty")
    result = tuple(getattr(value, k, None) for k in FIELDS)
    frames, voiced, strong, longest = result
    require(
        all(type(n) is int for n in result)
        and 0 < frames <= 87
        and 0 <= longest <= strong <= voiced <= frames
        and strong <= longest * (frames - strong + 1),
        "ac4_counts",
    )
    return result


def compare(pairs):
    pairs = tuple(pairs)
    fields = {}
    for i, field in enumerate(FIELDS):
        offsets = [abs(a[i] - b[i]) for a, b in pairs]
        fields[field] = dict(
            differences=sum(n != 0 for n in offsets),
            max_absolute=max(offsets),
            expected=sum(a[i] for a, _ in pairs),
            observed=sum(b[i] for _, b in pairs),
        )
    return dict(n=len(pairs), mismatches=sum(a != b for a, b in pairs), fields=fields)


def parity(rows, native, passes):
    sequence = [(i, key) for i in range(rows) for key in WINDOWS]
    require(
        rows > 0
        and len(passes) == 2
        and list(passes[0]) == sequence
        and list(passes[1]) == sequence[::-1]
        and list(native) == [k for k in sequence if k[1] != "tail_87"],
        "ac4_order",
    )
    digests = []
    bad_length = 0
    for table in passes:
        fingerprint = hashlib.sha256()
        for (i, key), received in table.items():
            fingerprint.update(encode([i, key, received]))
            bad_length += received[0] != WINDOWS[key]
        digests.append(fingerprint.hexdigest())
    reference, reverse = {}, {}
    for key in WINDOWS:
        if key != "tail_87":
            reference[key] = compare(
                (native[i, key], table[i, key]) for table in passes for i in range(rows)
            )
        reverse[key] = compare(
            (passes[0][i, key], passes[1][i, key]) for i in range(rows)
        )
    return dict(
        calls=2 * len(sequence),
        rust_checks=sum(v["n"] for v in reference.values()),
        reverse_checks=len(sequence),
        pass_sha256=digests,
        wrong_length=bad_length,
        vs_rust=reference,
        vs_reverse=reverse,
    )


def timed(call):
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    value = call()
    cpu = time.process_time_ns() - cpu
    wall = time.perf_counter_ns() - start
    return value, dict(wall_ns=wall, cpu_ns=cpu)


def memory():
    resident = Path("/proc/self/statm").read_text().split()[1]
    return dict(
        rss_bytes=int(resident) * os.sysconf("SC_PAGE_SIZE"),
        peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
    )


def distribution(values):
    values = sorted(values)
    return {
        key: values[(p * len(values) + 99) // 100 - 1]
        for key, p in zip(QUANTILES, (50, 95, 99, 100), strict=True)
    }


def cost(load, memory, latencies):
    return dict(
        construct=load,
        memory=memory,
        windows={
            key: dict(
                first=items[0],
                hot_count=len(items) - 1,
                hot={c: distribution(item[c] for item in items[1:]) for c in CLOCKS},
            )
            for key, items in latencies.items()
        },
    )


def clock(value):
    require(
        type(value) is dict
        and value.keys() == set(CLOCKS)
        and all(type(n) is int and n >= 0 for n in value.values())
        and value["wall_ns"] > 0,
        "ac4_clock",
    )


def validate(cost, rows):
    require(
        cost.keys() == {"construct", "memory", "windows"}
        and cost["memory"].keys() == set(MEMORY)
        and cost["windows"].keys() == WINDOWS.keys(),
        "ac4_resources",
    )
    clock(cost["construct"])
    high = 0
    for step in MEMORY:
        sample = cost["memory"][step]
        require(
            sample.keys() == {"rss_bytes", "peak_bytes"}
            and all(type(n) is int and n > 0 for n in sample.values())
            and sample["peak_bytes"] >= high,
            "ac4_memory",
        )
        high = sample["peak_bytes"]
    for result in cost["windows"].values():
        require(
            result.keys() == {"first", "hot_count", "hot"}
            and type(result["hot_count"]) is int
            and result["hot_count"] == rows * 2 - 1
            and result["hot"].keys() == set(CLOCKS),
            "ac4_window",
        )
        clock(result["first"])
        for name, series in result["hot"].items():
            points = [series[k] for k in QUANTILES]
            require(
                series.keys() == set(QUANTILES)
                and all(type(n) is int and n >= int(name == "wall_ns") for n in points)
                and points == sorted(points),
                "ac4_quantiles",
            )


def decision(parity, cost, rows):
    validate(cost, rows)
    vetoes = []
    for key in ("vs_rust", "vs_reverse"):
        if any(row["mismatches"] for row in parity[key].values()):
            vetoes.append(key)
    if parity["wrong_length"]:
        vetoes.append("wrong_length")
    for name in WINDOWS:
        if cost["windows"][name]["hot"]["wall_ns"]["p99"] > LIMIT_NS:
            vetoes.append("p99_" + name)
    return dict(passed=not vetoes, vetoes=vetoes)
