"""RW6. Verify the two mirrored runs and compare each to its own control."""

import math
import re
import statistics
import struct

from experiment import require
from review_perf_inputs import ORDER, RUNS, WARM, indices
from verifier_io import sha

TIMES = {
    "wall_ns",
    "cpu_ns",
    "caller_ns",
    "before_bytes",
    "after_bytes",
    "peak_kib",
    "threads_before",
    "threads_after",
    "common",
    "thread_ticks",
}
READ = TIMES | {
    "index",
    "pcm_sha256",
    "text_sha256",
    "scores",
    "f64_sha256",
    "f32_sha256",
    "worker_ms",
}
BLOCK = {"ordinal", "threads", "nice", "affinity", "backend", "load", "warmup", "calls"}


def fingerprints(scores):
    require(
        type(scores) is list
        and len(scores) == 3
        and all(
            type(s) is float and math.isfinite(s) and abs(s) <= 3.4028234663852886e38
            for s in scores
        )
        and scores[0] >= 0
        and 0 <= scores[2] <= 1,
        "rw6_scores",
    )
    return {
        "f64_sha256": sha(struct.pack("<ddd", *scores)),
        "f32_sha256": sha(struct.pack("<fff", *scores)),
    }


def timing(row):
    ticks = row["thread_ticks"]
    require(
        all(
            type(row[k]) is int and 0 <= row[k] < 2**63
            for k in TIMES - {"thread_ticks"}
        )
        and min(
            row[k]
            for k in ("wall_ns", "cpu_ns", "before_bytes", "after_bytes", "peak_kib")
        )
        > 0
        and row["caller_ns"] <= min(row["cpu_ns"], row["wall_ns"]) + 1_000_000
        and 1 <= row["common"] <= min(row["threads_before"], row["threads_after"])
        and type(ticks) is list
        and len(ticks) <= row["common"]
        and all(type(t) is int and 0 < t < 2**63 for t in ticks)
        and sorted(ticks, reverse=True) == ticks,
        "rw6_usage",
    )


def validate(block, n, grid):
    require(
        type(block) is dict
        and block.keys() == BLOCK
        and type(block["ordinal"]) is int
        and block["ordinal"] == n
        and type(block["threads"]) is int
        and block["threads"] == RUNS[n]
        and type(block["nice"]) is int
        and 10 <= block["nice"] <= 19
        and type(block["affinity"]) is int
        and block["affinity"] > 0
        and block["backend"] in ("int8", "int8_float32")
        and type(block["load"]) is dict
        and block["load"].keys() == TIMES
        and type(block["calls"]) is list
        and len(block["calls"]) == WARM,
        "rw6_block",
    )
    timing(block["load"])
    for i, read in zip(
        [WARM, *indices(n)], [block["warmup"], *block["calls"]], strict=True
    ):
        require(
            type(read) is dict
            and read.keys() == READ
            and type(read["index"]) is int
            and read["index"] == i
            and read["pcm_sha256"] == grid[i]["pcm_sha256"]
            and type(read["text_sha256"]) is str
            and re.fullmatch("[0-9a-f]{64}", read["text_sha256"])
            and type(read["worker_ms"]) is int
            and 0 <= read["worker_ms"] <= read["wall_ns"] // 1_000_000 + 1
            and fingerprints(read["scores"]).items() <= read.items(),
            "rw6_read",
        )
        timing(read)


def dist(series):
    values = sorted(series)
    return dict(
        p50=statistics.median(values),
        p95=values[math.ceil(len(values) * 0.95) - 1],
        maximum=values[-1],
    )


def stats(calls):
    return dict(
        count=len(calls),
        wall_ms=dist(c["wall_ns"] / 1e6 for c in calls),
        cpu_ms=dist(c["cpu_ns"] / 1e6 for c in calls),
        cpu_total_ns=sum(c["cpu_ns"] for c in calls),
        caller_ms=dist(c["caller_ns"] / 1e6 for c in calls),
        cores=dist(c["cpu_ns"] / c["wall_ns"] for c in calls),
        rss_mib=dist(c["after_bytes"] / 2**20 for c in calls),
        hwm_mib=dist(c["peak_kib"] / 1024 for c in calls),
        active_common_threads=dist(len(c["thread_ticks"]) for c in calls),
    )


def compare(ref, trial):
    by_id = {r["index"]: r for r in ref}
    return {
        field: sorted(r["index"] for r in trial if r[field] != by_id[r["index"]][field])
        for field in ("text_sha256", "f64_sha256", "f32_sha256")
    }


def limits(observed, base, control):
    failures = []
    wall = observed["wall_ms"]
    if wall["p50"] > 4200:
        failures.append("median")
    if wall["maximum"] >= 18_000:
        failures.append("budget")
    if observed["cores"]["p95"] > 4.2:
        failures.append("cores")
    if not control:
        if 100 * wall["p50"] > 95 * base["wall_ms"]["p50"]:
            failures.append("speed")
        if wall["p95"] > base["wall_ms"]["p95"]:
            failures.append("tail")
        if 100 * observed["cpu_total_ns"] > 105 * base["cpu_total_ns"]:
            failures.append("cpu")
    return failures


def summarize(blocks, grid):
    require(type(blocks) is list and len(blocks) == len(RUNS), "rw6_count")
    for n, block in enumerate(blocks):
        validate(block, n, grid)
    require(
        len({(b["backend"], b["affinity"], b["nice"]) for b in blocks}) == 1,
        "rw6_runtime",
    )
    results = {}
    controls = [blocks[i]["calls"] for i in (0, -1)]
    for i, threads in enumerate(ORDER):
        pair = [blocks[i]["calls"], blocks[-1 - i]["calls"]]
        repeat = compare(*pair)
        vetoes = ["repeat"] if any(repeat.values()) else []
        if threads != 4 and any(results["4"]["repeat"].values()):
            vetoes.append("unstable_control")
        passes = []
        for p, (calls, ref) in enumerate(zip(pair, controls, strict=True), 1):
            perf = stats(calls)
            differences = compare(ref, calls)
            flags = limits(perf, stats(ref), threads == 4)
            if any(differences.values()):
                flags.append("parity")
            vetoes.extend(f"pass{p}_{f}" for f in flags)
            passes.append(dict(metrics=perf, vs_4=differences, limits=flags))
        results[str(threads)] = dict(
            pooled=stats(pair[0] + pair[1]), passes=passes, repeat=repeat, vetoes=vetoes
        )
    return results
