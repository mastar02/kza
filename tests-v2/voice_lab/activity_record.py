"""AC5. Validate ordered synthetic observations before comparing acoustic views."""

from __future__ import annotations

from collections import defaultdict
from itertools import product

import factor_reads as fa
from experiment import Invalid, require
from hybrid_run import encode, sha
from spanish_adapter import stats

LEVELS = ("native", "quiet")
PROFILES = ("neutral", "peak", "hp100")
PASSES = ("forward", "reverse")
EVERY = 10


def schedule(indices, name):
    require(name in PASSES, "ac5_order")
    grid = tuple(product(sorted(indices), LEVELS, PROFILES))
    return grid[::-1] if name == "reverse" else grid


def integer(value, low=1, high=2**63 - 1):
    require(type(value) is int and low <= value <= high, "ac5_measurement")
    return value


def check_samples(samples, calls):
    positions = [*range(0, calls, EVERY), calls]
    require(type(samples) is list and len(samples) == len(positions), "ac5_samples")
    for position, row in zip(positions, samples, strict=True):
        require(
            type(row) is list and len(row) == 5 and integer(row[0], 0) == position,
            "ac5_samples",
        )
        fa._budget(row[1:4], False)
        integer(row[1], 1, 2**24)
        integer(row[4], 1, 2**24)
    return dict(
        samples=len(samples),
        min_free_mib=min(r[1] for r in samples),
        peak_temperature_c=max(r[2] for r in samples),
        max_device_busy_pct=max(r[3] for r in samples),
        peak_process_mib=max(r[4] for r in samples),
    )


def _counts(values, frames):
    require(type(values) is list and len(values) == 4, "ac5_counts")
    n, voiced, strong, longest = (integer(x, 0, 87) for x in values)
    require(
        n == frames
        and n > 0
        and longest <= strong <= voiced <= n
        and strong <= longest * (n - strong + 1),
        "ac5_counts",
    )
    return n, voiced, strong, longest


def _view(record, key, frames, historical):
    require(type(record) is list and len(record) == 9, "ac5_record")
    i, level, profile, digest, a, text, activity_ns, decode_ns, cpu_ns = record
    require((integer(i, 0), level, profile) == key, "ac5_order")
    require(
        type(digest) is str
        and len(digest) == 64
        and all(c in "0123456789abcdef" for c in digest),
        "ac5_digest",
    )
    require(type(text) is str and "\x00" not in text, "ac5_text")
    try:
        require(len(text.encode("utf-8")) <= 4096, "ac5_text")
    except UnicodeEncodeError:
        raise Invalid("ac5_text") from None
    if (level, profile) == ("native", "neutral"):
        require(text == historical, "ac5_identity")
    counts = _counts(a, frames)
    return (digest, counts, text), (
        integer(activity_ns),
        integer(decode_ns),
        integer(cpu_ns, 0),
    )


def analyze(indices, frames, observed, samples):
    """Use label-independent order. Count decoder and VAD clocks separately."""
    require(
        type(observed) is dict
        and set(observed) == set(PASSES)
        and indices
        and frames.keys() == indices.keys(),
        "ac5_records",
    )
    first = {}
    clocks = {}
    calls = 0
    for name in PASSES:
        rows = observed[name]
        keys = schedule(indices, name)
        require(type(rows) is list and len(rows) == len(keys), "ac5_records")
        latency = defaultdict(list)
        process = []
        for key, row in zip(keys, rows, strict=True):
            i = key[0]
            obs, cost = _view(row, key, frames[i], indices[i])
            if name == PASSES[0]:
                first[key] = obs
            else:
                require(first[key] == obs, "ac5_order_drift")
            act, stt, cpu = cost
            latency["activity"].append(act)
            latency["decoder"].append(stt)
            process.append(cpu)
        calls += len(keys)
        clocks[name] = dict(
            **{k: stats(v) for k, v in latency.items()}, process_ns=sum(process)
        )

    def project(j):
        return {
            i: {
                level: {profile: first[i, level, profile][j] for profile in PROFILES}
                for level in LEVELS
            }
            for i in indices
        }

    summary = dict(
        distinct=len(indices),
        calls=calls,
        drift=0,
        views_sha256=sha(encode([[*k, *v] for k, v in first.items()])),
        latency=clocks,
        gpu=check_samples(samples, calls),
    )
    return project(0), project(1), project(2), summary
