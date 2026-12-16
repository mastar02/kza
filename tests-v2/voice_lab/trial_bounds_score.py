"""AC6. Measure coarse endpoints, keeping absence and shared waves explicit."""

from collections import Counter
from typing import NamedTuple

import activity_record as rec
import activity_score as score
import measure
from experiment import require
from trial_voice_parity_score import distribution

FIELDS = {"voice": (4, 5), "strong": (6, 7)}
ADJUSTED = ("peak", "hp100")


def validate(summary, counters):
    """Validate both compact vectors without importing ML or opening a model."""
    require(type(summary) is list and len(summary) == 8, "ac6_summary")
    n, v, s, run, first, last, start, end = summary
    require(
        all(type(i) is int for i in summary)
        and (n, v, s, run) == counters
        and 1 <= n <= 87
        and 0 <= run <= s <= v <= n,
        "ac6_summary",
    )
    for count, a, b in ((v, first, last), (s, start, end)):
        if count:
            require(
                1 <= a <= b <= n and b - a + 1 >= count and (b == a) == (count == 1),
                "ac6_span",
            )
        else:
            require(a == b == 0, "ac6_empty")
    if s:
        gaps = end - start + 1 - s
        require(
            first <= start <= end <= last
            and v - s >= int(first != start) + int(last != end)
            and run * (1 + gaps) >= s
            and (run == s) == (gaps == 0),
            "ac6_runs",
        )
    return tuple(summary)


def analyze(indices, digests, counts, records):
    require(type(records) is dict and set(records) == set(rec.PASSES), "ac6_records")
    require(
        rec.PASSES == ("forward", "reverse")
        and rec.PROFILES == ("neutral", *ADJUSTED)
        and rec.LEVELS == ("native", "quiet"),
        "ac6_profiles",
    )
    measurements = {}
    performance = {}
    for name in rec.PASSES:
        rows = records[name]
        expected = rec.schedule(indices, name)
        require(type(rows) is list and len(rows) == len(expected) > 0, "ac6_volume")
        times = {"worker_ns": [], "oracle_ns": []}
        for row, key in zip(rows, expected, strict=True):
            require(type(row) is list and len(row) == 8, "ac6_record")
            i, level, profile, digest, result, reference, worker_ns, oracle_ns = row
            require(
                type(i) is int
                and (i, level, profile) == key
                and digests[i][level][profile] == digest,
                "ac6_binding",
            )
            historical = counts[i][level][profile]
            value = validate(result, historical)
            require(value == validate(reference, historical), "ac6_disagreement")
            if name == rec.PASSES[0]:
                require(key not in measurements, "ac6_duplicate")
                measurements[key] = value
            else:
                require(measurements[key] == value, "ac6_reordering")
            times["worker_ns"].append(rec.integer(worker_ns))
            times["oracle_ns"].append(rec.integer(oracle_ns))
        performance[name] = {
            arm: dict(distribution(ns), calls=len(ns), total=sum(ns))
            for arm, ns in times.items()
        }
    return measurements, performance


def positions(values, cls):
    a, b = FIELDS[cls]
    counts = Counter((s[a], s[b]) for s in values)
    return dict(
        clips=len(values),
        absent=counts[0, 0],
        at_start=sum(s[a] == 1 for s in values),
        at_end=sum(s[b] == s[0] for s in values),
        first=sorted(Counter(s[a] for s in values if s[a]).items()),
        last=sorted(Counter(s[b] for s in values if s[b]).items()),
    )


def shifts(pairs, cls):
    a, b = FIELDS[cls]
    joint = [(x, y) for x, y in pairs if x[a] and y[a]]
    result = dict(
        clips=len(pairs),
        absent_both=sum(not (x[a] or y[a]) for x, y in pairs),
        gained=sum(not x[a] and bool(y[a]) for x, y in pairs),
        lost=sum(bool(x[a]) and not y[a] for x, y in pairs),
        both=len(joint),
    )
    for i, name in ((a, "first"), (b, "last")):
        deltas = [y[i] - x[i] for x, y in joint]
        result[name] = dict(
            earlier2=sum(d <= -2 for d in deltas),
            earlier1=deltas.count(-1),
            same=deltas.count(0),
            later1=deltas.count(1),
            later2=sum(d >= 2 for d in deltas),
        )
    return result


class Event(NamedTuple):
    wave: int
    base: tuple
    adjusted: tuple
    errors_before: int
    errors_after: int
    both_read: bool = True


def observation(row, clip, readings, bounds, level, profile):
    i = clip["index"]
    ref = tuple(measure.words(row["text"]))

    before, after = (
        tuple(measure.words(readings[i][level][p])) for p in ("neutral", profile)
    )

    return Event(
        row["whole"],
        bounds[i, level, "neutral"],
        bounds[i, level, profile],
        measure.edits(ref, before),
        measure.edits(ref, after),
        bool(before and after),
    )


def effects(events, cls):
    a, _ = FIELDS[cls]
    endpoints = shifts([(e.base, e.adjusted) for e in events], cls)
    buckets = {}
    missing = Counter()
    for key in ("earlier2", "earlier1", "same", "later1", "later2"):
        buckets[key] = dict(fewer=0, equal=0, more=0, delta=0)
    for e in events:
        before, after = e.base[a], e.adjusted[a]
        if not before or not after:
            continue
        key = ("earlier2", "earlier1", "same", "later1", "later2")[
            max(0, min(4, 2 + after - before))
        ]
        if not e.both_read:
            missing[key] += 1
            continue
        group = buckets[key]
        delta = e.errors_after - e.errors_before
        group["fewer" if delta < 0 else "more" if delta > 0 else "equal"] += 1
        group["delta"] += delta
    for key, bucket in buckets.items():
        require(
            sum(bucket[k] for k in ("fewer", "equal", "more")) + missing[key]
            == endpoints["first"][key],
            "ac6_terms",
        )
    return dict(
        waves=len({e.wave for e in events}),
        shifts=endpoints,
        missing_text_by_start={k: missing[k] for k in buckets},
        word_errors_by_start=buckets,
    )


def groups(rows, arm, readings, bounds, level, profile):
    sets = score._groups(rows)
    events = [
        (clip["complete"], observation(row, clip, readings, bounds, level, profile))
        for row in rows
        for clip in score.pcm.checked_clips(row, arm)
    ]
    return {
        group: {
            label: {
                cls: effects(
                    [e for full, e in events if e.wave in waves and full is complete],
                    cls,
                )
                for cls in FIELDS
            }
            for label, complete in (("complete", True), ("partial", False))
        }
        for group, waves in sets.items()
    }


def summarize(rows, readings, counts, bounds):
    banks = score._inventory(rows, readings, counts)
    levels = {}
    for level in rec.LEVELS:
        unique = {
            p: [bounds[i, level, p] for i in sorted(counts)] for p in rec.PROFILES
        }
        levels[level] = dict(
            positions={
                p: {k: positions(v, k) for k in FIELDS} for p, v in unique.items()
            },
            shifts={
                p: {
                    k: shifts(list(zip(unique["neutral"], unique[p], strict=True)), k)
                    for k in FIELDS
                }
                for p in ADJUSTED
            },
            banks={
                suite: {
                    arm: {
                        p: groups(waves, arm, readings, bounds, level, p)
                        for p in ADJUSTED
                    }
                    for arm in score.q17.ARMS
                }
                for suite, waves in banks.items()
            },
        )
    return levels
