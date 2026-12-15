"""Closed extension of the previous array margin, operating only on retained strength."""

import json
import time
from collections import Counter

import array_lab as lab
import array_onnx_p12 as probe
import array_witness as baseline
import measure
from experiment import require
from rebind_reads import same


def decide(channels, here):
    """Only frame evidence and the index of the channel that already published."""
    if (
        len(channels) != 4
        or any(not values for values in channels)
        or any(len(v) != len(channels[0]) for v in channels)
    ):
        return "unusable", 0, 0, 0
    own = channels[here]
    peers = [values for i, values in enumerate(channels) if i != here]
    first = last = None
    active = votes = inspected = 0
    for i, value in enumerate(own):
        if value == 0:
            continue
        active += 1
        start, end = max(0, i - 2), min(len(own), i + 3)
        rival = max(max(other[start:end]) for other in peers)
        inspected += (end - start) * len(peers)
        # Squaring a binary32 value is exact here. Do not round the boundary.
        if value * value > 2 * rival * rival:
            votes += 1
            if first is None:
                first = i
            last = i
    if votes < 3:
        reason = "few_votes"
    elif last - first < 3:
        reason = "one_triple"
    else:
        reason = "persistent"
    return reason, active, inspected, votes


def key(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def verify_peak(bits, start, anchor):
    """Positive IEEE binary32 bits have the same order as the transported values."""
    best, peak = 0, None
    for j in range(len(bits) - 2):
        if anchor is not None and abs(start + j - anchor) > 2:
            continue
        value = min(bits[j : j + 3])
        if value > best:
            best, peak = value, [start + j, value]
    return peak


def validated(clip, series):
    """An unusable channel is unknown, unlike a valid low-VAD frame with zero strength."""
    here = lab.ROOMS.index(clip["event"]["room"])
    require(type(series) is list and len(series) == len(lab.ROOMS), "wrong_series")
    start, limit = clip["start"], clip["limit"]
    anchor = clip["peaks"][here]
    channels = []
    for i, (present, recorded, data) in enumerate(
        zip(clip["present"], clip["peaks"], series, strict=True)
    ):
        if not present:
            require(data is None and recorded is None, "missing_not_silent")
            channels.append(None)
            continue
        require(
            type(data) is dict
            and set(data) == {"strength", "usable"}
            and type(data["usable"]) is bool
            and type(data["strength"]) is list
            and len(data["strength"]) == limit - start,
            "incomplete_series",
        )
        bits = data["strength"]
        levels = [
            0.0 if type(b) is int and b == 0 else baseline.positive(b) for b in bits
        ]
        actual = None
        if i == here or anchor is not None:
            actual = verify_peak(bits, start, None if i == here else anchor[0])
        require(same(actual, recorded), "different_triple")
        channels.append(levels if data["usable"] else None)
    return channels, here


def assess(row, clips, series):
    # The old receipts can order concurrent events differently. Keep every event.
    attached = [c["event"] for c in clips]
    events = row["observed"]["publications"]
    require(same(sorted(attached, key=key), sorted(events, key=key)), "different_event")
    paired = row | dict(observed=row["observed"] | dict(publications=attached))
    before, policies = baseline.transition(paired, clips)
    margin = policies["margin"]
    measurements = [
        validated(clip, data) for clip, data in zip(clips, series, strict=True)
    ]
    info = dict(before=before, margin=margin, after=margin, reason="closed")
    if not margin.endswith("_clear"):
        return info, None
    (measurement,) = measurements
    cpu, wall = time.thread_time_ns(), time.perf_counter_ns()
    reason, active, inspected, votes = decide(*measurement)
    elapsed = time.perf_counter_ns() - wall
    cost = dict(
        cpu_us=(time.thread_time_ns() - cpu) / 1000,
        wall_us=elapsed / 1000,
        active=active,
        inspected=inspected,
        votes=votes,
    )
    info["reason"] = reason
    if reason != "persistent":
        info["after"] = row["result"] + "_vetoed"
    return info, cost


def assessment(groups):
    source = groups["kind/source"]
    raw, margin, after = (source[p] for p in ("before", "margin", "after"))
    kept = after["correct_clear"]
    correct, remaining = raw["correct_clear"], margin["correct_clear"]
    controls_ok = (
        groups["overall"]["after"]["duplicate"] == 0
        and set(groups["kind/quiet"]["after"]) <= {"missing"}
        and all(
            not label.endswith("_clear")
            for kind in ("tie", "fallback")
            for label in groups["kind/" + kind]["after"]
        )
    )
    return dict(
        n=sum(raw.values()),
        before=correct,
        margin=remaining,
        retained=kept,
        lost_from_original=correct - kept,
        lost_from_margin=remaining - kept,
        retained_pct_original=100 * kept / correct if correct else None,
        retained_pct_margin=100 * kept / remaining if remaining else None,
        wrong_before=raw["wrong_clear"],
        wrong_margin=margin["wrong_clear"],
        wrong_after=after["wrong_clear"],
        controls_ok=controls_ok,
        eligible=bool(
            controls_ok
            and correct
            and 100 * kept >= 98 * correct
            and not after["wrong_clear"]
        ),
    )


def costs(rows):
    summary = dict(n=len(rows))
    for k in ("active", "votes", "inspected", "cpu_us", "wall_us"):
        values = [r[k] for r in rows]
        summary[k] = measure.percentiles(values) | dict(
            total=round(sum(values), 3), maximum=max(values, default=None)
        )
    return summary


def summarize(plan, rows, evidence, series):
    groups = {arm: {} for arm in probe.ARMS}
    timed = {arm: [] for arm in probe.ARMS}
    for i, (trial, item, archive, signals) in enumerate(
        zip(plan["trials"], rows, evidence, series, strict=True)
    ):
        require(item["index"] == i and set(signals) == set(probe.ARMS), "trial_order")
        for arm in probe.ARMS:
            row = item["arms"][arm]
            result, cost = assess(row, archive[arm], signals[arm])
            if cost is not None:
                timed[arm].append(cost)
            labels = [
                "overall",
                "kind/" + row["kind"],
                "profile/" + trial["profile"],
                "order/" + ("reverse" if i % 2 else "forward"),
            ]
            if row["kind"] == "source":
                labels.extend(["source/" + row["origin"], "source/" + labels[-1]])
            for label in labels:
                bucket = groups[arm].setdefault(label, {})
                for k, value in result.items():
                    bucket.setdefault(k, Counter())[value] += 1
                bucket.setdefault("paired", Counter())[
                    "/".join(result[k] for k in ("before", "margin", "after"))
                ] += 1
    overview = {a: assessment(g) for a, g in groups.items()}
    return dict(
        by_arm=groups,
        source=overview,
        cost={a: costs(v) for a, v in timed.items()},
        candidate_for_independent_test=all(v["eligible"] for v in overview.values()),
    )
