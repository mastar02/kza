"""SF-W2-E. Compare synthetic MA1 captures without choosing a pass or reading PCM."""

from __future__ import annotations

import math

import boundary_trace as trace
import ma1_reserve as ma
import measure
from experiment import Invalid, require
from name_cover import native_score
from phase_repeat_inputs import parse

ARMS = ("single", "dual")
ORDERS = ("forward", "reverse")
_BAD_INPUT = (
    ValueError,
    TypeError,
    AttributeError,
    KeyError,
    IndexError,
    OverflowError,
    RecursionError,
)
SECONDARY = native_score(0.55)


def _capture(cases, rows):
    # The MA1 reader uses this validator before binding its cache. SF-W2
    # runs uncached. The caller binds the actual WAV and publication bytes.
    trace._capture(rows, cases)
    for row in rows:
        for clip in row["clips"]:
            # Lab::Verifier is additional_only. A normal command therefore
            # has neither verifier content nor recorded verification time.
            require(
                clip["kind"] == 5 or (not clip["shadow"] and not clip["shadow_ms"]),
                "sfw2_verifier",
            )
            clip["shadow"].encode("utf-8")  # A Rust String cannot contain surrogates.


def validate(cases, raw, arm, *, reverse=False):
    """Require the exact native stream order before normalizing to manifest order."""
    try:
        require(type(arm) is str and arm in ARMS and type(reverse) is bool, "sfw2_arm")
        require(type(raw) is bytes, "sfw2_bytes")
        ma.validate_grid(cases)
        lines = raw.splitlines()
        require(
            len(lines) == len(cases) and b"\n".join(lines) + b"\n" == raw,
            "sfw2_count",
        )
        rows = []
        for line in lines:
            row = parse(line.decode("utf-8"))
            require(row.pop("phase_arm", None) == arm, "sfw2_arm")
            rows.append(row)
        if reverse:
            rows.reverse()
        _capture(cases, rows)
        return rows
    except _BAD_INPUT:
        raise Invalid("sfw2_stream") from None


def _indicators(case, event):
    primary = native_score(event["peak"]) >= event["threshold"]
    secondary = native_score(event["secondary"]) >= SECONDARY
    first = event["clips"][0] if event["clips"] else None
    # MA1 first_full measures geometry alone. Never repair a partial first
    # publication with a later clip, even when the latter covers both edges.
    full = (
        first is not None
        and first["start"] <= case["onset"]
        and first["end"] >= case["end"]
    )
    return dict(
        primary_crossing=primary,
        secondary_crossing=secondary,
        crossing=primary or secondary,
        detected_without_crossing=bool(event["detected"])
        and not (primary or secondary),
        first_full=full,
        first_complete_quiet=full and trace._quiet(first),
        first_secondary=first is not None and first["kind"] == 5,
        secondary_delivery=any(c["kind"] == 5 for c in event["clips"]),
        first_early=first is not None and first["end"] < case["end"],
        first_late_start=first is not None and first["start"] > case["onset"],
    )


def _first_secondary(event):
    return next(
        i for i, tick in enumerate(event["trace"]) if native_score(tick[1]) >= SECONDARY
    )


def _deltas(manifest, before, after):
    result = []
    for case, a, b in zip(manifest, before, after, strict=True):
        # "reference" permits score changes and ignores only max_wake_ms,
        # trace[*][2] and shadow_ms. Keep cut, tail and verifier contents.
        delta = trace._delta(case, a, b, "reference")
        left, right = _indicators(case, a), _indicators(case, b)
        delta["flags"].update({k: (v, right[k]) for k, v in left.items()})
        # Measure a shift only where both arms cross. A missing signal is
        # already counted as a gain/loss, never as a zero-frame delay.
        delta["shift_frames"] = (
            _first_secondary(b) - _first_secondary(a)
            if left["secondary_crossing"] and right["secondary_crossing"]
            else None
        )
        delta["lower"] = sum(
            y[1] < x[1] for x, y in zip(a["trace"], b["trace"], strict=True)
        )
        result.append(delta)
    return result


def _changes(deltas):
    shifts = [d["shift_frames"] for d in deltas if d["shift_frames"] is not None]
    return dict(
        n=len(deltas),
        changed=sum(d["changed"] for d in deltas),
        clips_changed=sum(d["clips"] for d in deltas),
        intervals_changed=sum(d["asr"] for d in deltas),
        new_intervals=sum(d["new_intervals"] for d in deltas),
        lost_intervals=sum(d["lost_intervals"] for d in deltas),
        primary_frames_changed=sum(d["levels"][0] for d in deltas),
        secondary_frames_changed=sum(d["levels"][1] for d in deltas),
        secondary_frames_lower=sum(d["lower"] for d in deltas),
        first_secondary_crossing=dict(
            earlier=sum(t < 0 for t in shifts),
            same=sum(t == 0 for t in shifts),
            later=sum(t > 0 for t in shifts),
            max_shift_frames=max(map(abs, shifts), default=None),
        ),
        counters_changed={
            k: sum(k in d["event_fields"] for d in deltas)
            for k in trace.native.COUNTERS
        },
        clip_fields_changed={
            k: sum(d["clip_fields"][k] for d in deltas)
            for k in sorted(trace.native.CLIP - {"shadow_ms"})
        },
        paired={k: trace._paired(deltas, k) for k in deltas[0]["flags"]},
    )


def _group(manifest, run, indices, deltas):
    group = _changes([deltas[i] for i in indices])
    for arm, flag in zip(ARMS, ("lost", "gained"), strict=True):
        counts = trace._summary(manifest, run[arm], indices)
        for k, paired in group["paired"].items():
            n = paired["both"] + paired[flag]
            require(counts["waves"].setdefault(k, n) == n, "sfw2_count")
        group[arm] = counts
    return group


def _costs(events):
    def summary(values):
        return measure.percentiles(values) | dict(
            total=math.fsum(values), maximum=max(values, default=None)
        )

    # These are model times, not real-time capture or response latencies.
    wake = [tick[2] for e in events for tick in e["trace"]]
    verifier = [c["shadow_ms"] for e in events for c in e["clips"] if c["kind"] == 5]
    return dict(
        wake_frame_ms=summary(wake),
        wake_frames_over_80_ms=sum(t > 80 for t in wake),
        verifier_ms=summary(verifier),
    )


def _blockers(all_cases):
    issues = set()
    for group in all_cases.values():
        if group["primary_frames_changed"]:
            issues.add("primary_changed")
        if group["secondary_frames_lower"]:
            issues.add("secondary_decreased")
        if any(group[arm]["waves"]["detected_without_crossing"] for arm in ARMS):
            issues.add("detected_without_crossing")
        if group["paired"]["multiple"]["gained"]:
            issues.add("new_multiple_publication")
    for k in (
        "primary_crossing",
        "secondary_crossing",
        "crossing",
        "detected",
        "selected",
        "published",
        "first_full",
        "first_complete_quiet",
    ):
        if all_cases["requests"]["paired"][k]["lost"]:
            issues.add("lost_request_" + k)
        if all_cases["controls"]["paired"][k]["gained"]:
            issues.add("new_control_" + k)
    # An altered control interval is an exposure even if that wave already
    # had a different publication. Do not attribute any household action.
    if all_cases["controls"]["paired"]["secondary_delivery"]["gained"]:
        issues.add("new_control_secondary_delivery")
    if all_cases["controls"]["new_intervals"]:
        issues.add("new_control_interval")
    return issues


def _pass(manifest, run):
    deltas = _deltas(manifest, run["single"], run["dual"])
    groups = {}
    for name, literal in (("all", None), ("off_literal", True), ("other", False)):
        groups[name] = {}
        for label, request in (("requests", True), ("controls", False)):
            indices = [
                i
                for i, c in enumerate(manifest)
                if c["request"] is request
                and (literal is None or (c["pair"] == 0) is literal)
            ]
            groups[name][label] = _group(manifest, run, indices, deltas)
    return dict(
        groups=groups,
        costs={arm: _costs(run[arm]) for arm in ARMS},
        blockers=sorted(_blockers(groups["all"])),
    )


def summarize(cases, passes):
    """Return aggregate evidence only. Empty blockers confer no authority."""
    try:
        ma.validate_grid(cases)
        require(type(passes) is dict and passes.keys() == set(ORDERS), "sfw2_orders")
        for run in passes.values():
            require(type(run) is dict and run.keys() == set(ARMS), "sfw2_arms")
            for rows in run.values():
                _capture(cases, rows)
        manifest = list(cases.values())
        results = {order: _pass(manifest, passes[order]) for order in ORDERS}
        repeat = {
            arm: _changes(
                _deltas(manifest, passes["forward"][arm], passes["reverse"][arm])
            )
            for arm in ARMS
        }
        blockers = {k for result in results.values() for k in result["blockers"]}
        blockers.update(
            "order_changed_" + arm for arm in ARMS if repeat[arm]["changed"]
        )
        return dict(
            schema="nexa-synthetic-dual-phase-events-v1",
            synthetic_only=True,
            primary_pass="forward",
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            passes=results,
            between_orders=repeat,
            blockers=sorted(blockers),
        )
    except _BAD_INPUT:
        raise Invalid("sfw2_passes") from None
