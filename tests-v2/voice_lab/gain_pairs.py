"""AG350-V. Paired observations on authenticated, synthetic FJ1 waves.

The caller validates each native capture against its transformed WAV,
including scores, timings and the stable digest. No ASR or actions here.
All levels, profiles and groups share the original FJ1 ordinals. Never
pool orders. global has access to future samples.

Totals count waves unless a field names frames, samples, a raw _count,
publications or repeats. peak_before and peak_after are S16 maxima. Rails
start at abs 32441. Saturated counts only -32768 and +32767. Boosted means
gain above one, changed means at least one modified sample. first_full is
geometric. first_complete also requires no indicated cut. first_complete_quiet
adds quiet tail. Only the first publication can satisfy any of these.

Pairs use plain on the left at the same level and in the same order.
Drift counts positions with unequal stable digests. Per candidate and level,
each veto counts affected positions in either pass once. No-gain flags
require a common new quiet complete request and net improvement in both
passes of the specified weak split. Empty veto maps confer no authority.
"""

from collections import Counter
import re
from typing import get_args

import boundary_trace as trace
import dual_phase_events as native
from experiment import Invalid, require
import function_journey as fj
from rebind_reads import THRESHOLD, timing
import transfer_score

ORDERS = ("forward", "reverse")
LEVELS = ("native", "weak")
PROFILES = ("plain", "local", "global")
_SIGNAL = (
    "samples frames boosted_frames changed_frames changed_samples "
    "rails_before rails_after saturated_before saturated_after peak_before peak_after"
).split()
_SHA = re.compile("[0-9a-f]{64}")


def _fields(row, keys):
    return (
        type(row) is dict
        and all(type(k) is str for k in row)
        and row.keys() == set(keys)
    )


def _ordered(row, keys):
    return (
        type(row) is dict
        and all(type(k) is str for k in row)
        and tuple(row) == tuple(keys)
    )


def _signal(s, samples, profile):
    require(
        _fields(s, _SIGNAL)
        and all(type(v) is int and v >= 0 for v in s.values())
        and s["samples"] == samples == s["frames"] * trace.FRAME
        and s["changed_frames"] <= s["boosted_frames"] <= s["frames"]
        and s["changed_frames"]
        <= s["changed_samples"]
        <= s["changed_frames"] * trace.FRAME
        and (profile != "plain" or s["boosted_frames"] == 0)
        and (profile != "global" or s["boosted_frames"] in (0, s["frames"])),
        "ag350v_signal",
    )
    for side in ("before", "after"):
        peak, rails, sat = (
            s[name + "_" + side] for name in ("peak", "rails", "saturated")
        )
        require(
            sat <= rails <= samples
            and peak <= 32768
            and bool(rails) == (peak >= 32441)
            and (not sat or peak >= 32767)
            and (peak < 32768 or sat),
            "ag350v_range",
        )
    require(
        s["peak_before"] <= s["peak_after"]
        and (s["peak_before"] or not s["changed_samples"])
        and (s["changed_samples"] or s["peak_before"] == s["peak_after"])
        and all(
            0 <= s[k + "_after"] - s[k + "_before"] <= s["changed_samples"]
            for k in ("rails", "saturated")
        ),
        "ag350v_balance",
    )


def _event(e, case, frames):
    # The caller has already checked the native trace against the wave.
    # Recheck identifiers, shape and the accounting used by this reducer.
    require(
        _fields(e, trace.native.EVENT)
        and type(e["id"]) is str
        and e["id"] == case["id"]
        and type(e["sha256"]) is str
        and _SHA.fullmatch(e["sha256"])
        and type(e["frames"]) is int
        and e["frames"] == frames
        and type(e["trace"]) is list
        and len(e["trace"]) == frames
        and e["threshold"] == THRESHOLD
        and all(timing(e[k]) and e[k] <= 1 for k in ("peak", "secondary"))
        and all(
            type(e[k]) is int and 0 <= e[k] <= frames for k in trace.native.COUNTERS
        )
        and type(e["clips"]) is list
        and len(e["clips"]) <= e["selected"] <= len(e["clips"]) + e["dropped"]
        and e["selected"] + e["incomplete"] + e["no_speech"] <= e["detected"],
        "ag350v_event",
    )
    for c in e["clips"]:
        require(
            _fields(c, trace.native.CLIP)
            and type(c["start"]) is type(c["end"]) is type(c["kind"]) is int
            and c["kind"] in (1, 5)
            and 0 <= c["start"] < c["end"] <= case["samples"]
            and c["start"] % trace.FRAME == 0
            and type(c["leading_speech_cut"]) is bool
            and type(c["command_tail"]) is str
            and c["command_tail"] in trace.measure.TAIL_STATES,
            "ag350v_clip",
        )


def _observe(case, row, profile):
    require(
        _fields(row, ("stable", "signal", "event"))
        and type(row["stable"]) is str
        and _SHA.fullmatch(row["stable"]),
        "ag350v_row",
    )
    s, e = row["signal"], row["event"]
    _signal(s, case["samples"], profile)
    _event(e, case, s["frames"])
    indicators = native._indicators(case, e)
    clips = e["clips"]
    first = clips[0] if clips else None
    tail = trace._tail(first)
    cut = bool(first and first["leading_speech_cut"])
    return dict(
        **indicators,
        **{k: bool(e[k]) for k in trace.native.COUNTERS},
        crossing_without_detection=indicators["crossing"] and not e["detected"],
        detected_without_publication=bool(e["detected"] and not clips),
        published=bool(clips),
        multiple=len(clips) > 1,
        first_primary=bool(first and first["kind"] == 1),
        first_cut=cut,
        first_quiet=tail == "quiet",
        first_continued=tail == "continued",
        first_unknown=tail == "unknown",
        first_complete=indicators["first_full"] and not cut,
        boosted=bool(s["boosted_frames"]),
        changed=bool(s["changed_samples"]),
        rails=bool(s["rails_after"]),
        saturated=bool(s["saturated_after"]),
        **{k + "_count": e[k] for k in trace.native.COUNTERS},
        publications=len(clips),
        repeats=max(0, len(clips) - 1),
        first_start_samples=first["start"] if first else 0,
        first_end_samples=first["end"] if first else 0,
        **{k: s[k] for k in _SIGNAL},
    )


def _group_indices(cases):
    yield "all", list(range(len(cases)))
    for field, values in (
        ("split", fj.SPLITS),
        ("profile", trace.synthetic.PROFILES),
    ):
        for value in values:
            group = [i for i, c in enumerate(cases) if c[field] == value]
            yield value, group
            for name, request in (("requests", True), ("controls", False)):
                yield (
                    value + "_" + name,
                    [i for i in group if cases[i]["request"] is request],
                )
    yield "requests", [i for i, c in enumerate(cases) if c["request"]]
    for name in ("control", "reference", "variant"):
        yield name + "s", [i for i, c in enumerate(cases) if c["cohort"] == name]
    for name in get_args(fj.Control):
        yield (
            "control_" + name,
            [i for i, c in enumerate(cases) if c["control"] == name],
        )
    off = [i for i, c in enumerate(cases) if c["goal"] == "f02"]
    yield "f02", off
    for name, cohort in (("literal", "reference"), ("variants", "variant")):
        yield "f02_" + name, [i for i in off if cases[i]["cohort"] == cohort]


def _columns(cases, runs):
    names = tuple(cases)
    require(_ordered(runs, ORDERS), "ag350v_orders")
    result = {}
    for order, levels in runs.items():
        require(_ordered(levels, LEVELS), "ag350v_levels")
        for level, profiles in levels.items():
            require(_ordered(profiles, PROFILES), "ag350v_profiles")
            for profile, table in profiles.items():
                require(_ordered(table, names), "ag350v_order")
                result[order, level, profile] = [
                    _observe(cases[k], row, profile) for k, row in table.items()
                ]
    drift = {}
    for level in LEVELS:
        for profile in PROFILES:
            flags = []
            for i, k in enumerate(names):
                left, right = (runs[o][level][profile][k] for o in ORDERS)
                signal = left["signal"]
                plain = runs["forward"][level]["plain"][k]["signal"]
                require(
                    signal == right["signal"]
                    and left["event"]["sha256"] == right["event"]["sha256"]
                    and all(
                        signal[f] == plain[f]
                        for f in ("rails_before", "saturated_before", "peak_before")
                    ),
                    "ag350v_wave",
                )
                if level == "weak" and profile == "plain":
                    peak = runs["forward"]["native"]["plain"][k]["signal"][
                        "peak_before"
                    ]
                    require(signal["peak_before"] == round(peak / 8), "ag350v_weak")
                changed = left["stable"] != right["stable"]
                require(
                    changed
                    or result["forward", level, profile][i]
                    == result["reverse", level, profile][i],
                    "ag350v_stable",
                )
                flags.append(changed)
            drift[level, profile] = flags
    return result, drift


def _summary(columns, order, level, indices):
    totals, pairs = {}, {}
    baseline = columns[order, level, "plain"]
    flags = [k for k, v in baseline[0].items() if type(v) is bool]
    for profile in PROFILES:
        rows = columns[order, level, profile]
        totals[profile] = {
            k: max((rows[i][k] for i in indices), default=0)
            if k in ("peak_before", "peak_after")
            else sum(rows[i][k] for i in indices)
            for k in rows[0]
        }
        if profile != "plain":
            delta = [
                dict(flags={k: (baseline[i][k], rows[i][k]) for k in flags})
                for i in indices
            ]
            pairs[profile] = {k: trace._paired(delta, k) for k in flags}
    return dict(totals=totals, pairs=pairs)


def _veto(cases, columns, drift, profile):
    counts = Counter()
    gains, net = set(), Counter()
    for level in LEVELS:
        for i, c in enumerate(cases):
            observed = set()
            if drift[level, "plain"][i] or drift[level, profile][i]:
                observed.add("drift")
            gained = True
            for order in ORDERS:
                a = columns[order, level, "plain"][i]
                b = columns[order, level, profile][i]
                if c["request"]:
                    for field in (
                        "published",
                        "first_complete",
                        "first_complete_quiet",
                    ):
                        if a[field] and not b[field]:
                            observed.add("lost_" + field)
                elif b["publications"] > a["publications"]:
                    observed.add("added_control")
                if b["repeats"] > a["repeats"]:
                    observed.add("added_multiple")
                for key in ("rails", "saturated"):
                    if b[key + "_after"] > a[key + "_after"]:
                        observed.add("added_" + key)
                if c["request"] and level == "weak":
                    change = b["first_complete_quiet"] - a["first_complete_quiet"]
                    net[c["split"], order] += change
                    gained &= change > 0
            if c["request"] and level == "weak" and gained:
                gains.add(c["split"])
            counts.update(level + "_" + name for name in sorted(observed))
    for split in ("tune", "holdout"):
        if split not in gains or any(net[split, o] <= 0 for o in ORDERS):
            counts["weak_" + split + "_no_gain"] = 1
    return dict(counts)


def report(cases, runs):
    """Reduce one complete, ordered BA1/FJ1 matrix. Do not pool the candidates."""
    try:
        rows = transfer_score._cases(cases)
        columns, drift = _columns(cases, runs)
        groups = {}
        for name, indices in _group_indices(rows):
            levels = {}
            for level in LEVELS:
                panel = {
                    order: _summary(columns, order, level, indices) for order in ORDERS
                }
                panel["drift"] = {
                    p: sum(drift[level, p][i] for i in indices) for p in PROFILES
                }
                levels[level] = panel
            groups[name] = dict(n=len(indices), levels=levels)
        return dict(
            groups=groups,
            veto={p: _veto(rows, columns, drift, p) for p in PROFILES[1:]},
        )
    except native._BAD_INPUT:
        pass
    raise Invalid("ag350v_input")
