"""HX876. Paired first alerts on synthetic BA15, without a capture tail.

The caller authenticates the waves, P12 crossings, Silero clocks, temporal
margins, calibration and acquisition order. An alert on a control is exposure,
even in silence. Neither an alert nor a publication establishes permission.
"""

import math
import re

import addressed_effects as ba15
from experiment import Invalid, require
import ssl_window

_ARMS = ("p12", "temporal", "union")
_FLAGS = ("published", "no_vad", "short_window", "window", "tied_cut", "too_late")


def _sha(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _wave(case, fact, row, cut, seen):
    require(
        type(fact) is dict
        and fact.keys() == {"pcm", "p12", "published"}
        and type(fact["published"]) is bool
        and type(row) is dict
        and row.keys() == {"pcm", "vad", "tick", "features", "score"},
        "hx876_fields",
    )
    pin = fact["pcm"]
    require(
        _sha(pin) and type(row["pcm"]) is str and pin == row["pcm"] and pin not in seen,
        "hx876_pcm",
    )
    seen.add(pin)
    frames, partial = divmod(case["samples"], ssl_window.FRAME)
    require(not partial and 0 < frames <= ssl_window.front.MAX_FRAMES, "hx876_frames")
    p12, vad, tick = fact["p12"], row["vad"], row["tick"]
    require(
        (p12 is None or type(p12) is int and 12 <= p12 <= frames)
        and (vad is None or type(vad) is int and 0 <= vad < frames),
        "hx876_clock",
    )
    close = vad + 1 + ssl_window.AFTER if vad is not None else None
    expected = close if close is not None and close <= frames else None
    require(type(tick) is type(expected) and tick == expected, "hx876_clock")
    score = row["score"]
    if tick is None:
        require(score is row["features"] is None, "hx876_absent")
    else:
        require(
            type(score) is float and math.isfinite(score) and _sha(row["features"]),
            "hx876_margin",
        )
    fired = tick is not None and score > cut
    temporal = tick + 1 if fired and tick < frames else None
    return dict(
        published=fact["published"],
        no_vad=vad is None,
        short_window=vad is not None and tick is None,
        window=tick is not None,
        tied_cut=score == cut,
        too_late=fired and tick == frames,
        p12=p12,
        temporal=temporal,
        union=min((t for t in (p12, temporal) if t is not None), default=None),
    )


def _alerts(cases, rows, arm):
    times = {
        k: r[arm] * ssl_window.FRAME for k, r in rows.items() if r[arm] is not None
    }
    premature = {k for k, t in times.items() if t <= cases[k]["onset"]}
    late = {k for k, t in times.items() if t > cases[k]["end"]}
    return dict(
        any=set(times),
        premature=premature,
        timely=times.keys() - premature - late,
        late=late,
    )


def _masks(cases, rows):
    masks = {arm: _alerts(cases, rows, arm) for arm in _ARMS}
    base = masks["p12"]
    for arm, current in masks.items():
        both = base["any"] & current["any"]
        current.update(
            any_added=current["any"] - base["any"],
            any_lost=base["any"] - current["any"],
            timely_gained=current["timely"] - base["timely"],
            timely_lost=base["timely"] - current["timely"],
            earlier={k for k in both if rows[k][arm] < rows[k]["p12"]},
            later={k for k in both if rows[k][arm] > rows[k]["p12"]},
            tied={k for k in both if rows[k][arm] == rows[k]["p12"]},
        )
    return masks


def _groups(cases):
    try:
        labels = ba15._groups(cases)
    except (KeyError, TypeError, AttributeError, ValueError):
        raise Invalid("hx876_cases") from None
    return dict(
        all=set(cases),
        request=labels["requests"],
        off=labels["local_off"],
        f02=labels["off_literal"],
        controls=labels["controls"],
        **{
            tag: {k for k in labels["controls"] if cases[k]["category"] == tag}
            for tag in ba15.CATEGORIES[1:]
        },
    )


def _veto(groups, arm):
    requests, literal, controls = (
        groups[g][arm] for g in ("request", "f02", "controls")
    )
    checks = dict(
        no_request_gain=requests["timely_gained"] <= requests["timely_lost"],
        no_f02_gain=literal["timely_gained"] <= literal["timely_lost"],
        lost_timely_request=requests["timely_lost"],
        added_control=controls["any_added"],
        advanced_control=controls["earlier"],
        # A margin on the final frame has no observed emission. Preserve
        # the exposure separately instead of treating this as a safe miss.
        unobserved_control_close=groups["controls"]["too_late"],
    )
    if arm == "temporal":
        for tag in ("quoted", "confusable", "omitted"):
            checks["temporal_" + tag] = groups[tag][arm]["any"]
    return [reason for reason, blocked in checks.items() if blocked]


def report(cases, facts, trace, cut):
    """Return overlapping groups, the same panels by profile and voice, and vetoes.

    Each panel repeats inside unpublished for waves without an ordinary clip.
    Earlier, later and tied compare only paired alerts against P12. Too late
    counts above-cut windows whose extra computation frame exceeds the wave.
    External KS840, HX856 and measured latency vetoes remain with the caller.
    """
    require(type(cut) is float and math.isfinite(cut) and cut >= 0, "hx876_cut")
    require(
        all(
            type(d) is dict and all(type(k) is str for k in d)
            for d in (cases, facts, trace)
        )
        and cases.keys() == facts.keys() == trace.keys(),
        "hx876_inventory",
    )
    groups = _groups(cases)
    seen = set()
    rows = {k: _wave(c, facts[k], trace[k], cut, seen) for k, c in cases.items()}
    flags = {flag: {k for k, row in rows.items() if row[flag]} for flag in _FLAGS}
    masks = _masks(cases, rows)

    def counts(keys):
        def totals(fields):
            return {name: len(marked & keys) for name, marked in fields.items()}

        return dict(
            n=len(keys), **totals(flags), **{a: totals(masks[a]) for a in _ARMS}
        )

    def panels(scope):
        result = {}
        for label, members in groups.items():
            keys = members & scope
            result[label] = dict(
                counts(keys), unpublished=counts(keys - flags["published"])
            )
        return result

    def split(field, levels):
        return {
            str(level): panels({k for k, c in cases.items() if c[field] == level})
            for level in levels
        }

    total = panels(set(cases))
    return dict(
        groups=total,
        by_profile=split("profile", ba15.PROFILES),
        by_voice=split("voice_index", range(4)),
        veto={arm: _veto(total, arm) for arm in ("temporal", "union")},
    )
