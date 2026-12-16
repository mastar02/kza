"""FA1-S. Paired, aggregate lexical contrasts on a verified synthetic SC1 bank."""

from __future__ import annotations

import math
import struct
from collections import Counter

import measure
import rate_views as rate
import sherpa_score as sm
import solo_island_score as si
import solo_literal_score as literal
import word_context_score as word
from experiment import Invalid, require

CELLS = tuple(f"{n:03b}" for n in range(8))
BITS = (4, 2, 1)
EDGES = tuple((i, i + b) for b in BITS for i in range(8) if not i & b)
FIELDS = {"text", "compression_ratio", "avg_logprob", "no_speech_prob"}
# Rust char::is_whitespace (Unicode White_Space) plus the archive's explicit BOM.
SPACE = (
    "\t\n\v\f\r \u0085\u00a0\u1680\u2000\u2001\u2002\u2003\u2004"
    "\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
)
FILTERS = ("readable", "in_range", "oversize", "quality", "empty", "accepted")
BASE = ("word_errors", "no_words", "exact_text", "initial_nexa")
SWITCH = (
    "same_direction",
    "named_direction",
    "name_without_hit",
    "opposite",
    "named_opposite",
    "any_named_opposite",
)
CONTROL = ("exposed", "any_initial_nexa", "any_exposed", "later_exposure_only")
NEGATION = ("negation_lost", "negation_dropped")
OFF = ("off_here", "off_escritorio", "room_off")
CONTROLS = ("controls", "quote", "negated", "unaddressed", "without_name")


def _f32(n):
    require(type(n) is float and math.isfinite(n), "fa1_number")
    value = struct.unpack("<f", struct.pack("<f", n))[0]
    require(math.isfinite(value), "fa1_f32")
    return value


BOUNDS = {
    "no_speech_prob": (0.0, _f32(0.7)),
    "avg_logprob": (_f32(-1.1), 0.0),
    "compression_ratio": (_f32(0.1), _f32(2.4)),
}


def _fields(row, fields):
    return (
        type(row) is dict and all(type(k) is str for k in row) and row.keys() == fields
    )


def _filter(row):
    require(_fields(row, FIELDS) and type(row["text"]) is str, "fa1_reading")
    # Validate all three even if an earlier value would suffice for rejection.
    scores = {k: _f32(row[k]) for k in BOUNDS}
    in_range = all(lo <= scores[k] <= hi for k, (lo, hi) in BOUNDS.items())
    text = row["text"]
    oversize = len(text.encode("utf-8")) > 4096
    readable = not oversize and bool(text.strip(SPACE))
    return dict(
        readable=readable,
        in_range=in_range,
        oversize=oversize,
        quality=oversize or (readable and not in_range),
        empty=not oversize and not readable,
        accepted=readable and in_range,
    )


def _lexical(case, ref, hyp):
    flags = sm._flags(case, ref, hyp)
    named = word.initial(hyp)
    hit = flags.get("named_direction", False)
    return dict(
        word_errors=measure.edits(ref, hyp),
        no_words=not hyp,
        exact_text=hyp == ref,
        initial_nexa=named,
        same_direction=flags.get("same_direction", False),
        named_direction=hit,
        name_without_hit=named and not hit,
        opposite=flags.get("opposite", False),
        named_opposite=named and flags.get("opposite", False) and not rate.markers(hyp),
        exposed=flags.get("exposed", False),
        **{k: bool(hyp) and flags.get(k, False) for k in NEGATION},
    )


def _readings(cases, observations):
    require(
        type(observations) is dict
        and all(type(k) is str for k in observations)
        and list(observations) == list(cases),
        "fa1_order",
    )
    min_frames = si.stream.MIN_VOICE + si.stream.SETTLE
    result = {}
    for key, case in cases.items():
        cuts = observations[key]
        require(
            type(cuts) is list and len(cuts) * min_frames * si.FRAME <= case["samples"],
            "fa1_cuts",
        )
        ref = tuple(measure.words(case["text"]))
        blank = _lexical(case, ref, ())
        result[key] = []
        for cut in cuts:
            require(_fields(cut, set(CELLS)), "fa1_factorial")
            slots = []
            for code in CELLS:
                row = cut[code]
                status = _filter(row)
                raw = _lexical(case, ref, tuple(measure.words(row["text"])))
                slots.append((status, raw, raw if status["accepted"] else blank))
            result[key].append(slots)
    return result


def _groups(cases):
    requests, _, controls = si._groups(cases)
    refs = {k: literal._reference(cases[k]) for k in requests}
    return {
        "all": list(cases),
        "requests": requests,
        "switches": [k for k, (intent, _) in refs.items() if intent in sm.SWITCHES],
        "off_here": [k for k, pair in refs.items() if pair == ("off", "here")],
        "off_escritorio": [
            k for k, pair in refs.items() if pair == ("off", "escritorio")
        ],
        "room_off": [k for k, (intent, _) in refs.items() if intent == "room_off"],
        "controls": controls["all"],
        **{name: controls[name] for name in CONTROLS[1:]},
    }


def _coverage(keys, cases, readings):
    counts = [len(readings[k]) for k in keys]
    words = [len(measure.words(cases[k]["text"])) for k in keys]
    return dict(
        waves=len(keys),
        with_cut=len(keys) - counts.count(0),
        no_cut=counts.count(0),
        cuts=sum(counts),
        multiple=sum(n > 1 for n in counts),
        ref_words=sum(words),
        with_cut_words=sum(w for n, w in zip(counts, words, strict=True) if n),
    )


def _interactions(y):
    # Mixed finite differences for each pair with the third bit off and on.
    pairs = [
        y[a + b + k] - y[a + k] - y[b + k] + y[k]
        for a, b, c in ((4, 2, 1), (4, 1, 2), (2, 1, 4))
        for k in (0, c)
    ]
    return [*pairs, pairs[1] - pairs[0]]


def _effect(rows, metric):
    # Preserve the complete paired outcome within each wave or individual cut.
    patterns = Counter(tuple(int(s[metric]) for s in row) for row in rows)
    totals = [sum(n * x[i] for x, n in patterns.items()) for i in range(8)]
    edges = [[0, 0] for _ in EDGES]
    up = down = 0
    reversals = [0, 0, 0]
    for x, n in patterns.items():
        up += n * (x[7] > x[0])
        down += n * (x[7] < x[0])
        signs = [x[j] - x[i] for i, j in EDGES]
        for counts, delta in zip(edges, signs, strict=True):
            counts[0] += n * (delta > 0)
            counts[1] += n * (delta < 0)
        for axis in range(3):
            part = signs[4 * axis : 4 * axis + 4]
            reversals[axis] += n * (min(part) < 0 < max(part))
    deltas = [totals[j] - totals[i] for i, j in EDGES]
    axes = [deltas[i : i + 4] for i in (0, 4, 8)]
    direct = (
        dict(more=up, fewer=down)
        if metric == "word_errors"
        else dict(gained=up, lost=down)
    )
    return dict(
        counts=totals,
        direct=dict(**direct, delta=totals[7] - totals[0]),
        edges=edges,
        marginal=[sum(axis) / 4 for axis in axes],
        shapley_x6=[sum(axis) + axis[0] + axis[3] for axis in axes],
        interactions=_interactions(totals),
        reversals=reversals,
    )


def _projections(cuts, view):
    # Never search later cuts for a better first answer.
    projected = []
    for column in zip(*cuts, strict=True):
        row = dict(column[0][view])
        for k in ("initial_nexa", "exposed", "named_opposite", *NEGATION):
            row["any_" + k] = any(item[view][k] for item in column)
        row["later_exposure_only"] = row["any_exposed"] and not row["exposed"]
        projected.append(row)
    return projected


def _wer(errors, coverage):
    observed = coverage["with_cut_words"]
    total = coverage["ref_words"]
    all_errors = [n + total - observed for n in errors]

    def ratios(counts, words):
        return [round(100 * n / words, 6) if words else None for n in counts]

    return dict(
        with_cut_pct=ratios(errors, observed),
        all_errors=all_errors,
        all_pct=ratios(all_errors, total),
    )


def _cohort(group, keys, waves, readings, view, coverage):
    rows = [waves[k] for k in keys if waves[k]]
    switch = group in ("switches", *OFF)
    fields = list(BASE)
    if switch:
        fields.extend(SWITCH)
    if group in CONTROLS:
        fields.extend(CONTROL)
    if group == "negated":
        fields.extend(NEGATION)
        fields.extend("any_" + k for k in NEGATION)
    report = {k: _effect(rows, k) for k in fields}
    report["wer"] = _wer(report["word_errors"]["counts"], coverage)
    if switch:
        # Partition newly initial names by the actual 111 outcome. A new
        # wrong verb with a name that was already present belongs elsewhere.
        new = [r[7] for r in rows if not r[0]["initial_nexa"] and r[7]["initial_nexa"]]
        report["new_name_direct"] = {
            k: sum(r[k] for r in new)
            for k in ("named_direction", "name_without_hit", "named_opposite")
        }
    if group in CONTROLS:
        cuts = [[slot[view] for slot in cut] for k in keys for cut in readings[k]]
        report["by_cut"] = {
            field: _effect(cuts, field) for field in ("initial_nexa", "exposed")
        }
    return report


def _summarize(cases, observations):
    split = si._manifest(cases)
    require(
        all(
            type(k) is str and c.get("room", "escritorio") == "escritorio"
            for k, c in cases.items()
        ),
        "fa1_manifest",
    )
    readings = _readings(cases, observations)
    groups = _groups(cases)
    coverage = {g: _coverage(keys, cases, readings) for g, keys in groups.items()}
    first, clips = [], []
    for cuts in readings.values():
        for index, cut in enumerate(cuts):
            statuses = [v[0] for v in cut]
            if not index:
                first.append(statuses)
            clips.append(statuses)
    report = dict(
        schema="fa1-s-v1",
        split=split,
        order=dict(
            cells=list(CELLS),
            axes=["p", "v", "h"],
            edges=[[CELLS[i], CELLS[j]] for i, j in EDGES],
            interactions=["pv0", "pv1", "ph0", "ph1", "vh0", "vh1", "pvh"],
        ),
        coverage=coverage,
        filters={
            scope: {f: _effect(rows, f) for f in FILTERS}
            for scope, rows in (("first", first), ("clips", clips))
        },
    )
    for view, name in enumerate(("raw", "filtered"), 1):
        waves = {k: _projections(cuts, view) for k, cuts in readings.items()}
        report[name] = {
            g: _cohort(g, keys, waves, readings, view, coverage[g])
            for g, keys in groups.items()
        }
    return report


def summarize(cases, observations):
    """Score one full synthetic bank without returning text, IDs or input errors."""
    try:
        return _summarize(cases, observations)
    except Invalid as exc:
        raise ValueError(str(exc)) from None
    except (KeyError, AttributeError, IndexError, TypeError, ValueError, OverflowError):
        raise ValueError("malformed_factor_grid") from None
