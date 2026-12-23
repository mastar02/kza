"""KS845. Paired synthetic KS824 and KS840 diagnostics after KS828 validation.

Only a first alert in the union with P12 is timed. A control inside the
window still represents exposure, never successful recognition or admission.
"""

import math
import re

import adapt_grid
from experiment import Invalid, require
import segmental_grid as grid
import ssl_traces
import ssl_window
import template_prefix_run as banks


def _hash(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _bounds(name, key, case, pcm):
    frame = adapt_grid.FRAME
    onset, end = case["onset"], case["end"]
    require(type(onset) is type(end) is int and 0 <= onset < end, "ks845_marks")
    if name == "ba1":
        # BA1's manifest hashes the RIFF file, not the raw PCM.
        require(case["id"] == key, "ks845_identity")
        n = case["samples"]
    else:
        require(case["pcm_sha256"] == pcm, "ks845_identity")
        if name == "hf2":
            # The HF2 projection omits mix_end and samples. Only KS828 has
            # the exact upper bound. Each mix keeps at least this much tail.
            least = (end + frame - 1) // frame + grid.hf2.fw.TAIL
            return least, ssl_window.front.MAX_FRAMES
        require(case["key"] == key, "ks845_identity")
        n = grid.wn4.held.acoustic.SAMPLES
    require(type(n) is int and end <= n and n % frame == 0, "ks845_marks")
    return n // frame, n // frame


def _pair(name, key, case, a, b, seen):
    require(
        type(a) is type(b) is dict and a.keys() == b.keys() == ssl_traces._FIELDS,
        "ks845_fields",
    )
    require(
        all(
            type(a[k]) is type(b[k]) and a[k] == b[k]
            for k in ("pcm", "p12", "vad", "tick")
        )
        and _hash(a["pcm"])
        and a["pcm"] not in seen,
        "ks845_identity",
    )
    seen.add(a["pcm"])
    least, most = _bounds(name, key, case, a["pcm"])
    p12, vad, tick = a["p12"], a["vad"], a["tick"]
    require(
        least <= most
        and (p12 is None or type(p12) is int and 12 <= p12 <= most)
        and (vad is None or type(vad) is int and 0 <= vad < most),
        "ks845_clock",
    )
    if tick is None:
        require(vad is None or vad + 13 > max(least, p12 or 0), "ks845_short")
        require(all(r["features"] is r["score"] is None for r in (a, b)), "ks845_mask")
    else:
        require(
            type(tick) is int and vad is not None and tick == vad + 13 <= most,
            "ks845_clock",
        )
        # KS840 pins the full sequence. Its producer separately compares
        # the six projected means to the KS824 feature digest.
        require(
            all(
                type(r["score"]) is float
                and math.isfinite(r["score"])
                and _hash(r["features"])
                for r in (a, b)
            ),
            "ks845_mask",
        )


def _states(cases, rows, cut):
    first = {}
    for k, r in rows.items():
        tick = r["tick"] if r["score"] is not None and r["score"] > cut else None
        first[k] = grid._first(r["p12"], tick)
    states = adapt_grid._states(cases, "union", cases, first)
    return states["timely"], {k: first[k]["union"] for k in states["any"]}


def _bank(name, cases, baseline, candidate, baseline_cut, cut, seen):
    require(
        type(cases) is type(baseline) is type(candidate) is dict
        and len(cases) == banks._SIZES[name]
        and cases.keys() == baseline.keys() == candidate.keys()
        and all(type(k) is str and k for k in cases),
        "ks845_inventory",
    )
    for k, case in cases.items():
        _pair(name, k, case, baseline[k], candidate[k], seen)
    groups = banks.scopes._groups(name, cases)
    if name == "ba1":
        groups["f02"] = {k for k in groups["requests"] if cases[k]["goal"] == "f02"}
    old, old_ticks = _states(cases, baseline, baseline_cut)
    new, new_ticks = _states(cases, candidate, cut)
    result = {}
    for label, keys in groups.items():
        controls = keys & groups["controls"]
        common = controls & old_ticks.keys() & new_ticks.keys()
        timely = grid.adapt_score._matrix((k in old, k in new) for k in keys)
        any_time = grid.adapt_score._matrix(
            (k in old_ticks, k in new_ticks) for k in controls
        )
        result[label] = dict(
            n=len(keys),
            **timely,
            control_n=len(controls),
            **{f"control_{k}": v for k, v in any_time.items()},
            control_advanced=sum(new_ticks[k] < old_ticks[k] for k in common),
            control_delayed=sum(new_ticks[k] > old_ticks[k] for k in common),
        )
    return result


def compare(cases, baseline, candidate, baseline_cut, cut):
    """Return bank → group matrices for strict cuts, paired by wave key.

    both/lost/gained/neither compare in-window unions. The control_* matrix
    compares any exposure, including premature or late alerts. Advanced and
    delayed count only controls exposed in both. No policy decision is made.
    The caller authenticates both full traces and their traversal stamps.
    """
    require(
        all(
            type(v) is float and math.isfinite(v) and v >= 0.0
            for v in (baseline_cut, cut)
        ),
        "ks845_cut",
    )
    require(
        all(
            type(d) is dict and d.keys() == set(ssl_traces._BANKS)
            for d in (cases, baseline, candidate)
        ),
        "ks845_banks",
    )
    seen = set()
    try:
        return {
            name: _bank(
                name,
                cases[name],
                baseline[name],
                candidate[name],
                baseline_cut,
                cut,
                seen,
            )
            for name in ssl_traces._BANKS
        }
    except (KeyError, TypeError, ValueError, AttributeError):
        raise Invalid("ks845_input") from None
