"""WE2. Wave-paired diagnostic on the previously observed BA15 grid.

A crossing is the first frame closing above the relevant threshold. An
unshared crossing uses a frame where neither ordinary head crossed. It can
occur *after* an earlier shared crossing and is counted once per wave, not
as a second activation. A complement takes the earlier of the two first
crossings. No detection, usable audio or publication is inferred from it.
All three views use the same denominators, never pooled. Counts for the
two methods and their complements are relative to current. The paired
elastic_vs_diagonal and complements columns use diagonal as baseline.
Raw replacements may lose a crossing. For a complement, an earlier first
crossing can displace an ordinary first crossing out of the timing band.

The veto addresses only further diagnostic work as a *complement*. To
count a potential literal recovery, the current wave must lack both
detection and crossing, and the first candidate must be in the WE2
timing band. Elastic must gain such a wave without losing another vs
diagonal. The band is not an alignment to a phonetic or speech boundary.
"""

from collections import Counter
import math

import numpy as np

import addressed_effects as grid
import addressed_probe as probe
import bridge_proof_inputs as capture
from bridge_proof import native
from experiment import Invalid, require
from wake_elastic_fit import HI, LO
from wake_elastic_metric import DECIMALS, METHODS, WINDOW

BANK = native(0.55)
FRAME = capture.FRAME


def _first(mask, offset=1):
    hits = np.flatnonzero(mask)
    return (int(hits[0]) + offset) * FRAME if hits.size else 0


def _band(when, case):
    return bool(when) and LO <= when - case["onset"] <= HI


def _timing(when, case):
    elapsed = when - case["onset"]
    return dict(
        crossings=int(bool(when)),
        absent=int(not when),
        premature=int(bool(when) and elapsed <= 0),
        early=int(0 < elapsed < LO),
        in_band=int(_band(when, case)),
        late=int(elapsed > HI),
        after_speech=int(when > case["end"]),
    )


def _compare(old, new, case):
    both = bool(old and new)
    before, after = _band(old, case), _band(new, case)
    return dict(
        gained=int(not old and bool(new)),
        lost=int(bool(old) and not new),
        neither=int(not old and not new),
        earlier=int(both and new < old),
        same=int(both and new == old),
        later=int(both and new > old),
        gained_band=int(after and not before),
        lost_band=int(before and not after),
    )


def _current(case, event):
    # Compare after binary32 round-trip, exactly as for the BA15 peak checks.
    # Native wake_ms is a recorded cost, never a timestamp for the frame.
    primary, bank = np.array(
        [
            (native(p) >= event["threshold"], native(b) >= BANK)
            for p, b, _ in event["trace"]
        ]
    ).T
    ordinary = primary | bank
    first = _first(ordinary)
    p, b = _first(primary), _first(bank)
    counts = _timing(first, case)
    probe._geometry(case, event, counts)
    require(counts["ordinary_crossing_waves"] == counts["crossings"], "we2_trace")
    counts.update(
        primary=int(bool(p)),
        bank=int(bool(b)),
        primary_first=int(bool(p) and (not b or p < b)),
        bank_first=int(bool(b) and (not p or b < p)),
        both_first=int(bool(p) and p == b),
        published_waves=int(bool(event["clips"])),
        undetected_without_crossing=int(not event["detected"] and not first),
        undetected_with_crossing=int(not event["detected"] and bool(first)),
        detected_without_crossing=int(bool(event["detected"]) and not first),
    )
    return (
        dict(current=counts, primary=_timing(p, case), bank=_timing(b, case)),
        first,
        ordinary,
    )


def _wave(case, event, scores, cuts):
    require(type(scores) is dict and scores.keys() == set(METHODS), "we2_methods")
    rows, first, ordinary = _current(case, event)
    raw, combined = {}, {}
    for method in METHODS:
        margins = scores[method]
        require(
            type(margins) is np.ndarray
            and margins.dtype == np.float64
            and margins.shape == (event["frames"] - WINDOW + 1,)
            and margins.size > 0
            and np.isfinite(margins).all(),
            "we2_margins",
        )
        # Index zero is the end of frame 12, not the start of the wave.
        with np.errstate(over="ignore"):
            rounded = np.round(margins, DECIMALS)
        require(np.isfinite(rounded).all(), "we2_rounded")
        active = rounded > cuts[method]
        candidate = _first(active, WINDOW)
        extra = _first(active & ~ordinary[WINDOW - 1 :], WINDOW)
        union = min(first, candidate) if first and candidate else first or candidate
        raw[method], combined[method] = candidate, union
        rows[method] = _timing(candidate, case) | _compare(first, candidate, case)
        rows[method + "_unshared"] = _timing(extra, case) | dict(
            with_ordinary=int(bool(first and extra)),
            without_ordinary=int(bool(extra and not first)),
            after_shared_first=int(bool(extra) and candidate < extra),
        )
        rows["current_plus_" + method] = _timing(union, case) | _compare(
            first, union, case
        )
    rows["elastic_vs_diagonal"] = _compare(raw["diagonal"], raw["elastic"], case)
    rows["complements"] = _compare(combined["diagonal"], combined["elastic"], case)
    return rows


def _cell(keys, results):
    # Keep empty strata explicit. Every counter, including publication
    # geometry, is a wave count here: BA15 has at most one clip per wave.
    template = next(iter(results.values()))
    sums = {k: Counter(dict.fromkeys(row, 0)) for k, row in template.items()}
    for key in keys:
        for k, row in results[key].items():
            sums[k].update(row)
    return dict(n=len(keys), **{k: dict(v) for k, v in sums.items()})


def _groups(cases, labels, results):
    literal = labels["off_literal"]
    undetected = {k for k in literal if not results[k]["current"]["detected_waves"]}
    crossed = {k for k in undetected if results[k]["current"]["crossings"]}
    populations = dict(
        **labels,
        all=set(cases),
        other_requests=labels["requests"] - literal,
        off_literal_undetected_without_crossing=undetected - crossed,
        off_literal_undetected_with_crossing=crossed,
    )
    for goal in set(grid.LABELS) - {"room_off", "room_on", "off"}:
        populations[goal] = {k for k, c in cases.items() if c["expected"] == goal}
    for category in grid.CATEGORIES[1:]:
        populations[category] = {
            k for k, c in cases.items() if c["category"] == category
        }
    return {g: _cell(populations[g], results) for g in sorted(populations)}


def _vetoes(groups):
    """Gate only a possible complement experiment. Never approve a model."""
    missed = groups["off_literal_undetected_without_crossing"]
    vetoes = {}
    for method in METHODS:
        reasons = []
        pair = "current_plus_" + method
        controls = groups["controls"][pair]
        if not missed[method]["in_band"]:
            reasons.append("no_potential_literal_off")
        if controls["gained"]:
            reasons.append("new_control")
        if controls["earlier"]:
            reasons.append("earlier_control")
        if groups["all"][method]["premature"]:
            reasons.append("premature")
        if groups["requests"][pair]["lost_band"]:
            reasons.append("request_band_lost")
        if method == "elastic":
            paired = missed["elastic_vs_diagonal"]
            if not paired["gained_band"] or paired["lost_band"]:
                reasons.append("no_strict_elastic_gain")
        vetoes[method] = sorted(reasons)
    return vetoes


def summarize(cases, current, scores, cuts):
    """Inputs are bound by addressed_inputs.load and the frozen WE2 runner."""
    try:
        labels = grid._groups(cases)
        require(
            type(current) is dict
            and list(current) == list(cases)
            and all(e["id"] == k and len(e["clips"]) <= 1 for k, e in current.items())
            and type(scores) is dict
            and scores.keys() == cases.keys()
            and type(cuts) is dict
            and cuts.keys() == set(METHODS)
            and all(
                type(c) is float and math.isfinite(c) and c >= 0 for c in cuts.values()
            ),
            "we2_inventory",
        )
        capture.validate_events(current, cases)
        results = {k: _wave(c, current[k], scores[k], cuts) for k, c in cases.items()}
        groups = _groups(cases, labels, results)

        def strata(field, choices):
            views = {}
            for choice in choices:
                keys = {k for k, c in cases.items() if c[field] == choice}
                views[str(choice)] = {
                    g: _cell(keys & labels[g], results)
                    for g in ("requests", "off_literal", "controls")
                }
            return views

        return dict(
            schema="nexa-wake-elastic-transfer-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            waves=len(cases),
            cuts=dict(cuts),
            groups=groups,
            by_profile=strata("profile", grid.PROFILES),
            by_voice=strata("voice_index", range(4)),
            vetoes=_vetoes(groups),
        )
    except (TypeError, AttributeError, ValueError, KeyError, IndexError, OverflowError):
        raise Invalid("we2_transfer") from None
