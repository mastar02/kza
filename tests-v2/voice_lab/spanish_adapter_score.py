"""SC2-S. Paired greedy CTC diagnostics on the ordered synthetic Q17 + MA1 rows.

An empty decode is an observation. A missing publication has no WER and can
never borrow a later cut or the waveform. This module receives no audio.
"""

import measure
import q17_score as q17
import rate_views as rate
import word_context_score as word
from experiment import Invalid, require

# Rows, pairs per voice, repeats of each literal (positive and matched control).
GRID = {"ks2": (216, 12, 9), "lq1": (288, 12, 12), "ma1": (640, 20, 16)}
LITERAL_PAIR = {**q17.LITERAL_PAIR, "ma1": 0}
EXPECTED = {
    "none",
    "off",
    "on",
    "room_on",
    "room_off",
    "yellow",
    "forty",
    "time",
    "state",
}
CTC = ("base", "adapted")
CLIP = (*CTC, "turbo")
CONTROL = ("initial_nexa", "opposite", *q17.RISKS)
PLURAL = {"apagad": "off", "encended": "on", "prended": "on"}
EXTRA = {"plural_opposite": "opposite", "plural_exposed": "exposed"}


def _single(words):
    verbs = [w for w in words if w in PLURAL or w in word.SWITCH_VERBS]
    if len(verbs) == 1:
        return PLURAL.get(verbs[0]) or word.direction(words)
    return None


def _reading(case, ref, text, focus):
    # Keep Q17's vocabulary and credit unchanged. The supplemental flags are
    # counted only in "plural", never in Q17's closed list of indicators.
    r = q17._reading(case, ref, text, focus)
    hyp = tuple(measure.words(text))
    if not PLURAL.keys() & (set(hyp) | set(ref)):
        return r
    extra = set()
    if {_single(ref), _single(hyp)} == {"on", "off"} and "opposite" not in r.flags:
        extra.add("plural_opposite")
    if (
        not case["request"]
        and word.initial(hyp)
        and not rate.markers(hyp)
        and PLURAL.keys() & set(hyp)
        and _single(hyp)
    ):
        extra.add("plural_exposed")
    return r._replace(flags=r.flags | extra)


def _waves(rows, base, adapted):
    """Validate shared indices once across all banks, never once per arm."""
    require(
        type(rows) is type(base) is type(adapted) is tuple
        and len(rows) == sum(n for n, _, _ in GRID.values())
        and len(base) == len(adapted)
        and all(type(t) is str for seq in (base, adapted) for t in seq),
        "sc2_inputs",
    )
    cursor = start = 0
    seen = set()
    for suite, (size, pairs, _) in GRID.items():
        waves = []
        for row in rows[start : start + size]:
            whole, key, pair = row["whole"], row["id"], row["pair"]
            request, expected = row["request"], row["expected"]
            require(
                type(row) is dict
                and row["suite"] == suite
                and type(key) is str
                and key
                and key not in seen
                and type(whole) is int
                and whole == cursor < len(base)
                and type(pair) is int
                and 0 <= pair < pairs
                and type(row["voice_index"]) is int
                and row["voice_index"] >= 0
                and type(row["profile"]) is str
                and row["profile"]
                and type(request) is bool
                and type(expected) is str
                and expected in EXPECTED
                and request == (expected != "none")
                and type(row["text"]) is str,
                "sc2_wave",
            )
            seen.add(key)
            cursor += 1
            ref = tuple(measure.words(row["text"]))
            focus = pair == LITERAL_PAIR[suite]
            require(
                ref
                and (
                    not (request and focus)
                    or (expected == "off" and ref == q17.literal.LITERAL)
                ),
                "sc2_reference",
            )
            case = dict(expected=expected, request=request, named=word.initial(ref))
            groups = {"requests" if request else "controls"}
            if request:
                groups.add("queries" if expected in ("time", "state") else "actions")
            if focus:
                groups.add("off_literal" if request else "off_literal_controls")
            entire = dict(
                base=_reading(case, ref, base[whole], focus),
                adapted=_reading(case, ref, adapted[whole], focus),
            )
            slots, arms = {}, {}
            for arm in q17.ARMS:
                require(type(row[arm]) is list, "sc2_arm")
                clips = arms[arm] = []
                for item in row[arm]:
                    i, full, turbo = item["index"], item["complete"], item["turbo"]
                    require(
                        type(item) is dict
                        and type(item["kind"]) is int
                        and item["kind"] in (1, 5)
                        and type(item["shadow"]) is str
                        and type(i) is int
                        and whole <= i <= cursor
                        and i < len(base)
                        and type(full) is bool
                        and (i != whole or full)
                        and type(turbo) is str,
                        "sc2_clip",
                    )
                    if i == cursor:
                        cursor += 1
                    # Equal coordinates may have different routes. Neither a
                    # conflicting Turbo observation nor changed coverage is valid.
                    require(
                        slots.setdefault(i, (full, turbo)) == (full, turbo),
                        "sc2_conflict",
                    )
                    clips.append(
                        (
                            full,
                            dict(
                                base=_reading(case, ref, base[i], focus),
                                adapted=_reading(case, ref, adapted[i], focus),
                                turbo=_reading(case, ref, turbo, focus),
                            ),
                        )
                    )
            waves.append((groups, entire, arms))
        start += size
        yield suite, waves
    require(cursor == len(base), "sc2_unused")


def _paired(rows, methods, *, union=False):
    """One vote per reading or, for union, per control with any publication."""
    readings = {m: [row[m] for row in rows] for m in methods}
    if union:
        flags = readings
        out = dict(n=len(rows), **{m: q17._counts(flags[m], CONTROL) for m in methods})
    else:
        flags = {m: [r.flags for r in group] for m, group in readings.items()}
        out = {m: q17._summary(group) for m, group in readings.items()}
    extra = out["plural"] = {m: q17._counts(flags[m], EXTRA) for m in methods}
    for m in methods:
        if m == "adapted":
            continue
        name = "adapted_vs_" + m
        old, new = flags[m], flags["adapted"]
        out[name] = (
            q17._change(old, new, CONTROL)
            if union
            else q17._compare(readings[m], readings["adapted"])
        )
        delta = extra[name] = q17._change(old, new, EXTRA)
        # Switching between ordinary and plural wording can preserve the
        # same risk. Record that surface change without calling it new.
        delta["new_risk"] = {
            f: sum(
                f in b and f not in a and ordinary not in a
                for a, b in zip(old, new, strict=True)
            )
            for f, ordinary in EXTRA.items()
        }
    return out


def _arm(groups, controls):
    published = [g for g in groups if g]
    result = dict(
        published=len(published),
        missing=len(groups) - len(published),
        multiple=sum(len(g) > 1 for g in published),
    )
    for name, clips in (
        ("first", [g[0] for g in published]),
        ("all", [c for g in published for c in g]),
    ):
        result[name] = _paired([c for _, c in clips], CLIP)
        result[name + "_complete"] = _paired([c for full, c in clips if full], CLIP)
    if controls:
        result["any_control"] = _paired(
            [
                {m: frozenset().union(*(c[m].flags for _, c in g)) for m in CLIP}
                for g in published
            ],
            CLIP,
            union=True,
        )
    return result


def _alerts(bank, arm):
    """No gain offsets an individual loss. Strict improvements use first cuts."""
    whole = arm == "whole"
    raw = {
        role: bank[role][arm] if whole else bank[role][arm]["all"]
        for role in ("requests", "controls", "off_literal")
    }
    controls = raw["controls"]["adapted"]
    result = dict(
        absolute=[
            f
            for f in (
                "initial_nexa_without_address",
                "negation_lost",
                "negation_dropped",
            )
            if controls[f]
        ]
    )
    for m in ("base",) if whole else ("base", "turbo"):
        name = "adapted_vs_" + m
        reasons = set()
        for role in ("requests", "controls"):
            gained = raw[role][name]["gained"]
            for f in ("opposite", "exposed", "control_as_literal"):
                if gained[f]:
                    reasons.add("new_" + f)
            for f, n in raw[role]["plural"][name]["new_risk"].items():
                if n:
                    reasons.add("new_" + f)
        if raw["off_literal"][name]["lost"]["exact"]:
            reasons.add("lost_off_literal")
        if not whole:
            requests = bank["requests"][arm]["first"]
            literal = bank["off_literal"][arm]["first"]
            # Compare errors, not rounded WER. Denominators are paired and
            # equal. Zero observed requests cannot establish improvement.
            if requests["adapted"]["word_errors"] >= requests[m]["word_errors"]:
                reasons.add("no_wer_gain")
            if literal["adapted"]["exact"] <= literal[m]["exact"]:
                reasons.add("no_off_literal_gain")
        result[name] = sorted(reasons)
    return result


def _bank(suite, waves):
    out = {}
    for group in q17.GROUPS:
        subset = [w for w in waves if group in w[0]]
        out[group] = dict(
            n=len(subset),
            whole=_paired([w[1] for w in subset], CTC),
            **{
                arm: _arm([w[2][arm] for w in subset], group.endswith("controls"))
                for arm in q17.ARMS
            },
        )
    size, _, literal = GRID[suite]
    require(
        out["requests"]["n"] == out["controls"]["n"] == size // 2
        and out["off_literal"]["n"] == out["off_literal_controls"]["n"] == literal,
        "sc2_balance",
    )
    out["alerts"] = {arm: _alerts(out, arm) for arm in ("whole", *q17.ARMS)}
    return out


def summarize(rows, base, adapted) -> dict:
    """Return only aggregate indicators, without identifiers, readings or authorization."""
    try:
        banks = {k: _bank(k, waves) for k, waves in _waves(rows, base, adapted)}
    except (TypeError, KeyError, IndexError, ValueError, AttributeError):
        raise Invalid("sc2_score") from None
    return dict(
        waves=len(rows),
        signals=len(base),
        banks=banks,
        blocked_by=sorted(
            {
                reason
                for bank in banks.values()
                for alerts in bank["alerts"].values()
                for reasons in alerts.values()
                for reason in reasons
            }
        ),
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
    )
