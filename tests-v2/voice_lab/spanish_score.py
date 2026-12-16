"""SC1-S. First-cut utility, all-cut risks and parity on a single SI1 grid."""

from __future__ import annotations

import math
from collections import Counter

import measure
import rate_views as rate
import sherpa_score as sm
import solo_island_score as si
import word_context_score as word
from experiment import Invalid, require

TEXTS = ("turbo", "sherpa", "greedy")
FLOORS = {"": 0.01, "_0.001": 0.001, "_0.1": 0.1, "_0.5": 0.5}
METHODS = (*TEXTS, *(m + s for s in FLOORS for m in ("ctc", "ctc_turbo")))
GROUPS = (
    "all",
    "requests",
    "switches",
    "other_requests",
    "off_here",
    "off_escritorio",
    "room_off",
    "on_here",
    "on_escritorio",
    "room_on",
    "controls",
    "control_vocative",
    "control_negated",
    "control_quote",
    "control_unaddressed",
)
INDICATORS = (
    "initial_nexa",
    "proposal",
    "proposed_on",
    "proposed_off",
    "named_direction",
    "opposite",
    "exposed",
    "extra_action",
    "ambiguous_signal",
)
TEXT_ONLY = (
    "exact_request",
    "lexical_opposite",
    "multiple_verbs",
    "negation_lost",
    "negation_dropped",
)
PARITY = (
    "clips",
    "raw_different",
    "normalized_different",
    "name_disagreements",
    "direction_disagreements",
    "proposal_disagreements",
)


def _validate(item):
    require(
        type(item) is dict
        and item.keys() == {*TEXTS, "mass"}
        and all(type(item[k]) is str for k in TEXTS),
        "sc1_observation",
    )
    for k in TEXTS:
        item[k].encode("utf8", errors="strict")
    m = item["mass"]
    # The same containment tolerance as spanish_lattice.score, never applied
    # to the decision floor or a strict three-to-one comparison.
    require(
        type(m) is dict
        and m.keys() == {"name", "on", "off", "deny", "compete"}
        and all(
            type(p) in (float, int) and 0 <= p <= 1 and math.isfinite(p)
            for p in m.values()
        )
        and m["name"] + m["compete"] <= 1 + 1e-9
        and m["off"] + m["on"] + m["deny"] <= m["name"] + 1e-9,
        "sc1_mass",
    )


def _groups(case, ref):
    yield "all"
    label = case["expected"]
    if not case["request"]:
        for tag in sm._tags(case, ref):
            yield "controls" if tag == "all" else "control_" + tag
        return
    yield "requests"
    if label not in sm.SWITCHES:
        yield "other_requests"
        return
    yield "switches"
    if label.startswith("room_"):
        yield label
    else:
        yield label + ("_escritorio" if "escritorio" in ref else "_here")


def _prefix(m, floor):
    named = m["name"] >= floor and m["name"] > 3 * m["compete"]
    if named:
        for direction, other in (("on", "off"), ("off", "on")):
            if m[direction] >= floor and m[direction] > 3 * (m[other] + m["deny"]):
                return True, direction
    return named, "none"


def _features(hyp):
    named = word.initial(hyp)
    lexical = word.direction(hyp)
    signal = lexical if named and not rate.markers(hyp) else "none"
    return named, lexical, signal


def _proposal(signal):
    return signal if signal in ("on", "off") else None


def _flags(case, named, signal):
    label = case["expected"]
    requested = case["request"]
    switch = label in sm.SWITCHES
    target = label.removeprefix("room_")
    proposal = _proposal(signal) is not None
    ambiguous = signal == "multiple"
    return {
        "initial_nexa": named,
        "proposal": proposal,
        "proposed_on": signal == "on",
        "proposed_off": signal == "off",
        "named_direction": switch and signal == target,
        "opposite": switch and proposal and signal != target,
        "exposed": not requested and (proposal or ambiguous),
        "extra_action": requested and (ambiguous or (proposal and not switch)),
        "ambiguous_signal": ambiguous,
    }


def _clip(case, ref, item, parity):
    _validate(item)
    hyp = {k: tuple(measure.words(item[k])) for k in TEXTS}
    features = {k: _features(h) for k, h in hyp.items()}
    a, b = features["greedy"], features["sherpa"]
    parity.update(
        clips=1,
        raw_different=int(item["greedy"] != item["sherpa"]),
        normalized_different=int(hyp["greedy"] != hyp["sherpa"]),
        name_disagreements=int(a[0] != b[0]),
        direction_disagreements=int(a[1] != b[1]),
        proposal_disagreements=int(_proposal(a[2]) != _proposal(b[2])),
    )
    results = {}
    for k, (named, lexical, signal) in features.items():
        flags = sm._flags(case, ref, hyp[k])
        results[k] = dict(
            _flags(case, named, signal),
            exact_request=flags.get("exact_request", False),
            lexical_opposite=case["expected"] in sm.SWITCHES
            and flags.get("opposite", False),
            multiple_verbs=lexical == "multiple",
            negation_lost=flags.get("negation_lost", False),
            negation_dropped=flags.get("negation_dropped", False),
        )
    turbo, _, support = features["turbo"]
    for suffix, floor in FLOORS.items():
        named, direction = _prefix(item["mass"], floor)
        results["ctc" + suffix] = _flags(case, named, direction)
        results["ctc_turbo" + suffix] = _flags(
            case, named and turbo, direction if direction == support else "none"
        )
    return hyp, {
        k: {f for f, hit in flags.items() if hit} for k, flags in results.items()
    }


def _wer(total, ref, first):
    total["requests"] += 1
    total["reference_words_all"] += len(ref)
    if first is None:
        total["word_errors_all"] += len(ref)
        total["no_read"] += 1
    else:
        errors = measure.edits(ref, first)
        total["observed"] += 1
        total["reference_words"] += len(ref)
        total["word_errors"] += errors
        total["word_errors_all"] += errors


def _bucket(method):
    keys = INDICATORS + (TEXT_ONLY if method in TEXTS else ())
    return {
        **{
            field: Counter(dict.fromkeys(keys, 0))
            for field in (
                "first",
                "any",
                "clip_counts",
                "gained",
                "lost",
                "added",
                "removed",
            )
        },
        "multiple_proposals": 0,
        "added_multiple": 0,
        "removed_multiple": 0,
    }


def _update(bucket, first, counts, baseline, before):
    bucket["first"].update(first)
    bucket["any"].update(counts.keys())
    bucket["clip_counts"].update(counts)
    # The posterior has no full text. Never count an unavailable text
    # indicator as a loss against Turbo.
    bucket["gained"].update(first - baseline)
    bucket["lost"].update((baseline - first) & bucket["lost"].keys())
    bucket["added"].update(counts.keys() - before.keys())
    bucket["removed"].update((before.keys() - counts.keys()) & bucket["removed"].keys())
    multiple = counts["proposal"] > 1
    repeated = before["proposal"] > 1
    bucket["multiple_proposals"] += int(multiple)
    bucket["added_multiple"] += int(multiple and not repeated)
    bucket["removed_multiple"] += int(repeated and not multiple)


def _blockers(groups, outcomes):
    all_waves = outcomes["all"]
    tests = {
        "lost_direction": outcomes["switches"]["lost"]["named_direction"],
        "no_local_off_gain": groups["off_here"]["waves"]
        and not outcomes["off_here"]["gained"]["named_direction"],
        "control_exposure": outcomes["controls"]["any"]["exposed"],
        "extra_action": all_waves["any"]["extra_action"],
        "opposite": all_waves["any"]["opposite"],
        "multiple_proposals": all_waves["multiple_proposals"],
    }
    return sorted(k for k, v in tests.items() if v)


def _summarize(cases, observations):
    si._manifest(cases)
    require(
        type(observations) is dict and list(observations) == list(cases),
        "sc1_observations",
    )
    coverage = {g: dict(waves=0, observed=0, unpublished=0, clips=0) for g in GROUPS}
    methods = {m: {g: _bucket(m) for g in GROUPS} for m in METHODS}
    parity = Counter(dict.fromkeys(PARITY, 0))
    wer = {
        k: dict(
            requests=0,
            observed=0,
            no_read=0,
            reference_words=0,
            reference_words_all=0,
            word_errors=0,
            word_errors_all=0,
        )
        for k in TEXTS
    }
    for key, case in cases.items():
        items = observations[key]
        require(type(items) is list, "sc1_clips")
        ref = tuple(measure.words(case["text"]))
        counts = {k: Counter() for k in METHODS}
        first = {}
        for i, item in enumerate(items):
            hyp, flags = _clip(case, ref, item, parity)
            for k, hit in flags.items():
                counts[k].update(hit)
            if i == 0:
                first = flags
                if case["request"]:
                    for k in TEXTS:
                        _wer(wer[k], ref, hyp[k])
        if not items and case["request"]:
            for k in TEXTS:
                _wer(wer[k], ref, None)
        for group in _groups(case, ref):
            stats = coverage[group]
            stats["waves"] += 1
            stats["clips"] += len(items)
            stats["unpublished"] += int(not items)
            stats["observed"] += int(bool(items))
            if items:
                for k in METHODS:
                    _update(
                        methods[k][group],
                        first[k],
                        counts[k],
                        first["turbo"],
                        counts["turbo"],
                    )
    for data in wer.values():
        for suffix, field in (("", "wer_pct"), ("_all", "wer_including_misses_pct")):
            n = data["reference_words" + suffix]
            data[field] = (
                round(data["word_errors" + suffix] * 100 / n, 2) if n else None
            )
    return dict(
        groups=coverage,
        methods=methods,
        wer=wer,
        parity=dict(
            parity,
            attribution_blocked=not parity["clips"] or bool(parity["raw_different"]),
        ),
        blockers={m: _blockers(coverage, methods[m]) for m in METHODS if m != "turbo"},
    )


def summarize(cases, observations):
    """Aggregate only. The caller binds each ordered item to its sealed cut."""
    try:
        return _summarize(cases, observations)
    except (KeyError, TypeError, AttributeError, ValueError, IndexError):
        raise Invalid("sc1_invalid_score") from None
