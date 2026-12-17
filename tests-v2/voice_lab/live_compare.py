"""BA14. Audit two authenticated synthetic runs, counting each WAV once per pass.

The caller validates manifests, event bodies with validate_events, caches and
file identities. This audit binds their order and the native screen meters.
No receipt, historical projection or household outcome is available here.
"""

from collections import Counter
from typing import NamedTuple

import bridge_courtesy
import bridge_proof
from ablate_transcript import fingerprint
from bridge_proof_inputs import CLIP, COUNTERS, EVENT
from experiment import Invalid, require

_SCREEN = ("observe", "veto")
_ARMS = ("current", *_SCREEN)
_METER = ("checked", "matched", "published", "matched_published")


class _Evidence(NamedTuple):
    inference: str
    counters: tuple[int, ...]
    clips: tuple[str, ...]
    meter: tuple[int, ...]


def _meters(cases, rows):
    require(type(rows) is list and len(rows) == len(cases), "screen_inventory")
    for key, row in zip(cases, rows, strict=True):
        require(
            type(row) is dict
            and row.keys() == {"id", *_METER}
            and type(row["id"]) is str
            and row["id"] == key
            and all(type(row[k]) is int and row[k] in (0, 1) for k in _METER),
            "screen_row",
        )
        checked, matched, published, both = (row[k] for k in _METER)
        require(
            max(matched, published) <= checked and both == matched * published,
            "screen_arithmetic",
        )


def _inventory(cases, runs, meters):
    require(
        type(cases) is dict
        and bool(cases)
        and all(
            type(key) is str
            and key
            and type(case) is dict
            and type(case.get("request")) is bool
            and case.get("id", key) == key
            for key, case in cases.items()
        ),
        "screen_cases",
    )
    require(
        type(runs) is tuple and type(meters) is tuple and len(runs) == len(meters) == 2,
        "screen_pair",
    )
    for run, reports in zip(runs, meters, strict=True):
        require(
            type(run) is dict
            and run.keys() == set(_ARMS)
            and type(reports) is dict
            and reports.keys() == set(_SCREEN),
            "screen_arms",
        )
        for events in run.values():
            require(
                type(events) is dict and list(events) == list(cases),
                "screen_order",
            )
        for rows in reports.values():
            _meters(cases, rows)


def _evidence(key, event, meter):
    # The clock in trace[][2] is recorded inference, not wall time on replay.
    # Guard the shape and type of the single excluded field even for two
    # identical passes. The full event validator runs before compare().
    require(
        type(event) is dict
        and event.keys() == EVENT
        and type(event["id"]) is str
        and event["id"] == key
        and all(type(event[k]) is int for k in COUNTERS)
        and type(event["clips"]) is list
        and all(
            type(c) is dict
            and c.keys() == CLIP
            and type(c["shadow_ms"]) is int
            and 0 <= c["shadow_ms"] < 2**32
            for c in event["clips"]
        ),
        "screen_event",
    )
    return _Evidence(
        fingerprint({k: v for k, v in event.items() if k not in (*COUNTERS, "clips")}),
        tuple(event[k] for k in COUNTERS),
        tuple(map(bridge_proof.signature, event["clips"])),
        tuple(meter[k] for k in _METER) if meter else (),
    )


def _cohort():
    raw = (*COUNTERS, "deliveries", "published_waves")
    extra = (
        *_METER,
        "unpublished",
        "matched_unpublished",
        "literal_vetoes",
        "additional",
        "missing",
        "attributed",
        "literal_hits",
    )
    return dict(
        waves=0,
        current=dict.fromkeys(raw, 0),
        **{arm: dict.fromkeys((*raw, *extra), 0) for arm in _SCREEN},
        ba7=dict.fromkeys(
            (
                "kept",
                "removed",
                "lost",
                "unexpected",
                "changed",
                "unobservable",
                "unconfirmed",
            ),
            0,
        ),
    )


def _count(event, stats, arm, issues):
    for key in COUNTERS:
        stats[key] += event[key]
    clips = event["clips"]
    stats["deliveries"] += len(clips)
    stats["published_waves"] += bool(clips)
    if len(clips) > 1:
        # The BA1 cohort has at most one published turn per WAV.
        issues.add(arm + "_multiple_publications")
        if len({(c["start"], c["end"]) for c in clips}) != len(clips):
            issues.add(arm + "_duplicate_interval")


def _audit(arm, event, base, seen, stats, issues):
    checked, matched, published, both = seen.meter
    for field, count in zip(_METER, seen.meter, strict=True):
        stats[field] += count
    stats["unpublished"] += checked - published
    stats["matched_unpublished"] += matched - both
    if arm == "veto" and published != both:
        issues.add("veto_unmatched_publication")
    if seen.inference != base.inference:
        issues.add(arm + "_inference_changed")

    # runtime.rs records detected and selected together before verification.
    # A checked but undelivered proposal consumes one drop, including a literal
    # veto. Never add a second drop if observation also failed downstream.
    for key, before, after in zip(COUNTERS, base.counters, seen.counters, strict=True):
        if key == "dropped":
            expected = before + checked - published
            if after != expected:
                issues.add(
                    arm + ("_extra_drop" if after > expected else "_missing_drop")
                )
        elif after != before + (checked if key in ("detected", "selected") else 0):
            issues.add(arm + "_counter_changed")

    # A shared kind, a high score or an empty ordinary slot alone proves
    # nothing. Require a single distinct insertion into the ordered baseline.
    old, new = Counter(base.clips), Counter(seen.clips)
    additions = new - old
    stats["additional"] += additions.total()
    stats["missing"] += (old - new).total()
    preserved = tuple(c for c in seen.clips if c in old) == base.clips
    if not preserved:
        issues.add(arm + "_ordinary_changed")
    if additions.total() != published or (published and not preserved):
        issues.add(arm + "_unattributed")
        return None
    if not published:
        return None
    # BA7 had only vacant slots. With a second delivery, an ordinary tempo
    # wake could satisfy the same Rust witness; never credit either by guess.
    if base.clips:
        issues.add(arm + "_occupied_probe")
        return None
    signature = next(iter(additions))
    clip = event["clips"][seen.clips.index(signature)]
    if clip["kind"] != 5 or not clip["shadow"].strip():
        issues.add(arm + "_missing_witness")
        return None
    if (
        not clip["solo"]
        or clip["leading_speech_cut"]
        or clip["command_tail"] != "quiet"
    ):
        issues.add(arm + "_unverified_extra")
    stats["attributed"] += 1
    hit = bridge_courtesy.literal(clip["shadow"]) is not None
    stats["literal_hits"] += hit
    if hit != bool(matched):
        issues.add(arm + "_literal_disagreement")
    return signature, hit


def _pair(seen, extra, group, issues):
    stats = group["ba7"]
    observe, veto = (seen[arm].meter for arm in _SCREEN)
    dropped = COUNTERS.index("dropped")
    removed = (
        veto == (1, 0, 0, 0)
        and seen["veto"].clips == seen["current"].clips
        and seen["veto"].counters[dropped] == seen["current"].counters[dropped] + 1
    )
    group["veto"]["literal_vetoes"] += removed
    if observe[:2] != veto[:2]:
        issues.add("screen_changed")
    if observe[3] != veto[2]:
        issues.add("publication_changed")
    before, after = (extra[arm] for arm in _SCREEN)
    # BA7 can be recomputed only where an observed P12 publication carried a
    # verifier reading. An internal comparison alone never supplies its text.
    if before is None:
        if veto[2]:
            stats["unexpected"] += 1
            issues.add("ba7_unexpected")
        else:
            stats["unobservable"] += observe[0]
        return
    signature, hit = before
    # A suppressed meter bit is not proof of removal. Check the full ordered
    # output, the screening decision and its recorded drop.
    if not hit:
        if removed:
            stats["removed"] += 1
            return
        reason = (
            "unexpected"
            if veto[2] or seen["veto"].clips != seen["current"].clips
            else "unconfirmed"
        )
    elif after is None:
        reason = "lost"
    elif after[0] != signature:
        reason = "changed"
    else:
        stats["kept"] += 1
        return
    stats[reason] += 1
    issues.add("ba7_" + reason)


def _pass(cases, run, meters):
    groups = {"requests": _cohort(), "controls": _cohort()}
    counts = Counter()
    evidence = []
    for i, (key, case) in enumerate(cases.items()):
        group = groups["requests" if case["request"] else "controls"]
        group["waves"] += 1
        issues = set()
        seen, extra = {}, {}
        for arm in _ARMS:
            event = run[arm][key]
            row = meters[arm][i] if arm in _SCREEN else None
            seen[arm] = _evidence(key, event, row)
            _count(event, group[arm], arm, issues)
            if arm in _SCREEN:
                extra[arm] = _audit(
                    arm, event, seen["current"], seen[arm], group[arm], issues
                )
        _pair(seen, extra, group, issues)
        if not case["request"] and (
            seen["veto"].meter[2]
            or Counter(seen["veto"].clips) - Counter(seen["current"].clips)
        ):
            issues.add("new_control_publication")
        counts.update(issues)
        evidence.append(seen)
    return dict(**groups, vetoes=dict(sorted(counts.items()))), evidence


def compare(cases, runs, meters):
    """Return per-pass counts, then count unequal WAVs per arm without pooling."""
    _inventory(cases, runs, meters)
    try:
        pairs = [_pass(cases, run, log) for run, log in zip(runs, meters, strict=True)]
    except (
        KeyError,
        TypeError,
        AttributeError,
        ValueError,
        OverflowError,
        RecursionError,
    ):
        raise Invalid("screen_event") from None
    passes = [p for p, _ in pairs]
    vetoes = set(passes[0]["vetoes"]) | set(passes[1]["vetoes"])
    repeat = {}
    for arm in _ARMS:
        drift = dict.fromkeys(("waves", *_Evidence._fields), 0)
        for left, right in zip(pairs[0][1], pairs[1][1], strict=True):
            if left[arm] != right[arm]:
                drift["waves"] += 1
                for field in _Evidence._fields:
                    drift[field] += getattr(left[arm], field) != getattr(
                        right[arm], field
                    )
        repeat[arm] = drift
        if drift["waves"]:
            vetoes.add("repeat_" + arm)
    return dict(
        passes=passes,
        repeat=repeat,
        vetoes=sorted(vetoes),
        production_authorized_by_report=False,
        independent_validation=False,
    )
