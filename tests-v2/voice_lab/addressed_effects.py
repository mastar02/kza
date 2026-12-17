"""BA15. Score one synthetic house condition on the full addressed-control grid.

The caller binds the generator, exact scripts, signals, cache, publication
provenance and repeat runs. Internal verification counts require the separate
screen meters. A detector event, a decoded name and a household effect are
different observations. First-read accuracy uses measure.words even when
Brain did not consume that offline reading. first_name_added means an initial
name in the read without direct invocation, including quotes seen mid-script.
The first full hit requires both complete reference speech coverage and the
BA14-E verified house outcome.

Strata use arm_order for totals, pair_order for gains and losses. Zero-only
metrics are omitted from strata. The main arm and pair tables retain BA14-E's
format. Every count concerns WAVs in this single condition.
"""

from itertools import product

import endpoint_reserve as ea
import live_effects as live
import measure
from experiment import Invalid, require

CATEGORIES = ("request", "negated", "cancelled", "quoted", "confusable", "omitted")
PROFILES = ("near", "far", "pause", "overlap")
LABELS = (
    "off",
    "off",
    "off",
    "off",
    "on",
    "on",
    "room_off",
    "room_on",
    "yellow",
    "forty",
    "time",
    "state",
)
ACOUSTIC = (
    "detected",
    "selected",
    "late_start",
    "early_end",
    "leading_speech_cut",
    "first_exact_used",
    "first_initial_nexa",
    "first_name_added",
)
PAIRED = (
    "published",
    "first_exact",
    "admitted",
    "attempted",
    "wrong_destination",
    "changed",
    "duplicate",
    *live.diff.HITS,
)
FOCUS = (
    *ACOUSTIC,
    *PAIRED,
    "complete",
    "partial",
    "missed",
    "first_partial_hit",
    "first_missed_hit",
    "read",
    "called",
    "control_query_answer",
    "post",
    "confirmed",
    "partial_plan",
    "operation_match",
    "destination_match",
    "light_changed",
    "cosmos_changed",
    "risk",
)


def _groups(cases):
    # Closed labels and coordinates are derived independently of actual reads.
    # Check the ordered manifest before order is ever lost in a set.
    require(type(cases) is dict and len(cases) == 1152, "addressed_population")
    coordinates = product(range(4), range(72), range(4))
    for (key, c), (voice, item, profile) in zip(
        cases.items(), coordinates, strict=True
    ):
        category, pair = divmod(item, 12)
        require(
            type(c) is dict
            and key == c["id"] == f"blind-{40+voice}-{item:03}-{profile}"
            and c["suite"] == "ba15"
            and c["split"] == "blind"
            and all(
                type(c[k]) is int
                for k in ("item", "pair", "voice_index", "samples", "onset", "end")
            )
            and (c["item"], c["pair"], c["voice_index"]) == (item, pair, voice)
            and c["voice"] == ea.VOICES[voice][0]
            and c["profile"] == PROFILES[profile]
            and c["category"] == CATEGORIES[category]
            and c["expected"] == (LABELS[pair] if category == 0 else "none")
            and c["named"] is (category < 3)
            and live.ba.HEX.fullmatch(c["sha256"]),
            "addressed_label",
        )
        measure.check_case(key, c)
    requests = {k for k, c in cases.items() if c["request"]}
    controls = cases.keys() - requests
    actions = {k for k in requests if cases[k]["action"]}
    addressed = {k for k in controls if cases[k]["named"]}
    groups = dict(
        requests=requests,
        actions=actions,
        queries=requests - actions,
        controls=controls,
        addressed_controls=addressed,
        unaddressed_controls=controls - addressed,
        local_off={k for k in requests if cases[k]["pair"] < 4},
        off_literal={k for k in requests if cases[k]["pair"] == 0},
        room_off={k for k in requests if cases[k]["pair"] == 6},
        room_on={k for k in requests if cases[k]["pair"] == 7},
    )
    require(
        tuple(map(len, groups.values()))
        == (192, 160, 32, 960, 384, 576, 64, 16, 16, 16),
        "addressed_balance",
    )
    return groups


def _column(cases, events, reads, receipts, initial, profile):
    column = live._column(cases, events, reads, receipts, initial, profile)
    decoded = {r["id"]: r["reads"][0]["text"] for r in reads}
    for k, wave in column.items():
        event = events[k]
        flags = wave.flags
        flags.update(f for f in ("detected", "selected") if event[f])
        if not wave.clip:
            continue
        (clip,) = event["clips"]
        case = cases[k]
        words = measure.words(decoded[k])
        exact = words == measure.words(case["text"])
        named = words[:1] == ["nexa"]
        seen = dict(
            late_start=clip["start"] > case["onset"],
            early_end=clip["end"] < case["end"],
            leading_speech_cut=clip["leading_speech_cut"],
            first_exact=exact,
            first_exact_used=exact and "read" in flags,
            first_initial_nexa=named,
            first_name_added=named and not case["named"],
            risk=bool(flags & live.RISKS),
        )
        flags.update(f for f, present in seen.items() if present)
    return column


def _vectors(fields, totals):
    return {f: vector for f in fields if any(vector := [t.get(f, 0) for t in totals])}


def _strata(cases, groups, columns):
    def cell(keys):
        totals = [live._total(keys, columns[a]) for a in live.ARMS]
        deltas = [live._delta(keys, columns[a], columns[b]) for b, a in live.PAIRS]
        return dict(
            n=len(keys),
            totals=_vectors(FOCUS, totals),
            gained=_vectors(PAIRED, [d["gained"] for d in deltas]),
            lost=_vectors(PAIRED, [d["lost"] for d in deltas]),
        )

    categories = {
        name: {k for k, c in cases.items() if c["category"] == name}
        for name in CATEGORIES
    }
    focus = categories | {
        g: groups[g] for g in ("local_off", "off_literal", "room_off", "room_on")
    }

    def section(field, values):
        result = {}
        for v in values:
            selected = {k for k, c in cases.items() if c[field] == v}
            result[str(v)] = {g: cell(selected & keys) for g, keys in focus.items()}
        return result

    return dict(
        arm_order=list(live.ARMS),
        pair_order=[f"{b}_vs_{a}" for b, a in live.PAIRS],
        category={name: cell(keys) for name, keys in categories.items()},
        profile=section("profile", PROFILES),
        voice=section("voice_index", range(4)),
        local_off_formula={
            str(i): cell({k for k in groups["local_off"] if cases[k]["pair"] == i})
            for i in range(4)
        },
    )


def _compare(groups, columns, candidate, reference):
    result = live._compare(groups, columns[reference], columns[candidate])
    blocked = set(result["blocked_by"])
    if reference == "current":
        if result["removed"]["requests"]["n"] or result["removed"]["controls"]["n"]:
            blocked.add("lost_ordinary_publication")
        for group in ("requests", "local_off"):
            delta = result["groups"][group]
            if delta["gained"].get("first_full_hit", 0) <= delta["lost"].get(
                "first_full_hit", 0
            ):
                blocked.add("no_full_gain_" + group)
    result["blocked_by"] = sorted(blocked)
    return result


def summarize(cases, events, reads, receipts, *, initial, profile):
    """Return aggregates only. Capture, filter and repeat gates stay external."""
    try:
        require(
            type(initial) is str
            and initial in live.tr.INITIALS
            and type(profile) is str
            and profile in live.proof.MODES,
            "addressed_condition",
        )
        for table in (events, reads, receipts):
            live.diff._keys(table, live.ARMS)
        groups = _groups(cases)
        columns = {
            a: _column(cases, events[a], reads[a], receipts[a], initial, profile)
            for a in live.ARMS
        }
        paired = {f"{b}_vs_{a}": _compare(groups, columns, b, a) for b, a in live.PAIRS}
        return dict(
            schema="nexa-synthetic-addressed-effects-v1",
            initial=initial,
            profile=profile,
            waves=len(cases),
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            internal_checks_measured=False,
            arms={
                a: {g: live._total(keys, column) for g, keys in groups.items()}
                for a, column in columns.items()
            },
            paired=paired,
            strata=_strata(cases, groups, columns),
        )
    except (
        KeyError,
        IndexError,
        TypeError,
        ValueError,
        AttributeError,
        OverflowError,
        RecursionError,
    ):
        raise Invalid("addressed_evidence") from None
