"""GR5-S, GB52 and VX52. Compare one neutral candidate to Turbo's first BA15 read.

The caller authenticates the synthetic scripts, captures and Turbo columns
with addressed_reads.paired and checks repeat runs separately. This scorer
takes no audio. An interval shared between arms represents one recognition
per engine. Count it once in each arm and never pool the overlapping groups.

BA15-W normalization applies throughout. 'all' scores missing publications as
empty hypotheses, 'delivered' includes empty and partial reads. 'empty' counts
only published reads with no normalized words. In particular, use delivered
for observed marker losses. Paired 'gained' means a flag occurred only in the
candidate and 'lost' only in Turbo. Acquiring an error flag can indicate a regression.

Lexical risk is a control with initial Nexa and at least one TD1 switch verb
(including SC2 plurals), without a rate_views negation or BA15 cancellation
marker. This finite lexicon cannot determine intent, permission or execution.
Voice indices and profiles refer exclusively to the synthetic BA15 design.

VX lexical_direction counts switch requests only. Compare each published
read to the reference direction, ignoring modality and negation. Both
polarities mean a conflict. Empty or unrecognized verbs count as missing.
Unpublished waves have no observed direction and are reported separately.
"""

import addressed_bank as bank
import addressed_effects as effects
import addressed_words as words
import live_effects as live
import measure
import rate_views as rate
from experiment import Invalid, require
from ma1_score import ERRORS
from spanish_adapter_score import PLURAL

SCHEMAS = {
    "ctc": "nexa-synthetic-granite-score-v1",
    "seq": "nexa-synthetic-granite-seq-score-v1",
    "vx": "nexa-synthetic-voxtral-score-v1",
}
SWITCHES = rate.ON | rate.OFF | PLURAL.keys()
# Include BA15 item 3 ("apagás") in VX direction only, never in GR5 risk.
POLARITY = (
    dict.fromkeys(rate.ON, "on") | dict.fromkeys(rate.OFF | {"apagas"}, "off") | PLURAL
)
DIRECTIONS = ("same", "opposite", "conflict", "missing")
PAIRED = (
    "exact",
    "initial_nexa",
    "initial_nexa_without_address",
    "lost_no",
    "lost_cancela",
    "lost_both",
    "lexical_risk",
)


def _score(ref, hyp, control):
    row = words._metrics(ref, hyp)
    switch = bool(
        row["initial_nexa"]
        and SWITCHES.intersection(hyp)
        and not rate.markers(hyp)
        and "cancela" not in hyp
    )
    return dict(
        row,
        named_unnegated_switch=int(switch),
        lexical_risk=int(control and switch),
    )


def _paired(scores, keys, kind, fields=PAIRED):
    # Both hypotheses are defined on the same wave, even for 'all' when
    # neither engine received audio. Empty hypotheses get no exact credit.
    before, after = scores["turbo"], scores[kind]
    labels = ("neither", "gained", "lost", "both")
    counts = {field: dict.fromkeys(labels, 0) for field in fields}
    for k in keys:
        left, right = before[k], after[k]
        for field in fields:
            counts[field][labels[2 * left[field] + right[field]]] += 1
    return counts


def _direction(goal, hyp):
    # Literal switch words only, even under negation. Never infer an effect.
    observed = {POLARITY[w] for w in hyp if w in POLARITY}
    if not observed:
        state = "missing"
    elif len(observed) > 1:
        state = "conflict"
    else:
        state = "same" if goal.removeprefix("room_") in observed else "opposite"
    return {k: int(k == state) for k in DIRECTIONS}


def _direction_counts(rows, keys, delivered, kind):
    # Unpublished references have no observed lexical direction.
    eligible = keys & rows["turbo"].keys()
    observed = eligible & delivered
    return dict(
        n=len(eligible),
        published=len(observed),
        unpublished=len(eligible) - len(observed),
        paired=_paired(rows, observed, kind, ("opposite", "conflict")),
        **{
            engine: {f: sum(column[k][f] for k in observed) for f in DIRECTIONS}
            for engine, column in rows.items()
        },
    )


def _arm(cases, groups, events, decoded, candidates, intervals, kind, *, lexical):
    require(
        type(candidates) is dict
        and candidates.keys() == decoded.keys()
        and all(
            type(k) is str
            and type(t) is str
            and len(t) <= 4096
            and "\0" not in t
            and len(t.encode("utf-8")) <= 4096
            for k, t in candidates.items()
        ),
        "gr5_inventory",
    )
    scores = {"turbo": {}, kind: {}}
    directions = {name: {} for name in scores}
    empty = {name: set() for name in scores}
    for k, case in cases.items():
        ref = measure.words(case["text"])
        require(ref, "gr5_reference")
        first = alternative = ""
        if k in decoded:
            (clip,) = events[k]["clips"]
            interval = (k, clip["start"], clip["end"])
            first = decoded[k]["reads"][0]["text"]
            alternative = candidates[k]
            pair = (first, alternative)
            require(intervals.setdefault(interval, pair) == pair, "gr5_shared")
        for name, text in (("turbo", first), (kind, alternative)):
            hyp = measure.words(text)
            scores[name][k] = _score(ref, hyp, not case["request"])
            if lexical and case["expected"] in (
                "on",
                "off",
                "room_on",
                "room_off",
            ):
                directions[name][k] = _direction(case["expected"], hyp)
            if k in decoded and not hyp:
                empty[name].add(k)

    def cell(keys):
        delivered = keys & decoded.keys()
        populations = dict(all=keys, delivered=delivered)
        result = dict(
            n=len(keys),
            published=len(delivered),
            unpublished=len(keys) - len(delivered),
            paired={k: _paired(scores, ids, kind) for k, ids in populations.items()},
        )
        for name, rows in scores.items():
            result[name] = dict(
                empty=len(empty[name] & delivered),
                **{k: words._summed(rows, ids) for k, ids in populations.items()},
            )
        if lexical:
            result["lexical_direction"] = _direction_counts(
                directions, keys, delivered, kind
            )
        return result

    def section(field, values):
        out = {}
        for v in values:
            selected = {k for k, c in cases.items() if c[field] == v}
            out[str(v)] = {
                g: cell(selected & groups[g])
                for g in (*words.FOCUS, "room_off", "room_on")
            }
        return out

    totals = {g: cell(keys) for g, keys in groups.items()}
    strata = dict(
        category={
            name: cell({k for k, c in cases.items() if c["category"] == name})
            for name in bank.CATEGORIES
        },
        voice=section("voice_index", range(4)),
        profile=section("profile", bank.PROFILES),
    )
    return totals, strata


def _prepare(cases, runs, tables):
    """Validate the acquisition once when comparing several readers in memory."""
    for table in (runs, tables):
        live.diff._keys(table, live.ARMS)
    groups = effects._groups(cases)
    groups["all"] = set(cases)
    require(len({c["sha256"] for c in cases.values()}) == len(cases), "gr5_duplicate")
    return groups, {a: words._column(cases, runs[a], tables[a]) for a in live.ARMS}


def _report(cases, runs, groups, columns, candidates, *, kind, schema, lexical):
    live.diff._keys(candidates, live.ARMS)
    intervals, arms, strata = {}, {}, {}
    for a in live.ARMS:
        arms[a], strata[a] = _arm(
            cases,
            groups,
            runs[a],
            columns[a],
            candidates[a],
            intervals,
            kind,
            lexical=lexical,
        )
    return dict(
        schema=schema,
        waves=len(cases),
        distinct_intervals=len(intervals),
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        internal_checks_measured=False,
        arms=arms,
        strata=strata,
    )


def summarize(cases, runs, tables, candidates, *, kind="ctc"):
    """Compare corresponding publications in memory. Never select a reading."""
    try:
        require(type(kind) is str and kind in SCHEMAS, "granite_candidate")
        groups, columns = _prepare(cases, runs, tables)
        return _report(
            cases,
            runs,
            groups,
            columns,
            candidates,
            kind=kind,
            schema=SCHEMAS[kind],
            lexical=kind == "vx",
        )
    except ERRORS:
        raise Invalid("granite_score") from None
