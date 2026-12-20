"""FT58-P. Text-only projections of the real router on FT57-B reads.

These are *proposals*, including proposals still requiring a veto. There is
no authorization, audio dispatch, policy edit or live house here. Replays of
one trajectory in two orders are not separate observations. The first crop
is fixed before ASR. Truncation, a missing crop or an empty read stays in the
denominator. A later segment can never rescue a miss. Every candidate below
requires the same closed first crop and an exact initial name in EACH read.
A question or a quotation is still possible: measure exposure even when a
later production gate might decline the turn. Do not infer consent from text.

Concordance is measured on each complete typed record. Both records must
be specific. No word, object or slot is copied from a different reader.
Also report the stricter subset with byte-identical UTF-8. The report never
exports the text. The reference, interval coverage, script and labels are
used for scoring only. Never pick a member of a pair by its reference match.
"""

from itertools import combinations
from typing import NamedTuple

from experiment import Invalid, require
from hybrid_run import encode, sha
import measure
import rate_views
import transfer_proposals as typed
from transfer_reads import NAMES
import transfer_router as router
import transfer_timing as timing
from voice_design_capture import BAD

# Classes where two equal projections can describe unlike actions or no
# action at all. Count proposals of these classes, never claim agreement.
_SPECIFIC = frozenset(
    (
        "light_on",
        "light_off",
        "room_on",
        "room_off",
        "yellow",
        "brightness",
        "light_state",
        "climate_state",
        "time",
        "temperature",
        "ask_climate",
        "ask_scene",
    )
)
_CHANGES = frozenset(
    ("light_on", "light_off", "room_on", "room_off", "yellow", "brightness")
)


class Read(NamedTuple):
    row: dict
    lost: frozenset[str]


def _read(case, parts, column, outcomes):
    if not parts:
        return None
    item = column[parts[0]["key"]]
    if item["status"] != "ok":
        return None
    text = item["text"]
    row = outcomes[router.key(text)]
    ref = measure.words(case["text"])
    marked = set(rate_views.markers(ref)) | ({"no", "cancela"} & set(ref))
    return Read(row, frozenset(marked.difference(measure.words(text))))


def _views(rows, views, readings, outcomes):
    # Recheck the entire returned schedule and key mapping, including reads
    # excluded from first-crop metrics. Provenance and engine pins are checked
    # separately by transfer_reads.load and the Rust process by inspect.
    grid = {p["key"] for view in views.values() for parts in view for p in parts}
    require(type(readings) is dict and set(readings) <= set(NAMES), "ft58p_engines")
    texts = router._texts(readings)
    require(
        type(outcomes) is dict and texts.keys() == outcomes.keys(), "ft58p_coverage"
    )
    for key, row in outcomes.items():
        require(
            type(row) is dict and router._receipt(encode(row), key) == row,
            "ft58p_receipt",
        )
    for pair in readings.values():
        require(all(c.keys() == grid for c in pair), "ft58p_grid")
    return {
        name: {
            engine: tuple(
                [_read(c, p, col, outcomes) for c, p in zip(rows, parts, strict=True)]
                for col in readings[engine]
            )
            for engine in sorted(readings)
        }
        for name, parts in views.items()
    }


def _observe(case, frames, votes):
    if any(v is None for v in votes):
        return {}
    # Require complete independent observations, not merely a second status.
    rs = [v.row for v in votes]
    first = rs[0]
    named = all(r["named"] for r in rs)
    accepted = all(r["accepted"] for r in rs)
    proposed = all(r["proposal"] for r in rs)
    relevant = first["intent"] in _SPECIFIC
    same = relevant and all(typed.same(first, r) for r in rs[1:])
    identical = all(first["key"] == r["key"] for r in rs[1:])
    aligned = named and accepted and same
    closed = frames.closed_at is not None
    screened = closed and aligned
    goal = same and all(typed.match(case, r) for r in rs)
    changes = same and first["intent"] in _CHANGES
    lost = bool(frozenset.intersection(*(v.lost for v in votes)))
    return dict(
        delivered=True,
        named=named,
        accepted=accepted,
        proposed=proposed,
        named_proposed=named and proposed,
        proposal_uncertain=named and proposed and not closed,
        closed_named_proposed=closed and named and proposed,
        same_specific=same,
        typed_goal=goal,
        aligned_goal=goal and aligned,
        exposed=screened,
        exposed_goal=screened and goal,
        veto_still_required=screened and any(r["requires_veto"] for r in rs),
        exposed_proposal=screened and proposed,
        light_change=screened and changes,
        light_change_wrong_or_control=screened and changes and not goal,
        light_change_lost_marker=screened and changes and lost,
        byte_goal=screened and goal and identical,
        byte_light_change=screened and changes and identical,
        byte_wrong_or_control=screened and changes and identical and not goal,
        marker_missing=lost,
    )


def _mask(e):
    if e is None:
        return "absent"
    if e.pulse_at() is not None:
        return "regular"
    if e.probe is not None and e.probe < e.until:
        return "probe_extra"
    return "neither"


def _slices(rows, evidence):
    cuts = {}

    def select(k, fn):
        cuts[k] = {i for i, c in enumerate(rows) if fn(c)}

    def prefix(c):
        # Fixed script positions with an imperative followed by a limit,
        # a disjunction, a postponement or a withdrawal (not a parser).
        split, _, pos, _ = c["id"].split("-")
        return (split, int(pos)) in {
            ("holdout", 24),
            ("guard", 15),
            ("guard", 16),
            ("guard", 18),
            ("guard", 19),
            ("guard", 22),
        }

    select("request", lambda c: c["request"])
    select("reference", lambda c: c["cohort"] == "reference")
    select("variant", lambda c: c["cohort"] == "variant")
    select("off_literal", lambda c: c["goal"] == "f02" and c["cohort"] == "reference")
    select("control", lambda c: not c["request"])
    select("unaddressed", lambda c: not c["request"] and not c["named"])
    select("prefix", prefix)
    require(
        len(cuts["prefix"]) == 68 and cuts["prefix"] <= cuts["control"], "ft58p_prefix"
    )
    for field in ("goal", "control", "split", "profile"):
        for val in sorted({c[field] for c in rows if c[field] is not None}):
            select(f"{field}/{val}", lambda c: c[field] == val)
    for field in ("split", "profile"):
        for val in sorted({c[field] for c in rows}):
            group = f"{field}/{val}"
            for name in ("request", "control"):
                cuts[f"{group}/{name}"] = cuts[group] & cuts[name]
    for mask in ("regular", "probe_extra", "neither", "absent"):
        ids = {i for i, e in enumerate(evidence) if _mask(e) == mask}
        for name in (
            "request",
            "reference",
            "variant",
            "off_literal",
            "control",
            "unaddressed",
            "prefix",
        ):
            cuts[f"{mask}/{name}"] = ids & cuts[name]
    return cuts


_FIELDS = (
    "delivered named accepted proposed named_proposed proposal_uncertain "
    "closed_named_proposed same_specific typed_goal aligned_goal "
    "exposed exposed_goal veto_still_required exposed_proposal light_change "
    "light_change_wrong_or_control light_change_lost_marker byte_goal "
    "byte_light_change byte_wrong_or_control marker_missing"
).split()


def _summarize(vectors, cuts):
    # Accumulate by wave, never by PCM key. Multiple cases sharing a key can
    # have different labels. Do not classify two failed or empty reads alike.
    by_flag = {
        k: {i for i, v in enumerate(vectors) if v.get(k, False)} for k in _FIELDS
    }
    return {
        label: {"n": len(ids), **{k: len(ids & idx) for k, idx in by_flag.items()}}
        for label, ids in cuts.items()
    }


def _support(rows, ids):
    def position(c):
        return (c["split"], int(c["id"].split("-")[2]))

    return dict(
        n=len(ids),
        scripts=len({position(rows[i]) for i in ids}),
        voices=len({rows[i]["voice"] for i in ids}),
        voice_script=len({(rows[i]["voice"], position(rows[i])) for i in ids}),
    )


def _paired(rows, evidence, cuts, vectors):
    # Two distinct questions: exposure on ALL closed intervals, and the
    # subset that also has an ordinary early pulse. P12 is never pooled.
    def delta(label, metric, mask):
        def selected(view):
            return {
                i
                for i in cuts[view][label]
                if vectors[view][i].get(metric, False)
                and (mask is None or _mask(evidence[view][i]) == mask)
            }

        old, new = map(selected, ("short", "pause"))
        return dict(
            both=_support(rows, old & new),
            short_only=_support(rows, old - new),
            pause_only=_support(rows, new - old),
            neither=_support(rows, cuts["short"][label] - old - new),
        )

    return {
        label: {
            name: delta(label, metric, mask)
            for name, mask in (
                ("all", None),
                ("regular", "regular"),
                ("probe_extra", "probe_extra"),
            )
        }
        for label, metric in (
            ("request", "exposed_goal"),
            ("reference", "exposed_goal"),
            ("variant", "exposed_goal"),
            ("off_literal", "exposed_goal"),
            ("control", "light_change"),
            ("prefix", "light_change"),
            ("unaddressed", "light_change"),
        )
    }


def _arm(rows, observed, evidence, cuts, order, names):
    vectors = {}
    for preset in timing.PRESETS:
        streams = [observed[preset][n][order] for n in names]
        vectors[preset] = [
            _observe(c, e, votes)
            for c, e, *votes in zip(rows, evidence[preset], *streams, strict=True)
        ]
    return dict(
        **{k: _summarize(v, cuts[k]) for k, v in vectors.items()},
        paired=_paired(rows, evidence, cuts, vectors),
    )


def report(cases, views, frames, readings, outcomes):
    """Use already verified FT58-R, W and I results from the same invocation."""
    try:
        evidence = timing.align(cases, views, frames)
        rows = list(cases.values())
        observed = _views(rows, views, readings, outcomes)
        cuts = {k: _slices(rows, v) for k, v in evidence.items()}
        names = sorted(readings)
        groups = [(n,) for n in names] + list(combinations(names, 2))
        arms = {}
        for group in groups:
            a, b = (_arm(rows, observed, evidence, cuts, i, group) for i in range(2))
            if all(readings[n][0] == readings[n][1] for n in group):
                require(a == b, "ft58p_repeat")
            arms["+".join(group)] = dict(forward=a, reverse=b, aggregate_changed=a != b)
        return dict(
            schema="nexa-synthetic-ft58p-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            role="text_projection_without_authority",
            columns=sha(encode(views)),
            timing=sha(encode(evidence)),
            readers={
                n: dict(
                    forward=sha(encode(x)),
                    reverse=sha(encode(y)),
                    divergent=sum(x[k] != y[k] for k in x),
                )
                for n, (x, y) in readings.items()
            },
            outcomes=sha(encode(outcomes)),
            distinct_texts=len(outcomes),
            arms=arms,
        )
    except BAD:
        raise Invalid("ft58p_input") from None
