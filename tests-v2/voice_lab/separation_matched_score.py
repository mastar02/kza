"""SS140-M. Read separated and mixture audio on the same SS132 first clips.

The caller authenticates both waveforms, the common sample bounds, native
absences and individual FT63 receipts. SS132 validates both complete arms
against the same cases, clips and inventory. Its overlapping strata and
conservative subset retain their original definitions. Empty reads count.

In each order, gained means present with separated and absent with mixture.
Lost is the reverse. A gain in risky, duplicate, accidental or exposure is
a regression. Admission, a lexical match or a partial effect need not imply
success. The same_text subset compares raw strings including blanks. Quality
compares the three float32 wire values, even when the text is identical.

Stability compares the four possible paired states at each position. A
changed state need not reverse the direction of a gain. text_same_both counts
equal arms within each order, text_same_all_four also requires equality
across orders. No orders are pooled.
This diagnostic measures neither independent trials nor physical actions.
"""

import struct
from typing import NamedTuple

import delivery_signal_words as wire
from experiment import Invalid, require
from journey_inputs import ORDERS
import separation_rescue_score as rescue
from voice_design_capture import BAD
import voice_design_words as words

_ARMS = ("mixture", "separated")
_LEXICAL = ("initial_nexa", "exact")
_FLAGS = (
    *_LEXICAL,
    "admitted",
    "success",
    "effect",
    "effect_partial",
    "risky",
    "duplicate",
    "accidental",
    "exposure",
)
_STATES = ("neither", "gained", "lost", "both")


class _Pair(NamedTuple):
    text_same: bool
    quality_changed: bool
    receipt_changed: bool
    state: dict[str, str]


def _pair(case, clip, reads, scores):
    def flags(read, score):
        lex = words._score(case, read["text"])
        outcome = rescue._score(case, clip, read, score)
        return {f: (lex if f in _LEXICAL else outcome)[f] for f in _FLAGS}

    def quality(read):
        return struct.pack("<fff", *(read[k] for k in wire._QUALITY))

    x, y = reads
    a, b = scores
    old, new = flags(x, a), flags(y, b)
    return _Pair(
        x["text"] == y["text"],
        quality(x) != quality(y),
        a != b,
        {f: _STATES[2 * old[f] + new[f]] for f in _FLAGS},
    )


def _table(rows):
    return dict(
        n=len(rows),
        quality_changed=sum(r.quality_changed for r in rows),
        receipt_changed=sum(r.receipt_changed for r in rows),
        **{s: {f: sum(r.state[f] == s for r in rows) for f in _FLAGS} for s in _STATES},
    )


def _direction(rows, reference, candidate):
    counts = _table(rows)
    for f in _FLAGS:
        section = "lexical" if f in _LEXICAL else "score"
        require(
            counts["lost"][f] + counts["both"][f] == reference[section][f]
            and counts["gained"][f] + counts["both"][f] == candidate[section][f],
            "ss140m_totals",
        )
    same = [r for r in rows if r.text_same]
    return dict(
        counts,
        text_same=len(same),
        text_changed=len(rows) - len(same),
        same_text=_table(same),
    )


def _stability(forward, reverse):
    pairs = list(zip(forward, reverse, strict=True))
    result = dict(
        n=len(pairs), text_same_both=sum(a.text_same and b.text_same for a, b in pairs)
    )
    for f in _FLAGS:
        states = [(a.state[f], b.state[f]) for a, b in pairs]
        result[f] = dict(
            changed=sum(x != y for x, y in states),
            opposite=sum({x, y} == {"gained", "lost"} for x, y in states),
            gained_both=sum(x == y == "gained" for x, y in states),
            lost_both=sum(x == y == "lost" for x, y in states),
        )
    return result


def _tags(case):
    tags = {"all", case["split"], "requests" if case["request"] else "controls"}
    if case["profile"] == "overlap":
        tags.add("overlap")
    if case["goal"] == "f02":
        tags.add("off_literal" if case["cohort"] == "reference" else "off_variant")
    return tags


def _report(cases, clips, passes, scores, inventory):
    require(
        all(
            type(d) is dict
            and all(type(k) is str for k in d)
            and d.keys() == set(_ARMS)
            for d in (passes, scores)
        ),
        "ss140m_arms",
    )
    reports = {
        arm: rescue.report(cases, clips, passes[arm], scores[arm], inventory)
        for arm in _ARMS
    }
    reference = reports["mixture"]["groups"]
    candidate = reports["separated"]["groups"]
    require(
        reference.keys() == candidate.keys()
        and all(
            type(group["scheduled"]) is int
            and type(candidate[label]["scheduled"]) is int
            and group["scheduled"] == candidate[label]["scheduled"]
            for label, group in reference.items()
        ),
        "ss140m_population",
    )
    rows = {
        o: {
            k: _pair(
                cases[k],
                clips[k],
                [passes[a][o][k] for a in _ARMS],
                [scores[a][o][k] for a in _ARMS],
            )
            for k in clips
        }
        for o in ORDERS
    }

    def trial(keys, left, right):
        require(len(keys) == left["n"] == right["n"], "ss140m_positions")
        selected = {o: [rows[o][k] for k in keys] for o in ORDERS}
        return dict(
            n=len(keys),
            **{o: _direction(selected[o], left[o], right[o]) for o in ORDERS},
            stability=dict(
                _stability(**selected),
                text_same_all_four=sum(
                    len({passes[a][o][k]["text"] for a in _ARMS for o in ORDERS}) == 1
                    for k in keys
                ),
            ),
        )

    tags = {k: _tags(cases[k]) for k in clips}
    conservative = set(inventory["no_crossing_unmarked"]) - set(inventory["multiple"])
    pairs = {}
    for label, left in reference.items():
        right = candidate[label]
        scope = set(label.split("/"))
        keys = [k for k in clips if scope <= tags[k]]
        pairs[label] = dict(
            scheduled=left["scheduled"],
            **trial(keys, left, right),
            conservative=trial(
                [k for k in keys if k in conservative],
                left["conservative"],
                right["conservative"],
            ),
        )
    return dict(
        synthetic_only=True,
        diagnostic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        deadlines_observed=False,
        production_authorized_by_report=False,
        **reports,
        pairs=pairs,
    )


def report(cases, clips, passes, scores, inventory) -> dict:
    """Compare separated against mixture without changing clip selection."""
    try:
        return _report(cases, clips, passes, scores, inventory)
    except BAD:
        raise Invalid("ss140m_inputs") from None
