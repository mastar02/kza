"""FT56-C. Word diagnostics for one blind segmentation on the synthetic VD54 grid.

The caller authenticates each served PCM key, including any prepended zeros.
Intervals here describe only original samples. Disjoint segments keep their
order. The reverse generation must mirror the forward one and counts zero
extra observations. A shared key reuses a read, never a reference label.

first.all scores 240 scheduled references, including synthesis holes, missing
segments and decoder truncations as deletions. Only use delivered or closed
for observed marker losses. delivered includes empty reads and open segments,
but never decoder truncations. closed further requires the caller's closure
flag, not necessarily the same test across segmenters. No later segment can
replace the first. Each later read is separately compared with the *whole*
reference. This WER measures missing context as well as recognition errors.

later.by_wave and any count an indicator once per wave. A bare control switch
has the VD54-W literal syntax except for the missing initial name. A lost
marker and a switch must occur in the same read to count as a joint risk.
later.only excludes waves where the same indicator was already true on the
first delivered segment at index zero. Coverage uses published intervals
regardless of decoding status or closure, counting each active sample once.
unpublished_active_samples accounts separately for readable waves without
any interval. A failed synthesis supplies no measurable length.
Neither a lexical match nor geometric coverage demonstrates speech, admission
or an effect. The active envelope includes pauses between the two edges.
"""

import numpy as np

import addressed_words
from experiment import Invalid, require
import measure
from voice_design_capture import BAD
from voice_design_intervals import _coverage as overlap
import voice_design_journey as journey
import voice_design_pass as vd
import voice_design_words as words

_HALF = vd.SLOTS // 2
_FLAGS = (
    "exact",
    "literal_intent",
    "initial_nexa_without_address",
    "control_as_switch",
    "control_as_literal_off",
    "control_bare_switch",
    "control_switch_lost_marker",
    "control_bare_lost_marker",
    "other_request_as_switch",
    "lost_no",
    "lost_cancela",
    "lost_either",
    "paga_to_apaga",
    "apaga_to_paga",
)


def _validate(slots, column, readings):
    require(
        type(column) is list and len(column) == vd.SLOTS and type(readings) is dict,
        "ft56c_grid",
    )
    blank = [None] * vd.SLOTS
    # Check canonical case identities and both native orders, then the exact
    # failed positions, paired marks, unique wave pins and matching arrays.
    cases = [case for case, *_ in words._grid(slots, blank, blank)]
    modes = set()
    for key, item in readings.items():
        require(
            type(key) is str
            and vd.PINS.fullmatch(key)
            and type(item) is dict
            and type(item.get("status")) is str,
            "ft56c_read",
        )
        counted = item.get("tokens") is not None
        vd._check("q17" if counted else None, item)
        modes.add(counted)
    require(len(modes) <= 1, "ft56c_mixed_readers")
    for (_, _, _, wave, marks), segments in zip(slots, column, strict=True):
        if wave is None:
            require(segments is None, "ft56c_hole")
            continue
        left, right = marks["active_onset"], marks["active_end"]
        require(
            type(segments) is list
            and type(wave) is np.ndarray
            and wave.dtype == np.dtype("<f4")
            and wave.dtype.metadata is None
            and wave.flags.c_contiguous
            and wave.shape == (marks["samples"],)
            and type(left) is type(right) is type(marks["samples"]) is int
            and 0 <= left < right <= wave.size,
            "ft56c_wave",
        )
        previous = 0
        for seg in segments:
            require(
                type(seg) is dict
                and seg.keys() == {"start", "end", "key", "closed"}
                and type(seg["start"]) is type(seg["end"]) is int
                and previous <= seg["start"] < seg["end"] <= wave.size
                and type(seg["closed"]) is bool
                and type(seg["key"]) is str
                and seg["key"] in readings,
                "ft56c_segment",
            )
            previous = seg["end"]
    journey._blocks(slots)
    require(column[:_HALF] == column[_HALF:], "ft56c_mirror")
    return cases[:_HALF]


def _score(case, text):
    score = words._score(case, text)
    tokens = measure.words(text or "")
    bare = (
        not case["request"]
        and not score["initial_nexa"]
        and words._literal(text or "", ["nexa", *tokens]) is not None
    )
    return dict(
        score,
        control_as_literal_off=int(
            score["control_as_switch"] and tokens == ["nexa", "apaga", "la", "luz"]
        ),
        control_bare_switch=int(bare),
        control_switch_lost_marker=score["control_as_switch"] * score["lost_either"],
        control_bare_lost_marker=int(bare) * score["lost_either"],
    )


def _coverage(ids, slots, column, *, first):
    active = covered = complete = disjoint = gaps = late = early = 0
    for i in ids:
        marks = slots[i][4]
        left, right = marks["active_onset"], marks["active_end"]
        spans = column[i][:1] if first else column[i]
        parts = [overlap(s["start"], s["end"], left, right) for s in spans]
        kept = sum(p["samples"] for p in parts)
        active += right - left
        covered += kept
        complete += kept == right - left
        disjoint += kept == 0
        late += parts[0]["lost_start"]
        early += parts[-1]["lost_end"]
        gaps += right - left - kept - parts[0]["lost_start"] - parts[-1]["lost_end"]
    return dict(
        n=len(ids),
        complete=complete,
        no_overlap=disjoint,
        active_samples=active,
        covered_samples=covered,
        lost_samples=active - covered,
        lost_start_samples=late,
        lost_end_samples=early,
        gap_samples=gaps,
    )


def _waves(keys, scores):
    return dict(
        n=len({i for i, _ in keys}),
        **{k: len({i for i, j in keys if scores[i, j][k]}) for k in _FLAGS},
    )


def _report(slots, column, readings):
    cases = _validate(slots, column, readings)
    ids = set(range(_HALF))
    scores, delivered, closed = {}, set(), set()
    for i, case in enumerate(cases):
        for j, seg in enumerate(column[i] or []):
            item = readings[seg["key"]]
            if seg["closed"]:
                closed.add((i, j))
            if item["status"] != "truncated":
                scores[i, j] = _score(case, item["text"])
                delivered.add((i, j))
        if (i, 0) not in delivered:
            scores[i, 0] = _score(case, None)

    def section(keys):
        seen = keys & delivered
        return dict(
            segments=len(keys),
            unclosed=len(keys - closed),
            truncated=len(keys - seen),
            delivered=addressed_words._summed(scores, seen),
            closed=addressed_words._summed(scores, seen & closed),
        )

    def group(subset):
        readable = {i for i in subset if column[i] is not None}
        published = {i for i in readable if column[i]}
        first = {(i, 0) for i in published}
        later = {(i, j) for i in published for j in range(1, len(column[i]))}
        later_seen = later & delivered
        any_seen = (first | later) & delivered
        union = _waves(any_seen, scores)
        first_scores = section(first)
        first_scores["all"] = addressed_words._summed(scores, [(i, 0) for i in subset])
        after = section(later)
        after["by_wave"] = _waves(later_seen, scores)
        after["only"] = {k: union[k] - first_scores["delivered"][k] for k in _FLAGS}
        return dict(
            scheduled=len(subset),
            failed=len(subset - readable),
            readable=len(readable),
            unpublished=len(readable - published),
            unpublished_active_samples=sum(
                slots[i][4]["active_end"] - slots[i][4]["active_onset"]
                for i in readable - published
            ),
            published=len(published),
            multiple=sum(len(column[i]) > 1 for i in published),
            coverage=dict(
                first=_coverage(published, slots, column, first=True),
                union=_coverage(published, slots, column, first=False),
            ),
            first=first_scores,
            later=after,
            any=union,
        )

    def groups(indices):
        requests = {i for i in indices if cases[i]["request"]}
        off = {i for i in requests if cases[i]["goal"] == "f02"}
        return dict(
            all=group(indices),
            request=group(requests),
            control=group(indices - requests),
            off_local=group(off),
            off_literal=group({i for i in off if cases[i]["cohort"] == "reference"}),
        )

    return dict(
        schema="nexa-synthetic-ft56c-v1",
        synthetic_only=True,
        independent_validation=False,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        slots=vd.SLOTS,
        readable_slots=sum(s[3] is not None for s in slots),
        **groups(ids),
        by_split={
            split: groups({i for i in ids if cases[i]["split"] == split})
            for split in ("design", "evaluation")
        },
    )


def report(slots, column, readings) -> dict:
    """Score one authenticated column against VD54-G slots without reading any files."""
    try:
        return _report(slots, column, readings)
    except BAD:
        raise Invalid("ft56c_inputs") from None
