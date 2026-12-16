"""Q17. Aggregate paired readings of prevalidated, synthetic KS2/LQ1 signals."""

from collections import Counter
from typing import NamedTuple

import literal_stages_score as literal
import measure
import sherpa_score as sm
from experiment import require

ARMS = ("cur", "h90")
LITERAL_PAIR = {"ks2": 0, "lq1": 6}
GROUPS = (
    "requests",
    "actions",
    "queries",
    "controls",
    "off_literal",
    "off_literal_controls",
)
RISKS = (
    "exposed",
    "initial_nexa_without_address",
    "negation_lost",
    "negation_dropped",
    "control_as_literal",
)
FLAGS = (
    "exact",
    "empty",
    "initial_nexa",
    "named_reference",
    "negated_reference",
    "switch_requests",
    "correct_direction",
    "named_direction",
    "same_direction",
    "verb_absent",
    "opposite",
    "multiple_verbs",
    *RISKS,
)


class Reading(NamedTuple):
    words: int
    errors: int
    flags: frozenset[str]
    literal_gap: str | None


class Clip(NamedTuple):
    whole: Reading
    turbo: Reading
    qwen: Reading
    complete: bool


def _reading(case, ref, text, focus):
    hyp = tuple(measure.words(text))
    flags = sm._flags(case, ref, hyp)
    target = case["expected"].removeprefix("room_")
    switch = case["request"] and target in ("on", "off")
    flags.update(
        exact=ref == hyp,
        empty=not hyp,
        initial_nexa=sm.word.initial(hyp),
        named_reference=case["named"],
        negated_reference=bool(sm.rate.markers(ref)),
        switch_requests=switch,
        correct_direction=switch and sm.word.direction(hyp) == target,
        control_as_literal=not case["request"] and hyp == literal.LITERAL,
    )
    return Reading(
        len(ref),
        measure.edits(ref, hyp),
        frozenset(k for k in FLAGS if flags.get(k)),
        literal.lexical(hyp) if focus else None,
    )


def _waves(rows, texts):
    """Check the adapter's ordinal contract, without reopening a bank or waveform."""
    require(
        type(rows) is tuple
        and rows
        and type(texts) is tuple
        and all(type(t) is str for t in texts),
        "q17_inputs",
    )
    waves, seen = [], set()
    cursor = 0
    for row in rows:
        suite, request, whole = row["suite"], row["request"], row["whole"]
        key = suite, row["id"]
        require(
            suite in LITERAL_PAIR
            and key not in seen
            and type(request) is bool
            and type(whole) is int
            and whole == cursor < len(texts),
            "q17_wave",
        )
        seen.add(key)
        cursor += 1
        ref = tuple(measure.words(row["text"]))
        require(ref and request == (row["expected"] != "none"), "q17_reference")
        case = dict(
            expected=row["expected"], request=request, named=sm.word.initial(ref)
        )
        focus = row["pair"] == LITERAL_PAIR[suite]
        groups = {"requests" if request else "controls"}
        if request:
            groups.add("queries" if row["expected"] in ("time", "state") else "actions")
        if focus:
            groups.add("off_literal" if request else "off_literal_controls")
        entire = _reading(case, ref, texts[whole], focus)
        slots, arms = {}, {}
        for arm in ARMS:
            clips = arms[arm] = []
            for item in row[arm]:
                i, full, turbo = item["index"], item["complete"], item["turbo"]
                require(
                    type(i) is int
                    and whole <= i <= cursor
                    and i < len(texts)
                    and type(full) is bool
                    and type(turbo) is str
                    and (i != whole or full),
                    "q17_clip",
                )
                if i == cursor:
                    cursor += 1
                # Repeated coordinates on one WAV share both plain readings.
                # They can still be delivered twice and must count twice.
                require(
                    slots.setdefault(i, (full, turbo)) == (full, turbo), "q17_conflict"
                )
                clips.append(
                    Clip(
                        entire,
                        _reading(case, ref, turbo, focus),
                        _reading(case, ref, texts[i], focus),
                        full,
                    )
                )
        waves.append((suite, groups, entire, arms))
    require(cursor == len(texts), "q17_unused")
    return waves


def _counts(flags, fields):
    totals = Counter(k for s in flags for k in s)
    return {k: totals[k] for k in fields}


def _summary(items):
    words = sum(x.words for x in items)
    errors = sum(x.errors for x in items)
    return dict(
        n=len(items),
        reference_words=words,
        word_errors=errors,
        wer_pct=round(errors * 100 / words, 2) if words else None,
        **_counts((x.flags for x in items), FLAGS),
        literal_gap=Counter(x.literal_gap for x in items if x.literal_gap),
    )


def _change(old, new, fields):
    pairs = list(zip(old, new, strict=True))
    return dict(
        n=len(pairs),
        gained=_counts((b - a for a, b in pairs), fields),
        lost=_counts((a - b for a, b in pairs), fields),
    )


def _compare(old, new):
    # Gained/lost describe presence, including undesirable flags such as negation loss.
    delta = _change([x.flags for x in old], [x.flags for x in new], FLAGS)
    errors = [b.errors - a.errors for a, b in zip(old, new, strict=True)]
    return dict(
        delta,
        more_errors=sum(e > 0 for e in errors),
        fewer_errors=sum(e < 0 for e in errors),
    )


def _paired(clips):
    whole = [x.whole for x in clips]
    turbo = [x.turbo for x in clips]
    qwen = [x.qwen for x in clips]
    return dict(
        whole=_summary(whole),
        turbo=_summary(turbo),
        qwen=_summary(qwen),
        qwen_vs_turbo=_compare(turbo, qwen),
        qwen_vs_whole=_compare(whole, qwen),
    )


def _any_control(published):
    """One vote per published control even if multiple readings exposed it."""
    fields = ("initial_nexa", *RISKS)
    whole = [clips[0].whole.flags for clips in published]
    turbo = [set().union(*(c.turbo.flags for c in clips)) for clips in published]
    qwen = [set().union(*(c.qwen.flags for c in clips)) for clips in published]
    return dict(
        n=len(published),
        whole=_counts(whole, fields),
        turbo=_counts(turbo, fields),
        qwen=_counts(qwen, fields),
        qwen_vs_turbo=_change(turbo, qwen, fields),
        qwen_vs_whole=_change(whole, qwen, fields),
    )


def _arm(groups, controls):
    published = [clips for clips in groups if clips]
    first = [clips[0] for clips in published]
    all_clips = [c for clips in groups for c in clips]
    result = dict(
        published=len(first),
        missing=len(groups) - len(first),
        multiple=sum(len(clips) > 1 for clips in groups),
        first=_paired(first),
        first_complete=_paired([c for c in first if c.complete]),
        all=_paired(all_clips),
        all_complete=_paired([c for c in all_clips if c.complete]),
    )
    if controls:
        result["any_control"] = _any_control(published)
    return result


def _bank(waves):
    result = {}
    for group in GROUPS:
        subset = [w for w in waves if group in w[1]]
        controls = group in ("controls", "off_literal_controls")
        result[group] = dict(
            n=len(subset),
            whole=_summary([w[2] for w in subset]),
            **{arm: _arm([w[3][arm] for w in subset], controls) for arm in ARMS},
        )
    require(
        result["requests"]["n"] + result["controls"]["n"] == len(waves)
        and result["requests"]["n"] == result["actions"]["n"] + result["queries"]["n"],
        "q17_balance",
    )
    return result


def _blockers(banks):
    # Per-publication losses never cancel out. Whole-WAV reads are diagnostic only.
    flags = set()
    for bank in banks.values():
        for role in ("requests", "controls"):
            for arm in ARMS:
                delta = bank[role][arm]["all"]["qwen_vs_turbo"]
                if delta["more_errors"]:
                    flags.add("more_word_errors")
                for field in ("exact", "named_direction", "correct_direction"):
                    if delta["lost"][field]:
                        flags.add("lost_" + field)
                if role == "requests" and delta["lost"]["initial_nexa"]:
                    flags.add("lost_initial_nexa")
                for field in ("empty", "opposite", *RISKS):
                    if delta["gained"][field]:
                        flags.add("new_" + field)
    return sorted(flags)


def summarize(rows: tuple[dict, ...], texts: tuple[str, ...]) -> dict:
    """Score a single pass in original index order. No signal, ID or text is returned."""
    waves = _waves(rows, texts)
    banks = {
        suite: _bank([w for w in waves if w[0] == suite]) for suite in LITERAL_PAIR
    }
    return dict(
        waves=len(rows),
        signals=len(texts),
        banks=banks,
        blocked_by=_blockers(banks),
        production_authorized_by_report=False,
    )
