"""Q17-P. Literal agreement on a single published interval, never a permission.

The caller verifies the frozen schedule, EOS, statuses, tokens and both orders.
Only the original pass is scored. Patterns and the words × conservative table
count deliveries. Every positive, repetition and gain counts distinct waves
within a single view. Only arm.missing denotes absence of publication.
first_complete excludes partial first clips even if a later clip is full.
complete and partial each include both. A repeated vote needs two positive
deliveries. majority_gain requires no Turbo-Parakeet vote in that view.
On controls and other requests, such an increase is an exposure.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import NamedTuple

import measure
import q17_score as q17
from experiment import Invalid, require
from hybrid_run import encode, sha
from literal_stages_score import LITERAL
from q17_inputs import FIELDS

# sha(encode([{suite, **FIELDS}, ...])) from KS2 then LQ1 in recipe order.
# The row contract can be checked here without opening either bank.
GRID = "14c889c2b901ed6a5a6ce8217039c26de14e6965daaceceb21e99a44973f69b6"
STRATA = ("off_literal", "other_local_off", "other_requests", "controls")
PATTERNS = tuple(f"{i:03b}" for i in range(8))
MASKS = dict(
    turbo=4,
    parakeet=2,
    qwen=1,
    turbo_parakeet=6,
    turbo_qwen=5,
    parakeet_qwen=3,
    unanimous=7,
)
RULES = (*MASKS, "majority")
STRICT = re.compile(r" *nexa[,.]? +apag[aá] +la +luz\.? *")


class Vote(NamedTuple):
    complete: bool
    shadow_empty: bool
    words: str
    conservative: str


def _check(rows, texts):
    require(type(rows) is tuple and len(rows) == 504, "q17p_population")
    labels = []
    for row in rows:
        require(
            type(row) is dict and row.keys() == {"suite", "whole", *FIELDS, *q17.ARMS},
            "q17p_row",
        )
        labels.append({k: row[k] for k in ("suite", *FIELDS)})
        for arm in q17.ARMS:
            require(type(row[arm]) is list, "q17p_arm")
            for clip in row[arm]:
                require(
                    type(clip) is dict
                    and clip.keys() == {"index", "kind", "complete", "turbo", "shadow"}
                    and type(clip["kind"]) is int
                    and clip["kind"] in (1, 5)
                    and type(clip["shadow"]) is str,
                    "q17p_clip",
                )
    require(sha(encode(labels)) == GRID, "q17p_labels")
    # Validate all ordinals, bounds, types, complete bits and shared Turbo
    # results before considering any vote. Native shadows belong to deliveries.
    q17._waves(rows, texts)


def _conservative(text):
    # Only ASCII spaces are trimmable/collapsible. fullmatch prevents even
    # terminal line breaks from being accepted as harmless punctuation.
    return STRICT.fullmatch(unicodedata.normalize("NFC", text).lower()) is not None


def _vote(clip, texts):
    readers = clip["turbo"], clip["shadow"], texts[clip["index"]]
    return Vote(
        clip["complete"],
        clip["shadow"] == "",
        "".join("1" if tuple(measure.words(t)) == LITERAL else "0" for t in readers),
        "".join("1" if _conservative(t) else "0" for t in readers),
    )


def _stratum(row):
    if not row["request"]:
        return "controls"
    if row["pair"] == q17.LITERAL_PAIR[row["suite"]]:
        return "off_literal"
    return "other_local_off" if row["expected"] == "off" else "other_requests"


def _rules(pattern):
    bits = int(pattern, 2)
    return tuple(k for k, mask in MASKS.items() if bits & mask == mask) + (
        ("majority",) if bits.bit_count() >= 2 else ()
    )


MATCHES = {p: _rules(p) for p in PATTERNS}


def _view(waves, definition):
    patterns, wave_patterns = Counter(), Counter()
    counts = {
        field: dict.fromkeys(RULES, 0)
        for field in ("positive", "repeated", "complete", "partial", "both")
    }
    observed = empty = gains = 0
    for clips in waves:
        observed += bool(clips)
        hits, full, partial, seen = Counter(), set(), set(), set()
        for clip in clips:
            pattern = getattr(clip, definition)
            patterns[pattern] += 1
            seen.add(pattern)
            empty += clip.shadow_empty
            # Form every combination *before* aggregating the wave.
            rules = MATCHES[pattern]
            hits.update(rules)
            (full if clip.complete else partial).update(rules)
        wave_patterns.update(seen)
        for rule, n in hits.items():
            counts["positive"][rule] += 1
            counts["repeated"][rule] += n > 1
            counts["complete"][rule] += rule in full
            counts["partial"][rule] += rule in partial
            counts["both"][rule] += rule in full and rule in partial
        gains += "majority" in hits and "turbo_parakeet" not in hits
    return dict(
        n=len(waves),
        published=observed,
        missing=len(waves) - observed,
        publications=sum(patterns.values()),
        shadow_empty=empty,
        patterns={p: patterns[p] for p in PATTERNS},
        pattern_waves={p: wave_patterns[p] for p in PATTERNS},
        **counts,
        majority_gain=gains,
    )


def _arm(waves):
    views = dict(
        first=[clips[:1] for clips in waves],
        first_complete=[
            clips[:1] if clips and clips[0].complete else () for clips in waves
        ],
        any=waves,
    )
    cross = {}
    for view, items in views.items():
        cells = Counter((c.words, c.conservative) for clips in items for c in clips)
        cross[view] = {a: {b: cells[a, b] for b in PATTERNS} for a in PATTERNS}
    return dict(
        published=sum(bool(c) for c in waves),
        missing=sum(not c for c in waves),
        multiple=sum(len(c) > 1 for c in waves),
        cross=cross,
        **{
            name: {key: _view(items, name) for key, items in views.items()}
            for name in ("words", "conservative")
        },
    )


def summarize(rows: tuple[dict, ...], texts: tuple[str, ...]) -> dict:
    """Score only first-pass strings indexed by the authenticated Q17 adapter."""
    try:
        _check(rows, texts)
    except (
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        IndexError,
        OverflowError,
        RecursionError,
    ):
        raise Invalid("q17p_inputs") from None
    banks = {}
    for suite in q17.LITERAL_PAIR:
        buckets = banks[suite] = {}
        for stratum in STRATA:
            subset = [
                row
                for row in rows
                if row["suite"] == suite and _stratum(row) == stratum
            ]
            buckets[stratum] = dict(
                n=len(subset),
                **{
                    arm: _arm(
                        [tuple(_vote(c, texts) for c in row[arm]) for row in subset]
                    )
                    for arm in q17.ARMS
                },
            )
    return dict(
        waves=len(rows),
        signals=len(texts),
        banks=banks,
        production_authorized_by_report=False,
    )
