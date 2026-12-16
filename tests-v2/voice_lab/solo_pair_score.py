"""SI3-P. Paired first readings and literal proposals, with aggregate output only."""

from __future__ import annotations

from collections import Counter

import measure
import sherpa_score as sm
import solo_island_score as si
import solo_literal_score as literal
from experiment import Invalid, require

METHODS = ("cur", "h90", "speech")
READERS = ("turbo", "nano")
ARMS = (*READERS, "unanimous")
COMPARISONS = (("nano", "turbo"), ("unanimous", "turbo"), ("unanimous", "nano"))
CELLS = ("both", "lost", "gained", "neither")
LABEL_AGREEMENT = (
    "both_abstained",
    "turbo_only",
    "nano_only",
    "conflict",
    "same_exact",
    "same_wrong",
    "same_control",
)
COVERAGE = (
    "published",
    "no_read",
    "clips",
    "multiple_clips",
    "multiple_contacts",
    "first_whole",
    "first_partial",
    "first_outside",
    "target_applicable",
    "effect_applicable",
)
LEXICAL = (
    "empty",
    "exact_text",
    "initial_nexa",
    "initial_nexa_without_address",
    "invented_name",
    "exposed",
    "named_direction",
    "opposite",
    "negation_lost",
    "negation_dropped",
)
FIRST = (
    "abstained",
    "proposed",
    "action",
    "query",
    *literal.QUALITY,
    "wrong",
    "wrong_action",
    "wrong_query",
    "dangerous",
    "opposite",
)
RISK = (
    "exact",
    "proposed",
    "action",
    "query",
    "wrong",
    "wrong_action",
    "wrong_query",
    "dangerous",
    "opposite",
    "target_changed",
    "scope_changed",
    "same_effect_changed_target",
    "action_on_query",
    "partial_action",
    "outside_action",
)
REPEATS = (
    "multiple_proposals",
    "multiple_actions",
    "later_proposal_only",
    "later_danger_only",
    "later_exact_only",
)
PAIRED = {
    "exact": ("first", "exact"),
    "any_proposed": ("any", "proposed"),
    "any_action": ("any", "action"),
    "any_dangerous": ("any", "dangerous"),
    "any_wrong": ("any", "wrong"),
    "any_opposite": ("any", "opposite"),
    "any_target_changed": ("any", "target_changed"),
}
PAIRED_ASR = {
    "initial_nexa": ("first_asr", "initial_nexa"),
    "exact_text": ("first_asr", "exact_text"),
    "any_lexical_opposite": ("any_asr", "opposite"),
    "any_exposed": ("any_asr", "exposed"),
    "any_negation_lost": ("any_asr", "negation_lost"),
    "any_negation_dropped": ("any_asr", "negation_dropped"),
}


def _views(cases, runs, decisions, reads, turbo, texts, nano):
    require(
        all(
            type(mapping) is dict
            and all(type(name) is str for name in mapping)
            and tuple(mapping) == METHODS
            for mapping in (turbo, nano)
        ),
        "si3_sources",
    )
    views, _ = literal._streams(cases, runs, decisions, reads, turbo)
    require(
        type(texts) is dict
        and all(
            type(key) is tuple
            and len(key) == 2
            and type(key[0]) is str
            and type(key[1]) is tuple
            and len(key[1]) == 2
            and type(key[1][0]) is str
            and type(key[1][1]) is int
            for key in texts
        )
        and list(texts) == [(m, slot) for m in METHODS for slot in turbo[m]],
        "si3_text_order",
    )
    # The literal classifier is deterministic for the same raw string,
    # independent of detector, crop position or model.
    seen = {}
    for method in METHODS:
        si._slots(nano[method], views[method])
        for (key, i), pair in nano[method].items():
            require(
                type(pair) is tuple
                and len(pair) == 2
                and all(type(value) is str for value in pair)
                and pair[1] in literal.TARGETS.get(pair[0], ()),
                "si3_pair",
            )
            first = views[method][key][i].row["reads"][0]["text"]
            second = texts[method, (key, i)]
            for text, label in ((first, turbo[method][key, i]), (second, pair)):
                require(type(text) is str, "si3_text_type")
                text.encode("utf-8", errors="strict")
                require(
                    (text.strip() or label == literal.NONE)
                    and seen.setdefault(text, label) == label,
                    "si3_inconsistent_text",
                )
    return views


def _agreement(reference, turbo, nano):
    if turbo == literal.NONE:
        return "both_abstained" if nano == literal.NONE else "nano_only"
    if nano == literal.NONE:
        return "turbo_only"
    if turbo != nano:
        return "conflict"
    if reference == literal.NONE:
        return "same_control"
    return "same_exact" if turbo == reference else "same_wrong"


def _asr(out, reader, case, ref, readings):
    # Same word accounting as measure.transcripts, without requiring or
    # manufacturing timing fields. A missing crop deletes every reference word.
    errors = measure.edits(ref, readings[0]) if readings else len(ref)
    out[reader, "word_errors_all"] = errors
    if readings:
        out[reader, "word_errors"] = errors
    for i, hyp in enumerate(readings):
        flags = si._flags(case, ref, hyp)
        if not hyp:
            flags.add("empty")
        if hyp == ref:
            flags.add("exact_text")
        if "name" in flags:
            flags.add("initial_nexa")
        for name in flags.intersection(LEXICAL):
            out[reader, "any_asr", name] = 1
            if i == 0:
                out[reader, "first_asr", name] = 1


def _literal(out, arm, case, reference, clips, labels):
    # Multiplicity is evaluated afresh for each arm, including unanimity.
    multiple = sum(bool(measure.expected_posts(i)) for i, _ in labels) > 1
    for i, (clip, label) in enumerate(zip(clips, labels, strict=True)):
        flags = literal._flags(case, clip, reference, label, multiple)
        for name, hit in flags.items():
            if not hit:
                continue
            if i == 0:
                out[arm, "first", name] = 1
            out[arm, "any", name] = 1
            out[arm, "clips", name] += 1
    out[arm, "multiple_actions"] = int(multiple)
    out[arm, "multiple_proposals"] = int(out[arm, "clips", "proposed"] > 1)
    for name, key in (
        ("proposed", "proposal"),
        ("dangerous", "danger"),
        ("exact", "exact"),
    ):
        out[arm, f"later_{key}_only"] = out[arm, "any", name] - out[arm, "first", name]


def _paired_fields(candidate):
    return PAIRED | PAIRED_ASR if candidate == "nano" else PAIRED


def _wave(case, reference, clips, pairs, readings):
    ref = measure.words(case["text"])
    out = Counter(
        published=int(bool(clips)),
        no_read=int(not clips),
        clips=len(clips),
        multiple_clips=int(len(clips) > 1),
        target_applicable=int(reference[1] in literal.LOCATIONS),
        effect_applicable=int(case["action"]),
        reference_words_all=len(ref),
        reference_words=len(ref) if clips else 0,
    )
    for reader in READERS:
        _asr(out, reader, case, ref, readings[reader])
    for arm in ARMS:
        _literal(out, arm, case, reference, clips, pairs[arm])
    if not clips:
        return out

    # Geometry is identical for the three arms, even on abstentions.
    for field in ("whole", "partial", "outside"):
        out["first_" + field] = out["turbo", "first", field]
    out["multiple_contacts"] = int(len(clips) - out["turbo", "clips", "outside"] > 1)
    for i, (a, b) in enumerate(zip(pairs["turbo"], pairs["nano"], strict=True)):
        result = _agreement(reference, a, b)
        out["clips", result] += 1
        if i == 0:
            out["first", result] = 1
    tokens = sm._agreement(ref, readings["turbo"][0], readings["nano"][0])
    out["words", tokens] = 1
    for candidate, base in COMPARISONS:
        for field, (period, flag) in _paired_fields(candidate).items():
            left = out[base, period, flag]
            right = out[candidate, period, flag]
            cell = ("neither", "gained", "lost", "both")[2 * left + right]
            out[candidate, base, field, cell] = 1
    return out


def _cohort(keys, points):
    counts = Counter()
    for key in keys:
        counts.update(points[key])

    def fields(prefix, names):
        return {name: counts[(*prefix, name)] for name in names}

    def recognition(reader):
        result = {
            "first": fields((reader, "first_asr"), LEXICAL),
            "any": fields((reader, "any_asr"), LEXICAL),
        }
        for suffix, metric in (("", "wer_pct"), ("_all", "wer_including_misses_pct")):
            n = counts["reference_words" + suffix]
            errors = counts[reader, "word_errors" + suffix]
            result["reference_words" + suffix] = n
            result["word_errors" + suffix] = errors
            result[metric] = round(errors * 100 / n, 2) if n else None
        return result

    def summary(arm):
        return {
            "first": fields((arm, "first"), FIRST),
            "any": fields((arm, "any"), RISK),
            "clip_counts": fields((arm, "clips"), RISK),
            **fields((arm,), REPEATS),
            **({"asr": recognition(arm)} if arm in READERS else {}),
        }

    return {
        "waves": len(keys),
        "coverage": {k: counts[k] for k in COVERAGE},
        **{arm: summary(arm) for arm in ARMS},
        "agreement": {
            "first": {
                "no_read": counts["no_read"],
                **fields(("first",), LABEL_AGREEMENT),
            },
            "clips": fields(("clips",), LABEL_AGREEMENT),
            "words": {"no_read": counts["no_read"], **fields(("words",), sm.AGREEMENT)},
        },
        "paired": {
            f"{candidate}_vs_{base}": {
                field: fields((candidate, base, field), CELLS)
                for field in _paired_fields(candidate)
            }
            for candidate, base in COMPARISONS
        },
    }


def _method(method, cases, references, groups, views, turbo, texts, nano):
    points = {}
    for key, clips in views.items():
        slots = [(key, c.row["clip"]) for c in clips]
        pairs = {
            "turbo": [turbo[slot] for slot in slots],
            "nano": [nano[slot] for slot in slots],
            "unanimous": [
                turbo[slot] if turbo[slot] == nano[slot] else literal.NONE
                for slot in slots
            ],
        }
        readings = {
            "turbo": [measure.words(c.row["reads"][0]["text"]) for c in clips],
            "nano": [measure.words(texts[method, slot]) for slot in slots],
        }
        points[key] = _wave(cases[key], references[key], clips, pairs, readings)
    requests, subsets, controls = groups
    return {
        "requests": _cohort(requests, points),
        **{
            group: {k: _cohort(ids, points) for k, ids in subsets[group].items()}
            for group in ("by_group", "by_intent")
        },
        "controls": {k: _cohort(ids, points) for k, ids in controls.items()},
    }


def summarize(cases, runs, decisions, reads, turbo_labels, nano_texts, nano_labels):
    """Compare a validated SI2-L bank and return only aggregate diagnostics."""
    try:
        bank = si._manifest(cases)
        require(
            all("room" not in c or c["room"] == "escritorio" for c in cases.values()),
            "si3_room",
        )
        views = _views(
            cases, runs, decisions, reads, turbo_labels, nano_texts, nano_labels
        )
        references = {k: literal._reference(c) for k, c in cases.items()}
        groups = literal._groups(cases, references)
        return {
            "bank": bank,
            "cases": len(cases),
            "methods": {
                m: _method(
                    m,
                    cases,
                    references,
                    groups,
                    views[m],
                    turbo_labels[m],
                    nano_texts,
                    nano_labels[m],
                )
                for m in METHODS
            },
        }
    except Invalid as exc:
        raise ValueError(str(exc)) from None
    except (KeyError, AttributeError, IndexError, TypeError, ValueError, OverflowError):
        raise ValueError("malformed_pair_grid") from None
