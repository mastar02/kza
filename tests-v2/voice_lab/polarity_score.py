"""VP1-S: in-memory acoustic polarity comparison on externally verified anchors."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

import corpus
import experiment as exp
import measure
import name_controls as controls
import nbest
import phase_repeat_inputs as anchors
import rate_views as rate
from experiment import require
from third_vote_report import SWITCH_VERBS, words
from word_context_inputs import BANKS

THRESHOLD = 0.90
DIRECTIONS = ("on", "off")
SWITCHES = (*DIRECTIONS, "room_on", "room_off")
OUTPUTS = (*DIRECTIONS, "reject")
IDENTITY = {"id", "clip", "pcm_f32le_sha256"}
COMMON = IDENTITY | {"sha256", "samples", "reference", "neutral", "original_row_sha256"}
VETOES = ("inversion", "new_exposure", "cut_emission", "lost", "new_outside")
SEGMENTS = ("explicit_cut", "start_late_100ms", "early_end", "multiple_publications")
HEX = re.compile("[0-9a-f]{64}")


def _prediction(row, anchor, seen):
    require(
        type(row) is dict
        and row.keys() == IDENTITY | {"p"}
        and type(row["id"]) is str
        and type(row["clip"]) is int
        and type(row["pcm_f32le_sha256"]) is str
        and all(row[k] == anchor[k] for k in IDENTITY),
        "wrong_prediction_anchor",
    )
    probs = row["p"]
    require(
        type(probs) is dict
        and probs.keys() == set(OUTPUTS)
        and all(
            type(v) is float and math.isfinite(v) and 0 <= v <= 1
            for v in probs.values()
        )
        and math.isclose(math.fsum(probs.values()), 1.0, rel_tol=0, abs_tol=1e-7),
        "bad_probabilities",
    )
    # Identical crops must have one output, including removed contexts.
    identity = (anchor["samples"], *(probs[k] for k in OUTPUTS))
    require(
        seen.setdefault(row["pcm_f32le_sha256"], identity) == identity,
        "different_prediction_for_same_pcm",
    )
    return next((k for k in DIRECTIONS if probs[k] >= THRESHOLD), "reject")


def _anchor(anchor, native):
    fields = COMMON | {"start", "end"} if native else COMMON
    require(
        type(anchor) is dict
        and anchor.keys() == fields
        and type(anchor["id"]) is str
        and type(anchor["clip"]) is int
        and anchor["clip"] >= 0
        and type(anchor["samples"]) is int
        and 0 < anchor["samples"] <= anchors.origin.MAX_SAMPLES
        and all(
            type(anchor[k]) is str and HEX.fullmatch(anchor[k])
            for k in ("sha256", "pcm_f32le_sha256", "original_row_sha256")
        )
        and type(anchor["reference"]) is dict
        and type(anchor["neutral"]) is dict
        and rate.check_read(anchor["neutral"]) == anchor["neutral"],
        "bad_polarity_anchor",
    )


def _native(split, expected, cases):
    phrases = corpus.phrases(split)
    variants = (
        ("near", "far") if split == "tune" else ("near", "far", "pause", "overlap")
    )
    require(
        type(cases) is dict
        and len(cases) == BANKS[split]
        and cases.keys() == exp.expected_grid(split, phrases, variants),
        "bad_wave_grid",
    )
    groups = {}
    for key, case in cases.items():
        _, _, index, variant = key.split("-")
        measure.check_case(key, case)
        require(
            case["id"] == key
            and case["split"] == split
            and (case["text"], case["expected"]) == phrases[int(index)]
            and case["profile"] == variants[int(variant)]
            and HEX.fullmatch(case["sha256"])
            and all(type(case[k]) is int for k in ("samples", "onset", "end")),
            "wrong_case",
        )
        label = case["expected"]
        if label in SWITCHES:
            group = ("switch", label, label.removeprefix("room_"))
        elif case["request"]:
            group = ("outside", "other_request", None)
        else:
            group = (
                "control",
                "named_control" if case["named"] else "unnamed_control",
                None,
            )
        groups[key] = group
    counts = Counter(row["id"] for row in expected)
    order = [(k, i) for k in cases for i in range(counts[k])]
    require(
        order == [(row["id"], row["clip"]) for row in expected],
        "wrong_publication_order",
    )
    for row in expected:
        case = cases[row["id"]]
        labels = row["reference"]
        require(
            type(labels["leading_speech_cut"]) is bool
            and labels.keys() == {"text", "request", "named", "leading_speech_cut"}
            and labels["text"] == case["text"]
            and labels["request"] is case["request"]
            and labels["named"] is case["named"]
            and row["sha256"] == case["sha256"]
            and type(row["start"]) is type(row["end"]) is int
            and 0 <= row["start"] < row["end"] <= case["samples"]
            and row["end"] - row["start"] == row["samples"],
            "unbound_publication",
        )
    return groups


def _controls(expected):
    layout = [
        (stem, suffix, group, view, ending)
        for _, ending, stem in controls.grid()
        for suffix, group, view in controls.layout()
    ]
    groups = {}
    whole = {}
    for row, (stem, suffix, group, view, ending) in zip(expected, layout, strict=True):
        key = stem + suffix
        labels = rate.control_labels(
            dict(id=key, group=group, view=view, ending=ending)
        )
        require(
            row["id"] == key
            and row["clip"] == 0
            and nbest.fingerprint(row["reference"]) == nbest.fingerprint(labels),
            "wrong_control_anchor",
        )
        pcm = row["pcm_f32le_sha256"], row["samples"]
        if suffix == controls.POSITIVE:
            whole[stem] = pcm
            if ending in (0, 1):
                target = DIRECTIONS[ending]
                groups[key] = ("auxiliary", "nexa_whole_" + target, target)
            else:
                groups[key] = ("outside", "nexa_whole_other", None)
        elif view == "removed":
            require(pcm == whole[stem], "changed_removed_pair")
            groups[key] = ("removed", group + "_removed", None)
        else:
            if group in controls.NAMES:
                group = "nexa" if group == "Nexa" else "rival"
            groups[key] = ("control", group + "_" + view, None)
    return groups


def _neutral(text):
    tokens = words(text)
    verbs = [w for w in tokens if w in SWITCH_VERBS]
    name = tokens[:1] == ("nexa",)
    negated = bool(rate.markers(tokens))
    flags = set()
    if name and not verbs:
        flags.add("name_without_verb")
    if len(verbs) > 1:
        flags.add("multiple_verbs")
    if not name:
        flags.add("name_missing")
    if negated:
        flags.add("negated")
    if name and len(verbs) == 1 and not negated:
        return rate.polarity(verbs), flags
    return "reject", flags


def _segments(anchor, case, multiple):
    flags = set()
    labels = anchor["reference"]
    if case is None:
        cut = labels["view"] in ("partial", "clipped_name")
    else:
        cut = labels["leading_speech_cut"]
        if anchor["start"] > case["onset"] + 1600:
            flags.add("start_late_100ms")
        if anchor["end"] < case["end"]:
            flags.add("early_end")
        if multiple:
            flags.add("multiple_publications")
    if cut:
        flags.add("explicit_cut")
    if flags:
        flags.add("dubious_segment")
    return flags


def _observe(anchor, group, case, multiple, proposal):
    task, origin, target = group
    neutral, flags = _neutral(anchor["neutral"]["read"]["text"])
    flags.update(_segments(anchor, case, multiple))
    cut = "explicit_cut" in flags
    neutral_emitted = neutral in DIRECTIONS
    candidate_emitted = proposal in DIRECTIONS
    neutral_correct = not cut and neutral == target
    candidate_correct = not cut and proposal == target
    changed = candidate_emitted and proposal != neutral
    outcomes = dict(
        neutral_correct=neutral_correct,
        candidate_correct=candidate_correct,
        gained=candidate_correct and not neutral_correct,
        lost=neutral_correct and not candidate_correct,
        neutral_emitted=neutral_emitted,
        candidate_emitted=candidate_emitted,
        neutral_inversion=target is not None and neutral_emitted and neutral != target,
        inversion=target is not None and candidate_emitted and proposal != target,
        opposite_neutral=neutral_emitted and changed,
        cut_emission=cut and candidate_emitted,
        neutral_exposure=task == "control" and neutral_emitted,
        candidate_exposure=task == "control" and candidate_emitted,
        new_exposure=task == "control" and changed,
        new_outside=task == "outside" and changed,
    )
    flags.update(k for k, v in outcomes.items() if v)
    return dict(
        id=anchor["id"],
        clip=anchor["clip"],
        pcm_f32le_sha256=anchor["pcm_f32le_sha256"],
        origin=origin,
        task=task,
        target=target,
        neutral=neutral,
        candidate=proposal,
        flags=sorted(flags),
        vetoes=[k for k in VETOES if k in flags],
    )


def _ratio(hits, n):
    require(0 <= hits <= n, "bad_polarity_count")
    return dict(hits=hits, n=n, rate=hits / n if n else None)


def _metrics(rows):
    flags = Counter(k for row in rows for k in row["flags"])
    positives = [r for r in rows if r["target"] is not None]
    delivered = sum(r["clip"] is not None for r in positives)
    absent = sum(r["clip"] is None for r in rows)
    result = dict(
        n=len(rows),
        published=len(rows) - absent,
        no_publication=absent,
        positives=len(positives),
        positives_published=delivered,
        gained=flags["gained"],
        lost=flags["lost"],
        inversions=flags["inversion"],
        new_exposures=flags["new_exposure"],
        new_outside=flags["new_outside"],
        cut_emissions=flags["cut_emission"],
        flags=dict(flags),
    )
    for arm in ("neutral", "candidate"):
        hits = flags[arm + "_correct"]
        result[arm] = dict(
            emitted=flags[arm + "_emitted"],
            exposures=flags[arm + "_exposure"],
            correct=_ratio(hits, len(positives)),
            correct_published=_ratio(hits, delivered),
        )
    require(
        flags["gained"] - flags["lost"]
        == flags["candidate_correct"] - flags["neutral_correct"],
        "wrong_paired_balance",
    )
    return result


def _summary(rows):
    matrix = Counter(r["neutral"] + "->" + r["candidate"] for r in rows)
    require(matrix.total() == len(rows), "wrong_transition_count")
    return _metrics(rows) | dict(
        matrix=dict(matrix),
        by_signal={
            k: _metrics(subset)
            for k in ("name_without_verb", "dubious_segment", *SEGMENTS)
            if (subset := [r for r in rows if k in r["flags"]])
        },
    )


def _views(rows, groups):
    first = {r["id"]: r for r in rows if r["clip"] == 0}
    absent = []
    for key, (task, origin, target) in groups.items():
        if key not in first:
            absent.append(key)
            first[key] = dict(
                id=key,
                clip=None,
                task=task,
                origin=origin,
                target=target,
                neutral="unpublished",
                candidate="unpublished",
                flags=[],
            )
    require(
        len(first) == len(groups) and first.keys() == groups.keys(), "bad_first_grid"
    )
    waves = [first[k] for k in groups]
    result = dict(
        publications=len(rows),
        waves=len(groups),
        without_publication_ids=absent,
        all=_summary(rows),
        first=_summary(waves),
    )
    for field in ("origin", "task"):
        subsets = defaultdict(lambda: dict(all=[], first=[]))
        for view, items in (("all", rows), ("first", waves)):
            for row in items:
                subsets[row[field]][view].append(row)
        result["by_" + field] = {
            name: {view: _summary(entries) for view, entries in pair.items()}
            for name, pair in subsets.items()
        }
    return result


def _bank(split, predicted, pair, seen):
    require(type(pair) is tuple and len(pair) == 2, "bad_polarity_reference")
    expected, cases = pair
    native = split != "controls"
    require(
        type(predicted) is list
        and type(expected) is list
        and len(predicted) == len(expected) == anchors.COUNTS[split]
        and (cases is not None) is native,
        "wrong_polarity_inventory",
    )
    for anchor in expected:
        _anchor(anchor, native)
    groups = _native(split, expected, cases) if native else _controls(expected)
    counts = Counter(a["id"] for a in expected)
    rows = []
    for anchor, p in zip(expected, predicted, strict=True):
        key = anchor["id"]
        proposal = _prediction(p, anchor, seen)
        rows.append(
            _observe(
                anchor,
                groups[key],
                cases[key] if native else None,
                counts[key] > 1,
                proposal,
            )
        )
    return rows, _views(rows, groups)


def report(predictions, references):
    """Compare all four sealed grids. No inference, files or external actions."""
    require(
        type(predictions) is dict
        and type(references) is dict
        and predictions.keys() == references.keys() == anchors.COUNTS.keys(),
        "wrong_polarity_banks",
    )
    seen = {}
    rows = {}
    by_bank = {}
    try:
        for split in anchors.COUNTS:
            rows[split], by_bank[split] = _bank(
                split, predictions[split], references[split], seen
            )
    except (KeyError, ValueError, IndexError, TypeError, OverflowError):
        raise exp.Invalid("invalid_polarity_evidence") from None
    vetoes = Counter(k for bank in rows.values() for row in bank for k in row["vetoes"])
    gains = {
        s: by_bank[s]["by_origin"]["off"]["first"]["gained"]
        for s in ("tune", "holdout")
    }
    for split, count in gains.items():
        if not count:
            vetoes["no_first_off_gain_" + split] += 1
    return dict(
        schema="nexa-synthetic-polarity-score-v1",
        scope="synthetic_polarity_only",
        production_authorized_by_report=False,
        threshold=THRESHOLD,
        predictions_sha256=nbest.fingerprint(predictions),
        references_sha256=nbest.fingerprint(references),
        unique_pcm=len(seen),
        by_bank=by_bank,
        vetoes=dict(vetoes),
        off_first_gains=gains,
        passes=not vetoes,
        rows=rows,
    )
