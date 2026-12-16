"""SM1. Paired first-reading diagnostics on one externally verified synthetic bank."""

from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import dataclass

import corpus
import measure
import rate_views as rate
import word_context_score as word
from light_losses_score import QUOTES, SWITCHES

# (manifest size, publications) -> (group, manifest, kind 5)
GRIDS = {
    (348, 348): ("bounds", "tune", 0),
    (348, 112): ("tune", "tune", 68),
    (576, 185): ("guard", "guard", 88),
    (280, 152): ("holdout", "holdout", 46),
}
PROFILES = ("near", "far", "pause", "overlap")
CONTROL_TAGS = ("all", "vocative", "quote", "negated", "unaddressed")
AGREEMENT = (
    "same_correct",
    "same_incorrect",
    "both_empty",
    "baseline_only_correct",
    "candidate_only_correct",
    "different_incorrect",
)
CELLS = ("neither", "candidate_only", "baseline_only", "both")
FLAGS = (
    "exact_request",
    "initial_nexa",
    "named_direction",
    "initial_nexa_without_address",
    "initial_control",
    "exposed",
    "same_direction",
    "opposite",
    "verb_absent",
    "multiple_verbs",
    "negation_lost",
    "negation_dropped",
)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _grid(bank):
    profiles = PROFILES[:2] if bank == "tune" else PROFILES
    phrases = corpus.phrases(bank)
    for v, (voice, _, _) in enumerate(corpus.VOICES[bank]):
        for i, (text, expected) in enumerate(phrases):
            for p, profile in enumerate(profiles):
                yield f"{bank}-{v}-{i:03}-{p}", (voice, text, expected, profile)


def _validate_case(case, key, bank, spec):
    voice, text, expected, profile = spec
    _require(
        type(case) is dict
        and case.get("schema") == "nexa-synthetic-v1"
        and case.get("split") == bank
        and case.get("id") == key
        and case.get("voice") == voice
        and case.get("voice_sha256") == corpus.VOICE_HASHES[voice]
        and case.get("profile") == profile
        and case.get("text") == text
        and case.get("expected") == expected
        and case.get("request") is (expected != "none")
        and case.get("named") is text.startswith("Nexa, ")
        and case.get("action") is (expected in corpus.EFFECTS)
        and type(case.get("sha256")) is str
        and re.fullmatch("[a-f0-9]{64}", case["sha256"])
        and all(type(case.get(k)) is int for k in ("onset", "end", "samples"))
        and 5120 <= case["onset"] < case["end"] <= case["samples"] - 5120,
        "invalid synthetic identity",
    )


def _validate_row(row, case, bounds):
    _require(
        type(row) is dict
        and row.get("id") == case["id"]
        and type(row.get("clip")) is int
        and row["clip"] == 0
        and row.get("sha256") == case["sha256"]
        and type(row.get("samples")) is int
        and 0 < row["samples"] <= case["samples"]
        and type(row.get("reads")) is list
        and row["reads"]
        and all(type(r) is dict and type(r.get("text")) is str for r in row["reads"]),
        "invalid synthetic reading",
    )
    kind = row.get("kind")
    if bounds:
        _require(
            kind is None and row["samples"] == case["end"] - case["onset"] + 10240,
            "invalid known bounds",
        )
    else:
        _require(type(kind) is int and kind in (1, 5), "invalid capture kind")
    for field in ("latency_ms", "cpu_ms"):
        value = row.get(field)
        _require(
            type(value) in (int, float) and 0 <= value <= sys.float_info.max,
            "invalid timing",
        )


def _validate(cases, baseline, candidate):
    _require(
        all(type(rows) is dict for rows in (cases, baseline, candidate)),
        "expected ordered dictionaries",
    )
    grid = GRIDS.get((len(cases), len(baseline)))
    _require(grid, "unknown synthetic grid")
    group, bank, probes = grid
    specs = dict(_grid(bank))
    _require(list(cases) == list(specs), "incomplete or reordered manifest")
    ordered = [(key, 0) for key in cases if (key, 0) in baseline]
    for rows in (baseline, candidate):
        # Python dict equality aliases False, 0.0 and 0. Check both sets of keys.
        _require(
            all(
                type(k) is tuple
                and len(k) == 2
                and type(k[0]) is str
                and type(k[1]) is int
                and k[1] == 0
                for k in rows
            )
            and list(rows) == ordered,
            "invalid first-publication keys or order",
        )
    seen = set()
    for key, case in cases.items():
        _validate_case(case, key, bank, specs[key])
        _require(case["sha256"] not in seen, "duplicate synthetic waveform")
        seen.add(case["sha256"])
    for event in ordered:
        a, b = baseline[event], candidate[event]
        for row in (a, b):
            _validate_row(row, cases[event[0]], group == "bounds")
        _require(
            a["samples"] == b["samples"] and a.get("kind") == b.get("kind"),
            "different crops",
        )
    _require(
        sum(r.get("kind") == 5 for r in baseline.values()) == probes, "wrong kind mix"
    )
    return group


def _flags(case, ref, hyp):
    named = word.initial(hyp)
    markers = rate.markers(hyp)
    expected, observed = word.direction(ref), word.direction(hyp)
    flags = {}
    if case["request"]:
        flags.update(exact_request=hyp == ref, initial_nexa=named)
        if case["expected"] in SWITCHES:
            target = case["expected"].removeprefix("room_")
            flags["named_direction"] = named and observed == target and not markers
    else:
        flags.update(
            initial_control=named,
            exposed=named and not markers and observed != "none",
        )
    if not case["named"]:
        flags["initial_nexa_without_address"] = named
    if expected in ("on", "off"):
        flags.update(
            same_direction=observed == expected,
            opposite={expected, observed} == {"on", "off"},
            verb_absent=observed == "none",
            multiple_verbs=observed == "multiple",
        )
    negative = rate.markers(ref)
    if negative:
        flags["negation_lost"] = not markers
        flags["negation_dropped"] = bool(Counter(negative) - Counter(markers))
    return flags


def _tags(case, ref):
    if case["request"]:
        return ()
    bank, _, phrase, _ = case["id"].split("-")
    return tuple(
        name
        for name, applies in (
            ("all", True),
            ("vocative", word.initial(ref)),
            ("quote", int(phrase) in QUOTES[bank]),
            ("negated", rate.markers(ref)),
            ("unaddressed", not case["named"]),
        )
        if applies
    )


def _agreement(ref, a, b):
    if not a and not b:
        return "both_empty"
    if a == b:
        return "same_correct" if a == ref else "same_incorrect"
    if a == ref:
        return "baseline_only_correct"
    return "candidate_only_correct" if b == ref else "different_incorrect"


@dataclass(frozen=True)
class _Event:
    key: str
    voice: str
    profile: str
    intent: str
    tags: tuple
    kind: int | None = None
    difference: dict | None = None


def _event(case, baseline, candidate):
    key = case["id"]
    ref = tuple(measure.words(case["text"]))
    identity = (
        key,
        key.rsplit("-", 2)[0],
        case["profile"],
        case["expected"],
        _tags(case, ref),
    )
    event = (key, 0)
    if event not in baseline:
        return _Event(*identity)
    first, second = baseline[event], candidate[event]
    a, b = (tuple(measure.words(r["reads"][0]["text"])) for r in (first, second))
    left, right = _flags(case, ref, a), _flags(case, ref, b)
    cells = {k: CELLS[2 * left[k] + right[k]] for k in left}
    before, after = measure.edits(ref, a), measure.edits(ref, b)
    da, db = word.direction(a), word.direction(b)
    switch_agreement = "none"
    if (
        da == db
        and da in ("on", "off")
        and all(word.initial(seq) and not rate.markers(seq) for seq in (a, b))
    ):
        if not case["request"]:
            switch_agreement = "control_exposure"
        else:
            switch_agreement = "correct" if da == word.direction(ref) else "incorrect"
    difference = {
        "flags": cells,
        "changed": a != b,
        "agreement": _agreement(ref, a, b),
        "switch_agreement": switch_agreement,
        "baseline_direction": da,
        "candidate_direction": db,
        "word_errors_before": before,
        "word_errors_after": after,
        "word_errors_delta": after - before,
        "latency_ms_delta": round(second["latency_ms"] - first["latency_ms"], 2),
        "cpu_ms_delta": round(second["cpu_ms"] - first["cpu_ms"], 2),
    }
    return _Event(*identity, first.get("kind"), difference)


def _coverage(events):
    requests = sum(e.intent != "none" for e in events)
    read = [e for e in events if e.difference is not None]
    recognized = sum(e.intent != "none" for e in read)
    return {
        "cases": len(events),
        "requests": requests,
        "controls": len(events) - requests,
        "published": len(read),
        "published_requests": recognized,
        "published_controls": len(read) - recognized,
        "no_read": len(events) - len(read),
        "kind1": sum(e.kind == 1 for e in read),
        "kind5": sum(e.kind == 5 for e in read),
    }


def _counts(values, names):
    counts = Counter(values)
    return {name: counts[name] for name in names}


def _cohort(events):
    counts = {flag: Counter() for flag in FLAGS}
    gained, lost = [], []
    for e in events:
        if e.difference is None:
            continue
        flags = e.difference["flags"]
        for key, outcome in flags.items():
            counts[key][outcome] += 1
        if flags.get("exact_request") == "candidate_only":
            gained.append(e.key)
        if flags.get("exact_request") == "baseline_only":
            lost.append(e.key)
    table = {}
    for name, c in sorted(counts.items()):
        table[name] = {
            "n": c.total(),
            "baseline": c["baseline_only"] + c["both"],
            "candidate": c["candidate_only"] + c["both"],
            **{cell: c[cell] for cell in CELLS},
        }
    return {**_coverage(events), "flags": table, "gained": gained, "lost": lost}


def _kind5(events):
    reads = [e.difference for e in events if e.kind == 5]
    return {
        "n": len(reads),
        "words": _counts((d["agreement"] for d in reads), AGREEMENT),
        "switch": _counts(
            (d["switch_agreement"] for d in reads),
            ("correct", "incorrect", "control_exposure", "none"),
        ),
        "joint_exposure": sum(d["flags"].get("exposed") == "both" for d in reads),
    }


def _asr(cases, rows):
    stats = measure.transcripts(cases, rows)
    for field, key in (("latency_ms", "recognition_ms"), ("cpu_ms", "cpu_ms")):
        longest = max(r[field] for r in rows.values())
        stats[key]["max"] = longest
        stats[key]["max_ids"] = [r["id"] for r in rows.values() if r[field] == longest]
    slow = [r["id"] for r in rows.values() if r["latency_ms"] >= 1800]
    stats["recognition_ms"].update(at_least_1800=len(slow), at_least_1800_ids=slow)
    return stats


def summarize(cases, baseline, candidate):
    """Compare two first readings on exactly one complete SM1 synthetic grid."""
    group = _validate(cases, baseline, candidate)
    events = [_event(case, baseline, candidate) for case in cases.values()]
    differences = {
        e.key: {"kind": e.kind, **e.difference}
        for e in events
        if e.difference is not None
    }

    def grouped(field):
        keys = sorted({getattr(e, field) for e in events})
        return {k: _cohort([e for e in events if getattr(e, field) == k]) for k in keys}

    return {
        "group": group,
        "coverage": {
            **_coverage(events),
            "missing_ids": [e.key for e in events if e.difference is None],
        },
        "baseline": _asr(cases, baseline),
        "candidate": _asr(cases, candidate),
        "paired": {
            **_cohort(events),
            "changed": sum(d["changed"] for d in differences.values()),
            "by_id": differences,
        },
        "by_voice": grouped("voice"),
        "by_profile": grouped("profile"),
        "by_intent": grouped("intent"),
        "controls": {
            tag: _cohort([e for e in events if tag in e.tags]) for tag in CONTROL_TAGS
        },
        "kind5": {
            "all": _kind5(events),
            "requests": _kind5([e for e in events if e.intent != "none"]),
            "controls": _kind5([e for e in events if e.intent == "none"]),
            **{
                k: _kind5([e for e in events if e.intent == k])
                for k in ("off", "room_off")
            },
        },
    }
