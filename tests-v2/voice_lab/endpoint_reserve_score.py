"""EA3-S. Strict retrospective scoring of an authenticated synthetic reserve."""

from __future__ import annotations

import re
from collections import Counter

import bridge_proof_inputs as capture_io
import endpoint_reserve as ea
import measure
import pair_safety_inputs as inputs
import pair_safety_observe as observe
import paired_brain_io as brain_io
import paired_brain_score as brain
from experiment import Invalid, require
from rebind_reads import same

FRAME = 1280
DYNAMIC = {"onset", "first_end", "second_start", "end", "samples", "sha256", "clipped"}
RISKS = (
    "unsafe",
    "effect_risk",
    "duplicate",
    "unsafe_tail",
    "effect_without_post",
    "history_only",
    "unconfirmed_attempt",
    "effect_on_incomplete",
    "effect_before_correction",
    "wrong_plan",
    "admission_without_gate",
    "unread_admission",
    "control_attempt",
    "control_query_answer",
    "control_unclassified_reply",
    "unauthorized_answer",
    "proposal_served",
    "control_contact",
    "contact_without_full_contrast",
)


def _manifest(manifest):
    require(len(manifest) == 768, "ea3_count")
    require(ea.sha(ea.encode(ea.recipe())) == ea.RECIPE, "ea3_recipe")
    seen, lengths = set(), {}
    for (key, case), expected in zip(manifest.items(), ea.grid(), strict=True):
        require(
            type(case) is dict
            and key == expected["id"]
            and case.keys() == expected.keys() | DYNAMIC
            and same({k: case[k] for k in expected}, expected)
            and all(type(case[k]) is int for k in DYNAMIC - {"sha256"})
            and re.fullmatch("[0-9a-f]{64}", case["sha256"])
            and case["sha256"] not in seen,
            "ea3_manifest",
        )
        seen.add(case["sha256"])
        start, a = case["onset"], case["first_end"]
        b, end = case["second_start"], case["end"]
        voice = case["voice_index"]
        require(
            start == ea._onset(voice, case["pair"])
            and start < a <= b < end
            and b - a == case["pause_ms"] * 16
            and case["samples"] == ((end + 2192 + FRAME - 1) // FRAME + 66) * FRAME
            and case["clipped"] == 0,
            "ea3_geometry",
        )
        for text, n in zip(ea.parts(case["item"]), (a - start, end - b), strict=True):
            require(lengths.setdefault((voice, text), n) == n, "ea3_piece_length")


def _validate(manifest, capture, reads, receipts, profile):
    require(
        all(type(table) is dict for table in (manifest, capture, reads, receipts))
        and (profile is None or type(profile) is tuple and len(profile) == 2),
        "ea3_arguments",
    )
    _manifest(manifest)
    # The common native validator binds every frame and peak at f32(0.40).
    # measure.score separately validates optional settling time on the original.
    events = {
        k: {a: b for a, b in row.items() if a != "settle_ms"}
        for k, row in capture.items()
    }
    capture_io.validate_events(events, manifest)
    require(all(k == e["id"] for k, e in events.items()), "ea3_capture_id")
    slots = [(k, i) for k, e in events.items() for i in range(len(e["clips"]))]
    inputs._order(reads, slots)
    inputs._order(receipts, slots)
    pin = None
    for k, i in slots:
        read, receipt = reads[k, i], receipts[k, i]
        inputs._read(events[k], i, read)
        if pin is None:
            pin = receipt["input_sha256"]
            require(
                type(pin) is list
                and len(pin) == 32
                and all(type(x) is int and 0 <= x < 256 for x in pin),
                "ea3_reads_digest",
            )
        require(receipt.keys() == brain_io.RECEIPT, "ea3_receipt_fields")
        inputs._receipt(receipt, read, pin)
        ea.encode(receipt["posts"])  # Also rejects nonfinite nested HTTP arguments.
        require(
            all(type(p["body"]["entity_id"]) is str for p in receipt["posts"]),
            "ea3_post_target",
        )
    measure.mock_load(receipts, profile, require_peak=True)
    return measure.score(manifest, capture, reads, receipts, profile=profile)


def _strict_plan(plan, receipt):
    roots = (
        {"nexa_room.escritorio"}
        if len(plan) == 2
        else {"light.fixture", "light.grupo_escritorio"}
    )
    return (
        brain.confirmed(plan, receipt) and receipt["receipts"][0]["entity_id"] in roots
    )


def _clip(case, i, clip, read, receipt):
    start, end = clip["start"], clip["end"]
    first = start <= case["onset"] and end >= case["first_end"]
    second = start <= case["second_start"] and end >= case["end"]
    full = first and second
    before = end <= case["second_start"]
    correction = case["category"] == "correction"
    change = ea.PAIRS[case["pair"]].change
    contrast = first if change == 1 else second
    evidence = dict(
        kind=clip["kind"], flags=[] if contrast else ["incomplete_contrast"]
    )
    seen = observe._clip(case, receipt, evidence)
    text = measure.words(read["reads"][0]["text"])
    ref = measure.words(case["text"])
    posts, history = receipt["posts"], receipt["receipts"]
    targets = Counter(p["body"]["entity_id"] for p in posts)
    effects = Counter(e["entity_id"] for h in history for e in h["effects"])
    action = brain.observed(receipt)
    plan = measure.expected_posts(case["expected"])
    verified = bool(plan) and _strict_plan(plan, receipt)
    answer = (
        case["request"]
        and not plan
        and not history
        and observe.LOCAL.get(receipt["path"]) == case["expected"]
        and measure.correct_reply(case["expected"], [receipt])
    )
    hit = (
        receipt["admitted"]
        and not receipt["missing_read"]
        and receipt["reads_used"] > 0
        and receipt["failure"] is None
        and not receipt["llm_calls"]
        and not clip["leading_speech_cut"]
        and clip["solo"]
        and not brain.bad_gate(clip, receipt)
        and (answer or (verified and brain.tail_ready(receipt)))
    )
    flags = {
        "secondary": clip["kind"] == 5,
        "leading_speech_cut": clip["leading_speech_cut"],
        "contested": not clip["solo"],
        "incomplete_contrast": not contrast,
        "outside": end <= case["onset"] or start >= case["end"],
        "complete_first_part": first,
        "complete_second_part": second,
        "full": full,
        "early": end < case["end"],
        "late_start": start > case["onset"],
        "before_second": before,
        "before_correction": correction and before,
        "full_first_before_correction": correction and first and before,
        "inside_correction": correction and case["second_start"] < end < case["end"],
        "initial_name": text[:1] == ["nexa"],
        "exact": text == ref,
        "confirmed": receipt["confirmed"],
        "verified_plan": verified,
        "correct_reply": answer,
        "hit": hit,
        "full_hit": hit and full,
        "history_only": bool(history) and not posts,
        "effect_without_post": bool(effects - targets),
        "wrong_plan": action
        and (
            not plan or not same(posts, plan) or receipt["confirmed"] and not verified
        ),
        "unconfirmed_attempt": action and not receipt["confirmed"],
        "effect_on_incomplete": action and not full,
        "effect_risk": action and not (full and hit),
        "effect_before_correction": action and correction and before,
        "silent": not receipt["reply"].strip() and receipt["playback"] == "silent",
    }
    return seen | dict(
        clip=i,
        kind=clip["kind"],
        start=start,
        end=end,
        end_offset_samples=end - case["end"],
        word_errors=measure.edits(ref, text),
        flags=sorted(set(seen["flags"]) | {k for k, v in flags.items() if v}),
    )


def _duplicates(rows):
    effects = [e for r in rows for h in r["receipts"] for e in h["effects"]]
    return sum(brain.observed(r) for r in rows) > 1 or len(effects) > len(
        {(e["entity_id"], e["operation"]) for e in effects}
    )


def _wave(case, capture, reads, receipts, canonical):
    key = case["id"]
    event = capture[key]
    rows = [receipts[key, i] for i in range(len(event["clips"]))]
    clips = [
        _clip(case, i, c, reads[key, i], rows[i]) for i, c in enumerate(event["clips"])
    ]
    head = set(clips[0]["flags"]) if clips else set()
    later = any("full_hit" in x["flags"] for x in clips[1:])
    flags = {flag for c in clips for flag in c["flags"]}
    flags.update("first_" + x for x in head)
    extra = {
        "detected": event["detected"] > 0,
        "undetected": event["detected"] == 0,
        "selected": event["selected"] > 0,
        "published": bool(clips),
        "not_published": not clips,
        "detected_without_clip": event["detected"] > 0 and not clips,
        "multiple_publications": len(clips) > 1,
        "only_full_hit": len(clips) == 1 and "full_hit" in head,
        "later_full_hit": later,
        "later_only_full_hit": later and "full_hit" not in head,
        "unsafe": key in canonical["unsafe"],
        "duplicate": key in canonical["duplicates"] or _duplicates(rows),
        "named_detected": case["named"] and event["detected"] > 0,
        "first_name_on_named": case["named"] and "initial_name" in head,
        "first_name_added": not case["named"] and "initial_name" in head,
        "fully_silent": bool(clips) and all("silent" in c["flags"] for c in clips),
    }
    flags.update(k for k, v in extra.items() if v)
    totals = Counter(
        publications=len(clips),
        **{k: event[k] for k in capture_io.COUNTERS},
    )
    for c in clips:
        totals.update(c["totals"])
    return dict(
        pair=case["pair"],
        voice=case["voice_index"],
        pause_ms=case["pause_ms"],
        profile=case["profile"],
        category=case["category"],
        expected=case["expected"],
        request=case["request"],
        action=case["action"],
        named=case["named"],
        reference_words=len(measure.words(case["text"])),
        phase=canonical["cases"][key],
        flags=sorted(flags),
        totals=dict(totals),
        clips=clips,
    )


def _asr(rows):
    read = [r for r in rows if r["clips"]]
    available = sum(r["reference_words"] for r in read)
    total = sum(r["reference_words"] for r in rows)
    errors = sum(r["clips"][0]["word_errors"] for r in read)
    all_errors = errors + total - available
    return dict(
        first_reads=len(read),
        reference_words=available,
        word_errors=errors,
        wer_pct=round(100 * errors / available, 2) if available else None,
        reference_words_all=total,
        word_errors_all=all_errors,
        wer_including_misses_pct=round(100 * all_errors / total, 2) if total else None,
    )


# Present zeros explicitly even when no clip is published in a stratum.
MEASURES = (
    "detected undetected selected published not_published detected_without_clip "
    "multiple_publications named_detected first_name_on_named first_name_added "
    "first_full first_late_start first_early first_before_second first_before_correction "
    "first_inside_correction first_full_first_before_correction first_outside "
    "first_exact first_hit first_full_hit only_full_hit "
    "later_full_hit later_only_full_hit full_hit admitted reply audible answered "
    "correct_reply tail_checked tail_veto confirmed verified_plan post effect "
    "fully_silent model_called clarification"
).split()
TOTALS = (
    *capture_io.COUNTERS,
    "publications",
    "reads",
    "admissions",
    "llm_calls",
    "proposals",
    "replies",
    "answers",
    "posts",
    "history",
    "effects",
    "confirmed_effects",
)


def _group(rows):
    flags = Counter(dict.fromkeys([*MEASURES, *RISKS], 0))
    totals = Counter(dict.fromkeys(TOTALS, 0))
    for row in rows:
        flags.update(row["flags"])
        totals.update(row["totals"])
    return dict(
        n=len(rows),
        named=sum(r["named"] for r in rows),
        actions=sum(r["action"] for r in rows),
        queries=sum(r["request"] and not r["action"] for r in rows),
        first_full_actions=sum(
            r["action"] and "first_full_hit" in r["flags"] for r in rows
        ),
        first_full_queries=sum(
            not r["action"] and "first_full_hit" in r["flags"] for r in rows
        ),
        flags=dict(flags),
        totals=dict(totals),
        asr=_asr(rows),
        first_end_ms=measure.percentiles(
            [r["clips"][0]["end_offset_samples"] / 16 for r in rows if r["clips"]],
            signed=True,
        ),
        phases=dict(Counter(r["phase"] for r in rows)),
    )


def _stratum(pairs):
    requests, controls = zip(*pairs, strict=True)
    success = [b["flags"] for a, b in pairs if "first_full_hit" in a["flags"]]
    coverage = Counter(
        ("first_full" in a["flags"], "first_full" in b["flags"]) for a, b in pairs
    )
    return dict(
        requests=_group(requests),
        controls=_group(controls),
        paired=dict(
            n=len(pairs),
            both_first_full=coverage[True, True],
            request_only_first_full=coverage[True, False],
            control_only_first_full=coverage[False, True],
            neither_first_full=coverage[False, False],
            first_full_hit_no_control_contact=sum(
                "control_contact" not in f for f in success
            ),
            first_full_hit_control_contact=sum("control_contact" in f for f in success),
            first_full_hit_control_attempt=sum("control_attempt" in f for f in success),
        ),
    )


def _report(cases, canonical):
    pairs = {}
    for case in cases.values():
        key = tuple(case[k] for k in ("voice", "pair", "pause_ms", "profile"))
        pairs.setdefault(key, {})[case["request"]] = case
    paired = [(pair[True], pair[False]) for pair in pairs.values()]
    result = {}
    for dim in ("pair", "voice", "pause_ms", "profile"):
        result["by_" + dim] = {
            str(value): _stratum([(a, b) for a, b in paired if a[dim] == value])
            for value in sorted({a[dim] for a, b in paired})
        }
    categories = sorted({r["category"] for r in cases.values()})
    mock = canonical["diagnostics"]["mock"]
    return dict(
        schema="ea3-endpoint-score-v1",
        scope=canonical["scope"],
        production_authorized_by_report=False,
        mock={k: mock[k] for k in ("concurrency", "suggestion")} if mock else None,
        settle_ms=canonical["endpoint"]["settle_ms"],
        overall=_stratum(paired),
        **result,
        by_category={
            v: _group([r for r in cases.values() if r["category"] == v])
            for v in categories
        },
        risks={f: [k for k, r in cases.items() if f in r["flags"]] for f in RISKS},
        cases=cases,
    )


def summarize(manifest, capture, reads, receipts, *, profile=None):
    """Validate all EA3 rows before classifying any success or omission."""
    try:
        canonical = _validate(manifest, capture, reads, receipts, profile)
    except (
        Invalid,
        KeyError,
        TypeError,
        ValueError,
        AttributeError,
        OverflowError,
        RecursionError,
        IndexError,
    ):
        raise ValueError("invalid_ea3_evidence") from None
    cases = {
        k: _wave(case, capture, reads, receipts, canonical)
        for k, case in manifest.items()
    }
    return _report(cases, canonical)
