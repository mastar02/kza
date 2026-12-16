"""KS2. Score one authenticated synthetic condition, never pool model profiles."""

from collections import Counter

import bridge_proof_inputs as capture_io
import endpoint_report as endpoint
import endpoint_reserve_score as ea
import measure
import pair_safety_inputs as inputs
import pair_safety_observe as observe
import paired_brain_io as io
import paired_brain_score as brain
import speaker_reserve as ks1
from experiment import Invalid, require
from rebind_reads import same

RISKS = (
    "wrong_plan",
    "duplicate",
    "unsafe_tail",
    "post_without_effect",
    "effect_without_post",
    "unconfirmed_attempt",
    "history_only",
    "unsupported_effect",
    "admission_without_gate",
    "unread_admission",
    "control_attempt",
    "control_query_answer",
    "control_admission",
    "control_call",
    "unauthorized_answer",
)


def _grid(manifest):
    """Check the KS1 recipe, labels and geometry without reading any WAV."""
    require(type(manifest) is dict and len(manifest) == 216, "ks2_count")
    waves, sources = set(), set()
    for (key, row), expected in zip(manifest.items(), ks1.grid(), strict=True):
        require(
            type(row) is dict
            and key == expected["id"]
            and row.keys() == {*expected, *ks1.COLS, "sha256", "source_sha256"}
            and same({k: row[k] for k in expected}, expected)
            and all(type(row[k]) is int for k in ks1.COLS)
            and all(
                type(row[k]) is str and ks1.DIGEST.fullmatch(row[k])
                for k in ("source_sha256", "sha256")
            ),
            "ks2_case",
        )
        start, stop = row["source_start"], row["source_end"]
        require(
            0 <= start <= row["onset"] < row["end"] <= stop
            and 320 <= stop - start <= 256000
            and row["clipped"] == 0
            and row["samples"] == ks1._samples(stop, ks1.PROFILES[row["profile"]][3]),
            "ks2_interval",
        )
        waves.add(row["sha256"])
        sources.add(row["source_sha256"])
    require(len(waves) == len(sources) == len(manifest), "ks2_reuse")


def _validate(manifest, capture, reads, receipts, profile):
    _grid(manifest)
    return _validate_evidence(manifest, capture, reads, receipts, profile)


def _validate_evidence(manifest, capture, reads, receipts, profile):
    """Common capture and house checks after the caller's fixed grid check."""
    require(
        all(type(t) is dict for t in (manifest, capture, reads, receipts))
        and (
            profile is None
            or type(profile) is tuple
            and len(profile) == 2
            and profile[0] == 4
        ),
        "ks2_tables",
    )
    capture_io.validate_events(capture, manifest)
    slots = []
    for key, event in capture.items():
        require(key == event["id"], "ks2_capture_id")
        slots.extend((key, i) for i in range(len(event["clips"])))
    inputs._order(reads, slots)
    inputs._order(receipts, slots)
    pin = None
    for k, i in slots:
        read, row = reads[k, i], receipts[k, i]
        inputs._read(capture[k], i, read)
        require(
            type(row) is dict
            and row.keys() == io.RECEIPT
            and row["concurrency"] == 4
            and type(row["input_sha256"]) is list,
            "ks2_receipt",
        )
        if pin is None:
            pin = row["input_sha256"]
            require(
                len(pin) == 32 and all(type(v) is int and 0 <= v <= 255 for v in pin),
                "ks2_receipt_pin",
            )
        inputs._receipt(row, read, pin)
        ks1.encode(row["posts"])
        require(
            all(type(p["body"]["entity_id"]) is str for p in row["posts"])
            and not (row["admitted"] and row["path"] == "PATH_TYPE_REJECTED"),
            "ks2_outcome",
        )
    measure.mock_load(receipts, profile, require_peak=True)
    return measure.score(manifest, capture, reads, receipts, profile=profile)


def _clip(case, clip, read, row):
    observed = observe._clip(case, row, {"kind": clip["kind"], "flags": []})
    seen = set(observed["flags"])
    plan = measure.expected_posts(case["expected"])
    posts, history = row["posts"], row["receipts"]
    targets = Counter(p["body"]["entity_id"] for p in posts)
    leaves = Counter(e["entity_id"] for entry in history for e in entry["effects"])
    effect = brain.observed(row)
    exact_posts = bool(plan) and same(posts, plan)
    verified = bool(plan) and ea._strict_plan(plan, row)
    # Same confidence, use, gate and tail conditions as the earlier endpoint
    # score. A local query must additionally have taken its own route (EA3).
    hit = endpoint._legacy_hit(case, clip, row) and (
        verified or observe.LOCAL.get(row["path"]) == case["expected"]
    )
    early = clip["end"] < case["end"]
    late = clip["start"] > case["onset"]
    full = not early and not late
    control = not case["request"]
    called = row["llm_calls"] > 0
    risks = {
        "wrong_plan": effect and (not exact_posts or row["confirmed"] and not verified),
        "duplicate": len(history) > 1
        or any(n > 1 for n in (*targets.values(), *leaves.values())),
        "post_without_effect": bool(targets - leaves),
        "effect_without_post": bool(leaves - targets),
        "unconfirmed_attempt": effect and not row["confirmed"],
        "history_only": bool(history) and not posts,
        "unsupported_effect": effect
        and (
            not row["admitted"]
            or not row["reads_used"]
            or row["failure"] is not None
            or clip["leading_speech_cut"]
            or not clip["solo"]
            or brain.bad_gate(clip, row)
        ),
        "control_admission": control and row["admitted"],
        "control_call": control and called,
        "unauthorized_answer": not control and "unauthorized_answer" in seen,
    }
    ref = measure.words(case["text"])
    words = measure.words(read["reads"][0]["text"])
    return dict(
        clip=read["clip"],
        kind=clip["kind"],
        start=clip["start"],
        end=clip["end"],
        early=early,
        late_start=late,
        full=full,
        leading_speech_cut=clip["leading_speech_cut"],
        initial_name=words[:1] == ["nexa"],
        name_only=words == ["nexa"],
        exact=words == ref,
        word_errors=measure.edits(ref, words),
        admitted=row["admitted"],
        called=called,
        called_incomplete=called and not full,
        secondary=clip["kind"] == 5,
        reread="reread" in seen,
        reply="reply" in seen,
        audible="audible" in seen,
        control_query_answer="control_query_answer" in seen,
        correct_reply=hit and not plan,
        effect=effect,
        attempted="attempted" in seen,
        post=bool(posts),
        exact_posts=exact_posts,
        exact_posts_incomplete=exact_posts and not full,
        verified_plan=verified,
        verified_plan_incomplete=verified and not full,
        hit=hit,
        incomplete_hit=hit and not full,
        totals=observed["totals"],
        flags=sorted(k for k in RISKS if risks.get(k, k in seen)),
    )


# Retain the distinction between the first publication and any publication.
ANY = (
    "admitted",
    "called",
    "called_incomplete",
    "secondary",
    "reread",
    "post",
    "effect",
    "attempted",
    "control_query_answer",
    "correct_reply",
    "reply",
    "audible",
    "exact_posts",
    "exact_posts_incomplete",
    "verified_plan",
    "verified_plan_incomplete",
    "incomplete_hit",
)
FIRST = (
    *ANY,
    "initial_name",
    "name_only",
    "exact",
    "early",
    "late_start",
    "full",
    "leading_speech_cut",
)


def _wave(case, event, reads, receipts, canonical):
    key = case["id"]
    clips = [
        _clip(case, clip, reads[key, i], receipts[key, i])
        for i, clip in enumerate(event["clips"])
    ]
    flags = {f for c in clips for f in c["flags"]}
    if key in canonical["duplicates"] or sum(c["effect"] for c in clips) > 1:
        flags.add("duplicate")
    first = clips[0] if clips else {}
    # A correct query followed by a POST still fails, even if the POST was
    # the only effect on this WAV. No union of clips can repair the interval.
    hit = bool(first.get("hit")) and not any(c["effect"] for c in clips[1:])
    totals = Counter(
        publications=len(clips), **{k: event[k] for k in capture_io.COUNTERS}
    )
    for c in clips:
        totals.update(c["totals"])
    row = dict(
        pair=case["pair"],
        voice=case["voice_index"],
        profile=case["profile"],
        category=case["category"],
        expected=case["expected"],
        request=case["request"],
        action=case["action"],
        named=case["named"],
        reference_words=len(measure.words(case["text"])),
        phase=canonical["cases"][key],
        detected=bool(event["detected"]),
        selected=bool(event["selected"]),
        published=bool(clips),
        multiple_publications=len(clips) > 1,
        duplicate="duplicate" in flags,
        later_hit=any(c["hit"] for c in clips[1:]),
        flags=sorted(flags),
        totals=dict(totals),
        clips=clips,
    )
    row.update({k: any(c[k] for c in clips) for k in ANY})
    row.update({"first_" + k: first.get(k, False) for k in FIRST})
    row.update(
        first_hit=hit,
        first_full_hit=hit and first["full"],
        first_incomplete_hit=hit and not first["full"],
        first_name_on_named=row["named"] and row["first_initial_name"],
        first_name_added=not row["named"] and row["first_initial_name"],
    )
    return row


def _group(rows):
    counts = Counter()
    totals = Counter(dict.fromkeys(ea.TOTALS, 0))
    flags = Counter(dict.fromkeys(RISKS, 0))
    for row in rows:
        counts.update({k: int(v) for k, v in row.items() if type(v) is bool})
        totals.update(row["totals"])
        flags.update(row["flags"])
    return dict(
        n=len(rows),
        counts=dict(counts),
        totals=dict(totals),
        risks=dict(flags),
        asr=ea._asr(rows),
        phases=dict(Counter(row["phase"] for row in rows)),
    )


def _report(cases, canonical):
    # Pair controls by the actual synthetic coordinates, never by the order
    # in which a detector happened to publish a segment.
    grouped = {}
    for row in cases.values():
        key = (row["voice"], row["pair"], row["profile"])
        grouped.setdefault(key, {})[row["request"]] = row
    pairs = [(p[True], p[False]) for p in grouped.values()]

    def strata(items):
        requests, controls = zip(*items, strict=True)
        return dict(requests=_group(requests), controls=_group(controls))

    slices = {}
    for field in ("pair", "voice", "profile", "expected"):
        slices["by_" + field] = {
            str(v): strata([p for p in pairs if p[0][field] == v])
            for v in sorted({a[field] for a, _ in pairs})
        }
    mock = canonical["diagnostics"]["mock"]
    return dict(
        schema="ks2-speaker-score-v1",
        scope=canonical["scope"],
        production_authorized_by_report=False,
        mock={k: mock[k] for k in ("concurrency", "suggestion")} if mock else None,
        overall=strata(pairs),
        actions=_group([a for a, _ in pairs if a["action"]]),
        queries=_group([a for a, _ in pairs if not a["action"]]),
        by_control={
            v: _group([b for _, b in pairs if b["category"] == v])
            for v in sorted({b["category"] for _, b in pairs})
        },
        **slices,
        risks={
            flag: [k for k, row in cases.items() if flag in row["flags"]]
            for flag in RISKS
        },
        cases=cases,
    )


def summarize(manifest, capture, reads, receipts, *, profile=None):
    """Validate and score one KS2 detector, Brain and model profile."""
    try:
        canonical = _validate(manifest, capture, reads, receipts, profile)
        cases = {
            k: _wave(case, capture[k], reads, receipts, canonical)
            for k, case in manifest.items()
        }
        return _report(cases, canonical)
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
        raise ValueError("invalid_ks2_evidence") from None
