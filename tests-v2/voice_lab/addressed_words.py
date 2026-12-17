"""BA15-W. Aggregate both offline Turbo reads of the same synthetic crop.

The caller authenticates waveforms, source intervals, columns and provenance.
The ASR record binds a wave hash and crop length, not an absolute offset.
No decision, receipt or extra verification is inferred from the transcript.

As in measure.transcripts, 'all' treats an unpublished reference as deletions.
'delivered' includes every publication, even a partial crop or an empty read.
Use the latter to count lost markers on observed reads. Each marker is tested
independently after measure.words normalization (cancelá -> cancela). A quoted
name promoted to first position counts as an initial name without invocation.
Timings are per offline call. The second call prepends 320 ms of zeros and
is neither a second detector nor evidence that Brain requested a reread.
"""

from collections import Counter

import addressed_bank as bank
import addressed_consistency as consistency
import addressed_effects as effects
import bridge_proof_inputs as capture
import live_effects as live
import measure
from experiment import Invalid, require
from hybrid_run import encode
from ma1_score import ERRORS

FOCUS = ("requests", "local_off", "off_literal")
READS = (("first", "latency_ms"), ("reread_320", "reread_ms"))


def _column(cases, events, reads):
    require(
        type(events) is dict
        and list(events) == list(cases)
        and all(
            type(e) is dict and e["id"] == k and len(e["clips"]) <= 1
            for k, e in events.items()
        ),
        "ba15_word_events",
    )
    capture.validate_events(events, cases)
    slots = [(k, 0) for k, e in events.items() if e["clips"]]
    decoded = live._index(reads, slots)
    # An empty list is meaningful only if the entire arm published nothing.
    if reads:
        consistency._column(b"".join(map(encode, reads)))
    for (key, _), row in decoded.items():
        event = events[key]
        live.ba._read(row, event, event["clips"][0])
    return {key: row for (key, _), row in decoded.items()}


def _metrics(ref, hyp):
    named = ref[:1] == ["nexa"]
    initial = hyp[:1] == ["nexa"]
    lost_no = "no" in ref and "no" not in hyp
    lost_cancel = "cancela" in ref and "cancela" not in hyp
    return dict(
        n=1,
        reference_words=len(ref),
        word_errors=measure.edits(ref, hyp),
        exact=int(ref == hyp),
        named_reference=int(named),
        initial_nexa=int(initial),
        initial_nexa_without_address=int(initial and not named),
        reference_no=int("no" in ref),
        reference_cancela=int("cancela" in ref),
        lost_no=int(lost_no),
        lost_cancela=int(lost_cancel),
        lost_either=int(lost_no or lost_cancel),
        lost_both=int(lost_no and lost_cancel),
    )


def _summed(scores, keys):
    # Scores always span the full grid, even if no read reached this cohort.
    counts = Counter(dict.fromkeys(next(iter(scores.values())), 0))
    for k in keys:
        counts.update(scores[k])
    words = counts["reference_words"]
    return dict(
        counts, wer_pct=round(100 * counts["word_errors"] / words, 2) if words else None
    )


def _exposure(cases, events, keys):
    # Count repeated detector activations, not just affected waves. The clock
    # is the full synthetic duration, including margins, exactly as in measure.
    other = [k for k in keys if not cases[k]["named"]]
    samples = sum(cases[k]["samples"] for k in other)
    hours = samples / measure.HZ / 3600
    wakes = sum(events[k]["detected"] for k in other)
    published = sum(bool(events[k]["clips"]) for k in other)
    return dict(
        n=len(other),
        samples=samples,
        hours=round(hours, 5),
        wakes=wakes,
        wakes_per_hour=round(wakes / hours, 3) if hours else None,
        published=published,
        publications_per_hour=round(published / hours, 3) if hours else None,
    )


def _arm(cases, groups, events, reads):
    decoded = _column(cases, events, reads)
    scores, empty = {}, {}
    for i, (name, _) in enumerate(READS):
        scores[name], empty[name] = {}, set()
        for k, case in cases.items():
            ref = measure.words(case["text"])
            hyp = measure.words(decoded[k]["reads"][i]["text"]) if k in decoded else []
            scores[name][k] = _metrics(ref, hyp)
            if not hyp and k in decoded:
                empty[name].add(k)

    def cell(keys):
        published = keys & decoded.keys()
        result = dict(
            n=len(keys),
            published=len(published),
            unpublished=len(keys) - len(published),
            detected_waves=sum(events[k]["detected"] > 0 for k in keys),
            selected_waves=sum(events[k]["selected"] > 0 for k in keys),
            nonaddressed=_exposure(cases, events, keys),
        )
        for name, clock in READS:
            result[name] = dict(
                all=_summed(scores[name], keys),
                delivered=_summed(scores[name], published),
                empty=len(empty[name] & published),
                recognition_ms=measure.percentiles(
                    [decoded[k][clock] for k in published]
                ),
            )
        return result

    def section(field, values):
        out = {}
        for v in values:
            selected = {k for k, c in cases.items() if c[field] == v}
            out[str(v)] = {g: cell(selected & groups[g]) for g in FOCUS}
        return out

    totals = {g: cell(keys) for g, keys in groups.items()}
    strata = dict(
        category={
            name: cell({k for k, c in cases.items() if c["category"] == name})
            for name in bank.CATEGORIES
        },
        voice=section("voice_index", range(4)),
        profile=section("profile", bank.PROFILES),
    )
    return totals, strata


def summarize(cases, events, reads):
    """Return overlapping cohorts per arm. Never pool arms as new waves."""
    try:
        for table in (events, reads):
            live.diff._keys(table, live.ARMS)
        groups = effects._groups(cases)
        groups["all"] = set(cases)
        for label, case in zip(bank.grid(), cases.values(), strict=True):
            bank._check_row(label, case)
        require(
            len({c["sha256"] for c in cases.values()}) == len(cases), "ba15_duplicate"
        )
        arms, strata = {}, {}
        for a in live.ARMS:
            arms[a], strata[a] = _arm(cases, groups, events[a], reads[a])
        return dict(
            schema="nexa-synthetic-addressed-words-v1",
            waves=len(cases),
            synthetic_only=True,
            independent_validation=False,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            internal_checks_measured=False,
            arms=arms,
            strata=strata,
        )
    except ERRORS:
        raise Invalid("addressed_words") from None
