"""Tail observation contrasts on verified synthetic crops. Units are microseconds."""

from collections import Counter

import flow_pairs_bank as bank
import measure
from bridge_proof_inputs import METHODS
from experiment import require
from flow_pairs_score import POSITIONS
from measure import TAIL_STATES
from rebind_reads import same

DELAYS = (0, 250, 1000, None)
KEYS = ("0", "250", "1000", "late")
RETAIN_US = 8_000_000
BOUNDS = ("start", "end", "kind")
SHAPES = ("whole", "partial", "mixed", "duplicate", "absent")


def matrix(pairs):
    counts = Counter(pairs)
    return {a: {b: counts[a, b] for b in TAIL_STATES} for a in TAIL_STATES}


def distribution(values, *, signed=False):
    return measure.percentiles(values, signed=signed) | {
        "max": max(values, default=None)
    }


def point(rows, budget):
    counts = Counter(r["state"] for r in rows)
    return dict(
        states={s: counts[s] for s in TAIL_STATES},
        started_us=distribution([r["started_us"] for r in rows]),
        elapsed_us=distribution([r["elapsed_us"] for r in rows]),
        over_budget=sum(r["elapsed_us"] > budget for r in rows),
    )


def contrast(samples, i):
    # The requests run concurrently. Neither scheduled time nor the end of the
    # late RPC gives a lower bound on time since an early result was returned.
    changes, gaps, expired = [], [], Counter()
    boundary = 0
    for sample in samples:
        early, late = sample[i], sample[-1]
        a, b = early["state"], late["state"]
        changes.append((a, b))
        gap = late["started_us"] - (early["started_us"] + early["elapsed_us"])
        gaps.append(gap)
        if a != "unknown" and b == "unknown" and gap >= RETAIN_US:
            expired[a] += 1
            # start and duration were independently truncated to microseconds.
            boundary += gap - RETAIN_US < 2
    return dict(
        transitions=matrix(changes),
        late_before_early_finish=sum(x < 0 for x in gaps),
        late_start_minus_response_us=distribution(gaps, signed=True),
        compatible_expiry=expired.total(),
        compatible_at_precision_limit=boundary,
        compatible_quiet=expired["quiet"],
        compatible_continued=expired["continued"],
    )


def reversal(sample):
    # Also catch actual non-overlapping reversals when scheduling changes
    # the nominal order. Concurrent unknowns never repair a contradiction.
    return any(
        a["state"] == "continued"
        and b["state"] == "quiet"
        and (i < j or a["started_us"] + a["elapsed_us"] <= b["started_us"])
        for i, a in enumerate(sample)
        for j, b in enumerate(sample)
    )


def moments(samples):
    return dict(
        n=len(samples),
        reads={
            k: point([s[i] for s in samples], 250_000 if k == "late" else 2_600_000)
            for i, k in enumerate(KEYS)
        },
        to_late={k: contrast(samples, i) for i, k in enumerate(KEYS[:-1])},
        # Count a crop at most once even if several readers disagree.
        continued_to_quiet=sum(reversal(s) for s in samples),
        conflicting_determined=sum(
            {"continued", "quiet"} <= {r["state"] for r in s} for s in samples
        ),
    )


def label(c):
    require(
        type(c["unknown"]) is type(c["continued"]) is bool
        and not (c["unknown"] and c["continued"]),
        "bad_reference_label",
    )
    if c["unknown"]:
        return "unknown"
    return "continued" if c["continued"] else "quiet"


def reference(groups):
    """Align only identical ordered clip lists. No vacancy is a tail label."""

    def bounds(clips):
        return [[c[k] for k in BOUNDS] for c in clips]

    changes = []
    changed = missing = added = 0
    for old, new in groups:
        if not same(bounds(old), bounds(new)):
            changed += 1
            missing += len(old)
            added += len(new)
            continue
        changes.extend((label(x), label(y)) for x, y in zip(old, new, strict=True))
    return dict(
        changed_geometry=changed,
        unpaired_prior_clips=missing,
        unpaired_new_clips=added,
        paired_clips=len(changes),
        changed_labels=sum(x != y for x, y in changes),
        transitions=matrix(changes),
    )


def position(rows, index, key, request):
    coverage, previous = Counter(), Counter()
    groups, whole, contacts = [], [], []
    for old, new, readings in rows:
        slot, prior = new["positions"][key], old["positions"][key]
        require(slot["request"] is prior["request"], "different_position_role")
        if slot["request"] is not request:
            continue
        status = slot["status"]
        coverage[status] += 1
        previous[prior["status"]] += 1
        hits = [i for i, c in enumerate(new["clips"]) if c["overlap"][index]]
        groups.append(
            (
                [c for c in old["clips"] if c["overlap"][index]],
                [new["clips"][i] for i in hits],
            )
        )
        require(
            len(hits) == slot["contacts"] and (status != "whole" or len(hits) == 1),
            "position_contacts",
        )
        target = whole if status == "whole" else contacts
        target.extend(readings[i] for i in hits)
    return dict(
        n=coverage.total(),
        coverage={k: coverage[k] for k in SHAPES},
        prior_coverage={k: previous[k] for k in SHAPES},
        prior=reference(groups),
        whole=moments(whole),
        other_contacts=moments(contacts),
    )


def method(rows):
    published = [s for _, _, readings in rows for s in readings]
    return dict(
        no_publication=sum(not r for _, _, r in rows),
        prior=reference((old["clips"], new["clips"]) for old, new, _ in rows),
        changed_result_wavs=sum(not same(a, b) for a, b, _ in rows),
        published=moments(published),
        **{
            k: {
                "requests": position(rows, i, k, True),
                "controls": position(rows, i, k, False),
            }
            for i, k in enumerate(POSITIONS)
        },
    )


def summarize(records):
    require(records, "empty_grid")
    return dict(
        wavs=len(records),
        methods={m: method([r[m] for _, r in records]) for m in METHODS},
    )


def analyze(prior, current, observations, old_protocol, new_protocol):
    records = []
    for old, new in zip(prior, current, strict=True):
        require(
            all(
                same(old[k], new[k])
                for k in (
                    "id",
                    "sha256",
                    "pair",
                    "gap_frames",
                    "kind",
                    "sources",
                    "separation_samples",
                )
            ),
            "different_wave",
        )
        records.append(
            (
                new["gap_frames"],
                {
                    m: (
                        old["methods"][m],
                        new["methods"][m],
                        observations[m][new["id"]],
                    )
                    for m in METHODS
                },
            )
        )
    overall = summarize(records)
    methods = overall["methods"]
    for m, r in methods.items():
        r["same_intervals"] = (
            old_protocol[m]["asr_input_sha256"] == new_protocol[m]["asr_input_sha256"]
        )
        r["same_content"] = (
            old_protocol[m]["capture_content_sha256"]
            == new_protocol[m]["capture_content_sha256"]
        )
    return dict(
        capture_equal=all(
            r["same_intervals"] and r["same_content"] and not r["changed_result_wavs"]
            for r in methods.values()
        ),
        blocked_by_reversal=any(
            r["published"]["continued_to_quiet"] for r in methods.values()
        ),
        overall=overall,
        by_gap={
            str(g): summarize([r for r in records if r[0] == g]) for g in bank.GAPS
        },
    )
