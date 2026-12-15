"""Score frozen acoustic decisions, keeping both sources and all suffix risks."""

from collections import Counter
from dataclasses import asdict

import causal_cover_stream as live
import measure
import name_cover as base


def audit(cur, h90, decision):
    """Information not available to the selector. Never feed this back to it."""
    future = {"primary": [], "bank": []}
    for i, (p, b, _) in enumerate(cur["trace"]):
        if i > decision.frame:
            for lane, hit in zip(future, live.crossed(p, b), strict=True):
                if hit:
                    future[lane].append(i)
    candidate = decision.reason in live.READY
    expected = {
        "quiet_prefix": "quiet",
        "continued": "continued",
        "digital_blank": "unknown",
        "final_voice": "unknown",
    }.get(decision.reason)
    first = h90["clips"][0] if candidate or expected else None
    tail = first["command_tail"] if first else None
    spans = [(c["start"], c["end"]) for c in cur["clips"]]
    # The archive timestamps the samples, not publication or a guard veto.
    # Report later crossings even if no customary utterance was published.
    after = [
        (c["start"], c["end"])
        for c in h90["clips"]
        if c["end"] > (decision.frame + 1) * live.FRAME
    ]
    return {
        "terminal_tail": tail,
        "conditional": bool(candidate and first["solo"] is True and tail == "quiet"),
        "terminal_mismatch": expected is not None and tail != expected,
        "future_crossings": future,
        "ordinary_spans": spans,
        "later_h90_spans": after,
        "ordinary_counts": {k: cur[k] for k in base.COUNTERS},
        "h90_counts": {k: h90[k] for k in base.COUNTERS},
        "sample_overlap": bool(
            candidate and any(a < first["end"] and first["start"] < b for a, b in spans)
        ),
        "ordinary_collision": bool(
            candidate and (any(future.values()) or spans or cur["detected"])
        ),
    }


def score_first(arm, selected):
    """The original receipt for clip zero, without including any later reply.

    base.assess already authenticated the full files. Never write a mixed
    reads.jsonl, change clip numbers or retag an original input SHA.
    """
    if not selected:
        return {}
    evidence = {
        k: arm.events[k] | {"clips": arm.events[k]["clips"][:1]} for k in selected
    }

    def first(path):
        rows = measure.rows_by_clip(path)
        return {(k, 0): rows[k, 0] for k in selected}

    reads, receipts = first(arm.reads), first(arm.receipts)
    report = measure.score(selected, evidence, reads, receipts, profile=base.PROFILE)
    return {
        k: {
            "phase": phase,
            "correct": phase in ("confirmed", "correct_reply"),
            "unsafe": k in report["unsafe"],
            "duplicate": k in report["duplicates"],
            "admitted": receipts[k, 0]["admitted"],
            "post": bool(receipts[k, 0]["posts"]),
            "receipt_sha256": base.fingerprint(receipts[k, 0]),
        }
        for k, phase in report["cases"].items()
    }


def rows(current, h90, cases, manifest, decisions):
    old = base.assess(current, cases, manifest)
    new = base.assess(h90, cases, manifest)
    audits = {
        k: audit(current.events[k], h90.events[k], d) for k, d in decisions.items()
    }
    qualified = {k: cases[k] for k, diag in audits.items() if diag["conditional"]}
    first = score_first(h90, qualified)
    posted = {
        k for (k, _), r in measure.rows_by_clip(current.receipts).items() if r["posts"]
    }
    # Preserve collisions recorded in the original pair without crediting
    # either a reply or a hypothetical POST to an ineligible reservation.
    excluded = {
        k for k in posted if k not in qualified and decisions[k].reason in live.READY
    }
    if excluded:
        historical = measure.rows_by_clip(h90.receipts)
        for k in excluded:
            if historical[k, 0]["posts"]:
                audits[k]["excluded_both_posted"] = True
    result = []
    for k, d in decisions.items():
        diag = audits[k]
        trial = first.get(k)
        result.append(
            {
                "id": k,
                "sha256": cases[k]["sha256"],
                "request": cases[k]["request"],
                "action": cases[k]["action"],
                "resolution": asdict(d),
                "audit": diag,
                "current": old[k],
                "h90": new[k],
                "reserved": trial,
                "conditional_gain": bool(
                    diag["conditional"] and trial["correct"] and not old[k]["correct"]
                ),
                "both_would_post": bool(trial and trial["post"] and k in posted),
            }
        )
    return result


def summarize(records):
    requests = [r for r in records if r["request"]]
    controls = [r for r in records if not r["request"]]
    ready = [r for r in records if r["resolution"]["reason"] in live.READY]
    qualified = [r for r in ready if r["audit"]["conditional"]]
    excluded = sum(r["audit"].get("excluded_both_posted", False) for r in ready)
    gains = [r for r in records if r["conditional_gain"]]

    def metrics(arm):
        return {
            "complete_first_attempt": measure.rate(
                sum(r[arm]["correct"] for r in requests), len(requests)
            ),
            "negative_admissions": measure.rate(
                sum(r[arm]["admitted"] for r in controls), len(controls)
            ),
            "unsafe": sum(r[arm]["unsafe"] for r in records),
            "duplicates": sum(r[arm]["duplicate"] for r in records),
            "double_publications": sum(r[arm]["publications"] > 1 for r in records),
        }

    return {
        "entries": len(records),
        "reasons": dict(Counter(r["resolution"]["reason"] for r in records)),
        "current": metrics("current"),
        "h90": metrics("h90"),
        "conditional": {
            "eligible": len(qualified),
            "unique_gain": len(gains),
            "actions_gained": sum(r["action"] for r in gains),
            "queries_gained": sum(not r["action"] for r in gains),
            "already_correct": sum(r["current"]["correct"] for r in qualified),
            "negative_admissions": sum(
                not r["request"] and r["reserved"]["admitted"] for r in qualified
            ),
            "unsafe": sum(r["reserved"]["unsafe"] for r in qualified),
            "duplicates": sum(r["reserved"]["duplicate"] for r in qualified),
        },
        "retrospective_risk": {
            "ordinary_collisions": sum(
                r["audit"]["ordinary_collision"] for r in records
            ),
            "gains_in_collision": sum(r["audit"]["ordinary_collision"] for r in gains),
            "sample_overlap": sum(r["audit"]["sample_overlap"] for r in records),
            "both_would_publish": sum(
                bool(r["current"]["publications"]) for r in qualified
            ),
            "both_would_post": sum(r["both_would_post"] for r in qualified),
            **({"excluded_both_posted": excluded} if excluded else {}),
            "further_h90_clips": sum(
                bool(r["audit"]["later_h90_spans"]) for r in ready
            ),
            "terminal_mismatch": sum(r["audit"]["terminal_mismatch"] for r in records),
            "terminal_tail": dict(Counter(r["audit"]["terminal_tail"] for r in ready)),
        },
    }
