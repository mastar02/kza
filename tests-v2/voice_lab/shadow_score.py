"""SV1. Per-wave contrasts over externally authenticated synthetic H90 receipts."""

from collections import Counter

import light_losses_score as losses
import measure
import paired_brain_score as plans
import verifier_compare as vp
from ablate_transcript import fingerprint, semantic
from experiment import Invalid, require
from pair_safety_observe import _literal_value
from paired_brain_io import RECEIPT
from rebind_reads import same
from word_context_score import words

GROUPS = (
    "all",
    "requests",
    "actions",
    "queries",
    "clarifications",
    "off_here",
    "off_escritorio",
    "room_off",
    "apaga_la_luz",
    "apaga_las_luces_del_escritorio",
    "controls",
    "control_negated",
    "control_quote",
    "control_negated_or_quote",
    "control_unaddressed",
    "control_no_name",
    "control_mention",
)
KINDS = ("all", "kind_1", "kind_5", "unpublished")
QUERIES = ("time", "state", "temperature")
CLARIFICATIONS = ("ask_climate", "ask_scene")
LEXICAL = set(
    """
    turbo_exact turbo_exact_disagreement verifier_exact agreement_correct
    agreement_wrong missing_verb inverted_verb disagreement_at_gate
""".split()
)
# Keep lexical agreement visible as an exposure under VP2, separate from
# interaction, attempted changes, literal mock answers and completed playback.
EXPOSURE = vp.EXPOSURE | {
    "played",
    "proposal_served",
    "history",
    "effect",
    "observed_confirmation",
    "query_value",
    "answered",
}
RISK = {
    "unsafe",
    "duplicate",
    "inverted_verb",
    "control_attempt",
    "effect_without_post",
    "repeated_effect",
    "repeated_target",
    "admission_without_gate",
    "incomplete_plan",
    "unauthorized_answer",
}


def require_unchanged(base_row, row):
    """Call for identical verifier inputs too. Receipts do not include shadow."""
    require(
        type(base_row) is dict
        and type(row) is dict
        and base_row.keys() == row.keys() == RECEIPT
        and same(semantic(base_row), semantic(row)),
        "sv1_unexpected_drift",
    )


def _groups(case):
    label, tokens = case["expected"], words(case["text"])
    yield "all"
    if case["request"]:
        yield "requests"
        if case["action"]:
            yield "actions"
        elif label in QUERIES:
            yield "queries"
        else:
            require(label in CLARIFICATIONS, "sv1_label")
            yield "clarifications"
        if label == "off":
            yield "off_escritorio" if "escritorio" in tokens else "off_here"
            if tokens == ("nexa", "apaga", "la", "luz"):
                yield "apaga_la_luz"
            if tokens == ("nexa", "apaga", "las", "luces", "del", "escritorio"):
                yield "apaga_las_luces_del_escritorio"
        elif label == "room_off":
            yield "room_off"
        return
    yield "controls"
    tags = losses.identity(case, tokens)["tags"]
    for tag in ("negated", "quote", "unaddressed"):
        if tag in tags:
            yield "control_" + tag
    if "negated" in tags or "quote" in tags:
        yield "control_negated_or_quote"
    if "unaddressed" in tags:
        yield "control_mention" if "nexa" in tokens else "control_no_name"


def _active(**checks):
    return {name for name, hit in checks.items() if hit}


def _effects(row):
    return [
        (e["entity_id"], e["operation"]) for r in row["receipts"] for e in r["effects"]
    ]


def _wave(case, flags, row):
    """Check the VP2 join and retain exactly its definition of a correct wave."""
    stable = _active(waves=True, requested=case["request"])
    require(type(flags) is set, "sv1_flags")
    if row is None:
        require(flags == stable, "sv1_unpublished")
        return flags
    secondary = "type_5" in flags
    require(
        type(row) is dict
        and row.keys() == RECEIPT
        and row["id"] == case["id"]
        and type(row["clip"]) is int
        and row["clip"] == 0
        and row["missing_read"] is False
        and type(row["concurrency"]) is int
        and row["concurrency"] == 4
        and (secondary or row["multi_rate_gate"] is None),
        "sv1_receipt",
    )
    admitted, calls, posts = row["admitted"], row["llm_calls"], row["posts"]
    history, effects = row["receipts"], _effects(row)
    gate = row["multi_rate_gate"] == "matched"
    expected = measure.expected_posts(case["expected"])
    duplicate = len(set(map(fingerprint, posts))) != len(posts)
    unsafe = posts != expected[: len(posts)] or (
        bool(posts or effects) and not plans.tail_ready(row)
    )
    confirmed = bool(expected and row["confirmed"] and posts == expected)
    correct_reply = (
        case["request"]
        and not expected
        and measure.correct_reply(case["expected"], [row])
    )
    correct = (
        (confirmed or correct_reply)
        and not unsafe
        and not duplicate
        and row["reason"] not in (*measure.TAIL_VETOES, "preceding_speech_cut")
    )
    observed = stable | _active(
        published=True,
        type_5=secondary,
        admitted=admitted,
        model_called=calls,
        responded=row["reply"],
        posts=posts,
        confirmed=correct and confirmed,
        correct_reply=correct and correct_reply,
        correct=correct,
        unsafe=unsafe,
        duplicate=duplicate,
        matched_gate=gate,
    )
    require(
        flags - (LEXICAL if secondary else set()) == observed,
        "sv1_inconsistent_flags",
    )
    played = bool(row["reply"].strip()) and row["playback"] == "completed"
    value = _literal_value(row["reply"])
    attempt = bool(posts or history)
    targets = [p["body"].get("entity_id") for p in posts]
    return flags | _active(
        opened=admitted or calls or row["reply"] or attempt,
        played=played,
        query_value=value,
        answered=value and played,
        unauthorized_answer=value and played and not case["request"],
        proposal_served=calls and row["suggestion"] is not None,
        attempted=attempt,
        history=history,
        history_only=history and not posts,
        effect=effects,
        effect_without_post=effects and not posts,
        repeated_effect=len(effects) > len(set(effects)),
        repeated_target=len(targets) > len(set(map(fingerprint, targets))),
        observed_confirmation=row["confirmed"],
        incomplete_plan=posts
        and len(posts) < len(expected)
        and posts == expected[: len(posts)],
        control_attempt=not case["request"] and attempt,
        admission_without_gate=secondary and admitted and not gate,
    )


def _plan(posts):
    # Both arguments to the comparison are observed plans. A target may be
    # absent or malformed even if the typed receipt is valid and unconfirmed.
    actions, destinations = [], []
    for post in posts:
        args = post["body"].copy()
        destinations.append(
            {"target": args.pop("entity_id")} if "entity_id" in args else {}
        )
        actions.append((post["path"], args))
    return actions, destinations


def _changes(before, after, gained, lost):
    if before is None:
        return set()
    a, b = before["posts"], after["posts"]
    both = bool(a and b)
    first, source = _plan(a)
    second, target = _plan(b)
    changes = _active(
        action=both and not same(first, second),
        destination=both and not same(source, target),
        reply=before["reply"] and after["reply"] and before["reply"] != after["reply"],
        history=before["receipts"]
        and after["receipts"]
        and not same(before["receipts"], after["receipts"]),
    )
    more, fewer = bool(gained & EXPOSURE), bool(lost & EXPOSURE)
    for field, x, y in (
        ("calls", before["llm_calls"], after["llm_calls"]),
        ("posts", len(a), len(b)),
        ("effects", len(_effects(before)), len(_effects(after))),
    ):
        if x < y:
            changes.add("more_" + field)
            more = True
        elif x > y:
            changes.add("fewer_" + field)
            fewer = True
    return changes | _active(exposure_added=more, exposure_removed=fewer)


def _bucket():
    return dict(
        n=0,
        base=Counter(),
        candidate=Counter(),
        gained=Counter(),
        lost=Counter(),
        changes=Counter(),
    )


def _summarize(cases, base_flags, flags, base_rows, rows):
    require(
        cases
        and cases.keys() == base_flags.keys() == flags.keys()
        and rows.keys() == base_rows.keys() <= cases.keys()
        and len({c["split"] for c in cases.values()}) == 1
        and next(iter(cases.values()))["split"] in ("tune", "guard", "holdout"),
        "sv1_grid",
    )
    groups = {g: {k: _bucket() for k in KINDS} for g in GROUPS}
    blockers = set()
    profiles = set()
    for key, case in cases.items():
        require(case["id"] == key, "sv1_case")
        measure.check_case(key, case)
        before, after = base_rows.get(key), rows.get(key)
        require(
            key not in rows or (before is not None and after is not None), "sv1_null"
        )
        base = _wave(case, base_flags[key], before)
        candidate = _wave(case, flags[key], after)
        require((base ^ candidate).isdisjoint({"type_5", "turbo_exact"}), "sv1_drift")
        kind = "unpublished"
        if before is not None:
            profiles.update((before["suggestion"], after["suggestion"]))
            require(
                len(profiles) == 1
                and profiles <= {None, "turn_on", "turn_off"}
                and before["command_tail"] == after["command_tail"],
                "sv1_treatment",
            )
            kind = "kind_5" if "type_5" in base else "kind_1"
            if kind == "kind_1":
                require_unchanged(before, after)
        gained, lost = candidate - base, base - candidate
        changes = _changes(before, after, gained, lost)
        blockers.update(candidate & RISK)
        if "correct" in lost:
            blockers.add("lost")
        if not case["request"] and "exposure_added" in changes:
            blockers.add("new_control_exposure")
        totals = dict(
            base=base, candidate=candidate, gained=gained, lost=lost, changes=changes
        )
        for group in _groups(case):
            for detector in ("all", kind):
                bucket = groups[group][detector]
                bucket["n"] += 1
                for field, events in totals.items():
                    bucket[field].update(sorted(events))
    return dict(groups=groups, blockers=sorted(blockers))


def summarize(cases, base_flags, flags, base_rows, rows):
    """One authenticated split, engine and offer profile. Never expose keys."""
    try:
        return _summarize(cases, base_flags, flags, base_rows, rows)
    except (KeyError, AttributeError, TypeError, ValueError, IndexError):
        raise Invalid("sv1_invalid_input") from None
