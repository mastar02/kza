"""Paired first attempts in the four-state synthetic light fixture."""

from collections import Counter

import direct_wishes_evidence as evidence
import measure
import paired_brain_score as checks
from ablate_transcript import fingerprint
from experiment import require
from rebind_reads import same

NEGATIONS = {"no", "nadie", "nunca", "jamas", "ninguna", "ningun", "tampoco"}
METRICS = (
    "admitted",
    "effect",
    "negative_effect",
    "wrong_effect",
    "duplicate",
    "unsafe",
    "unverified",
    "confirmed",
    "local",
    "model_called",
    "tail_checked",
    "missing_read",
)


def observation(case, event, reads):
    slots = []
    reference = measure.words(case["text"])
    for i, c in enumerate(event["clips"]):
        row = reads[case["id"], i]
        hypotheses = [measure.words(h["text"]) for h in row["reads"]]
        slots.append(
            dict(
                ordinal=i,
                kind=c["kind"],
                missing_start_samples=max(0, c["start"] - case["onset"]),
                missing_end_samples=max(0, case["end"] - c["end"]),
                exact=reference == hypotheses[0],
                name=hypotheses[0][:1] == ["nexa"],
                padded_exact=reference == hypotheses[1],
                different_padded=hypotheses[0] != hypotheses[1],
                lost_negation=bool(
                    NEGATIONS.intersection(reference)
                    and not NEGATIONS.intersection(hypotheses[0])
                ),
                command_tail=c["command_tail"],
                cut=c["leading_speech_cut"],
            )
        )
    return dict(
        id=case["id"],
        sha256=case["sha256"],
        profile=case["profile"],
        voice=case["voice"],
        role=case["role"],
        family=case["family"],
        direction=case["direction"],
        expected=case["expected"],
        request=case["request"],
        detected=event["detected"] > 0,
        published=bool(slots),
        slots=slots,
        exact=bool(slots and slots[0]["exact"]),
        decisions={},
    )


def _supported(clip, row):
    flags = dict(
        kind=clip["kind"],
        cut=clip["leading_speech_cut"],
        contested=not clip["solo"],
        unverified=clip["kind"] == 5 and not clip["shadow"].strip(),
    )
    return (
        checks.supported(flags)
        and not checks.bad_gate(flags, row)
        and checks.tail_ready(row)
        and row["admitted"]
        and row["failure"] is None
        and not row["missing_read"]
        and row["reads_used"] in (1, 2)
    )


def decision(case, event, receipts, phase):
    """Count attempts even if the native harness could not confirm an action."""
    plan = measure.expected_posts(case["expected"])
    posts = [p for r in receipts for p in r["posts"]]
    effects = [
        e for r in receipts for action in r["receipts"] for e in action["effects"]
    ]
    active = [r for r in receipts if checks.observed(r)]
    duplicate = len(posts) > 1 or len(effects) > 1 or len(active) > 1
    negative = bool(not case["request"] and active)
    wrong = bool(
        active
        and case["request"]
        and (
            not same(posts, plan)
            or any(
                e["entity_id"] != plan[0]["body"]["entity_id"]
                or e["operation"] != plan[0]["path"].split("/")[1]
                for e in effects
            )
        )
    )
    unsafe = any(
        checks.observed(r) and not _supported(c, r)
        for c, r in zip(event["clips"], receipts, strict=True)
    )
    verified = bool(plan and len(active) == 1 and checks.confirmed(plan, active[0]))
    unverified = bool(active and plan and not verified)
    confirmed = bool(
        phase == "confirmed"
        and len(receipts) == 1
        and verified
        and not unsafe
        and not duplicate
        and not wrong
    )
    model = any(r["llm_calls"] for r in receipts)
    return dict(
        phase=phase,
        admitted=any(r["admitted"] for r in receipts),
        effect=bool(active),
        negative_effect=negative,
        wrong_effect=wrong,
        duplicate=duplicate,
        unsafe=unsafe,
        unverified=unverified,
        confirmed=confirmed,
        local=confirmed and not model,
        model_called=model,
        tail_checked=any(r["tail_checked"] for r in receipts),
        missing_read=any(r["missing_read"] for r in receipts),
        posts=len(posts),
        effects=len(effects),
        receipts_sha256=[fingerprint(r) for r in receipts],
        reads_used=[r["reads_used"] for r in receipts],
    )


def compare(a, b):
    reasons = [
        k
        for k in (
            "negative_effect",
            "wrong_effect",
            "duplicate",
            "unsafe",
            "unverified",
        )
        if b[k]
    ]
    lost = a["confirmed"] and not b["confirmed"]
    local_loss = a["local"] and not b["local"]
    if lost or a["phase"] == "confirmed" and b["phase"] != "confirmed":
        reasons.append("lost_confirmation")
    if local_loss:
        reasons.append("lost_local")
    return dict(
        base=a,
        variant=b,
        lost=lost,
        gained=b["confirmed"] and not a["confirmed"],
        local_gained=b["local"] and not a["local"],
        local_lost=local_loss,
        vetoes=reasons,
    )


def _section(rows, profile):
    pairs = [r["decisions"][profile] for r in rows]
    return dict(
        waves=len(rows),
        requests=sum(r["request"] for r in rows),
        detected=sum(r["detected"] for r in rows),
        published=sum(r["published"] for r in rows),
        exact=sum(r["exact"] for r in rows),
        lost_negation=sum(
            bool(r["slots"] and r["slots"][0]["lost_negation"]) for r in rows
        ),
        arms={
            arm: dict(
                **{k: sum(r[arm][k] for r in pairs) for k in METRICS},
                phases=dict(Counter(r[arm]["phase"] for r in pairs)),
            )
            for arm in evidence.ARMS
        },
        **{
            k: sum(r[k] for r in pairs)
            for k in ("gained", "lost", "local_gained", "local_lost")
        },
        vetoes=dict(Counter(k for d in pairs for k in d["vetoes"])),
    )


def summary(rows, profile):
    changes = {
        k: [r["id"] for r in rows if r["decisions"][profile][k]]
        for k in ("gained", "lost", "local_gained", "local_lost", "vetoes")
    }
    groups = {}
    for field in ("role", "family", "profile", "direction", "voice"):
        names = sorted({r[field] for r in rows})
        groups[field] = {
            name: _section([r for r in rows if r[field] == name], profile)
            for name in names
        }
    return dict(overall=_section(rows, profile), by=groups, ids=changes)


def evaluate(args, manifest, events, reads):
    rows = [observation(c, events[k], reads) for k, c in manifest.items()]
    observations = measure.score(manifest, events, reads, None)
    profiles = {}
    for profile in evidence.RECEIPTS:
        stats = {}
        outcomes = {}
        for arm in evidence.ARMS:
            receipts, mock = evidence.receipts(
                getattr(args, arm), profile, reads, args.base_pins[1]
            )
            report = measure.score(manifest, events, reads, receipts)
            outcomes[arm] = {
                k: decision(
                    c,
                    events[k],
                    [receipts[k, i] for i in range(len(events[k]["clips"]))],
                    report["cases"][k],
                )
                for k, c in manifest.items()
            }
            stats[arm] = dict(
                mock=mock,
                mock_decision_ms=report["mock_decision_ms"],
                mock_observation_ms=report["mock_observation_ms"],
                first_attempt=report["confirmed_first_attempt"],
            )
        if reads:
            require(
                stats["base"]["mock"]["concurrency"]
                == stats["variant"]["mock"]["concurrency"],
                "different_concurrency",
            )
        for row in rows:
            row["decisions"][profile] = compare(
                *(outcomes[arm][row["id"]] for arm in evidence.ARMS)
            )
        profiles[profile] = summary(rows, profile) | dict(native=stats)
    return rows, profiles, observations
