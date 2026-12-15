"""Session-only diagnostics on top of the frozen contact and confirmation rules."""

from datetime import datetime, timedelta, timezone

import flow_pairs_score as geometry
import measure
import paired_brain_score as prior
from ablate_transcript import fingerprint
from bridge_proof_inputs import METHODS
from experiment import require
from rebind_reads import same
from session_receipts import COUNTS

ARMS = ("historical", "isolated", "single", "repeat")
COMPARISONS = (
    ("historical", "isolated"),
    ("isolated", "single"),
    ("single", "repeat"),
)
COUNTERS = (
    "redelivered",
    "duplicate_skip",
    "clean_duplicate_skip",
    "replay_violation",
    "replay_effect",
    "replay_admitted",
    "replay_tail",
    "replay_stt",
    "replay_voice",
    "replay_llm",
    "replay_posts",
    "original_skipped",
    "multiple_tail_queries",
    "same_post_different_id",
    "changed_state",
    "posts_without_state_change",
    "post_state_mismatch",
    "tied_end",
    "earlier_end",
)

# Exact service plans in the serial lab only. House::apply preserves every
# other attribute and converts 40 percent to (40 * 255 + 50) // 100.
_CHANGES = {
    fingerprint(measure.expected_posts(label)): patch
    for label, patch in {
        "on": dict(light="on"),
        "off": dict(light="off"),
        "room_on": dict(light="on", cosmos="on"),
        "room_off": dict(light="off", cosmos="off"),
        "yellow": dict(light="on", rgb=[255, 255, 0]),
        "forty": dict(light="on", brightness=102),
    }.items()
}


def post_state_mismatch(r):
    if not r or "session" not in r or not r["posts"]:
        return False
    s = r["session"]
    patch = _CHANGES.get(fingerprint(r["posts"]))
    return patch is not None and not same(s["after"], s["before"] | patch)


def live_answer(label, clip, r):
    """Use the actual state before this turn, retaining all prior non-text gates."""
    if (
        not prior.supported(clip)
        or prior.bad_gate(clip, r)
        or not r["admitted"]
        or r["missing_read"]
        or r["reads_used"] != 1
        or r["llm_calls"]
        or r["failure"] is not None
        or r["posts"]
        or r["receipts"]
        or r["playback"] != "completed"
    ):
        return False
    s = r["session"]
    if not same(s["before"], s["after"]):
        return False
    if label == "state":
        before = s["before"]
        if before["light"] == "off":
            expected = ["La luz está apagada"]
        else:
            pct = (before["brightness"] * 100 + 127) // 255
            expected = [f"La luz está encendida al {pct} por ciento"]
    else:
        now = datetime.fromtimestamp(s["now_ms"] / 1000, timezone(timedelta(hours=-3)))
        expected = [
            f"Son las {now.hour}:{now.minute:02}",
            f"Son las {now.hour:02}:{now.minute:02}",
        ]
    # The mock records the exact TTS input. ASR word normalization would
    # discard signs and separators in contradictory numeric answers.
    return r["reply"].strip().removesuffix(".") in expected


def replay_flags(r):
    if not r:
        return {}
    s = r["session"]
    skipped = s["skip"] == "duplicate_captures"
    voice = bool(
        any(s[k] for k in COUNTS - {"tail_queries"})
        or r["reply"]
        or r["playback"] != "silent"
    )
    effect = prior.observed(r) or not same(s["before"], s["after"])
    violation = bool(
        not skipped
        or s["turn"]
        or r["reads_requested"]
        or r["tail_checked"]
        or r["admitted"]
        or voice
        or r["llm_calls"]
        or r["receipts"]
        or effect
    )
    return dict(
        redelivered=True,
        duplicate_skip=skipped,
        clean_duplicate_skip=skipped and not violation,
        replay_violation=violation,
        replay_effect=effect,
        replay_admitted=r["admitted"],
        replay_tail=r["tail_checked"],
        replay_stt=bool(r["reads_requested"]),
        replay_voice=voice,
        replay_llm=bool(r["llm_calls"]),
        replay_posts=len(r["posts"]),
        replay_sha256=fingerprint(r),
    )


def evaluate(event, zones, rows, replays):
    view = prior.evaluate(event, zones, rows)
    contacts = {name: [] for name in geometry.POSITIONS}
    seen = set()
    high = 0
    for clip, a, r, redelivery in zip(
        event["clips"], view["clips"], rows, replays, strict=True
    ):
        step = r.get("session")
        detail = geometry.locate(clip, zones)
        end = (clip["end"] + 15) // 16
        # Union before comparing IDs. Two deliveries of the same ID cannot
        # duplicate one another on the distinct-publication axis.
        posted = {fingerprint(p) for p in r["posts"]}
        if redelivery:
            posted.update(fingerprint(p) for p in redelivery["posts"])
        changed = bool(step and not same(step["before"], step["after"]))
        a.update(dict.fromkeys(COUNTERS, False))
        a.update(replay_flags(redelivery))
        a.update(
            original_skipped=bool(step and step["skip"]),
            multiple_tail_queries=bool(step and step["tail_queries"] > 1),
            same_post_different_id=bool(step and seen & posted),
            changed_state=changed,
            posts_without_state_change=bool(step and r["posts"] and not changed),
            post_state_mismatch=post_state_mismatch(r)
            or post_state_mismatch(redelivery),
            tied_end=bool(step and end == high),
            earlier_end=bool(step and end < high),
            reply_sha256=fingerprint([r["reply"], r["playback"]]),
            plan_sha256=fingerprint(r["posts"]),
            verdict_sha256=fingerprint(
                [
                    r[k]
                    for k in (
                        "admitted",
                        "path",
                        "reason",
                        "failure",
                        "multi_rate_gate",
                    )
                ]
            ),
        )
        seen.update(posted)
        high = max(high, end)
        # Count every effect (even when no history row exists), but keep the
        # denominator in native publications. A replay is never a new request.
        a["effect"] |= changed or a["replay_effect"]
        a["admitted"] |= a["replay_admitted"]
        a["posts"] += a["replay_posts"]
        if a["replay_effect"] and not prior.tail_ready(redelivery):
            a["unsafe_tail"] = True
        flagged = (
            a["replay_violation"]
            or a["multiple_tail_queries"]
            or a["post_state_mismatch"]
            or bool(changed and not r["posts"])
        )
        for name, size in zip(geometry.POSITIONS, detail["overlap"], strict=True):
            if size:
                contacts[name].append((a, detail, r, flagged))

    # Recompute positional totals after incorporating every replay. Distinct
    # publications count separately, even when a POST occurred only on retry.
    for name, items in contacts.items():
        pos = view[name]
        effects = sum(a["effect"] for a, *_ in items)
        pos.update(
            effect=effects > 0,
            multiple_effect_clips=effects > 1,
            admitted=any(a["admitted"] for a, *_ in items),
            posts=sum(a["posts"] for a, *_ in items),
        )
        if len(items) != 1 or any(flagged for *_, flagged in items):
            pos["correct"] = False
        elif pos["whole"] and pos["request"] and pos["expected"] in ("time", "state"):
            _, detail, r, _ = items[0]
            if "session" in r:
                pos["correct"] = live_answer(pos["expected"], detail, r)
    view["both_correct"] = all(
        view[k]["correct"] for k in geometry.POSITIONS
    ) and not any(
        c["replay_violation"] or c["outside"] and (c["effect"] or c["admitted"])
        for c in view["clips"]
    )
    return view


def cases(zones, methods, results, profile):
    for key, z in zones.items():
        views = {}
        for name, (events, _) in methods.items():
            rows, again = results[name]
            event = events[key]
            slots = [(key, i) for i in range(len(event["clips"]))]
            views[name] = evaluate(
                event,
                z["zones"],
                [rows[s] for s in slots],
                [again.get(s) for s in slots],
            )
        yield dict(
            id=key,
            sha256=z["sha256"],
            pair=z["pair"],
            kind=z["kind"],
            gap_frames=z["gap_frames"],
            profile=profile,
            methods=views,
        )


def difference(before, after, name):
    old, new = ([r["methods"][name] for r in data] for data in (before, after))
    clips = [
        (x, y)
        for a, b in zip(old, new, strict=True)
        for x, y in zip(a["clips"], b["clips"], strict=True)
    ]
    require(
        all(x["signature"] == y["signature"] for x, y in clips),
        "different_publications",
    )
    changes = prior.delta(old, new)
    changes["clips"] = dict(
        n=len(clips),
        **{
            k + "_changed": sum(x[k] != y[k] for x, y in clips)
            for k in ("reply_sha256", "plan_sha256", "verdict_sha256", "confirmed")
        },
        **{
            flag: prior.movement([x for x, _ in clips], [y for _, y in clips], flag)
            for flag in ("admitted", "effect")
        },
    )
    return changes


def report(data):
    require(
        all(
            [r["id"] for r in data[k]] == [r["id"] for r in data["isolated"]]
            for k in ARMS
        ),
        "different_wave_grid",
    )
    reports = {}
    alerts = []
    for arm in ARMS:
        rows = data[arm]
        reports[arm] = prior.report(rows)
        for name, summary in reports[arm]["methods"].items():
            groups = [r["methods"][name]["clips"] for r in rows]
            clips = [c for group in groups for c in group]
            summary["deliveries"] = dict(
                populated_wavs=sum(bool(g) for g in groups),
                multiple_publications=sum(len(g) > 1 for g in groups),
                **{k: sum(c[k] for c in clips) for k in COUNTERS},
            )
            if arm != "historical":
                counts = summary["clips"]
                risk = any(counts["effect_" + k] for k in prior.EFFECT_FLAGS)
                if risk or counts["control_admissions"]:
                    alerts.append([arm, name, "control_or_uncertain_effect"])
                if summary["deliveries"]["replay_violation"]:
                    alerts.append([arm, name, "replay_violation"])
            if summary["deliveries"]["post_state_mismatch"]:
                alerts.append([arm, name, "post_state_mismatch"])
    comparisons = {}
    for left, right in COMPARISONS:
        label = f"{left}_to_{right}"
        comparisons[label] = {}
        for name in METHODS:
            d = difference(data[left], data[right], name)
            comparisons[label][name] = d
            if d["total"]["requests"]["lost"] or d["both_requests"]["lost"]:
                alerts.append([label, name, "lost_requests"])
            if any(v["gained"] for v in d["total"]["controls"].values()):
                alerts.append([label, name, "new_control_exposure"])
    return dict(arms=reports, comparisons=comparisons, alerts=alerts)
