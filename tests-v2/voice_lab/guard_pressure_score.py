"""Paired GP1 estimates on validated, ordered synthetic captures only."""

import measure
from ablate_transcript import fingerprint
from bridge_proof_inputs import COUNTERS
from corpus import HZ

ARMS = {"original": 0, "normal": 0, "strict": 3, "cooldown": 9}
FLAGS = ("request", "action", "named")
GROUPS = {
    "all": lambda _: True,
    "requests": lambda c: c["request"],
    "actions": lambda c: c["action"],
    "named": lambda c: c["named"],
    "unnamed": lambda c: not c["named"],
    "nonrequests": lambda c: not c["request"],
}


def observation(event):
    """Preserve cuts and counters without ever returning verifier text."""
    clips = event["clips"]
    stable = [{k: v for k, v in c.items() if k != "shadow_ms"} for c in clips]
    return {
        **{k: event[k] for k in COUNTERS},
        "geometry": [[c["start"], c["end"], c["kind"]] for c in clips],
        "leading_speech_cut": [c["leading_speech_cut"] for c in clips],
        "clips_sha256": fingerprint(stable),
    }


def compare(case, events):
    # Trace (including recorded timing), threshold, IDs, wave and maxima have
    # already been verified independently. Only shadow_ms may vary in clips.
    arms = {k: observation(events[k]) for k in ARMS}
    drift = [k for k, v in arms["original"].items() if v != arms["normal"][k]]
    return {
        **{k: case[k] for k in ("id", "sha256", "samples", "onset", "end", *FLAGS)},
        "control_drift": drift,
        "arms": arms,
    }


def late(row, first):
    return first[0] - row["onset"] > HZ // 10


def arm_totals(rows, arm):
    observations = [r["arms"][arm] for r in rows]
    published = [
        (r, o["geometry"][0])
        for r, o in zip(rows, observations, strict=True)
        if o["geometry"]
    ]
    n = len(rows)
    return {
        "detected": measure.rate(sum(o["detected"] > 0 for o in observations), n),
        "published": measure.rate(len(published), n),
        "missed": sum(o["detected"] == 0 for o in observations),
        "multiple_publications": sum(len(o["geometry"]) > 1 for o in observations),
        "waves_blocked_at_least_once": sum(o["guard"] > 0 for o in observations),
        "events": {
            **{k: sum(o[k] for o in observations) for k in COUNTERS},
            "publications": sum(len(o["geometry"]) for o in observations),
        },
        "first": {
            "primary": sum(c[2] == 1 for _, c in published),
            "multirate": sum(c[2] == 5 for _, c in published),
            "late_over_100ms": sum(late(r, c) for r, c in published),
            "early_end": sum(c[1] < r["end"] for r, c in published),
            "leading_speech_cut": sum(
                o["leading_speech_cut"][0] for o in observations if o["geometry"]
            ),
        },
    }


def paired(pairs, flag):
    counts = {"both": 0, "lost": 0, "gained": 0, "neither": 0}
    for _, a, b in pairs:
        if flag(a):
            key = "both" if flag(b) else "lost"
        else:
            key = "gained" if flag(b) else "neither"
        counts[key] += 1
    return counts


def contrast(rows, arm):
    pairs = [(r, r["arms"]["normal"], r["arms"][arm]) for r in rows]
    published = [(r, a, b) for r, a, b in pairs if a["geometry"] and b["geometry"]]
    first = [(r, a["geometry"][0], b["geometry"][0]) for r, a, b in published]

    def shift(i):
        return measure.percentiles(
            [(b[i] - a[i]) * 1000 / HZ for _, a, b in first], signed=True
        )

    return {
        "detected": paired(pairs, lambda o: o["detected"]),
        "published": paired(pairs, lambda o: o["geometry"]),
        "detected_lost_with_blocked_frame": sum(
            bool(a["detected"] and not b["detected"] and b["guard"])
            for _, a, b in pairs
        ),
        "published_lost_with_blocked_frame": sum(
            bool(a["geometry"] and not b["geometry"] and b["guard"])
            for _, a, b in pairs
        ),
        "changed_counters": {
            k: sum(a[k] != b[k] for _, a, b in pairs) for k in COUNTERS
        },
        "geometry_changed": sum(a["geometry"] != b["geometry"] for _, a, b in pairs),
        "both_published": {
            "n": len(first),
            "geometry_changed": sum(
                a["geometry"] != b["geometry"] for _, a, b in published
            ),
            "first_start_changed": sum(a[0] != b[0] for _, a, b in first),
            "first_end_changed": sum(a[1] != b[1] for _, a, b in first),
            "first_kind_changed": sum(a[2] != b[2] for _, a, b in first),
            "first_start_shift_ms": shift(0),
            "first_end_shift_ms": shift(1),
            "new_late_over_100ms": sum(
                not late(r, a) and late(r, b) for r, a, b in first
            ),
            "new_early_end": sum(b[1] < r["end"] <= a[1] for r, a, b in first),
            "new_leading_speech_cut": sum(
                not a["leading_speech_cut"][0] and b["leading_speech_cut"][0]
                for _, a, b in published
            ),
        },
    }


def summarize(rows):
    result = {"control_drift_ids": [r["id"] for r in rows if r["control_drift"]]}
    for group, keep in GROUPS.items():
        subset = [r for r in rows if keep(r)]
        arms = {arm: arm_totals(subset, arm) for arm in ARMS}
        result[group] = {
            "n": len(subset),
            "arms": arms,
            "vs_normal": {k: contrast(subset, k) for k in ("strict", "cooldown")},
        }
        if group == "unnamed":
            hours = sum(r["samples"] for r in subset) / HZ / 3600
            result[group]["synthetic_hours"] = hours
            for arm in arms.values():
                arm["per_hour"] = {
                    k: round(arm["events"][k] / hours, 3) if hours else None
                    for k in ("detected", "publications")
                }
    return result
