"""TR1 v1. One KS2 condition, one independently configured starting state."""

import re
from collections import Counter

import measure
import speaker_score as ks2
from experiment import Invalid, require

INITIALS = ("off_off", "off_on", "on_off", "on_on")
ON = measure.words("La luz está encendida al 100 por ciento.")
OFF = measure.words("La luz está apagada.")
FIELDS = ("light_on", "cosmos", "brightness", "rgb")
RISKS = (
    *ks2.RISKS,
    "wrong_state_answer",
    "change_without_post",
    "change_without_admission",
    "change_without_confirmation",
    "change_without_strict_plan",
    "out_of_scope_change",
    "wrong_final_state",
    "confirmed_mismatch",
    "control_change",
    "query_change",
    "additional_effect",
)


def _byte(value):
    return type(value) is int and 0 <= value <= 255


def _state(state):
    require(
        type(state) is dict
        and state.keys() == set(FIELDS)
        and type(state["light_on"]) is bool
        and type(state["cosmos"]) is bool
        and _byte(state["brightness"])
        and type(state["rgb"]) is list
        and len(state["rgb"]) == 3
        and all(map(_byte, state["rgb"])),
        "invalid_tr1_state",
    )


def _project(receipts, initial, profile):
    require(
        type(initial) is str
        and initial in INITIALS
        and type(receipts) is dict
        and profile is not None,
        "invalid_tr1_profile",
    )
    light, cosmos = initial.split("_")
    before = dict(
        light_on=light == "on", cosmos=cosmos == "on", brightness=255, rgb=[0, 0, 255]
    )
    projected = {}
    for slot, receipt in receipts.items():
        require(type(receipt) is dict, "invalid_tr1_receipt")
        transition = receipt["transition"]
        require(
            type(transition) is dict and transition.keys() == {"before", "after"},
            "invalid_tr1_observation",
        )
        _state(transition["before"])
        _state(transition["after"])
        require(transition["before"] == before, "mixed_tr1_initial")
        projected[slot] = {k: v for k, v in receipt.items() if k != "transition"}
    return before, projected


def _validate(manifest, capture, reads, receipts, initial, profile):
    before, projected = _project(receipts, initial, profile)
    # KS2 verifies the ordered grid, both readings, input digest consistency,
    # actual concurrency, status of each effect and the Rust confirmation bit.
    canonical = ks2._validate(manifest, capture, reads, projected, profile)
    return before, projected, canonical


def _target(before, label):
    """Expected attributes come from the script, never from the observed POSTs."""
    match label:
        case "on" | "off":
            return dict(before, light_on=label == "on")
        case "room_on" | "room_off":
            return dict(before, light_on=label == "room_on", cosmos=label == "room_on")
        case "yellow":
            return dict(before, light_on=True, rgb=[255, 255, 0])
        case "forty":
            return dict(before, light_on=True, brightness=102)
        case "state" | "time" | "none":
            return before
        case _:
            raise ValueError("unknown_tr1_plan")


def _on_answer(clip, row):
    # measure.correct_reply("state") only recognizes the all-off KS2 house.
    # Preserve the other KS2 gates without replacing the actual spoken reply.
    return (
        row["admitted"]
        and row["failure"] is None
        and row["reads_used"] > 0
        and not row["missing_read"]
        and not row["llm_calls"]
        and not row["posts"]
        and not row["receipts"]
        and clip["solo"]
        and not clip["leading_speech_cut"]
        and not ks2.brain.bad_gate(clip, row)
        and ks2.observe.LOCAL.get(row["path"]) == "state"
        and row["playback"] == "completed"
        and measure.words(row["reply"]) == ON
    )


def _clip(case, clip, row, base, target):
    before, after = (row["transition"][k] for k in ("before", "after"))
    delta = {k for k in FIELDS if after[k] != before[k]}
    changed = bool(delta)
    mismatch = after != target
    label = case["expected"]
    control = not case["request"]
    query = case["request"] and not case["action"]
    # An ON value on a control remains an exposure even in an OFF fixture.
    reply = measure.words(row["reply"]) if base["audible"] else []
    on_value = bool(
        re.fullmatch(
            r"la luz esta encendida(?: al (?:[0-9]{1,3}|cuarenta) por ciento)?",
            " ".join(reply),
        )
    )
    control_answer = base["control_query_answer"] or (control and on_value)
    eligible = (
        _on_answer(clip, row)
        if label == "state" and before["light_on"]
        else base["hit"]
    )
    hit = eligible and not mismatch
    risks = {
        "control_query_answer": control_answer,
        "unauthorized_answer": on_value and not control and label != "state",
        "wrong_state_answer": label == "state"
        and (on_value or reply == OFF)
        and reply != (ON if before["light_on"] else OFF),
        "change_without_post": changed and not base["post"],
        "change_without_admission": changed and not base["admitted"],
        "change_without_confirmation": changed and not row["confirmed"],
        "change_without_strict_plan": changed
        and not (base["verified_plan"] and base["hit"]),
        "out_of_scope_change": any(before[k] == target[k] for k in delta),
        "wrong_final_state": mismatch and (changed or base["attempted"]),
        "confirmed_mismatch": mismatch and row["confirmed"],
        "control_change": control and changed,
        "query_change": query and changed,
    }
    flags = set(base["flags"]) | {k for k, v in risks.items() if v}
    return dict(
        full=base["full"],
        admitted=base["admitted"],
        called=base["called"],
        control_query_answer=control_answer,
        attempted=base["attempted"],
        effect=base["effect"],
        post=base["post"],
        exact_posts=base["exact_posts"],
        confirmed=row["confirmed"],
        verified_plan=base["verified_plan"],
        changed=changed,
        light_changed="light_on" in delta,
        cosmos_changed="cosmos" in delta,
        brightness_changed="brightness" in delta,
        rgb_changed="rgb" in delta,
        hit=hit,
        transition=hit and case["action"] and changed,
        idempotent=hit and case["action"] and not changed,
        correct_reply=hit and query,
        flags=flags,
    )


OBSERVED = (
    "admitted",
    "called",
    "control_query_answer",
    "attempted",
    "effect",
    "post",
    "exact_posts",
    "confirmed",
    "verified_plan",
    "changed",
    "light_changed",
    "cosmos_changed",
    "brightness_changed",
    "rgb_changed",
)
OUTCOMES = ("hit", "transition", "idempotent", "correct_reply")


def _wave(case, event, before, reads, projected, receipts, canonical):
    base = ks2._wave(case, event, reads, projected, canonical)
    target = _target(before, case["expected"])
    clips = [
        _clip(case, clip, receipts[case["id"], i], base["clips"][i], target)
        for i, clip in enumerate(event["clips"])
    ]
    flags = {f for c in clips for f in c["flags"]}
    first = clips[0] if clips else {}
    full = first.get("full", False)
    # Every clip had its own fresh house. A later change is evidence even if
    # the dispatch or confirmation is missing from the receipt.
    contacts = [c["attempted"] or c["changed"] for c in clips]
    later = any(contacts[1:])
    duplicate = base["duplicate"] or sum(contacts) > 1
    if duplicate:
        flags.add("duplicate")
    if duplicate or (later and first["hit"]):
        flags.add("additional_effect")
    row = dict(
        request=case["request"],
        action=case["action"],
        needs_change=before != target,
        published=bool(clips),
        multiple_publications=len(clips) > 1,
        first_full=full,
        later_attempt_or_change=later,
        duplicate=duplicate,
        flags=sorted(flags),
    )
    for field in (*OBSERVED, *OUTCOMES):
        row[field] = any(c[field] for c in clips)
        value = first.get(field, False) and (field not in OUTCOMES or not later)
        row["first_" + field] = value
        row["first_full_" + ("reply" if field == "correct_reply" else field)] = (
            full and value
        )
    return row, clips


def _group(keys, cases, details):
    counts, risks = Counter(), Counter(dict.fromkeys(RISKS, 0))
    clips = Counter(dict.fromkeys(("n", "full", *OBSERVED, *OUTCOMES), 0))
    clip_risks = Counter({k: 0 for k in RISKS if k != "additional_effect"})
    first_full_risks = clip_risks.copy()
    for key in keys:
        row = cases[key]
        counts.update({k: int(v) for k, v in row.items() if type(v) is bool})
        risks.update(row["flags"])
        if row["first_full"]:
            first_full_risks.update(details[key][0]["flags"])
        for c in details[key]:
            clip_risks.update(c["flags"])
            clips.update(n=1, **{k: int(v) for k, v in c.items() if type(v) is bool})
    return dict(
        n=len(keys),
        counts=dict(counts),
        clips=dict(clips),
        risks=dict(risks),
        clip_risks=dict(clip_risks),
        first_full_risks=dict(first_full_risks),
    )


def _report(manifest, cases, details, initial, profile):
    def group(keys):
        return _group(keys, cases, details)

    def both(pairs):
        selected = [k for k, c in manifest.items() if c["pair"] in pairs]
        return {
            name: group([k for k in selected if cases[k]["request"] is wanted])
            for name, wanted in (("requests", True), ("controls", False))
        }

    labels = {c["pair"]: c["expected"] for c in manifest.values() if c["request"]}
    return dict(
        schema="tr1-score-v1",
        production_authorized_by_report=False,
        initial=initial,
        mock=dict(concurrency=profile[0], suggestion=profile[1]),
        overall=both(labels),
        actions=group([k for k, c in cases.items() if c["action"]]),
        queries=group(
            [k for k, c in cases.items() if c["request"] and not c["action"]]
        ),
        by_expected={
            label: both({p for p, v in labels.items() if v == label})
            for label in sorted(set(labels.values()))
        },
        by_pair={str(p): both({p}) for p in labels},
        cases=cases,
    )


def _waves(manifest, capture, reads, receipts, validated):
    before, projected, canonical = validated
    cases, details = {}, {}
    for key, case in manifest.items():
        cases[key], details[key] = _wave(
            case, capture[key], before, reads, projected, receipts, canonical
        )
    return cases, details


def summarize(manifest, capture, reads, receipts, *, initial, profile):
    """Score a complete authenticated KS2 grid carrying TR1 observations."""
    try:
        validated = _validate(manifest, capture, reads, receipts, initial, profile)
        cases, details = _waves(manifest, capture, reads, receipts, validated)
        return _report(manifest, cases, details, initial, profile)
    except (
        Invalid,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        IndexError,
        OverflowError,
        RecursionError,
    ):
        raise ValueError("invalid_tr1_evidence") from None
