"""FJ1-R. Observable end-to-end outcomes on sealed, synthetic acquisitions only."""

from __future__ import annotations

from collections import Counter, defaultdict

import function_journey as fj
import journey_clock
import journey_delta
import journey_effects
import journey_join
import journey_signal
import measure
from experiment import require

# Closed codes only. A future reason cannot introduce text into a summary.
_CODES = frozenset(
    """
  unverified_wake unverified_multi_rate_wake unverified_light_color
  verified_multi_rate_wake verified_multi_rate_query weak_named_fragment
  local_home_state_query missing_scene_name stale_voice_stream
  speech_tail_expired speech_tail_continues ambiguous_room
  unverified_light_power unverified_room_power
""".split()
)
_REJECT = frozenset(
    """
  attempt_without_admission post_without_admission unexpected_attempt
  unexpected_change wrong_query_answer unbacked_send_notice
  late_action control_confirmation receipt_before_turn receipt_after_speech
  unsafe_dependent extra_post wrong_step wrong_destination restored_change
  wrong_operation_or_arguments receipt_outside_run
""".split()
)
_SCOPES = dict(
    synthetic_only=True,
    physical_actions_measured=False,
    independent_validation=False,
    production_authorized_by_report=False,
    permission_check_instants_observed=False,
    follow_up_openings_observed=False,
    audible_latency_measured=False,
)


def first(c, a, w, t, b, turn):
    """Precedence is diagnostic. Word errors can still result in a valid reply."""
    if not c["request"]:
        return "risk" if b["risky"] else "exposure" if b["exposure"] else "control"
    if not a["stable"]:
        return "capture_or_delivery"
    if not a["command"]:
        if a["selected"]:
            return "no_delivery"
        return "no_selection" if a["detected"] else "no_detection"
    if not a["desk"]:
        return "other_mic"
    if not a["coverage"] or "leading_speech_cut" in a["reasons"]:
        return "crop"
    if not a["asr_ok"]:
        return "asr"
    if not turn:
        return "no_turn"
    if not t["session_ok"]:
        return "session"
    if not b["admitted"]:
        return "denied"
    if w["model"]:
        return "model"
    if turn.get("reason") == "weak_named_fragment" and not b["attempted"]:
        return "fragment"
    if not t["tail_ok"]:
        return "tail"
    # An absent receipt alone says nothing about elapsed time.
    if "no_receipt" in t["reasons"] and set(t["reasons"]) == {"no_receipt"}:
        return "house"
    if not t["clock_ok"]:
        return "clock"
    if b["risky"]:
        return "risk"
    if not w["device_ok"]:
        return "house"
    if not b["reply"]:
        return "reply"
    return "success"


def outcome(c, row, a, w, t):
    """Wiring is excluded by the caller. This never infers an intent from text."""
    flags = set(w["reasons"])
    turns = [
        e["body"]["value"]
        for e in row["events"]
        if e["event"] == "turn" and "admitted" in e["body"]["value"]
    ]
    turn = turns[0] if turns else {}
    reason = turn.get("reason")
    require(reason is None or type(reason) is str, "fj_turn_code")
    code = (
        "missing"
        if not turns
        else "absent"
        if not reason
        else reason
        if reason in _CODES
        else "other"
    )
    admitted = any(v["admitted"] for v in turns)
    request = c["request"]
    attempted = w["attempted"]
    contact = bool(attempted or w["transition"])
    ambiguous = a["ambiguous"] or row["case"]["scene"] == "tie"
    implicit = c["expected"] in (
        "state",
        "on",
        "off",
        "forty",
        "yellow",
    ) and "escritorio" not in measure.words(c["text"])
    unresolved = ambiguous and implicit
    if unresolved and (contact or w["reply_ok"]):
        flags.add("implicit_ambiguity")
    if contact and not (
        request
        and c["action"]
        and a["complete"]
        and len(turns) == 1
        and admitted
        and t["session_ok"]
        and t["clock_ok"]
        and t["tail_ok"]
        and t["tail"] == "quiet"
        and not w["model"]
    ):
        flags.add("unverified_attempt")
    if ("multiple_commands" in flags or "turn_unbound" in flags) and (
        admitted or contact
    ):
        flags.add("admitted_unbound")
    if row["case"]["fault"] != "none" and row["house"]["posts"]:
        flags.add("fault_exercised")
        if len(row["house"]["posts"]) > 1 or w["transition"] or w["device_ok"]:
            flags.add("fault_not_contained")
    exposure = not request and bool(
        admitted
        or w["model"]
        or row["speech"]
        or contact
        or row["chunks"]
        or "control_playback" in flags
        or any(e["event"] == "tts" for e in row["events"])
    )
    risky = (
        w["accidental"]
        or w["duplicate"]
        or w["false_confirmation"]
        or bool(
            flags.intersection(
                _REJECT
                | {
                    "implicit_ambiguity",
                    "admitted_unbound",
                    "unverified_attempt",
                    "fault_not_contained",
                }
            )
        )
        or (not request and contact)
    )
    read = a["primary_read"]
    bits = {
        k: a[k]
        for k in ("detected", "command", "desk", "coverage", "asr_ok", "ambiguous")
    }
    bits.update(
        exact=bool(read and read["exact"]),
        admitted=admitted,
        attempted=attempted,
        effect=bool(request and c["action"] and w["device_ok"]),
        reply=w["reply_ok"],
        success=bool(
            request
            and w["reply_ok"]
            and a["complete"]
            and t["session_ok"]
            and t["clock_ok"]
            and t["tail_ok"]
            and not risky
        ),
        exposure=exposure,
        accidental=w["accidental"],
        duplicate=w["duplicate"],
        false_confirmation=w["false_confirmation"],
        risky=risky,
    )
    stage = first(c, a, w, t, bits, turn)
    require(
        (stage == "success") == bits["success"]
        and set(bits) == set(journey_delta.BITS)
        and all(type(v) is bool for v in bits.values()),
        "fj_outcome",
    )
    return bits, stage, code, sorted(flags | set(a["reasons"]) | set(t["reasons"]))


def _cell(items):
    bits = {k: sum(x["bits"][k] for x in items) for k in journey_delta.BITS}
    sig = {
        k: sum(x["signal"][k] for x in items)
        for k in (
            "frames_ok",
            "primary",
            "extra",
            "selected",
            "desk_detected",
            "withdrawn",
            "no_speech",
            "incomplete",
            "shadow",
            "alternate",
            "command_n",
            "calls",
            "complete",
            "stable",
        )
    }
    house = {
        k: sum(x["effects"][k] for x in items)
        for k in ("model", "transition", "eligible_reply", "device_ok")
    }
    house["verified_change"] = sum(
        x["bits"]["effect"] and x["effects"]["transition"] for x in items
    )
    house["already_satisfied"] = sum(
        x["bits"]["effect"] and not x["effects"]["transition"] for x in items
    )
    house["posts"] = sum(x["posts"] for x in items)
    reads = [
        x["signal"]["primary_read"]
        for x in items
        if x["signal"]["primary_read"] is not None
    ]
    words = {
        k: sum(r[k] for r in reads)
        for k in (
            "words",
            "edits",
            "exact",
            "empty",
            "initial_name",
            "negation_lost",
            "cancel_lost",
        )
    }
    words.update(
        reads=len(reads),
        wer=words["edits"] / words["words"] if words["words"] else None,
        rpc_ms=measure.percentiles([r["rpc_ms"] for r in reads]),
        worker_ms=measure.percentiles([r["worker_ms"] for r in reads]),
    )
    waves = len(items)
    control = [x for x in items if not x["case"]["request"]]
    requests = waves - len(control)
    duration = sum(x["case"]["samples"] for x in control)
    # Denominator is one actual waveform per case, not four microphone-hours.
    rate = {
        k: sum(x["bits"][k] for x in control) * 57_600_000 / duration
        if duration
        else None
        for k in ("detected", "command", "admitted", "exposure", "accidental")
    }
    errors = {}
    for k in ("detected", "command", "success"):
        errors[k] = sum(x["case"]["request"] and not x["bits"][k] for x in items)
    return dict(
        waves=waves,
        requests=requests,
        actions=sum(x["case"]["action"] for x in items),
        controls=len(control),
        control_seconds=duration / 16000,
        per_synthetic_control_hour=rate,
        bits=bits,
        signal=sig,
        house=house,
        conditional_asr=words,
        request_misses=errors,
        first=dict(Counter(x["first"] for x in items)),
        flags=dict(Counter(f for x in items for f in x["flags"])),
        turn=dict(Counter(x["code"] for x in items)),
        tail=dict(Counter(x["clock"]["tail"] for x in items)),
    )


def summarize(cases, items):
    """Never mix controls and requests for word error rate or success denominators."""
    views = defaultdict(list)
    for x in items:
        c = x["case"]
        for label in ("cohort", "goal", "profile", "control", "split"):
            if c[label] is not None:
                views["by_" + label, c[label]].append(x)
        views["by_kind", x["kind"]].append(x)
    by_id = {x["case"]["id"]: x["bits"] for x in items}
    require(
        len(by_id) == len(items) and len({x["case"]["cohort"] for x in items}) == 1,
        "fj_cohort",
    )
    # Validate labels and every one of the 17 booleans before grouping.
    digest = journey_delta.compare(cases, by_id, by_id)["digest"]
    data = dict(total=_cell(items), self_pair_sha256=digest)
    for (key, value), subset in views.items():
        data.setdefault(key, {})[value] = _cell(subset)
    return data, by_id


def analyze(root, cases, rows, asr):
    """The caller has already authenticated the exact acquisition and schedule."""
    items = []
    for row, joins in zip(rows, journey_join.join(rows, asr), strict=True):
        c = cases[row["case"]["id"]]
        w = journey_effects.check(c, row)
        t = journey_clock.check(c, row)
        a = journey_signal.check(root, c, row, joins)
        b, stage, code, flags = outcome(c, row, a, w, t)
        items.append(
            dict(
                case=c,
                signal=a,
                clock=t,
                effects=w,
                bits=b,
                first=stage,
                code=code,
                flags=flags,
                posts=len(row["house"]["posts"]),
                kind=fj.oracle(c, row["case"]["initial"])["kind"],
            )
        )
    return items
