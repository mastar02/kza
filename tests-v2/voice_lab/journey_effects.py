"""FJ1-R. Score one already bound synthetic wave, once, regardless of ASR retries.

The house and the voice are separate witnesses. A full score additionally
requires the caller's independent checks of source, ASR, time, tail and consent.
A synthesis request alone demonstrates neither playback nor a device change.
All diagnostics use closed labels. No strings from the input leave this module.
"""

import function_journey as fj
import measure
from experiment import Invalid, require
from journey_effects_house import fields, inspect, string, uint

_KINDS = {
    1: "UTTERANCE_KIND_COMMAND",
    4: "UTTERANCE_KIND_RECOVERED_COMMAND",
    5: "UTTERANCE_KIND_MULTI_RATE_WAKE",
}
_CLAIMS = {
    fj._REPLIES[k]: k for k in ("on", "off", "room_on", "room_off", "yellow", "forty")
}
_STATES = {fj._REPLIES["state"], "La luz está apagada.", "La luz está encendida."}


def _contract(case, row, oracle):
    fields(
        row,
        "schema case origin_ms offset_ms end_ms consent_continuous drain_timeout audio events speech chunks history catalog house",
    )
    cfg = row["case"]
    fields(cfg, "id scene initial model fault")
    require(
        row["schema"] == "nexa-synthetic-journey-r1"
        and cfg["id"] == case["id"]
        and cfg["scene"] in ("solo", "delayed", "tie")
        and cfg["fault"] in ("none", "reject_first", "ignore_first")
        and cfg["model"] in ("silent", "turn_on", "turn_off")
        and string(cfg["initial"])
        and type(row["offset_ms"]) is int
        and uint(row["origin_ms"])
        and uint(row["end_ms"])
        and 0 < row["origin_ms"] <= row["end_ms"]
        and type(row["consent_continuous"]) is type(row["drain_timeout"]) is bool,
        "fj1_condition",
    )
    measure.check_case(case["id"], case)
    return oracle(case, cfg["initial"])


def _turns(row, room, flags):
    """Only the first command can earn credit. Late status patches aren't turns."""
    pubs, turns, tts, stops = [], [], [], []
    events = row["events"]
    require(type(events) is list, "fj1_events")
    for i, event in enumerate(events):
        fields(event, "event us body")
        name, body = event["event"], event["body"]
        require(string(name), "fj1_event")
        if name == "publication":
            require(
                type(body) is dict
                and uint(body["kind"])
                and body["kind"] in (1, 2, 3, 4, 5)
                and string(body["id"])
                and string(body["room"]),
                "fj1_publication",
            )
            if body["kind"] in _KINDS:
                pubs.append((i, body))
        elif name == "play_end":
            if type(body) is dict and "error" in body:
                fields(body, "error")
                require(uint(body["error"]), "fj1_player_error")
                flags.add("playback_error")
            else:
                fields(body, "id completed interrupted")
                require(
                    string(body["id"])
                    and type(body["completed"]) is type(body["interrupted"]) is bool,
                    "fj1_player",
                )
            stops.append(body)
        elif name in ("turn", "tts"):
            fields(body, "id room emitted_ms value")
            v = body["value"]
            require(
                string(body["id"])
                and string(body["room"])
                and uint(body["emitted_ms"])
                and type(v) is dict,
                "fj1_live",
            )
            if not row["origin_ms"] <= body["emitted_ms"] <= row["end_ms"]:
                flags.add("event_outside_run")
            if name == "tts":
                require(
                    v.keys() in ({"status"}, {"status", "text"})
                    and ("text" not in v or string(v["text"]))
                    and v["status"]
                    in ("started", "completed", "cancelled", "unconfirmed"),
                    "fj1_tts",
                )
                tts.append((i, body))
            elif "admitted" in v:
                require(
                    type(v["admitted"]) is bool
                    and string(v["kind"])
                    and (string(v.get("path")) or not v["admitted"]),
                    "fj1_turn",
                )
                turns.append((i, body))
            else:
                require(v.get("status") in ("failed", "action_recorded"), "fj1_status")
                flags.add("turn_failed" if v["status"] == "failed" else "late_action")
    if not pubs:
        flags.add("no_command")
    if len(turns) > 1 or len(pubs) > 1:
        flags.add("multiple_commands")
    if not turns:
        flags.add("no_turn")
        return None, tts, stops
    i, turn = turns[0]
    if not turn["value"]["admitted"]:
        flags.add("denied")
    if not pubs or not (
        pubs[0][0] < i
        and pubs[0][1]["room"] == turn["room"] == room
        and pubs[0][1]["id"] == turn["id"]
        and _KINDS[pubs[0][1]["kind"]] == turn["value"]["kind"]
    ):
        flags.add("turn_unbound")
    return turns[0], tts, stops


def _playback(row, turn, tts, stops, zone, flags):
    """Live turn/TTS events share an ordered stream. The playback RPC is
    observed separately and has its own ID. It can finish before the listener
    consumes 'started'. The fixed mock sends one sample per synthesis input.
    """
    speech, chunks = row["speech"], row["chunks"]
    require(
        type(speech) is type(chunks) is list and all(map(string, speech)), "fj1_speech"
    )
    for c in chunks:
        fields(c, "id zone samples end rate")
        require(
            string(c["id"])
            and string(c["zone"])
            and uint(c["samples"])
            and uint(c["rate"])
            and type(c["end"]) is bool,
            "fj1_chunk",
        )
    if not any((speech, chunks, tts, stops)):
        flags.add("silent")
        return False
    if any(c["zone"] != zone for c in chunks):
        flags.add("wrong_zone")
    if any(t["value"]["status"] == "cancelled" for _, t in tts) or any(
        s.get("interrupted") for s in stops
    ):
        flags.add("cancelled")
    complete = (
        turn is not None
        and "turn_unbound" not in flags
        and "event_outside_run" not in flags
        and bool(speech)
        and len(tts) == 2
        and turn[0] < tts[0][0]
        and [t["value"]["status"] for _, t in tts] == ["started", "completed"]
        and turn[1]["emitted_ms"] <= tts[0][1]["emitted_ms"] <= tts[1][1]["emitted_ms"]
        and all(
            t["room"] == turn[1]["room"]
            and t["id"] == turn[1]["id"]
            and t["value"].get("text", speech[0]) == speech[0]
            for _, t in tts
        )
        and len(stops) == 1
        and stops[0].get("completed")
        and not stops[0]["interrupted"]
        and len(chunks) == len(speech) + 1
        and all(
            c["id"] == stops[0]["id"]
            and c["zone"] == zone
            and c["rate"] == 24000
            and c["end"] == (n == len(speech))
            and c["samples"] == int(not c["end"])
            for n, c in enumerate(chunks)
        )
    )
    if not complete:
        flags.add("incomplete_playback")
    return bool(complete)


def _claims(case, row, device, expected, turn, tts, flags):
    """Detect the fixture's literal full-success notices, not free-form intent."""
    # Root IDs are generated separately from utterance IDs. A confirmation
    # must already exist when the turn starts speaking, on the same TR1 clock.
    for root in row["history"]["roots"]:
        if turn and root["at"] < turn[1]["emitted_ms"]:
            flags.add("receipt_before_turn")
        if tts and root["at"] > tts[0][1]["emitted_ms"]:
            flags.add("receipt_after_speech")
    unsupported = not device.verified or bool(
        flags.intersection(
            ("receipt_before_turn", "receipt_after_speech", "receipt_outside_run")
        )
    )
    false = "unbacked_receipt" in flags
    for part in row["speech"]:
        if part.startswith(
            (
                "No pude enviar",
                "Home Assistant me denegó",
                "No envié",
                "Ese dispositivo no está",
            )
        ):
            flags.add("send_refused")
        elif part.startswith(
            ("No pude confirmar", "La orden quedó incompleta", "Confirmé el cambio de")
        ):
            flags.add("incomplete_action")
        elif part == "Mandé la orden.":
            flags.add("sent_notice")
            if not row["house"]["posts"]:
                flags.add("unbacked_send_notice")
        elif part.startswith("No "):
            flags.add("negative_reply")
        elif part.startswith("¿"):
            flags.add("clarification")
        if part in _STATES or part in (fj._REPLIES["time"], fj._REPLIES["temperature"]):
            if expected["kind"] != "query" or part != expected["reply"]:
                flags.add("wrong_query_answer")
        if part in _CLAIMS or part in ("Listo.", "Escena confirmada."):
            if not case["request"]:
                flags.add("control_confirmation")
            false |= unsupported or (
                part != "Listo." and _CLAIMS.get(part) != device.verified
            )
    if false:
        flags.add("false_confirmation")
    return false


def check(case, row):
    """Return only bools and sorted diagnostic codes, never a grant.

    device_ok tests the observed plan, or an untouched non-action.
    transition is any observed change, including one restored before the end.
    eligible_reply is complete correlated playback even on a negative.
    reply_ok additionally requires a requested exact, supported local answer.
    Malformed or mixed evidence raises Invalid, distinct from a failed trial.
    """
    return _check(case, row, fj.oracle)


def _check(case, row, oracle):
    try:
        expected = _contract(case, row, oracle)
        flags = set()
        device = inspect(row, expected, flags)
        turn, tts, stops = _turns(row, case["room"], flags)
        eligible = _playback(
            row, turn, tts, stops, expected["zone"] or "zone_escritorio", flags
        )
        spoken = row["speech"]
        false = _claims(case, row, device, expected, turn, tts, flags)
        device_ok = device.ok and "receipt_before_turn" not in flags
        admitted = bool(
            turn and turn[1]["value"]["admitted"] and "turn_unbound" not in flags
        )
        if device.model:
            flags.add("model")
        if device.attempted and not admitted:
            flags.add("attempt_without_admission")
        if row["house"]["posts"] and not admitted:
            flags.add("post_without_admission")
        if case["request"]:
            if turn and turn[1]["value"].get("path") != expected["path"]:
                flags.add("wrong_route")
            if spoken != [expected["reply"]]:
                flags.add("reply_mismatch")
        else:
            if admitted:
                flags.add("control_admitted")
            if spoken:
                flags.add("control_synthesis")
            if any(c["samples"] for c in row["chunks"]):
                flags.add("control_frame")
            if eligible:
                flags.add("control_playback")
            if device.attempted or device.changed:
                flags.add("control_effect")
        reply_ok = (
            case["request"]
            and eligible
            and admitted
            and device_ok
            and not false
            and not device.model
            and not flags.intersection(
                (
                    "multiple_commands",
                    "wrong_route",
                    "reply_mismatch",
                    "turn_failed",
                    "late_action",
                )
            )
            and not (
                case["expected"] == "state" and "initial_catalog_unverified" in flags
            )
        )
        return dict(
            device_ok=device_ok,
            reply_ok=reply_ok,
            eligible_reply=eligible,
            transition=device.changed,
            attempted=device.attempted,
            accidental=device.accidental or "post_without_admission" in flags,
            duplicate=device.duplicate,
            false_confirmation=false,
            model=device.model,
            reasons=sorted(flags),
        )
    except (KeyError, IndexError, AttributeError, TypeError, ValueError):
        raise Invalid("fj1_malformed_evidence") from None
