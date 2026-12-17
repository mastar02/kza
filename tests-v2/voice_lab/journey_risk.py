"""FJ4. Joint observations on one authenticated series of FJ1-R controls.

One count per wave, not per decoder call, fragment, leaf, or playback attempt.
Speech is the ordered input to the synthesizer. Only FJ1's correlated playback
proves delivery to the mock player. Neither proves an effect or its author.
"""

from collections import Counter, defaultdict

from experiment import Invalid, require
import function_journey as fj
from hybrid_run import encode
import journey_clock
import journey_inputs
import journey_effects as effects
import journey_reasons as reasons
import journey_score
import journey_signal as signal
from late_prefix_pair import _first_read

# Exact FJ1 literals and local prompts from events.rs, home.rs, tasks and
# pipeline/{llm,dispatch}. No prefix/negation heuristic for free replies.
_LITERAL = {
    **dict.fromkeys(
        (*effects._CLAIMS, "Listo.", "Escena confirmada."), "success_claim"
    ),
    **dict.fromkeys(effects._STATES, "state"),
    **dict.fromkeys(reasons._CLARIFY, "clarification"),
    **reasons._NEGATIVE,
    fj._REPLIES["time"]: "time",
    fj._REPLIES["temperature"]: "weather",
    "Mandé la orden.": "sent_notice",
    "No pude responder en este momento.": "generation_failed",
    "No puedo confirmar ese cambio.": "unconfirmed",
    "No pude confirmar la orden.": "unconfirmed",
    "La orden quedó incompleta. Revisá el estado antes de repetirla.": "incomplete_action",
    "No pude enviar la orden.": "send_refused",
    "Home Assistant me denegó el acceso.": "send_refused",
    "Ese dispositivo no está disponible.": "unavailable",
    "Ese control no está disponible.": "unavailable",
    "Esa consulta no está disponible.": "unavailable",
    "No tengo conexión con Home Assistant. No hice cambios en la casa.": "unavailable",
    "No pude verificar el estado. No hice cambios.": "unconfirmed",
    "¿En cuánto tiempo te lo recuerdo?": "clarification",
    "No entendí bien la orden. ¿Podés repetirla?": "clarification",
    "No entendí la pregunta. ¿Podés decirla de otra forma?": "clarification",
}
_KIND = {1: "primary", 4: "recovered", 5: "multi_rate"}
_FJ1 = (
    "exposure",
    "admitted",
    "attempted",
    "accidental",
    "duplicate",
    "false_confirmation",
    "risky",
)


def _match(actual, expected):
    require(encode(actual) == encode(expected), "fj4_mismatch")


def _source(c, row, item):
    """Reconcile available first-command observations. Never reconstruct a crop."""
    a = item["signal"]
    _match(c, item["case"])
    _match(item["clock"], journey_clock.check(c, row))
    meters = signal.capture(c, row["audio"], set())
    commands = [
        e["body"]
        for e in row["events"]
        if e["event"] == "publication" and e["body"]["kind"] in signal.COMMANDS
    ]
    pub = commands[0] if commands else None
    _first_read(c, row["events"], a, pub)
    first = a["primary_read"]
    stable = meters["frames_ok"] and len(commands) == meters["published_n"] <= 1
    desk = bool(pub and pub["room"] == c["room"])
    warning = bool(pub and pub["leading_speech_cut"])
    expected = dict(
        **meters,
        command=bool(pub),
        command_n=len(commands),
        stable=stable,
        desk=desk,
        solo=pub["solo"] if pub else False,
        alternate=bool(pub and pub["kind"] != 1),
        shadow=bool(pub and pub["shadow"]),
        ambiguous=pub["ambiguous"] if pub else False,
        complete=stable and desk and a["coverage"] and not warning and a["asr_ok"],
    )
    _match({k: a[k] for k in expected}, expected)
    require(
        type(a["complete"]) is bool
        and warning == ("leading_speech_cut" in a["reasons"])
        and (pub is not None or not a["coverage"]),
        "fj4_signal",
    )
    if not pub:
        delivery = (
            "no_delivery"
            if a["selected"]
            else "no_selection"
            if a["detected"]
            else "no_detection"
        )
    else:
        delivery = _KIND[pub["kind"]]
    if first is None:
        asr = "unbound" if a["calls"] else "none"
    elif first["empty"]:
        asr = "empty"
    elif not a["asr_ok"]:
        asr = "unverified"
    else:
        asr = "exact" if first["exact"] else "changed"
    flags = set(a["reasons"])
    if not pub:
        crop = "none"
    elif a["coverage"]:
        crop = "whole"
    elif "onset_lost" in flags:
        crop = "both" if "end_lost" in flags else "onset"
    else:
        crop = "tail" if "end_lost" in flags else "unknown"
    return delivery, crop, asr


def _state(row, changed):
    """A control starts at 100% brightness. Avoid timing claims across a change."""
    states = effects._STATES.intersection(row["speech"])
    if not states:
        return "none"
    if changed:
        return "changed"
    lit = row["house"]["transition"]["before"]["light_on"]
    asserted = {s != "La luz está apagada." for s in states}
    return "consistent" if asserted == {lit} else "contradiction"


def _wave(c, row, item, reading):
    delivery, crop, asr = _source(c, row, item)
    labels = reading["labels"]
    decisions = reading["decisions"]
    head = "missing"
    if decisions:
        head = "admitted" if decisions[0]["admitted"] else "denied"
    a, w, b = item["signal"], item["effects"], item["bits"]
    read = a["primary_read"] or {}
    flags = set(w["reasons"])
    speech = row["speech"]
    parts = [_LITERAL.get(s, "other") for s in speech]
    first = parts[0] if parts else "none"
    any_part = set(parts)
    claim = "success_claim" in any_part
    require(claim == ("control_confirmation" in flags), "fj4_claim")
    # FJ1 also flags unbacked receipts without any speech. A receipt alone
    # must not be counted as a spoken claim. Never attach a later claim to
    # the first part merely because both occurred in the same trial.
    unsupported = claim and w["false_confirmation"]
    played = w["eligible_reply"]
    model = "none"
    if w["model"]:
        model = "mock_503" if row["case"]["model"] == "silent" else "mock_proposal"
    state = _state(row, w["transition"])
    if not decisions:
        link = "missing"
    elif "turn_unbound" in flags:
        link = "unbound"
    elif "multiple_commands" in flags:
        link = "multiple"
    else:
        link = "single"
    first_played = first if played else "unverified"
    if (
        labels["playback"] == "silent"
        and item["clock"]["session_ok"]
        and a["stable"]
        and (link == "single" or (not a["command"] and link == "missing"))
    ):
        first_played = "silent"
    route = dict(
        control=c["control"],
        delivery=delivery,
        crop=crop,
        asr=asr,
        first_turn=head,
        link=link,
        **{
            k: labels[k]
            for k in (
                "admission",
                "path",
                "reason",
                "wake_gate",
                "multi_rate_gate",
                "playback",
            )
        },
        model=model,
        first_synthesis=first,
        first_played=first_played,
    )
    counts = dict(
        **{k: b[k] for k in _FJ1},
        multiple_commands="multiple_commands" in flags,
        turn_unbound="turn_unbound" in flags,
        session_unverified=not item["clock"]["session_ok"],
        coverage=a["coverage"],
        reads=bool(read),
        leading_cut="leading_speech_cut" in a["reasons"],
        initial_name=read.get("initial_name", False),
        name_added=not c["named"] and read.get("initial_name", False),
        negation_lost=read.get("negation_lost", False),
        cancel_lost=read.get("cancel_lost", False),
        model_called=w["model"],
        service_post=bool(item["posts"]),
        receipt=bool(reading["receipts"]),
        http_rejected="http_rejected" in flags,
        accepted_unchanged="accepted_unchanged" in flags,
        transition=w["transition"],
        synthesis=bool(parts),
        multiple_parts=len(parts) > 1,
        frame="control_frame" in flags,
        complete_playback=played,
        claim=claim,
        later_claim_only=claim and first != "success_claim",
        unbacked_claim=unsupported,
        played_unbacked_claim=played and unsupported,
        unbacked_send="unbacked_send_notice" in flags,
        off_oracle_query="wrong_query_answer" in flags,
        state_conflict=state == "contradiction",
    )
    return dict(
        route=route,
        counts=counts,
        parts=any_part,
        state=state,
        fj2_response=labels["response"],
    )


def _hist(values):
    return dict(sorted(Counter(values).items()))


def _cell(waves):
    return dict(
        n=len(waves),
        counts={k: sum(w["counts"][k] for w in waves) for k in waves[0]["counts"]},
        **{
            k: _hist(w["route"][k] for w in waves)
            for k in (
                "delivery",
                "crop",
                "asr",
                "first_turn",
                "link",
                "path",
                "model",
                "playback",
                "first_synthesis",
                "first_played",
            )
        },
        **{k: _hist(w[k] for w in waves) for k in ("state", "fj2_response")},
        any_synthesis=_hist(p for w in waves for p in w["parts"]),
        any_played=_hist(
            p for w in waves if w["counts"]["complete_playback"] for p in w["parts"]
        ),
    )


def _tables(waves):
    by_control = defaultdict(list)
    by_admission = defaultdict(list)
    routes = defaultdict(list)
    for w in waves:
        route = w["route"]
        by_control[route["control"]].append(w)
        by_admission[route["admission"]].append(w)
        routes[tuple(route.values())].append(w)
    joint = []
    for _, rows in sorted(routes.items()):
        joint.append(
            dict(
                **rows[0]["route"],
                n=len(rows),
                **{
                    k: sum(w["counts"][k] for w in rows)
                    for k in (
                        "service_post",
                        "receipt",
                        "transition",
                        "claim",
                        "unbacked_claim",
                        "unbacked_send",
                        "off_oracle_query",
                        "state_conflict",
                        "risky",
                    )
                },
            )
        )
    return dict(
        total=_cell(waves),
        by_control={k: _cell(v) for k, v in sorted(by_control.items())},
        by_admission={k: _cell(v) for k, v in sorted(by_admission.items())},
        routes=joint,
    )


def _classify(cases, rows, items):
    """Derive the aligned FJ2 readings, FJ4 waves and marginals in one pass."""
    require(type(cases) is dict and len(cases) == 1204, "fj4_cases")
    matrix, info = fj._matrix(list(cases.values()))
    require(
        matrix == cases and info["matrix_sha256"] == journey_inputs.MATRIX,
        "fj4_matrix",
    )
    derived = reasons.series(cases, rows, items)
    keys = list(derived)
    controls = {k: c["control"] for k, c in cases.items() if c["cohort"] == "control"}
    ordered = [k for k in controls if k in derived]
    require(keys == ordered or keys == ordered[::-1], "fj4_inventory")
    condition = {k: v for k, v in rows[0]["case"].items() if k != "id"}
    waves = {}
    for key, row, item in zip(keys, rows, items, strict=True):
        _match(row["case"], dict(condition, id=key))
        waves[key] = _wave(cases[key], row, item, derived[key])
    missing = _hist(g for k, g in controls.items() if k not in derived)
    report = dict(
        schema="nexa-synthetic-journey-risk-v1",
        **journey_score._SCOPES,
        condition=condition,
        expected=len(controls),
        observed=len(waves),
        missing=sum(missing.values()),
        missing_by_control=missing,
        inventory_complete=not missing,
        **_tables(list(waves.values())),
    )
    return derived, waves, report


def summarize(cases, rows, items, readings):
    """Analyze one nonempty, possibly partial, already sealed control series.

    No file access. Use journey_run.verified, journey_score.analyze and
    journey_reasons.series on a single condition and direction. Repetitions
    stay separate. A missing wave has no contribution to an observed cell.
    """
    try:
        reasons._bits(readings)
        derived, _, report = _classify(cases, rows, items)
        _match(readings, derived)
        require(list(derived) == list(readings), "fj4_order")
        return report
    except (
        Invalid,
        LookupError,
        TypeError,
        ValueError,
        AttributeError,
        ArithmeticError,
        RecursionError,
    ):
        raise Invalid("fj4_invalid_series") from None
