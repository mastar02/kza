"""FJ2-R. Closed, in-memory diagnostics for already authenticated FJ1-R pairs.

A local clarification requires one known complete utterance, one bound turn,
correlated playback, a valid session, no model call, no service POST, no
receipt and no observed change. The room verb prompt and the generic repeat
prompt share a turn reason. Only the former identifies the explicit room verb
instruction, and requires the fast domotics route. A prompt is neither a
receipt nor credit for a missed action.
Only the original oracle decides reply and success. A nominal LLM route and
an observed model call are recorded separately. A complete playback marked
'model' had a model call in the same trial, including fallback after failure.
It does not attribute the exact words to the model. The first decision and
first denied reason are marginals. Ordered details retain further decisions,
root receipts and their leaf statuses.

Unknown strings collapse into fixed categories. No transcript, utterance ID,
receipt ID, device name, raw timestamp or free-text digest leaves this module.
In comparisons across builds, route changes are diagnostic. On repetitions
of the same binary, even a hidden route change is evidence of instability
and journey_pair rejects the comparison. Nothing here authorizes dispatch.
"""

from collections import Counter, defaultdict
from copy import deepcopy

import function_journey as fj
import journey_delta as delta
import journey_effects as effects
import journey_score as score
from experiment import Invalid, require
from hybrid_run import encode, sha
from journey_effects_house import _STATUS
from light_losses_score import PATHS, REASONS


# Exact constants in nexa-brain events.rs, pipeline/dispatch.rs and tasks/mod.rs.
# Never infer a negative from a prefix, punctuation, or the recognized request.
_CLARIFY = {
    "No hice cambios. Repetí mi nombre, decí «encendé» y nombrá la habitación.": "room_verb",
    "No entendí bien. Repetí mi nombre y el pedido.": "repeat",
    "Repetí mi nombre y el pedido con la habitación.": "room_short",
    "Repetí el pedido diciendo Nexa y el nombre de la habitación.": "room",
    fj._REPLIES["ask_scene"]: "scene",
    fj._REPLIES["ask_climate"]: "climate",
}
_NEGATIVE = {
    "No hice cambios en la casa.": "no_change",
    "No entendí con seguridad.": "uncertain",
    "No entendí.": "not_understood",
    "No puedo ejecutar esa acción por voz.": "refusal",
    "No controlo cerraduras ni alarmas de seguridad por voz.": "security",
}
_REASONS = (
    REASONS
    | score._CODES
    | set(
        """
    unverified_light_setting unverified_modal_lights withdrawn_pending_light
    local_light_courtesy direct_light_setting conflicting_state_evidence
    withdrawn_reminder_read withdrawn_household_query uncontested_local_light
    unverified_light_state reminder_shadow_veto ambiguous_wake recovered_room
    duplicate_effect_collapsed overlapping_device_effects unverified_device_effects
    home_unavailable compound_security_refusal withdrawn_light_switch
""".split()
    )
)
_WAKE = set(
    "unverified_ring_stop unverified_split_name unverified_followup missing_initial_name conflicting_address".split()
)
_MULTI = set(
    "missing_verifier tokens_disagree missing_name insufficient_evidence outside_pattern matched".split()
)
_MISSING = {"missing", "absent", "other"}
_TURN = {
    "path": PATHS | _MISSING,
    "reason": _REASONS | _MISSING,
    "wake_gate": _WAKE | _MISSING,
    "multi_rate_gate": _MULTI | _MISSING,
}
_FIRST = set(
    """
    risk exposure control capture_or_delivery no_delivery no_selection no_detection
    other_mic crop asr no_turn session denied model fragment tail house clock reply success
""".split()
)
_COUNT = {"none", "one", "multiple"}
_AXES = {
    "first": _FIRST,
    "admission": {
        "missing",
        "admitted",
        "denied",
        "multiple_admitted",
        "multiple_denied",
        "mixed",
    },
    **_TURN,
    "denial": _TURN["reason"] | {"not_denied"},
    "turn_update": {"none", "failed", "action_recorded", "both"},
    "model_calls": _COUNT,
    "posts": _COUNT,
    "receipt": set(_STATUS) | {"missing", "multiple"},
    "state_change": {"observed", "none"},
    "playback": {"complete", "silent", "cancelled", "incomplete"},
    "response": {
        "silent",
        "unverified",
        "model",
        "negative",
        "clarification",
        "query",
        "action",
        "other",
    },
    "prompt": {"none", *_CLARIFY.values(), *_NEGATIVE.values()},
    "reply": {"supported", "not_proven"},
    "tail": set(
        "not_required missing unbound incomplete expired error unknown quiet continued".split()
    ),
}
_DETAIL = {"decisions", "receipts"}
_ERRORS = (
    KeyError,
    IndexError,
    AttributeError,
    TypeError,
    ValueError,
    OverflowError,
    RecursionError,
)


def _closed(value, domain):
    require(value is None or type(value) is str, "fj2_code")
    if value is None or not value:
        return "absent"
    # Missing/absent are reserved for actual absence, never input spellings.
    return value if value in domain and value not in _MISSING else "other"


def _decision(value):
    return dict(
        admitted=value["admitted"],
        **{k: _closed(value.get(k), allowed) for k, allowed in _TURN.items()},
    )


def _response(row, w, t, turns, kind):
    if not w["eligible_reply"]:
        if "silent" in w["reasons"]:
            return "silent", "silent", "none"
        status = "cancelled" if "cancelled" in w["reasons"] else "incomplete"
        return status, "unverified", "none"
    playback = "complete"
    if w["model"]:
        return playback, "model", "none"
    if w["reply_ok"] and kind in ("query", "transition", "idempotent"):
        return playback, "query" if kind == "query" else "action", "none"
    if (
        len(turns) == 1
        and len(row["speech"]) == 1
        and t["session_ok"]
        and not (w["attempted"] or w["transition"] or w["false_confirmation"])
        and not set(w["reasons"]).intersection(
            ("multiple_commands", "turn_failed", "late_action")
        )
    ):
        phrase = row["speech"][0]
        prompt = _CLARIFY.get(phrase)
        if prompt and turns[0]["admitted"]:
            fragment = turns[0]["reason"] == "weak_named_fragment"
            fast = turns[0]["path"] == "PATH_TYPE_FAST_DOMOTICS"
            if (prompt not in ("room_verb", "repeat") or fragment) and (
                prompt != "room_verb" or fast
            ):
                return playback, "clarification", prompt
        if phrase in _NEGATIVE:
            return playback, "negative", _NEGATIVE[phrase]
    return playback, "other", "none"


def _count(n):
    return "none" if not n else "one" if n == 1 else "multiple"


def _decision_labels(decisions, receipts):
    main = decisions[0] if decisions else dict.fromkeys(_TURN, "missing")
    denied = [d["reason"] for d in decisions if not d["admitted"]]
    if not decisions:
        admission = "missing"
    elif denied and len(denied) < len(decisions):
        admission = "mixed"
    else:
        admission = ("multiple_" if len(decisions) > 1 else "") + (
            "denied" if denied else "admitted"
        )
    return dict(
        admission=admission,
        **{k: main[k] for k in _TURN},
        denial=denied[0] if denied else "not_denied" if decisions else "missing",
        receipt="missing"
        if not receipts
        else "multiple"
        if len(receipts) > 1
        else receipts[0]["status"],
    )


def _reading(c, row, item):
    # Reconcile the raw playback and receipt evidence with the trusted scorer.
    # Signal and clock evaluations already exist. Do not replay or open inputs.
    w = effects.check(c, row)
    t = item["clock"]
    require(
        all(type(t[k]) is bool for k in ("session_ok", "clock_ok", "tail_ok")),
        "fj2_clock",
    )
    bits, first, code, flags = score.outcome(c, row, item["signal"], w, t)
    kind = fj.oracle(c, row["case"]["initial"])["kind"]
    posts = len(row["house"]["posts"])
    require(
        item["case"] == c
        and encode(item["effects"]) == encode(w)
        and encode(item["bits"]) == encode(bits)
        and item["kind"] == kind
        and item["first"] == first
        and item["code"] == code
        and item["flags"] == flags
        and type(item["posts"]) is int
        and item["posts"] == posts,
        "fj2_alignment",
    )
    decisions = [
        _decision(event["body"]["value"])
        for event in row["events"]
        if event["event"] == "turn" and "admitted" in event["body"]["value"]
    ]
    receipts = [
        dict(status=r["status"], leaves=[e["status"] for e in r["effects"]])
        for r in row["history"]["receipts"]
    ]
    playback, response, prompt = _response(row, w, t, decisions, kind)
    updates = [
        name
        for reason, name in (
            ("turn_failed", "failed"),
            ("late_action", "action_recorded"),
        )
        if reason in w["reasons"]
    ]
    labels = dict(
        turn_update="both" if len(updates) == 2 else updates[0] if updates else "none",
        first=first,
        **_decision_labels(decisions, receipts),
        model_calls=_count(row["house"]["llm_calls"]),
        posts=_count(posts),
        state_change="observed" if w["transition"] else "none",
        playback=playback,
        response=response,
        prompt=prompt,
        reply="supported" if w["reply_ok"] else "not_proven",
        tail=t["tail"],
    )
    return dict(
        condition=dict(row["case"]),
        bits=bits,
        labels=labels,
        decisions=decisions,
        receipts=receipts,
    )


def _labels(data, schema):
    return (
        type(data) is dict
        and data.keys() == schema.keys()
        and all(
            type(data[k]) is str and data[k] in codes for k, codes in schema.items()
        )
    )


def _validate(key, reading):
    require(
        type(reading) is dict
        and reading.keys() == {"condition", "bits", "labels", *_DETAIL}
        and _labels(reading["labels"], _AXES),
        "fj2_labels",
    )
    condition = reading["condition"]
    require(
        _labels(
            condition,
            dict(
                id={key},
                scene={"solo", "delayed", "tie"},
                fault={"none", "reject_first", "ignore_first"},
                model={"silent", "turn_on", "turn_off"},
                initial={"off_off", "on_off", "off_on", "on_on"},
            ),
        ),
        "fj2_condition",
    )
    rows = reading["decisions"]
    require(
        type(rows) is list
        and len(rows) <= 2048
        and all(
            type(d) is dict
            and d.keys() == {"admitted", *_TURN}
            and type(d["admitted"]) is bool
            and _labels({k: d[k] for k in _TURN}, _TURN)
            for d in rows
        ),
        "fj2_decisions",
    )
    receipts = reading["receipts"]
    require(
        type(receipts) is list
        and len(receipts) < 128
        and all(
            type(r) is dict
            and r.keys() == {"status", "leaves"}
            and type(r["leaves"]) is list
            and all(
                type(s) is str and s in _STATUS for s in (r["status"], *r["leaves"])
            )
            for r in receipts
        ),
        "fj2_receipts",
    )
    labels, bits = reading["labels"], reading["bits"]
    require(
        all(labels[k] == v for k, v in _decision_labels(rows, receipts).items())
        and bits["admitted"] is any(d["admitted"] for d in rows)
        and bits["attempted"] is bool(receipts or labels["posts"] != "none")
        and bits["reply"] is (labels["reply"] == "supported")
        and bits["success"] is (labels["first"] == "success"),
        "fj2_contradiction",
    )


def _bits(data):
    require(type(data) is dict and bool(data), "fj2_empty")
    for key, reading in data.items():
        require(type(key) is str, "fj2_key")
        _validate(key, reading)
    return {k: x["bits"] for k, x in data.items()}


def series(cases, rows, items):
    """Use the aligned full lists from one journey_pair._series invocation."""
    try:
        require(
            type(rows) is list and type(items) is list and len(rows) == len(items),
            "fj2_rows",
        )
        out = {}
        for row, item in zip(rows, items, strict=True):
            key = row["case"]["id"]
            require(key not in out and key in cases, "fj2_case")
            out[key] = _reading(cases[key], row, item)
        bits = _bits(out)
        delta._keys(cases, bits, bits)
        return out
    except _ERRORS:
        raise Invalid("fj2_malformed") from None


def _cell(waves):
    before, after, transitions = {}, {}, {}
    for axis in _AXES:
        pairs = Counter(
            (w["before"]["labels"][axis], w["after"]["labels"][axis]) for w in waves
        )
        a, b = Counter(), Counter()
        moves = []
        for (left, right), n in sorted(pairs.items()):
            a[left] += n
            b[right] += n
            if left != right:
                moves.append(dict(before=left, after=right, n=n))
        before[axis] = dict(a)
        after[axis] = dict(b)
        transitions[axis] = moves
    return dict(
        n=len(waves),
        changed=sum(bool(w["changes"] or w["bit_changes"]) for w in waves),
        bits_changed=sum(bool(w["bit_changes"]) for w in waves),
        hidden_changes=sum(w["hidden"] for w in waves),
        changes_by_axis=dict(Counter(k for w in waves for k in w["changes"])),
        before=before,
        after=after,
        transitions=transitions,
    )


def compare(cases, before, after, *, repetition: bool):
    """Pair by canonical BA1 ID, not execution order. Never offset losses with gains."""
    try:
        require(type(repetition) is bool, "fj2_repeat")
        keys = delta._keys(cases, _bits(before), _bits(after))
        groups = {"goal": defaultdict(list), "control": defaultdict(list)}
        waves = []
        for key in keys:
            a, b = before[key], after[key]
            require(a["condition"] == b["condition"], "fj2_condition")
            changes = [k for k in _AXES if a["labels"][k] != b["labels"][k]]
            changes.extend(k for k in sorted(_DETAIL) if a[k] != b[k])
            bits = [k for k in delta.BITS if a["bits"][k] != b["bits"][k]]
            wave = dict(
                id=key,
                before=deepcopy(a),
                after=deepcopy(b),
                changes=changes,
                bit_changes=bits,
                hidden=bool(changes) and not bits,
            )
            waves.append(wave)
            for field, groups_by_value in groups.items():
                value = cases[key][field]
                if value is not None:
                    groups_by_value[value].append(wave)
        total = _cell(waves)
        return dict(
            total=total,
            **{
                f"by_{field}": {k: _cell(v) for k, v in subsets.items()}
                for field, subsets in groups.items()
            },
            changed=total["changed"],
            hidden_changes=total["hidden_changes"],
            repeat_divergence=repetition and bool(total["changed"]),
            repeat_hidden_divergence=repetition and bool(total["hidden_changes"]),
            digest=sha(encode(waves)),
            waves=waves,
        )
    except _ERRORS:
        raise Invalid("fj2_malformed") from None
