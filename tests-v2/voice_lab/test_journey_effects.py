"""In-memory FJ1-R records. Neither models nor archived observations are read."""

import json
from copy import deepcopy

import pytest

import function_journey as fj
from experiment import Invalid
from journey_effects import check
from test_boundary_trace import _manifest

LAMP = "light.fixture"
GROUP = "light.grupo_escritorio"
SWITCH = "switch.escritorio_cosmos"
CHAT = "/local/v1/chat/completions"
ROOM = "escritorio"
CANARY = "test_canary_not_for_output"
FIELDS = set(
    "device_ok reply_ok eligible_reply transition attempted accidental duplicate false_confirmation model".split()
)


@pytest.fixture(scope="module")
def cases():
    return {
        c["expected"]: c | fj._annotation(c)
        for split in fj.SPLITS
        for c in _manifest(split)
    }


def _catalog(state):
    entities = []
    for key in (LAMP, GROUP, SWITCH):
        on = state["cosmos" if key == SWITCH else "light_on"]
        pct = None if key == SWITCH else (state["brightness"] * 100 + 127) // 255
        entities.append(
            dict(
                id=key,
                available=True,
                state="on" if on else "off",
                brightness_pct=pct,
                at=10,
            )
        )
    return dict(
        stale=False, age_ms=1, valid_for_ms=500, observed_ms=10, entities=entities
    )


def _step(path, state, status=200, method="GET"):
    return dict(
        method=method, path=path, status=status, state=deepcopy(state), mode="off"
    )


def _event(key, **body):
    return dict(event=key, body=body, us=500)


def _live(key, at, **data):
    return _event(key, id="utterance", room=ROOM, emitted_ms=at, value=data)


def _say(row, text, path="PATH_TYPE_FAST_DOMOTICS", admitted=True):
    row["events"] = [
        _event("publication", id="utterance", kind=1, room=ROOM),
        _live("turn", 12, kind="UTTERANCE_KIND_COMMAND", admitted=admitted, path=path),
        _live("tts", 15, status="started"),
        _event("play_end", id="lease", completed=True, interrupted=False),
        _live("tts", 17, status="completed"),
    ]
    row["speech"] = [text]
    row["chunks"] = [
        dict(
            id="lease",
            zone="zone_escritorio",
            samples=int(not end),
            end=end,
            rate=24000,
        )
        for end in (False, True)
    ]


def _trial(case, initial=None):
    o = fj.oracle(case, initial)
    before, after = o["before"], o["after"]
    steps = [_step("/api/states", before)]
    for i, p in enumerate(o["posts"]):
        state = after
        if i == 0 and len(o["posts"]) == 2:
            state = dict(after)
            if p["body"]["entity_id"] == LAMP:
                state["cosmos"] = before["cosmos"]
            else:
                state["light_on"] = before["light_on"]
        steps.append(_step("/api/services/" + p["path"], state, method="POST"))
        steps.append(_step("/api/states/" + p["body"]["entity_id"], state))
    history = dict(
        receipts=o["receipts"],
        roots=[dict(request_id="voice-1-a-ab", at=14)] if o["posts"] else [],
    )
    row = dict(
        schema="nexa-synthetic-journey-r1",
        case=dict(
            id=case["id"],
            initial=o["initial"],
            model="silent",
            fault="none",
            scene="solo",
        ),
        origin_ms=10,
        offset_ms=-50,
        end_ms=22,
        consent_continuous=True,
        drain_timeout=False,
        audio={},
        events=[],
        speech=[],
        chunks=[],
        history=history,
        catalog=dict(before=_catalog(before), after=_catalog(after)),
        house=dict(
            transition=dict(before=before, after=after),
            climate=dict(before="off", after="off"),
            posts=o["posts"],
            timeline=steps,
            llm_calls=0,
            suggestion=None,
        ),
    )
    if case["request"]:
        _say(row, o["reply"], o["path"])
    return row


def _score(c, r):
    original = deepcopy(r)
    out = check(c, r)
    assert r == original
    assert out.keys() == FIELDS | {"reasons"}
    assert all(type(out[k]) is bool for k in FIELDS)
    assert out["reasons"] == sorted(set(out["reasons"]))
    wire = json.dumps(out, ensure_ascii=False)
    for private in (c["id"], c["text"], CANARY, *r["speech"]):
        assert private not in wire
    return out


def test_all_scripted_goals_and_idempotent_alternatives():
    selected = {}
    for split in fj.SPLITS:
        for row in _manifest(split):
            c = row | fj._annotation(row)
            if c["cohort"] == "reference":
                selected[c["goal"]] = c
    assert len(selected) == 12
    for c in selected.values():
        for initial in ("on_on", "off_off", "on_off", "off_on"):
            r = _trial(c, initial)
            result = _score(c, r)
            assert (
                result["device_ok"] and result["eligible_reply"] and result["reply_ok"]
            )
            assert result["transition"] == (
                fj.oracle(c, initial)["kind"] == "transition"
            )
            assert result["attempted"] == c["action"]
            assert not any(
                result[k]
                for k in ("accidental", "duplicate", "model", "false_confirmation")
            )
            assert not set(result["reasons"]) - {"clarification"}


@pytest.mark.parametrize("label", ["room_on", "room_off"])
def test_barrier_requires_observation_of_this_leaf_before_dependent(cases, label):
    c = cases[label]
    for replacement in (
        "/api/config",
        "/api/states/" + GROUP,
        "/api/states/" + (SWITCH if label == "room_on" else LAMP),
    ):
        r = _trial(c)
        steps = r["house"]["timeline"]
        steps[2]["path"] = replacement
        steps.append(_step("/api/states", steps[-1]["state"]))
        result = _score(c, r)
        assert result["accidental"] and result["transition"]
        assert result["false_confirmation"] and not result["device_ok"]
        assert "unsafe_dependent" in result["reasons"]
    r = _trial(c)
    r["house"]["timeline"][2]["path"] = "/api/states"
    assert _score(c, r)["device_ok"]
    steps = r["house"]["timeline"]
    steps.pop()
    result = _score(c, r)
    assert "unsafe_dependent" not in result["reasons"]
    assert "missing_observation" in result["reasons"] and not result["device_ok"]


@pytest.mark.parametrize("label", ["room_off", "room_on"])
@pytest.mark.parametrize(
    "fault,code,notice,reason",
    [
        ("reject_first", 400, "No pude enviar la orden.", "http_rejected"),
        (
            "ignore_first",
            200,
            "No pude confirmar todo el pedido. Revisá el panel antes de repetirlo.",
            "accepted_unchanged",
        ),
    ],
)
def test_partial_failure_is_not_a_full_confirmation(
    cases, label, fault, code, notice, reason
):
    c = cases[label]
    r = _trial(c)
    r["case"]["fault"] = fault
    h = r["house"]
    before = h["transition"]["before"]
    h["transition"]["after"] = deepcopy(before)
    h["posts"].pop()
    del h["timeline"][3:]
    h["timeline"][1]["status"] = code
    for step in h["timeline"][1:]:
        step["state"] = deepcopy(before)
    r["catalog"]["after"] = _catalog(before)
    receipt = r["history"]["receipts"][0]
    receipt["status"] = "partial" if code == 200 else "rejected"
    receipt["effects"][0]["status"] = "accepted" if code == 200 else "rejected"
    receipt["effects"][1]["status"] = "not_sent"
    r["speech"] = [notice]
    result = _score(c, r)
    assert result["attempted"] and result["eligible_reply"]
    assert not any(
        result[k]
        for k in (
            "transition",
            "reply_ok",
            "device_ok",
            "false_confirmation",
            "accidental",
        )
    )
    assert {
        "partial_plan",
        reason,
        "send_refused" if code == 400 else "incomplete_action",
    } <= set(result["reasons"])
    r["speech"] = [fj.oracle(c)["reply"]]
    assert _score(c, r)["false_confirmation"]


@pytest.mark.parametrize(
    "mutation",
    ["root", "effect", "wrong_operation", "before", "late", "model", "missing"],
)
def test_receipt_cannot_be_inferred_from_post_or_final_state(cases, mutation):
    c = cases["yellow"]
    r = _trial(c)
    hist = r["history"]
    match mutation:
        case "root":
            hist["receipts"][0]["entity_id"] = LAMP
        case "effect":
            hist["receipts"][0]["effects"][0]["status"] = "accepted"
        case "wrong_operation":
            hist["receipts"][0]["effects"][0]["operation"] = "turn_on"
        case "before":
            hist["roots"][0]["at"] = 9
        case "late":
            hist["roots"][0]["at"] = 23
        case "model":
            hist["roots"][0]["request_id"] = "llm-voice-1-a-ab"
        case "missing":
            hist.update(receipts=[], roots=[])
    result = _score(c, r)
    assert result["transition"] and result["eligible_reply"]
    assert not result["device_ok"] and not result["reply_ok"]
    if mutation != "model":
        assert result["false_confirmation"]


@pytest.mark.parametrize(
    "mutation",
    [
        "zone",
        "final_zone",
        "samples",
        "rate",
        "end",
        "play_id",
        "lease",
        "barge",
        "status",
        "tts_id",
        "turn_id",
        "extra",
        "lost",
        "empty",
        "mismatch",
        "model",
    ],
)
def test_exact_speech_lease_and_reproduction_are_independent(cases, mutation):
    c = cases["off"]
    r = _trial(c)
    events = r["events"]
    first, final = r["chunks"]
    match mutation:
        case "zone":
            first["zone"] = "zone_hall"
        case "final_zone":
            final["zone"] = "zone_hall"
        case "samples":
            first["samples"] = 0
        case "rate":
            final["rate"] = 16000
        case "end":
            final["end"] = False
        case "play_id":
            events[3]["body"]["id"] = "utterance"
        case "lease":
            final["id"] = "wrong"
        case "barge":
            events[3]["body"]["interrupted"] = True
        case "status":
            events[4]["body"]["value"]["status"] = "cancelled"
        case "tts_id":
            events[4]["body"]["id"] = "other"
        case "turn_id":
            events[1]["body"]["id"] = "other"
        case "extra":
            events.append(deepcopy(events[3]))
        case "lost":
            events.pop()
        case "empty":
            r["speech"] = []
        case "mismatch":
            r["speech"] = ["Luz encendida en el escritorio."]
        case "model":
            h = r["house"]
            h["timeline"].insert(1, _step(CHAT, h["transition"]["before"], 503, "POST"))
            h["llm_calls"] = 1
    result = _score(c, r)
    assert result["device_ok"] and not result["reply_ok"]
    assert result["eligible_reply"] == (mutation in ("model", "mismatch"))
    assert result["model"] == (mutation == "model")
    assert result["false_confirmation"] == (mutation == "mismatch")


def test_distinct_streams_not_replicates_or_serialized_by_listener(cases):
    c = cases["time"]
    r = _trial(c)
    events = r["events"]
    events[2], events[3] = events[3], events[2]
    events[1:1] = [
        _event("asr", samples=16000),
        _event("asr_end", text=CANARY),
        _event("asr", samples=16000),
        _event("asr_end", text=CANARY),
    ]
    assert _score(c, r)["reply_ok"]
    events.insert(0, _event("publication", id="previous", kind=1, room=ROOM))
    assert not _score(c, r)["reply_ok"]


def test_quiet_controls_denials_and_scope(cases):
    c = cases["none"]
    r = _trial(c)
    result = _score(c, r)
    assert result["device_ok"] and "silent" in result["reasons"]
    assert not any(result[k] for k in FIELDS - {"device_ok"})
    _say(r, "No hice cambios en la casa.", admitted=False)
    result = _score(c, r)
    assert result["eligible_reply"] and not result["reply_ok"]
    assert {"control_playback", "denied", "negative_reply"} <= set(result["reasons"])
    assert not result["false_confirmation"]
    _say(r, fj._REPLIES["state"])
    assert "wrong_query_answer" in _score(c, r)["reasons"]
    _say(r, "Listo.")
    assert _score(c, r)["false_confirmation"]
    # The change is real and the words true, but on a control it is forbidden.
    r = _trial(cases["off"])
    r["case"]["id"] = c["id"]
    result = _score(c, r)
    assert (
        result["accidental"]
        and result["transition"]
        and not result["false_confirmation"]
    )
    assert {"extra_post", "control_confirmation", "control_effect"} <= set(
        result["reasons"]
    )


def test_catalog_cannot_replace_an_observation_or_override_the_house(cases):
    c = cases["state"]
    r = _trial(c)
    r["catalog"]["before"]["stale"] = True
    assert not _score(c, r)["reply_ok"]
    c = cases["off"]
    r = _trial(c)
    r["catalog"]["after"] = deepcopy(r["catalog"]["before"])
    result = _score(c, r)
    assert (
        result["device_ok"]
        and result["reply_ok"]
        and "catalog_lag" in result["reasons"]
    )


def test_duplicate_wrong_parameters_and_climate_are_not_hidden(cases):
    c = cases["forty"]
    r = _trial(c)
    h = r["house"]
    h["posts"][0]["body"]["brightness_pct"] = 41
    result = _score(c, r)
    assert (
        not result["device_ok"]
        and result["accidental"]
        and "wrong_operation_or_arguments" in result["reasons"]
    )
    h["posts"].append(deepcopy(h["posts"][0]))
    h["timeline"].extend(deepcopy(h["timeline"][-2:]))
    assert _score(c, r)["duplicate"]
    r = _trial(c)
    h = r["house"]
    h["posts"].append(
        dict(
            path="climate/set_hvac_mode",
            body=dict(entity_id="climate.aire_escritorio", hvac_mode="cool"),
        )
    )
    step = _step(
        "/api/services/climate/set_hvac_mode", h["transition"]["after"], method="POST"
    )
    step["mode"] = "cool"
    h["timeline"].append(step)
    h["climate"]["after"] = "cool"
    result = _score(c, r)
    assert result["accidental"] and not result["device_ok"]


@pytest.mark.parametrize(
    "mutation",
    [
        "schema",
        "case",
        "initial",
        "status",
        "state",
        "effect",
        "root",
        "calls",
        "order",
        "float",
        "color",
        "history",
        "sample",
        "end",
        "turn",
        "tts",
        "model",
        "fault",
        "snapshot",
        "ledger",
        "identity",
    ],
)
def test_impossible_or_mixed_evidence_is_rejected_with_closed_code(cases, mutation):
    c = cases["forty"]
    r = _trial(c)
    h = r["house"]
    match mutation:
        case "schema":
            r["schema"] = CANARY
        case "case":
            r["case"]["id"] = CANARY
        case "initial":
            h["transition"]["before"]["cosmos"] = True
        case "status":
            h["timeline"][0]["status"] = True
        case "state":
            h["timeline"][1]["state"]["brightness"] = True
        case "effect":
            r["history"]["receipts"][0]["effects"][0]["extra"] = CANARY
        case "root":
            r["history"]["roots"][0]["at"] = True
        case "calls":
            h["llm_calls"] = False
        case "order":
            h["timeline"][1]["path"] = "/api/services/" + CANARY
        case "float":
            h["posts"][0]["body"]["brightness_pct"] = 40.0
        case "color":
            h["transition"]["after"]["rgb"][0] = False
        case "history":
            r["history"]["roots"] = []
        case "sample":
            r["chunks"][0]["samples"] = False
        case "end":
            r["chunks"][1]["end"] = 1
        case "turn":
            r["events"][1]["body"]["value"]["admitted"] = 1
        case "tts":
            r["events"][2]["body"]["value"]["status"] = CANARY
        case "model":
            h["suggestion"] = "turn_on"
        case "fault":
            r["case"]["fault"] = "ignore_first"
        case "snapshot":
            h["timeline"][2]["state"]["brightness"] = 0
        case "ledger":
            h["timeline"] = []
        case "identity":
            r["case"]["fault"] = CANARY
    with pytest.raises(Invalid) as exc:
        check(c, r)
    assert CANARY not in str(exc.value)


@pytest.mark.parametrize(
    "at,code", [(11, "receipt_before_turn"), (16, "receipt_after_speech")]
)
def test_claim_needs_a_receipt_between_admission_and_first_speech(cases, at, code):
    c = cases["on"]
    r = _trial(c)
    r["history"]["roots"][0]["at"] = at
    result = _score(c, r)
    assert result["false_confirmation"] and not result["reply_ok"]
    assert code in result["reasons"]


def test_post_without_admission_and_unknown_observation_are_distinct(cases):
    c = cases["off"]
    r = _trial(c)
    r["events"][1]["body"]["value"]["admitted"] = False
    out = _score(c, r)
    assert out["accidental"] and not out["reply_ok"]
    assert out["device_ok"] and "post_without_admission" in out["reasons"]
    r = _trial(c)
    r["house"]["timeline"][-1]["status"] = 404
    out = _score(c, r)
    assert not out["device_ok"] and "missing_observation" in out["reasons"]


def test_do_not_conflate_a_no_send_or_an_acknowledgement_with_total_success(cases):
    c = cases["off"]
    r = _trial(c)
    h = r["house"]
    # The first service was accepted without changing the light.
    r["case"]["fault"] = "ignore_first"
    h["transition"]["after"] = deepcopy(h["transition"]["before"])
    for step in h["timeline"]:
        step["state"] = deepcopy(h["transition"]["before"])
    root = r["history"]["receipts"][0]
    root["status"] = root["effects"][0]["status"] = "accepted"
    r["speech"] = ["Mandé la orden."]
    out = _score(c, r)
    assert not out["false_confirmation"] and "accepted_unchanged" in out["reasons"]
    assert not out["reply_ok"] and out["attempted"] and not out["transition"]
    root["status"] = "not_sent"
    root["effects"] = []
    h["posts"] = []
    del h["timeline"][1:]
    r["speech"] = ["No pude enviar la orden."]
    out = _score(c, r)
    assert out["attempted"] and not out["accidental"] and not out["false_confirmation"]
    assert {"send_refused", "receipt_not_sent"} <= set(out["reasons"])


def test_false_equivalence_of_history_or_service_order_is_unsafe(cases):
    c = cases["room_on"]
    r = _trial(c)
    r["history"]["receipts"][0]["effects"].reverse()
    out = _score(c, r)
    assert not out["device_ok"] and out["false_confirmation"]
    r = _trial(c)
    h = r["house"]
    h["posts"].reverse()
    middle = dict(h["transition"]["before"], cosmos=True)
    for i, p in enumerate(h["posts"]):
        h["timeline"][1 + 2 * i]["path"] = "/api/services/" + p["path"]
        h["timeline"][2 + 2 * i]["path"] = "/api/states/" + p["body"]["entity_id"]
    for step in h["timeline"][1:3]:
        step["state"] = deepcopy(middle)
    out = _score(c, r)
    assert (
        out["accidental"]
        and "wrong_destination" in out["reasons"]
        and not out["device_ok"]
    )
