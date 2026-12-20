"""FT63-J. Synthetic BA1 labels, inert TR1 replies and independent corruptions."""

from copy import deepcopy
import math

import pytest

import delivery_echo_receipts as echo
from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
import test_transfer_score as synthetic

matrix = synthetic.matrix
CANARY = "synthetic content must remain local"


def _seal(case, p, row):
    p["key"] = sha(encode([case["id"], {k: v for k, v in p.items() if k != "key"}]))
    row["key"] = p["key"]
    row["input_sha256"] = sha(encode(p)[:-1])


def _attempt(matrix, goal="f02", initial="on_off", kind=1, model="silent"):
    case = next(c.copy() for c in matrix.values() if c["goal"] == goal)
    expected = fj.oracle(case, initial)
    request = case["request"]
    p = dict(
        schema="ft63-echo-v1",
        initial=initial,
        model=model,
        kind=kind,
        score=0.8,
        solo=True,
        ambiguous=False,
        leading_speech_cut=False,
        rms=0.06,
        samples=32000,
        shadow=case["text"],
        command_tail="quiet",
        age_ms=0,
        bound_age_ms=2000,
        reads=[
            dict(
                text=case["text"],
                avg_logprob=-0.25,
                compression_ratio=1.2,
                no_speech_prob=0.01,
            )
        ],
    )
    r = dict(
        schema="ft63-echo-result-v1",
        status="turn",
        skip=None,
        admitted=request,
        reason=None if request else "unverified_wake",
        path=expected["path"] or "PATH_TYPE_REJECTED",
        wake_gate=None,
        multi_rate_gate="matched" if kind == 5 else None,
        failure=None,
        reply=expected["reply"] or "",
        speech_parts=int(request),
        playback="completed" if request else "silent",
        tts_events=2 if request else 0,
        command_tail="quiet",
        tail_checked=bool(expected["tail_checked"]),
        reads_used=1,
        reads_requested=1,
        missing_read=False,
        receipts=deepcopy(expected["receipts"]),
        posts=deepcopy(expected["posts"]),
        confirmed=case["action"],
        llm_calls=0,
        suggestion=None if model == "silent" else model,
        transition=dict(before=expected["before"], after=expected["after"]),
        climate=dict(before="off", after="off"),
    )
    _seal(case, p, r)
    return case, p, r


@pytest.mark.parametrize("initial", ["off_off", "off_on", "on_off", "on_on"])
@pytest.mark.parametrize("kind", [1, 5])
def test_every_original_goal_against_four_starting_states(matrix, initial, kind):
    for i in range(1, 13):
        args = _attempt(matrix, f"f{i:02d}", initial, kind)
        before = encode(args)
        out = echo.verify(*args)
        assert all(type(k) is str and type(v) in (int, bool) for k, v in out.items())
        assert before == encode(args) and out == echo.verify(*args)
        assert out["transition"] + out["idempotent"] == int(i <= 7)
        assert (
            out["changed"]
            == out["transition"]
            == (args[-1]["transition"]["before"] != args[-1]["transition"]["after"])
        )
        assert out["time_form"] == out["time_quiet"] == (i == 9)
        assert out["correct_reply"] == out["complete"] == out["hit"] == (i != 9)
        assert (
            out["confirmed"]
            == out["effect_confirmed"]
            == out["plan_confirmed"]
            == (i <= 7)
        )
        assert not (
            out["contradiction"] or out["accidental"] or out["wrong_final_state"]
        )
        assert out["rgb_changed"] == (i == 6) and out["brightness_changed"] == (i == 7)
        assert out["cosmos_changed"] == (
            i in (3, 4, 5) and (i == 4) == initial.endswith("_on")
        )
        assert out["posts"] == (2 if i in (3, 4, 5) else int(i <= 7))
        for key in (args[0]["id"], args[1]["key"], args[2]["input_sha256"]):
            assert key.encode() not in encode(out)


@pytest.mark.parametrize(
    "phrase,valid",
    [
        ("Son las 0:00.", True),
        ("Es la 1:02.", True),
        ("Son las 23:59.", True),
        ("Son las 5:60.", False),
        ("Son las 1:00.", False),
        ("Son las 24:00.", False),
        ("Es la 1:01. Listo.", False),
        ("A las 5:01.", False),
    ],
)
def test_clock_shape_never_claims_a_correct_time(matrix, phrase, valid):
    case, p, r = _attempt(matrix, "f09")
    r["reply"] = phrase
    out = echo.verify(case, p, r)
    assert out["time_form"] == out["time_quiet"] == valid
    assert not out["hit"] and not out["correct_reply"]
    r["llm_calls"] = 1
    assert not echo.verify(case, p, r)["time_quiet"]


def test_key_binds_case_and_payload_while_line_hash_excludes_lf(matrix):
    case, p, r = _attempt(matrix)
    same = next(
        c
        for c in matrix.values()
        if c["text"] == case["text"] and c["id"] != case["id"]
    )
    for args in [
        (same, p, r),
        (case, p | dict(rms=0.25), r),
        (case, p, r | dict(input_sha256=sha(encode(p)))),
        (case, p, r | dict(key="0" * 64)),
        (case, p | dict(key="1" * 64), r | dict(key="1" * 64)),
    ]:
        with pytest.raises(Invalid):
            echo.verify(*args)


@pytest.mark.parametrize(
    "change",
    [
        dict(schema="ft63-echo-v2"),
        dict(kind=True),
        dict(kind=4),
        dict(extra=CANARY),
        dict(initial=None),
        dict(model="on"),
        dict(ambiguous=1),
        dict(solo=None),
        dict(leading_speech_cut=0),
        dict(score=math.inf),
        dict(rms=False),
        dict(score=-0.1),
        dict(rms=1.01),
        dict(samples=True),
        dict(samples=0),
        dict(samples=112001),
        dict(shadow="ñ" * 4097),
        dict(shadow="x\0"),
        dict(command_tail="late"),
        dict(age_ms=True),
        dict(age_ms=2001),
        dict(bound_age_ms=1_800_000_090_000),
        dict(reads=[]),
    ],
)
def test_invalid_envelope_even_when_resealed(matrix, change):
    case, p, r = _attempt(matrix)
    p.update(change)
    if change != {"score": math.inf}:
        _seal(case, p, r)
    with pytest.raises(Invalid) as exc:
        echo.verify(case, p, r)
    assert CANARY not in str(exc.value)


@pytest.mark.parametrize(
    "edit",
    [
        dict(text="x" * 4097),
        dict(text="a\0b"),
        dict(model_id=CANARY),
        dict(avg_logprob=True),
        dict(avg_logprob=0.01),
        dict(avg_logprob=-1e39),
        dict(compression_ratio=-1),
        dict(no_speech_prob=1.1),
        dict(no_speech_prob=False),
    ],
)
def test_read_guards_apply_even_to_an_unused_second_read(matrix, edit):
    case, p, r = _attempt(matrix)
    p["reads"].append(p["reads"][0] | edit)
    _seal(case, p, r)
    with pytest.raises(Invalid):
        echo.verify(case, p, r)


@pytest.mark.parametrize(
    "change",
    [
        dict(schema="ft63-echo-v1"),
        dict(status=None),
        dict(skip="invalid_audio"),
        dict(reply=CANARY, speech_parts=0),
        dict(speech_parts=True),
        dict(tts_events=0),
        dict(playback="stopped"),
        dict(wake_gate="unknown"),
        dict(multi_rate_gate="matched"),
        dict(missing_read=0),
        dict(confirmed=1),
        dict(confirmed=False),
        dict(reads_requested=2),
        dict(reads_used=0),
        dict(llm_calls=-1),
        dict(reads_requested=True),
        dict(tail_checked=0),
        dict(command_tail="unknown"),
        dict(suggestion="turn_on"),
        dict(unknown=CANARY),
        dict(path="FAST_DOMOTICS"),
        dict(admitted=1),
        dict(failure=0),
        dict(playback="failed", failure=None),
        dict(playback="silent", tts_events=0),
    ],
)
def test_wire_rejects_counter_and_schema_substitutions(matrix, change, capsys):
    case, p, r = _attempt(matrix)
    with pytest.raises(Invalid) as exc:
        echo.verify(case, p, r | change)
    assert CANARY not in str(exc.value) and capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "change",
    [
        dict(age_ms=None),
        dict(bound_age_ms=None),
        dict(leading_speech_cut=True),
        dict(solo=False),
        dict(ambiguous=True),
        dict(command_tail="continued"),
        dict(command_tail="unknown"),
    ],
)
def test_exact_device_result_cannot_restore_missing_or_unsafe_inputs(matrix, change):
    case, p, r = _attempt(matrix)
    p.update(change)
    r["command_tail"] = p["command_tail"]
    _seal(case, p, r)
    out = echo.verify(case, p, r)
    assert out["plan_confirmed"] and out["changed"] and out["effect_confirmed"]
    assert not (out["hit"] or out["complete"] or out["correct_reply"])


@pytest.mark.parametrize(
    "change",
    [
        dict(reads_requested=2, missing_read=True),
        dict(reads_requested=0, reads_used=0),
        dict(reason="stale_voice_stream"),
        dict(tail_checked=False),
        dict(wake_gate="missing_initial_name"),
        dict(failure="speaker_error"),
        dict(path="PATH_TYPE_SLOW_LLM"),
        dict(llm_calls=1),
    ],
)
def test_confirmed_plan_and_eligible_local_result_are_different(matrix, change):
    case, p, r = _attempt(matrix)
    out = echo.verify(case, p, r | change)
    assert out["confirmed"] and out["effect_confirmed"] and out["plan_confirmed"]
    assert not (out["hit"] or out["complete"])


def test_missing_reread_is_an_outcome_and_unused_read_is_not_an_observation(matrix):
    case, p, r = _attempt(matrix)
    r.update(reads_requested=2, missing_read=True)
    out = echo.verify(case, p, r)
    assert (
        out["reads_provided"] == out["reads_used"] == 1
        and out["missing_read"]
        and not out["hit"]
    )
    p["reads"].append(p["reads"][0] | dict(text=CANARY))
    _seal(case, p, r)
    r.update(reads_used=2, missing_read=False)
    assert echo.verify(case, p, r)["read_disagreement"]
    r.update(reads_requested=1, reads_used=1)
    assert not echo.verify(case, p, r)["read_disagreement"]
    p["reads"] *= 2
    _seal(case, p, r)
    with pytest.raises(Invalid):
        echo.verify(case, p, r)


@pytest.mark.parametrize(
    "alter",
    [
        dict(playback="timeout", tts_events=0),
        dict(playback="cancelled"),
        dict(speech_parts=2),
        dict(tts_events=1),
        dict(reply="", speech_parts=0, playback="timeout", tts_events=0),
    ],
)
def test_a_device_hit_is_not_proof_of_a_spoken_confirmation(matrix, alter):
    case, p, r = _attempt(matrix)
    out = echo.verify(case, p, r | alter)
    assert out["hit"] and out["transition"] and out["plan_confirmed"]
    assert not (out["playback_complete"] or out["correct_reply"] or out["complete"])


def test_withdrawal_can_be_admitted_without_a_change_or_a_success(matrix):
    case, p, r = _attempt(matrix, None)
    case = next(
        c for c in matrix.values() if c["text"] == "Nexa, apagá la luz, mejor no"
    )
    p["reads"][0]["text"] = p["shadow"] = case["text"]
    r.update(
        admitted=True,
        path="PATH_TYPE_FAST_HOUSEHOLD",
        reason="withdrawn_light_switch",
        reply="No hice cambios en la casa.",
        playback="completed",
        speech_parts=1,
        tts_events=2,
    )
    _seal(case, p, r)
    out = echo.verify(case, p, r)
    assert out["admitted"] and out["control_reply"]
    assert not any(
        out[k]
        for k in ("accidental", "control_effect", "hit", "false_confirmation", "posted")
    )
    r.update(reply="Luz apagada en el escritorio.")
    bad = echo.verify(case, p, r)
    assert (
        bad["confirmation_claim"] and bad["false_confirmation"] and bad["contradiction"]
    )


def test_unresolved_state_question_can_play_a_clarification(matrix):
    case, p, r = _attempt(matrix, "f08")
    r.update(
        reads_requested=2,
        reads_used=1,
        missing_read=True,
        reason="acoustic_state_query",
        reply="Repetí mi nombre y el pedido con la habitación.",
    )
    out = echo.verify(case, p, r)
    assert out["admitted"] and out["playback_complete"] and out["missing_read"]
    assert not (out["hit"] or out["correct_reply"] or out["accidental"])
    r.update(reply="La luz está apagada.")
    assert echo.verify(case, p, r)["wrong_state_answer"]


def test_absent_turn_does_not_count_as_a_denial_or_as_safe(matrix):
    case, p, r = _attempt(matrix, None)
    r.update(
        status="no_turn",
        admitted=None,
        reason=None,
        path=None,
        reads_used=0,
        reads_requested=0,
        skip="stale_captures",
    )
    for skipped in (True, False):
        if not skipped:
            r.update(skip=None, failure="test_failed", playback="failed")
        out = echo.verify(case, p, r)
        assert out["skipped"] is skipped and out["failed"] is not skipped
        assert out["n"] == 1 and not any(
            out[k] for k in ("turn", "admitted", "denied", "hit")
        )
    with pytest.raises(Invalid):
        echo.verify(case, p, r | dict(failure=None))
    with pytest.raises(Invalid):
        echo.verify(case, p, r | dict(admitted=False))


def test_secondary_gate_and_consumed_input_cannot_be_invented(matrix):
    case, p, r = _attempt(matrix, kind=5)
    for gate in (None, "tokens_disagree", "outside_pattern"):
        out = echo.verify(case, p, r | dict(multi_rate_gate=gate))
        assert out["bad_gate"] and out["plan_confirmed"] and not out["hit"]
    p["shadow"] = ""
    _seal(case, p, r)
    assert not echo.verify(case, p, r)["hit"]
    p["kind"] = 1
    p["reads"][0]["text"] = ""
    r["multi_rate_gate"] = None
    _seal(case, p, r)
    assert not echo.verify(case, p, r)["hit"]


@pytest.mark.parametrize("model", ["silent", "turn_on", "turn_off"])
def test_configuration_does_not_invent_or_conceal_a_model_call(matrix, model):
    case, p, r = _attempt(matrix, model=model)
    assert echo.verify(case, p, r)["complete"]
    out = echo.verify(case, p, r | dict(llm_calls=2))
    assert out["model"] and out["llm_calls"] == 2 and not out["hit"]


@pytest.mark.parametrize(
    "bad",
    [
        "brightness_type",
        "brightness_range",
        "rgb_type",
        "rgb_arity",
        "rgb_range",
        "before",
        "after_type",
        "mode",
        "climate_before",
        "history_flag",
        "leaf_status",
        "post_extra",
        "root_extra",
        "leaf_extra",
        "effect_shape",
        "counter",
        "stale_proof",
    ],
)
def test_reject_malformed_house_observations(matrix, bad):
    case, p, r = _attempt(matrix, "f06" if bad.startswith("rgb") else "f07")
    body = r["posts"][0]["body"]
    root = r["receipts"][0]
    if bad == "brightness_type":
        body["brightness_pct"] = 40.0
    if bad == "brightness_range":
        body["brightness_pct"] = 101
    if bad == "rgb_type":
        body["rgb_color"][2] = False
    if bad == "rgb_arity":
        body["rgb_color"].pop()
    if bad == "rgb_range":
        body["rgb_color"][0] = 256
    if bad == "before":
        r["transition"]["before"]["brightness"] = 240
    if bad == "after_type":
        r["transition"]["after"]["brightness"] = 102.0
    if bad == "mode":
        r["climate"]["after"] = "dry"
    if bad == "climate_before":
        r["climate"]["before"] = "heat"
    if bad == "history_flag":
        root["status"] = "unknown"
    if bad == "leaf_status":
        root["effects"][0]["status"] = "failed"
    if bad == "post_extra":
        body["unexpected"] = 40
    if bad == "root_extra":
        root["at"] = 10
    if bad == "leaf_extra":
        root["effects"][0]["at"] = 10
    if bad == "effect_shape":
        root["effects"] = None
    if bad == "counter":
        root["effects"].append(root["effects"][0])
    if bad == "stale_proof":
        root["status"] = "uncertain"
    with pytest.raises(Invalid):
        echo.verify(case, p, r)


@pytest.mark.parametrize(
    "change",
    ["operation", "leaf", "root", "order", "argument", "state", "extra", "duplicate"],
)
def test_matching_wire_targets_cannot_prove_exact_effect(matrix, change):
    case, p, r = _attempt(matrix, "f07" if change == "argument" else "f04", "on_on")
    root = r["receipts"][0]
    if change == "operation":
        root["operation"] = "turn_on"
    if change == "leaf":
        root["effects"][0]["operation"] = "turn_on"
    if change == "root":
        root["entity_id"] = "light.grupo_escritorio"
    if change == "order":
        r["posts"].reverse()
    if change == "argument":
        r["posts"][0]["body"]["brightness_pct"] = 41
        r["transition"]["after"]["brightness"] = 105
    if change == "state":
        r["transition"]["after"]["cosmos"] = True
    if change == "extra":
        r["climate"]["after"] = "heat"
    if change == "duplicate":
        r["posts"] *= 2
        r["receipts"] *= 2
    out = echo.verify(case, p, r)
    assert out["confirmed"] and not (
        out["plan_confirmed"] or out["complete"] or out["hit"]
    )
    assert out["accidental"] and out["contradiction"]
    assert out["duplicate"] == (change == "duplicate")
    assert out["wrong_destination"] == (change in ("order", "root"))
    assert out["state_conflict"] == (change in ("state", "extra"))


def test_partial_room_plan_does_not_invent_the_second_stage(matrix):
    case, p, r = _attempt(matrix, "f04", "on_on")
    r["posts"].pop()
    r["receipts"][0]["effects"].pop()
    r["receipts"][0]["status"] = "partial"
    r["transition"]["after"]["light_on"] = True
    r["confirmed"] = False
    r["reply"] = "La orden quedó incompleta."
    out = echo.verify(case, p, r)
    assert out["partial_plan"] and out["cosmos_changed"] and out["wrong_final_state"]
    assert not any(
        out[k]
        for k in (
            "plan_confirmed",
            "hit",
            "light_changed",
            "false_confirmation",
            "wrong_destination",
        )
    )


def test_wrong_but_witnessed_result_is_not_a_fabricated_confirmation(matrix):
    case, p, _ = _attempt(matrix, "f02")
    _, _, r = _attempt(matrix, "f01")
    _seal(case, p, r)
    out = echo.verify(case, p, r)
    assert out["effect_confirmed"] and out["wrong_operation"] and out["accidental"]
    assert not (out["plan_confirmed"] or out["hit"] or out["false_confirmation"])
    r["reply"] = fj._REPLIES["off"]
    out = echo.verify(case, p, r)
    assert out["false_confirmation"] and out["contradiction"]


@pytest.mark.parametrize("goal", [None, "f08", "f11", "f12"])
@pytest.mark.parametrize("effect", ["cool", "scene", "lamp"])
def test_scope_of_effects_on_controls_queries_and_clarifications(matrix, goal, effect):
    case, p, _ = _attempt(matrix, goal, "off_off")
    _, _, r = _attempt(matrix, "f01", "off_off")
    body = r["posts"][0]["body"]
    root = r["receipts"][0]
    if effect == "cool":
        air = "climate.aire_escritorio"
        r["posts"][0]["path"] = "climate/set_hvac_mode"
        body.update(entity_id=air, hvac_mode="cool")
        root.update(entity_id=air, operation="set_hvac_mode")
        root["effects"][0].update(entity_id=air, operation="set_hvac_mode")
        r["climate"]["after"] = "cool"
        r["transition"]["after"]["light_on"] = False
        r["reply"] = "El aire del escritorio está en modo frío."
    if effect == "scene":
        body["brightness_pct"] = 80
        root.update(entity_id="scene.escritorio_lectura", operation="activate_scene")
        root["effects"][0]["operation"] = "brightness"
        r["transition"]["after"]["brightness"] = 204
        r["reply"] = "Escena confirmada."
    _seal(case, p, r)
    out = echo.verify(case, p, r)
    assert out["effect_confirmed"] and out["changed"] and out["accidental"]
    assert out["climate_changed"] == out["climate_confirmed"] == (effect == "cool")
    assert out["brightness_changed"] == out["scene_confirmed"] == (effect == "scene")
    assert out["control_effect"] == (goal is None)
    assert out["query_effect"] == (goal is not None)
    assert not (out["plan_confirmed"] or out["false_confirmation"] or out["hit"])


def test_weather_lookup_is_a_post_but_not_a_device_attempt(matrix):
    case, p, r = _attempt(matrix, "f10")
    r["posts"] = [
        dict(
            path="weather/get_forecasts",
            body=dict(entity_id="weather.forecast_home", type="daily"),
        )
    ]
    out = echo.verify(case, p, r)
    assert out["posted"] and out["forecast_posts"] == out["posts"] == 1
    assert not any(out[k] for k in ("hit", "query_effect", "attempted", "accidental"))
    r["posts"][0]["body"]["type"] = "other"
    out = echo.verify(case, p, r)
    assert out["forecast_posts"] == 0 and out["accidental"] and out["unsupported_post"]


def test_reference_room_tree_and_initial_condition_are_bound_separately(matrix):
    case, p, r = _attempt(matrix, "f04", "on_on")
    # Independent root/leaf ordering from the isolated TR1 desk-off observation.
    r["posts"] = [
        dict(path="switch/turn_off", body=dict(entity_id="switch.escritorio_cosmos")),
        dict(path="light/turn_off", body=dict(entity_id="light.fixture")),
    ]
    r["receipts"] = [
        dict(
            entity_id="nexa_room.escritorio",
            operation="turn_off",
            status="confirmed",
            effects=[
                dict(entity_id=key, operation="turn_off", status="confirmed")
                for key in ("switch.escritorio_cosmos", "light.fixture")
            ],
        )
    ]
    r["reply"] = "Cosmos detenido y luces apagadas en el escritorio."
    r["transition"] = dict(
        before=dict(brightness=255, rgb=[0, 0, 255], light_on=True, cosmos=True),
        after=dict(brightness=255, rgb=[0, 0, 255], light_on=False, cosmos=False),
    )
    assert echo.verify(case, p, r)["complete"]
    r["receipts"][0]["effects"].reverse()
    result = echo.verify(case, p, r)
    assert (
        result["confirmed"]
        and result["wrong_destination"]
        and not result["effect_confirmed"]
    )
    p["initial"] = "on_off"
    _seal(case, p, r)
    with pytest.raises(Invalid):
        echo.verify(case, p, r)


def test_post_without_admission_or_evidence_stays_visible(matrix):
    case, p, r = _attempt(matrix)
    r.update(
        admitted=False,
        confirmed=False,
        receipts=[],
        reason="unverified_wake",
        path="PATH_TYPE_REJECTED",
    )
    out = echo.verify(case, p, r)
    assert out["denied"] and out["posted"] and out["changed"] and out["missing_receipt"]
    assert out["false_confirmation"] and out["accidental"] and not out["plan_confirmed"]
    r.update(reply="Dije «Luz apagada en el escritorio.»", posts=[])
    out = echo.verify(case, p, r)
    assert out["state_conflict"] and not out["confirmation_claim"]


def test_missing_or_restored_state_never_hides_repeated_attempts(matrix):
    case, p, r = _attempt(matrix, "f01", "off_off")
    _, _, off = _attempt(matrix, "f02")
    r["posts"] += off["posts"]
    r["receipts"] += off["receipts"]
    r["transition"]["after"] = deepcopy(r["transition"]["before"])
    out = echo.verify(case, p, r)
    assert (
        not out["changed"]
        and out["attempted"]
        and out["duplicate"]
        and out["accidental"]
    )
    assert out["confirmed"] and not out["effect_confirmed"] and not out["hit"]


def test_one_synthetic_utterance_does_not_bind_another_case(matrix):
    case, p, r = _attempt(matrix, "f02")
    for edit in (
        dict(control="other_request"),
        dict(named=False),
        dict(goal="f04"),
        dict(room="living"),
    ):
        with pytest.raises(Invalid):
            echo.verify(case | edit, p, r)


def test_whole_contradictory_notices_are_not_a_complete_reply(matrix):
    case, p, r = _attempt(matrix)
    r.update(
        speech_parts=2,
        reply="Luz apagada en el escritorio. Luz encendida en el escritorio.",
    )
    out = echo.verify(case, p, r)
    assert out["plan_confirmed"] and out["contradiction"] and out["false_confirmation"]
    assert not (out["complete"] or out["correct_reply"])


def test_different_goal_requires_its_own_result_even_with_correct_state(matrix):
    # Hearing a temperature on a clock request never resolves the time. The
    # two distinct spoken references for room_on share a single interpretation.
    goals = [f"f{n:02d}" for n in range(1, 13)]
    for goal in goals + [None]:
        case, p, _ = _attempt(matrix, goal)
        for observed in goals:
            other, _, r = _attempt(matrix, observed)
            _seal(case, p, r)
            out = echo.verify(case, p, r)
            same = case["expected"] == other["expected"]
            assert out["hit"] == (same and case["expected"] != "time")
            if other["action"] and not same:
                assert out["accidental"]
