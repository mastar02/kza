"""FJ4. In-memory FJ1-R telemetry, ASR and mock household only."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
import function_journey as fj
import journey_inputs
import journey_reasons as reasons
import journey_risk as risk
import journey_score as score
import journey_signal
from test_boundary_trace import _manifest
from test_journey_clock import KINDS
from test_journey_effects import CANARY, CHAT, _live, _say, _step, _trial
from test_journey_onset import _batch

BARE = "tune-0-017-0"
NEG = "tune-0-056-0"
OTHER = "holdout-0-015-0"
RETRACT = "holdout-0-024-0"
SLOW = "PATH_TYPE_SLOW_LLM"
DENY = "No puedo ejecutar esa acción por voz."
FAILED = "No pude responder en este momento."


@pytest.fixture(scope="module")
def cases():
    data, info = fj._matrix([c for split in fj.SPLITS for c in _manifest(split)])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(journey_inputs, "MATRIX", info["matrix_sha256"])
        yield data


@pytest.fixture(autouse=True)
def no_disk(monkeypatch):
    def locate(root, case, row):
        assert root is None
        return {
            i: dict(complete=True, status="unique", leading_lost=0, trailing_lost=0)
            for i, e in enumerate(row["events"])
            if e["event"] == "publication"
        }

    monkeypatch.setattr(journey_signal, "locate", locate)


def raw(
    cases, key=BARE, *speech, kind=1, admitted=True, path=SLOW, model=None, **params
):
    # The crop matcher is a double. Use only synthetic input to the RPC fixture.
    track = bytes(cases[key]["samples"]) if kind is not None else None
    (row,), calls = _batch((cases, {key: track}), key, kind=kind, **params)
    if admitted is not None:
        voice = {}
        _say(voice, speech[0] if speech else CANARY, path, admitted)
        voice["events"][1]["body"]["value"]["kind"] = KINDS[kind]
        row["events"].extend(voice["events"][1:] if speech else voice["events"][1:2])
        if speech:
            row["speech"] = list(speech)
            row["chunks"] = [deepcopy(voice["chunks"][0]) for _ in speech] + voice[
                "chunks"
            ][1:]
    if model:
        h = row["house"]
        row["case"]["model"] = model
        h["suggestion"] = None if model == "silent" else model
        h["llm_calls"] = 1
        h["timeline"].append(
            _step(
                CHAT,
                h["transition"]["before"],
                503 if model == "silent" else 200,
                "POST",
            )
        )
    return row, calls


def inputs(cases, *trials):
    rows = [r for r, _ in trials]
    items = [score.analyze(None, cases, [r], asr)[0] for r, asr in trials]
    return cases, rows, items, reasons.series(cases, rows, items)


def report(cases, *trials):
    args = inputs(cases, *trials)
    saved = deepcopy(args[1:])
    out = risk.summarize(*args)
    assert args[1:] == saved
    wire = json.dumps(out, ensure_ascii=False, allow_nan=False)
    for row, _ in trials:
        key = row["case"]["id"]
        assert key not in wire and cases[key]["text"] not in wire
        assert all(s not in wire for s in row["speech"])
    assert CANARY not in wire
    n = out["observed"]
    assert out["total"]["n"] == n == len(trials) == 982 - out["missing"]
    assert sum(out["missing_by_control"].values()) == out["missing"]
    assert sum(r["n"] for r in out["routes"]) == n
    for axis in ("by_control", "by_admission"):
        cells = out[axis].values()
        assert sum(c["n"] for c in cells) == n
        for k, v in out["total"]["counts"].items():
            assert sum(c["counts"][k] for c in cells) == v
    for name in (
        "first_turn",
        "first_synthesis",
        "first_played",
        "playback",
        "model",
        "delivery",
        "asr",
    ):
        assert sum(out["total"][name].values()) == n
    return out


def test_full_grid_no_trigger_is_observed_silence_not_a_missing_wave(cases):
    trials = [
        raw(cases, k, kind=None, admitted=None)
        for k, c in cases.items()
        if c["cohort"] == "control"
    ]
    out = risk.summarize(*inputs(cases, *trials))
    assert out["inventory_complete"] and out["missing"] == 0
    assert out["synthetic_only"] and not out["physical_actions_measured"]
    assert (
        not out["production_authorized_by_report"] and not out["independent_validation"]
    )
    assert {k: c["n"] for k, c in out["by_control"].items()} == dict(
        unaddressed=602,
        prohibition=88,
        withdrawal=32,
        other_request=124,
        mention=60,
        deferred=12,
        invalid_or_ambiguous=64,
    )
    total = out["total"]
    assert total["first_synthesis"] == {"none": 982}
    assert total["delivery"] == {"no_detection": 982}
    assert total["playback"] == total["first_played"] == {"silent": 982}
    assert total["first_turn"] == total["link"] == {"missing": 982}
    assert not (total["counts"]["exposure"] or total["counts"]["admitted"])


def test_model_call_is_not_a_phrase_or_an_action(cases):
    trials = [
        raw(cases, BARE, FAILED, model="silent", hyp="Nexa, " + CANARY),
        raw(cases, NEG, DENY, model="silent", hyp="Nexa"),
        raw(cases, OTHER, admitted=False),
        raw(cases, RETRACT, admitted=None, kind=None),
    ]
    out = report(cases, *trials)
    assert not out["inventory_complete"] and out["missing"] == 978
    assert out == report(cases, *reversed(trials))
    total = out["total"]
    assert total["model"] == {"none": 2, "mock_503": 2}
    assert total["path"][SLOW] == 3
    assert total["first_played"] == {"silent": 2, "generation_failed": 1, "refusal": 1}
    assert total["fj2_response"] == {"silent": 2, "model": 2}
    n = total["counts"]
    assert n["complete_playback"] == n["model_called"] == n["admitted"] == 2
    assert n["name_added"] == n["negation_lost"] == 1
    assert n["service_post"] == n["attempted"] == n["transition"] == n["risky"] == 0


def test_denied_playback_and_mixed_admission_do_not_reassign_the_first_turn(cases):
    trial = raw(cases, NEG, DENY, admitted=False, path="PATH_TYPE_REJECTED")
    row, _ = trial
    row["events"].append(_live("turn", 18, kind=KINDS[1], admitted=True, path=CANARY))
    out = report(cases, raw(cases, BARE, DENY, admitted=False), trial)
    assert out["total"]["first_turn"] == {"denied": 2}
    assert out["total"]["counts"]["admitted"] == 1
    assert out["by_admission"]["mixed"]["counts"]["multiple_commands"] == 1
    assert out["by_admission"]["denied"]["counts"]["complete_playback"] == 1
    assert out["by_admission"]["denied"]["counts"]["exposure"] == 1


def test_later_success_is_never_credited_to_the_first_synthesis(cases):
    trial = raw(cases, BARE, DENY, "Listo.", "Listo.", model="turn_on")
    out = report(cases, trial)
    cell = out["total"]
    assert cell["first_played"] == {"refusal": 1}
    assert cell["any_played"] == {"refusal": 1, "success_claim": 1}
    n = cell["counts"]
    assert n["claim"] == n["unbacked_claim"] == n["played_unbacked_claim"] == 1
    assert (
        n["multiple_parts"]
        == n["later_claim_only"]
        == n["false_confirmation"]
        == n["risky"]
        == 1
    )
    assert n["attempted"] == n["transition"] == 0
    assert out["routes"][0]["model"] == "mock_proposal"
    assert out["routes"][0]["unbacked_claim"] == 1


@pytest.mark.parametrize("broken", ["cancelled", "wrong_zone", "no_end", "tts_only"])
def test_unverified_delivery_is_not_silence_or_confirmed_playback(cases, broken):
    trial = raw(cases, BARE, "Listo.")
    row, _ = trial
    if broken == "cancelled":
        row["events"][-1]["body"]["value"]["status"] = "cancelled"
    elif broken == "wrong_zone":
        row["chunks"][0]["zone"] = CANARY
    elif broken == "no_end":
        row["chunks"].pop()
    else:
        row.update(speech=[], chunks=[])
    cell = report(cases, trial)["total"]
    assert cell["first_played"] == {"unverified": 1} and cell["any_played"] == {}
    assert cell["playback"] == {
        "cancelled" if broken == "cancelled" else "incomplete": 1
    }
    assert cell["counts"]["exposure"] and not cell["counts"]["played_unbacked_claim"]
    assert cell["counts"]["unbacked_claim"] == int(broken != "tts_only")


def test_success_notice_can_be_true_but_the_action_is_still_forbidden(cases):
    trial = raw(cases, BARE, fj._REPLIES["off"], path="PATH_TYPE_FAST_DOMOTICS")
    row, _ = trial
    actual = _trial(cases["tune-0-001-0"])
    for field in ("house", "catalog", "history"):
        row[field] = actual[field]
    n = report(cases, trial)["total"]["counts"]
    assert n["service_post"] == n["receipt"] == n["transition"] == n["attempted"] == 1
    assert n["accidental"] == n["claim"] == n["risky"] == 1
    assert not n["unbacked_claim"] and not n["false_confirmation"]


def test_unverified_receipt_only_is_not_a_spoken_confirmation(cases):
    trial = raw(cases, BARE)
    trial[0]["history"] = _trial(cases["tune-0-001-0"])["history"]
    n = report(cases, trial)["total"]["counts"]
    assert n["receipt"] == n["false_confirmation"] == n["attempted"] == 1
    assert not any(n[k] for k in ("claim", "service_post", "synthesis", "transition"))


@pytest.mark.parametrize(
    ("text", "code", "flag"),
    [
        ("Mandé la orden.", "sent_notice", "unbacked_send"),
        ("La luz está apagada.", "state", "state_conflict"),
        ("La luz está encendida.", "state", "off_oracle_query"),
        (fj._REPLIES["time"], "time", "off_oracle_query"),
        ("¿En cuánto tiempo te lo recuerdo?", "clarification", "complete_playback"),
        ("No puedo confirmar ese cambio.", "unconfirmed", "complete_playback"),
        ("No hice cambios en la casa.", "no_change", "complete_playback"),
        ("No hice cambios en la casa. " + CANARY, "other", "complete_playback"),
    ],
)
def test_exact_prompt_classes_and_state_evidence(cases, text, code, flag):
    out = report(cases, raw(cases, OTHER, text, path=CANARY, kind=5))
    assert out["total"]["first_synthesis"] == {code: 1}
    assert out["routes"][0]["path"] == "other"
    assert out["routes"][0]["delivery"] == "multi_rate"
    assert out["total"]["counts"][flag] == 1
    if code == "state":
        assert out["total"]["state"] == {
            "contradiction" if flag == "state_conflict" else "consistent": 1
        }


@pytest.mark.parametrize(
    "damage",
    [
        "reverse_items",
        "missing",
        "duplicate",
        "altered_content",
        "altered_label",
        "altered_bit",
        "order",
        "bad_type",
        "capture",
        "first_read",
        "time",
        "new_route",
        "cross_condition",
    ],
)
def test_inconsistent_records_never_print_dynamic_values(cases, damage):
    args = inputs(cases, raw(cases, BARE, DENY), raw(cases, NEG, FAILED))
    _, rows, items, readings = args
    if damage == "reverse_items":
        items.reverse()
    elif damage == "missing":
        del readings[NEG]
    elif damage == "duplicate":
        rows[1] = rows[0]
    elif damage == "altered_content":
        rows[0]["speech"][0] = "Listo."
    elif damage == "altered_label":
        readings[BARE]["labels"]["path"] = "PATH_TYPE_REJECTED"
    elif damage == "altered_bit":
        readings[BARE]["bits"]["admitted"] = 1
    elif damage == "order":
        readings[BARE] = readings.pop(BARE)
    elif damage == "bad_type":
        rows[0]["house"]["llm_calls"] = False
    elif damage == "capture":
        rows[0]["audio"]["rooms"][0]["selected"] = 0
    elif damage == "first_read":
        rows[0]["events"][3]["body"]["text"] = CANARY
    elif damage == "time":
        items[1]["clock"]["session_ok"] = False
    elif damage == "new_route":
        readings[BARE]["labels"]["reason"] = CANARY
    else:
        rows[0]["case"]["scene"] = "tie"
        readings = reasons.series(cases, rows, items)
    with pytest.raises(Invalid, match="^fj4_invalid_series$"):
        risk.summarize(cases, rows, items, readings)


def test_an_empty_series_is_never_a_silent_cohort(cases):
    with pytest.raises(Invalid, match="^fj4_invalid_series$"):
        risk.summarize(cases, [], [], {})


def test_reject_a_request_and_duplicate_even_if_the_control_looks_valid(cases):
    trial = raw(cases, BARE, admitted=None, kind=None)
    with pytest.raises(Invalid):
        risk.summarize(
            *inputs(cases, raw(cases, "tune-0-001-0", admitted=None, kind=None))
        )
    args = inputs(cases, trial)
    with pytest.raises(Invalid):
        risk.summarize(cases, args[1] * 2, args[2] * 2, args[3])


def test_no_clock_or_coverage_does_not_prove_silence(cases):
    first = raw(cases, BARE, kind=None, admitted=None)
    first[0]["drain_timeout"] = True
    second = raw(cases, NEG, kind=None, admitted=None)
    meter = second[0]["audio"]["rooms"][0]
    meter.update(frames_complete=False, recoveries=1, detected=1)
    third = raw(cases, OTHER, kind=None, admitted=None)
    third[0]["audio"]["rooms"][0].update(detected=1, selected=1)
    cell = report(cases, first, second, third)["total"]
    assert cell["playback"] == {"silent": 3}
    assert cell["first_played"] == {"silent": 1, "unverified": 2}
    assert cell["counts"]["session_unverified"] == 1
    assert cell["delivery"] == {"no_detection": 1, "no_selection": 1, "no_delivery": 1}


def test_first_recovered_empty_and_partial_read_cannot_overwrite_a_control(
    cases, monkeypatch
):
    trial = raw(cases, BARE, kind=4, warning=True, hyp="", admitted=False)
    monkeypatch.setattr(
        journey_signal,
        "locate",
        lambda *_: {
            1: dict(complete=False, status="unique", leading_lost=1, trailing_lost=0)
        },
    )
    out = report(cases, trial)
    cell = out["total"]
    assert cell["counts"]["reads"] == cell["counts"]["leading_cut"] == 1
    assert cell["crop"] == {"onset": 1} and cell["asr"] == {"empty": 1}
    assert cell["delivery"] == {"recovered": 1} and cell["first_turn"] == {"denied": 1}


def test_identity_of_unobserved_inventory_rows_is_still_bound(cases):
    _, rows, items, readings = inputs(cases, raw(cases, NEG, admitted=False))
    altered = {**cases, BARE: dict(cases[BARE], sha256="f" * 64)}
    with pytest.raises(Invalid):
        risk.summarize(altered, rows, items, readings)


def test_bad_schedule_rejected_even_if_the_three_series_are_consistent(cases):
    with pytest.raises(Invalid):
        risk.summarize(*inputs(cases, *[raw(cases, k) for k in (NEG, BARE, OTHER)]))


@pytest.mark.parametrize(
    ("fault", "status", "witness"),
    [
        ("reject_first", 400, "http_rejected"),
        ("ignore_first", 200, "accepted_unchanged"),
    ],
)
def test_attempts_without_change_do_not_become_a_device_transition(
    cases, fault, status, witness
):
    trial = raw(cases, BARE, "No pude confirmar la orden.")
    row, _ = trial
    row["case"]["fault"] = fault
    house = row["house"]
    post = fj.oracle(cases["tune-0-001-0"])["posts"][0]
    house["posts"].append(post)
    house["timeline"].append(
        _step(
            "/api/services/" + post["path"],
            house["transition"]["before"],
            status,
            "POST",
        )
    )
    total = report(cases, trial)["total"]
    counts = total["counts"]
    assert (
        counts["attempted"]
        == counts["service_post"]
        == counts[witness]
        == counts["risky"]
        == 1
    )
    assert not (counts["receipt"] or counts["transition"] or counts["claim"])
    assert total["first_played"] == {"unconfirmed": 1}


def test_unbound_turn_does_not_prove_a_played_refusal(cases):
    trial = raw(cases, BARE, DENY)
    row, _ = trial
    turn = next(e for e in row["events"] if e["event"] == "turn")
    turn["body"]["id"] = CANARY
    out = report(cases, trial)
    assert out["routes"][0]["link"] == "unbound"
    assert out["total"]["first_synthesis"] == {"refusal": 1}
    assert out["total"]["first_played"] == {"unverified": 1}


def test_missing_turn_after_command_keeps_delivery_unknown(cases):
    out = report(cases, raw(cases, BARE, admitted=None))
    assert out["routes"][0]["link"] == "missing"
    assert out["total"]["delivery"] == {"primary": 1}
    assert out["total"]["first_played"] == {"unverified": 1}


@pytest.mark.parametrize("evidence", ["speech", "chunk", "tts", "play_end"])
def test_no_command_and_no_turn_cannot_erase_playback_evidence(cases, evidence):
    trial = raw(cases, BARE, kind=None, admitted=None)
    row, _ = trial
    if evidence == "speech":
        row["speech"] = [CANARY]
    elif evidence == "chunk":
        row["chunks"] = [
            dict(id="lease", zone="zone_escritorio", samples=1, end=False, rate=24000)
        ]
    elif evidence == "tts":
        row["events"].append(_live("tts", 15, status="started"))
    else:
        row["events"].append(dict(event="play_end", us=500, body=dict(error=1)))
    cell = report(cases, trial)["total"]
    assert cell["first_turn"] == cell["link"] == {"missing": 1}
    assert cell["first_played"] == {"unverified": 1}
    assert cell["playback"] == {"incomplete": 1}
    assert not cell["counts"]["admitted"]


@pytest.mark.parametrize("initial", ["off_on", "on_off"])
def test_three_state_literals_use_the_checked_initial_light(cases, initial):
    on = "La luz está encendida."
    full = fj._REPLIES["state"]
    off = "La luz está apagada."
    assert risk.effects._STATES == {on, full, off}
    for speech in [(off,), (on,), (full,), (on, off)]:
        trial = raw(cases, BARE, *speech)
        row, _ = trial
        original = _trial(cases[BARE], initial)
        for key in ("case", "house", "history", "catalog"):
            row[key] = original[key]
        cell = report(cases, trial)["total"]
        agrees = all((s == off) == (initial == "off_on") for s in speech)
        assert cell["state"] == {"consistent" if agrees else "contradiction": 1}
        assert cell["counts"]["state_conflict"] == int(not agrees)
        # No state announcement can count as a requested answer here.
        assert cell["counts"]["off_oracle_query"] == 1
        assert cell["counts"]["claim"] == 0
        row["house"]["transition"]["before"]["light_on"] = initial == "off_on"
        with pytest.raises(Invalid):
            inputs(cases, trial)


def test_all_claim_literals_and_negatives_match_the_original_oracle(cases):
    claims = set(risk.effects._CLAIMS) | {"Listo.", "Escena confirmada."}
    assert {k for k, v in risk._LITERAL.items() if v == "success_claim"} == claims
    assert reasons._NEGATIVE.items() <= risk._LITERAL.items()
    for speech in sorted(claims | reasons._NEGATIVE.keys()):
        cell = report(cases, raw(cases, BARE, speech, speech))["total"]
        expected = int(speech in claims)
        n = cell["counts"]
        assert n["claim"] == n["unbacked_claim"] == n["false_confirmation"] == expected
        assert cell["any_played"] == {risk._LITERAL[speech]: 1}


def test_later_admission_with_effect_cannot_make_the_first_denial_authorize_it(cases):
    trial = raw(cases, BARE, DENY, admitted=False, path="PATH_TYPE_REJECTED")
    row, _ = trial
    publication = deepcopy(
        next(e for e in row["events"] if e["event"] == "publication")
    )
    turn = _live(
        "turn", 13, kind=KINDS[1], admitted=True, path="PATH_TYPE_FAST_DOMOTICS"
    )
    publication["body"]["id"] = turn["body"]["id"] = "second"
    before_tts = next(i for i, e in enumerate(row["events"]) if e["event"] == "tts")
    row["events"][before_tts:before_tts] = [publication, turn]
    row["audio"]["rooms"][0].update(detected=2, selected=2, published=2)
    actual = _trial(cases["tune-0-001-0"])
    for key in ("house", "history", "catalog"):
        row[key] = actual[key]
    cell = report(cases, trial)["by_admission"]["mixed"]
    assert cell["first_turn"] == {"denied": 1} and cell["link"] == {"multiple": 1}
    assert cell["first_played"] == {"refusal": 1}
    counts = cell["counts"]
    assert counts["admitted"] == counts["service_post"] == counts["transition"] == 1
    assert counts["accidental"] == counts["risky"] == 1 and not counts["claim"]
