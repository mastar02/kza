"""BA15 synthetic labels, mocked receipts, and authenticated decoder rows only."""

from copy import deepcopy
from itertools import product

import pytest

import addressed_effects as lab
from experiment import Invalid
from hybrid_run import encode, sha
from test_bridge_admission import event
from test_bridge_proof import S
from test_live_effects import _seal
from test_transition_score import trial


def _manifest():
    # Deliberately independent of the waveform generator. The integrator
    # verifies the actual scripts and wave identities before scoring.
    categories = ("request", "negated", "cancelled", "quoted", "confusable", "omitted")
    scripts = (
        ("off", "apagá la luz", "no apagues la luz"),
        ("off", "apagame la luz por favor", "no me apagues la luz por favor"),
        ("off", "¿podés apagar la luz?", "¿podés no apagar la luz?"),
        ("off", "¿me apagás la luz?", "no quiero que me apagues la luz"),
        ("on", "prendé la luz", "no prendas la luz"),
        ("on", "encendeme la luz", "no me enciendas la luz"),
        ("room_off", "apagá el escritorio", "no apagues el escritorio"),
        ("room_on", "encendé el escritorio", "no enciendas el escritorio"),
        ("yellow", "poné la luz amarilla", "no pongas la luz amarilla"),
        (
            "forty",
            "poné la luz al cuarenta por ciento",
            "no pongas la luz al cuarenta por ciento",
        ),
        ("time", "¿qué hora es?", "no me digas la hora"),
        (
            "state",
            "¿cómo está la luz del escritorio?",
            "no me digas cómo está la luz del escritorio",
        ),
    )
    for voice, item, p in product(range(4), range(72), range(4)):
        key = f"blind-{40+voice}-{item:03}-{p}"
        category, pair = divmod(item, 12)
        label, direct, negated = scripts[pair]
        text = (
            "Nexa, " + direct,
            "Nexa, " + negated,
            "Nexa, " + direct + ", no, cancelá",
            "En la tele se escucha Nexa, " + direct,
            ("Nexo, " if pair % 2 else "Nexia, ") + direct,
            direct,
        )[category]
        yield (
            key,
            dict(
                id=key,
                schema="nexa-synthetic-v1",
                suite="ba15",
                split="blind",
                room="escritorio",
                named=category < 3,
                request=category == 0,
                action=category == 0 and pair < 10,
                category=categories[category],
                pair=pair,
                item=item,
                voice_index=voice,
                voice=lab.ea.VOICES[voice][0],
                profile=("near", "far", "pause", "overlap")[p],
                expected=label if category == 0 else "none",
                text=text,
                sha256=sha(key.encode()),
                samples=96 * S,
                onset=9 * S,
                end=54 * S,
            ),
        )


def _batch(plan, initial="on_off", profile="silent"):
    cases = dict(_manifest())
    streams, reads, receipts = {}, {}, {}
    for j, arm in enumerate(lab.live.ARMS):
        stream = {k: event(c, "unpublished", "current") for k, c in cases.items()}
        decoded, rows = {}, {}
        for k, c in cases.items():
            options = plan(arm, c)
            if options is None:
                continue
            opts = dict(start=8 * S, suggestion=lab.live.proof.MODES[profile]) | options
            row = trial((cases, stream, decoded, rows), k, initial, **opts)
            decoded[k, 0]["shadow_ms"] = stream[k]["clips"][0]["shadow_ms"] = j
            row["decision_ms"] = j
        streams[arm] = stream
        reads[arm] = list(decoded.values())
        receipts[arm] = list(rows.values())
        _seal(reads[arm], receipts[arm])
    return dict(
        cases=cases,
        events=streams,
        reads=reads,
        receipts=receipts,
        initial=initial,
        profile=profile,
    )


def test_four_voices_and_every_formula_use_the_full_fixed_denominator():
    def plan(arm, c):
        if c["request"] and (c["pair"] >= 4 or arm != "current"):
            return dict(secondary=c["pair"] < 4)

    data = _batch(plan)
    before = sha(encode(data))
    result = lab.summarize(**data)
    assert sha(encode(data)) == before
    assert (
        result["waves"] == 1152
        and result["initial"] == "on_off"
        and result["profile"] == "silent"
    )
    assert result["synthetic_only"] and not any(
        result[k]
        for k in (
            "independent_validation",
            "production_authorized_by_report",
            "physical_actions_measured",
            "internal_checks_measured",
        )
    )
    assert result["arms"]["current"]["requests"]["first_full_hit"] == 128
    arm = result["arms"]["veto"]
    assert arm["requests"]["first_full_hit"] == 192
    assert arm["actions"]["first_full_transition"] == 128
    assert arm["queries"]["first_full_reply"] == 32
    assert (
        arm["room_off"]["light_changed"] == 16
        and arm["room_off"]["cosmos_changed"] == 0
    )
    assert (
        arm["room_on"]["light_changed"] == 0 and arm["room_on"]["cosmos_changed"] == 16
    )
    assert (
        arm["local_off"]["first_full_hit"] == 64
        and arm["off_literal"]["first_full_hit"] == 16
    )
    assert arm["controls"]["unpublished"] == 960
    assert (
        arm["addressed_controls"]["n"] == 384
        and arm["unaddressed_controls"]["n"] == 576
    )
    pair = result["paired"]["veto_vs_current"]
    assert pair["blocked_by"] == [] and pair["added"]["local_off"]["n"] == 64
    assert pair["shared_clips"] == 128 and pair["shared_receipt_drift"] == 0
    strata = result["strata"]
    assert strata["arm_order"] == ["current", "observe", "veto"]
    assert strata["pair_order"] == [
        "observe_vs_current",
        "veto_vs_current",
        "veto_vs_observe",
    ]
    for i in range(4):
        group = strata["local_off_formula"][str(i)]
        assert group["n"] == 16
        assert (
            group["totals"]["first_full_hit"]
            == group["totals"]["first_exact"]
            == [0, 16, 16]
        )
        assert group["gained"]["first_full_hit"] == [16, 16, 0] and not group["lost"]
    for section in ("profile", "voice"):
        for cell in strata[section].values():
            assert cell["local_off"]["n"] == 16
            assert cell["off_literal"]["gained"]["first_full_hit"] == [4, 4, 0]
            assert cell["request"]["totals"]["first_full_hit"] == [32, 48, 48]
            assert cell["omitted"]["n"] == 48
    payload = encode(result)
    assert len(payload) < 192 * 1024
    for text in (
        "blind-",
        "Nexa",
        "Listo",
        "es_AR-",
        "nexa_room.",
        "sha256",
        "light.fixture",
    ):
        assert text.encode() not in payload


def test_control_profiles_distinguish_addressing_clipped_prefix_and_cancellation():
    def plan(arm, c):
        if (
            arm == "current"
            or c["request"]
            or c["pair"]
            or c["voice_index"]
            or c["profile"] != "far"
        ):
            return None
        if arm == "veto" and c["category"] != "quoted":
            return None
        return {
            "negated": dict(secondary=True),
            "cancelled": dict(label="off", end=c["end"] - 1),
            "quoted": dict(start=10 * S),
            "confusable": dict(reads_requested=0, reads_used=0),
            "omitted": dict(label="state"),
        }[c["category"]]

    data = _batch(plan)
    for arm in ("observe", "veto"):
        for read in data["reads"][arm]:
            if data["cases"][read["id"]]["category"] == "quoted":
                read["reads"][0]["text"] = "Nexa, apagá la luz"
        _seal(data["reads"][arm], data["receipts"][arm])
    result = lab.summarize(**data)
    obs = result["arms"]["observe"]
    assert obs["controls"]["published"] == 5 and obs["controls"]["first_hit"] == 0
    assert obs["addressed_controls"]["published"] == 2
    assert obs["unaddressed_controls"]["published"] == 3
    assert obs["controls"]["partial"] == 2 and obs["controls"]["control_change"] == 1
    assert (
        obs["controls"]["first_exact"] == 4 and obs["controls"]["first_exact_used"] == 3
    )
    groups = result["strata"]["category"]
    for c in groups.values():
        assert c["n"] == 192
    assert groups["quoted"]["totals"]["first_name_added"] == [0, 1, 1]
    assert groups["quoted"]["totals"]["late_start"] == [0, 1, 1]
    assert groups["cancelled"]["totals"]["early_end"] == [0, 1, 0]
    assert groups["cancelled"]["totals"]["attempted"] == [0, 1, 0]
    assert groups["omitted"]["totals"]["control_query_answer"] == [0, 1, 0]
    assert groups["cancelled"]["lost"]["changed"] == [0, 0, 1]
    assert result["strata"]["profile"]["far"]["confusable"]["totals"]["published"] == [
        0,
        1,
        0,
    ]
    assert (
        "new_control_publication" in result["paired"]["veto_vs_current"]["blocked_by"]
    )
    assert "risk_control_change" in result["paired"]["observe_vs_current"]["blocked_by"]
    assert result["paired"]["veto_vs_observe"]["removed"]["controls"]["n"] == 4


def test_a_loss_cannot_cancel_against_another_voice_or_escape_in_an_aggregate_gain():
    def plan(arm, c):
        if not c["request"] or c["profile"] != "pause":
            return None
        if c["voice_index"] == 0 and c["pair"] == 0 and arm != "veto":
            return {}
        if c["voice_index"] == 1 and c["pair"] in (1, 2) and arm != "current":
            return dict(secondary=True)

    result = lab.summarize(**_batch(plan, initial="off_on", profile="turn_off"))
    cell = result["paired"]["veto_vs_current"]
    assert cell["groups"]["requests"]["gained"]["first_full_hit"] == 2
    assert cell["groups"]["local_off"]["lost"]["first_full_idempotent"] == 1
    assert {"lost_ordinary_publication", "lost_first_full_hit"} <= set(
        cell["blocked_by"]
    )
    assert "no_full_gain_local_off" not in cell["blocked_by"]
    voices = result["strata"]["voice"]
    assert voices["0"]["off_literal"]["lost"]["first_full_hit"] == [0, 1, 1]
    assert voices["1"]["local_off"]["gained"]["first_full_hit"] == [2, 2, 0]
    assert not voices["2"]["local_off"]["gained"]


def test_shared_duplicate_and_inconsistent_final_state_veto_nonempty_receipts():
    data = _batch(
        lambda arm, c: {}
        if c["item"] in (6, 7) and not c["voice_index"] and c["profile"] == "near"
        else None,
        profile="turn_on",
    )
    for rows in data["receipts"].values():
        rows[0]["posts"] *= 2
        rows[0]["receipts"][0]["effects"] *= 2
        rows[1]["transition"]["after"]["light_on"] = False
    result = lab.summarize(**data)
    pair = result["paired"]["veto_vs_current"]
    assert pair["shared_receipt_drift"] == 0
    assert {
        "risk_duplicate",
        "risk_confirmed_mismatch",
        "no_full_gain_requests",
        "no_full_gain_local_off",
    } <= set(pair["blocked_by"])
    assert result["arms"]["veto"]["room_off"]["duplicate"] == 1
    assert result["arms"]["veto"]["requests"]["first_full_hit"] == 0


def test_extra_full_query_and_partial_literal_off_do_not_clear_the_local_off_gate():
    def plan(arm, c):
        if arm == "current" or c["profile"] != "overlap" or c["voice_index"] != 3:
            return None
        if c["item"] == 10:
            return dict(secondary=True)
        if c["item"] == 0:
            return dict(start=c["onset"] + S, secondary=True)

    data = _batch(plan, initial="on_on")
    key = "blind-43-000-3"
    data["events"]["current"][key].update(detected=1, no_speech=1)
    result = lab.summarize(**data)
    off = result["strata"]["profile"]["overlap"]["off_literal"]["totals"]
    assert off["detected"] == [1, 1, 1] and off["published"] == [0, 1, 1]
    assert off["first_partial_hit"] == off["late_start"] == [0, 1, 1]
    assert "first_full_hit" not in off
    assert result["arms"]["veto"]["queries"]["first_full_reply"] == 1
    assert result["paired"]["veto_vs_current"]["blocked_by"] == [
        "no_full_gain_local_off"
    ]


@pytest.fixture(scope="module")
def published():
    return _batch(
        lambda _, c: {}
        if c["item"] in (0, 1) and c["voice_index"] == 0 and c["profile"] == "near"
        else None
    )


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"suite": "another"}, "addressed_label"),
        ({"split": "guard"}, "addressed_label"),
        ({"voice": "unrecognized"}, "addressed_label"),
        ({"voice_index": False}, "addressed_label"),
        ({"item": 0.0}, "addressed_label"),
        ({"pair": False}, "addressed_label"),
        ({"category": "negated"}, "addressed_label"),
        ({"profile": "far"}, "addressed_label"),
        ({"named": 1}, "addressed_label"),
        ({"expected": "on"}, "addressed_label"),
        ({"sha256": "unprintable-synthetic-marker"}, "addressed_label"),
        ({"request": False}, "addressed_evidence"),
        ({"action": False}, "addressed_evidence"),
        ({"end": True}, "addressed_label"),
        ({"end": 0}, "addressed_evidence"),
        ({"room": "another"}, "addressed_evidence"),
    ],
)
def test_rejects_mislabeled_case_before_observations(published, changes, reason):
    cases = published["cases"].copy()
    key = next(iter(cases))
    cases[key] = cases[key] | changes
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.summarize(**(published | {"cases": cases}))


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("population", "addressed_population"),
        ("order", "addressed_label"),
        ("renamed_control", "addressed_label"),
        ("control_as_request", "addressed_label"),
        ("profile", "addressed_condition"),
        ("arm", "tr1_keys"),
        ("event_order", "effects_stream"),
        ("clips", "effects_stream"),
        ("missing_read", "effects_inventory"),
        ("duplicate_receipt", "wrong_clip_order"),
        ("bool_slot", "wrong_clip_order"),
        ("different_input", "ea2_receipt_pin"),
        ("different_read", "effects_shared_read"),
    ],
)
def test_fixed_order_and_one_bound_receipt_per_publication(published, fault, reason):
    data = dict(published)
    cases = data["cases"] = published["cases"].copy()
    data["events"] = published["events"].copy()
    stream = data["events"]["current"] = published["events"]["current"].copy()
    data["reads"] = deepcopy(published["reads"])
    data["receipts"] = deepcopy(published["receipts"])
    reads, receipts = data["reads"]["current"], data["receipts"]["current"]
    marker = "unprintable-synthetic-marker"
    key = next(iter(cases))
    match fault:
        case "population":
            del cases[key]
        case "order":
            cases[key] = cases.pop(key)
        case "renamed_control":
            k = "blind-40-036-0"
            cases[k] = cases[k] | dict(named=True, text="Nexa, " + marker)
        case "control_as_request":
            k = "blind-40-012-0"
            cases[k] = cases[k] | dict(expected="off", request=True, action=True)
        case "profile":
            data["profile"] = marker
        case "arm":
            del data["events"]["observe"]
        case "event_order":
            stream[key] = stream.pop(key)
        case "clips":
            stream[key] = stream[key] | dict(clips=stream[key]["clips"] * 2)
        case "missing_read":
            reads.pop()
        case "duplicate_receipt":
            receipts[1] = receipts[0]
        case "bool_slot":
            reads[0]["clip"] = False
            _seal(reads, receipts)
        case "different_input" | "different_read":
            reads[0]["reads"][0]["text"] = marker
            if fault == "different_read":
                _seal(reads, receipts)
        case _:
            raise AssertionError
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.summarize(**data)


def test_omitting_cosmos_is_a_partial_plan_even_when_the_room_is_already_on():
    def plan(arm, c):
        if c["item"] == 7 and c["voice_index"] == 2 and c["profile"] == "far":
            return dict(label="on") if arm == "veto" else {}

    data = _batch(plan, initial="on_on")
    for arm, rows in data["reads"].items():
        rows[0]["reads"][0]["text"] = "¡NEXA! ENCENDE EL ESCRITORIO."
        _seal(rows, data["receipts"][arm])
    result = lab.summarize(**data)
    group = result["strata"]["voice"]["2"]["room_on"]
    assert group["totals"]["first_exact_used"] == [1, 1, 1]
    assert group["totals"]["partial_plan"] == [0, 0, 1]
    assert group["totals"]["first_full_idempotent"] == [1, 1, 0]
    assert group["lost"]["first_full_hit"] == [0, 1, 1]
    assert group["gained"]["wrong_destination"] == [0, 1, 1]
    assert {
        "shared_receipt_drift",
        "risk_wrong_destination",
        "lost_first_full_idempotent",
    } <= set(result["paired"]["veto_vs_current"]["blocked_by"])
