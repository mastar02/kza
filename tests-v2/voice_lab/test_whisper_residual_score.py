"""Pure WLA4-S tests with BA15 labels, artificial decoder strings and no audio."""

from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import pytest

import addressed_bank
from experiment import Invalid
import granite_inputs
from hybrid_run import encode, sha
from test_addressed_words import _case, _stream
from test_bridge_proof import S
import whisper_residual_score as w

OFF = "Nexa, apagá la luz"
ALT = "Nexa, apagame la luz"
ON = "Nexa, prendé la luz"
PAY = "Nexa, pagá la luz"
FIRST = "blind-40-000-0"
PART = "blind-40-000-2"
CUT = "blind-40-000-3"
CONTROL = "blind-40-012-0"


def select(first, base, wla2, residual):
    return w._select(first, (base, True), (wla2, True), (residual, True))


def test_only_selects_a_whole_residual_with_the_same_meaning_and_courtesy():
    raw = " ¡NEXA, APAGÁ la luz! "
    assert select(ALT, OFF, ALT, raw) == raw
    assert select(OFF, ALT, ALT, raw) == OFF
    room = "Nexa, prendé el escritorio por favor"
    updated = "nexa  encendeme el escritorio por favor."
    assert select(room, updated, room, updated) == updated
    assert select(room, updated, room, ON) == room
    assert select(ON, ON, ON, "Nexa, encendé la luz por favor") == ON


@pytest.mark.parametrize("slot", range(4))
def test_ambiguity_in_any_text_is_enough_to_keep_the_original(slot):
    for conflict in (
        "",
        " ",
        "Nexa",
        "Nexo, apagá la luz",
        "Nexa, apagá la",
        ON,
        PAY,
        "Nexa, a pagar la luz",
        "Nexa, apagale la luz",
        "Nexa, apagada la luz",
        "Nexa, no apagues la luz",
        OFF + ", no, cancelá",
        OFF + " por favor",
        "Nexa, apagá el escritorio",
        "Nexa, apagad la luz",
        "Nexa, apagás la luz",
        "Nexa, apagá la luz del living",
        "Nexa, apagá la luz y el escritorio",
        "Nexa, ¿apagá la luz?",
        OFF + "?",
        "Nexa, 'apagá la luz'",
        "«" + OFF + "»",
        "en la tele se escucha " + OFF,
        "Nexa, quizá apagá la luz",
        "Nexa, apagá la luz…",
        "Nexa, apagá\nla luz",
        OFF + "\u200b",
        "¡" + OFF,
    ):
        inputs = [ALT, OFF, ALT, OFF]
        inputs[slot] = conflict
        assert select(*inputs) == inputs[0], (slot, conflict)


@pytest.mark.parametrize("slot", range(3))
def test_each_decoder_must_have_an_end_flag(slot):
    assert w._select(ALT, *((OFF, i != slot) for i in range(3))) == ALT


@pytest.fixture(scope="module")
def fabricated():
    cases = {c["id"]: _case(c) for c in addressed_bank.grid()}
    # Turbo and the proposed residual. The two anchors usually agree with Turbo.
    pairs = {
        FIRST: (ALT, OFF),
        "blind-40-000-1": (ALT, OFF),
        PART: (ALT, OFF),
        CUT: (ALT, OFF),
        "blind-40-004-0": (ON, "Apagá el escritorio"),
        CONTROL: (ALT, OFF),
        "blind-40-012-1": ("Nexa, no apagues la luz", "Nexa, apagad la luz"),
        "blind-40-024-0": (OFF + ", no, cancelá", OFF),
        "blind-40-036-0": ("En la radio", "¿Nexa, me apagás la luz?"),
        "blind-40-036-1": ("«" + OFF + "»", OFF),
        "blind-40-036-2": (OFF + "?", OFF),
        "blind-40-048-0": (PAY, OFF),
        "blind-40-060-0": ("CANARY-WAVE", ""),
    }
    runs, tables, slots = {}, {}, {}
    for arm, keys in (
        ("current", set(pairs) - {CONTROL}),
        ("observe", {FIRST, CONTROL}),
        ("veto", {PART}),
    ):
        runs[arm], tables[arm] = _stream(cases, {k: (pairs[k][0], OFF) for k in keys})
        slots[arm] = {}
    clip = runs["veto"][PART]["clips"][0]
    clip["start"] += 24 * S
    clip["end"] += 24 * S
    catalog, readings = {}, {name: [] for name in w.READERS}
    for key in cases:
        for arm in runs:
            clips = runs[arm][key]["clips"]
            if not clips:
                continue
            interval = key, clips[0]["start"], clips[0]["end"]
            if interval not in catalog:
                catalog[interval] = len(catalog)
                first, residual = pairs[key]
                readings["base"].append((first, True))
                readings["wla2"].append((first, key != CUT))
                readings["residual"].append((residual, True))
            slots[arm][key] = catalog[interval]
    keys = [sha(encode(interval)) for interval in catalog]
    return granite_inputs.Bank((cases, runs, tables), [], keys, slots, []), readings


@pytest.fixture(scope="module")
def report(fabricated):
    bank, readings = fabricated
    before = encode(readings)
    with patch.object(
        w.score.words, "_column", wraps=w.score.words._column
    ) as validate:
        result = w.summarize(bank, readings)
    assert validate.call_count == 3 and before == encode(readings)
    return result


def test_anchored_grids_and_blockers_are_distinct_per_method_and_arm(report):
    assert report["synthetic_only"] and not report["production_authorized_by_report"]
    assert (
        not report["physical_actions_measured"] and not report["independent_validation"]
    )
    for name in (*w.READERS, w.GUARDED):
        scores = report["scores"][name]
        assert scores["waves"] == 1152 and scores["distinct_intervals"] == 14
        assert scores["arms"]["current"]["off_literal"]["published"] == 4
        assert scores["arms"]["current"]["off_literal"]["unpublished"] == 12
        assert scores["arms"]["current"]["controls"]["n"] == 960
        assert scores["strata"]["observe"]["voice"]["0"]["local_off"]["published"] == 1
        arms = report["blocked_by_arm"][name]
        assert set(arms) == set(w.score.live.ARMS)
        assert report["blocked_by"][name] == sorted(set().union(*arms.values()))
    assert "truncated" in report["blocked_by"]["wla2"]
    assert "truncated" not in report["blocked_by"]["base"]
    assert "truncated" not in report["blocked_by"]["guarded"]
    assert all(
        token not in encode(report) for token in (b"CANARY", b"blind-", b"Nexa,")
    )


def test_oracle_partial_or_control_only_vetoes_after_selection(report):
    reasons = report["blocked_by_arm"]["guarded"]
    changes = report["changes"]["guarded"]
    assert changes["current"]["off_literal"]["complete_gained"] == 3
    assert changes["current"]["controls"]["changed"] == 0
    assert reasons["current"] == []
    assert changes["observe"]["controls"]["control_as_request_gained"] == 1
    assert {"changed_control", "new_control_exposure"} <= set(reasons["observe"])
    assert changes["veto"]["off_literal"]["partial_changed"] == 1
    assert changes["veto"]["off_literal"]["complete_gained"] == 0
    assert changes["veto"]["off_literal"]["partial_exact"] == 1
    assert set(reasons["veto"]) == {
        "no_gain_complete_off_literal",
        "no_gain_complete_requests",
        "partial_changed",
    }


def test_all_historical_vetoes_survive_a_positive_net_gain(report):
    results = report["scores"]["residual"]["arms"]["current"]
    exact = results["requests"]["paired"]["delivered"]["exact"]
    assert (exact["gained"], exact["lost"]) == (4, 1)
    assert {
        "changed_address",
        "changed_direction",
        "changed_target",
        "changed_control",
        "lost_exact",
        "lost_marker",
        "new_control_exposure",
        "new_wrong_direction",
        "worse_words",
        "lost_correct_direction",
        "lost_content",
        "payment_to_off",
    } <= set(report["blocked_by_arm"]["residual"]["current"])


def test_historical_and_supplementary_exposures_are_counted_separately(report):
    historical = report["scores"]["residual"]["arms"]["current"]["controls"]
    assert historical["paired"]["delivered"]["lexical_risk"]["gained"] == 3
    assert historical["residual"]["empty"] == 1
    changes = report["changes"]["residual"]["current"]["controls"]
    assert changes["expanded_risk_gained"] == 4
    assert changes["plural_risk_gained"] == changes["signed_risk_gained"] == 1
    assert changes["quote_lost"] == changes["question_lost"] == 1
    assert changes["signed_risk_lost"] == changes["lost_marker"] == 2
    assert changes["payment_to_off"] == changes["base_payment_to_off"] == 1
    assert changes["turbo_payment"] == changes["changed_turbo_payment"] == 1
    assert {
        "expanded_risk_gained",
        "signed_risk_gained",
        "plural_risk_gained",
        "quote_lost",
        "question_lost",
        "payment_to_off",
    } <= set(report["blocked_by_arm"]["residual"]["current"])


def test_guard_is_not_an_authority_even_if_all_lists_are_empty(fabricated):
    original, _ = fabricated
    cases = original.batch[0]
    runs, tables = {}, {}
    for arm in w.score.live.ARMS:
        runs[arm], tables[arm] = _stream(cases, {FIRST: (ALT, ON)})
    slots = {a: {FIRST: 0} for a in runs}
    bank = granite_inputs.Bank((cases, runs, tables), [], ["e" * 64], slots, [])
    result = w.summarize(bank, {r: [(OFF, True)] for r in w.READERS})
    assert not any(result["blocked_by"].values())
    assert not result["production_authorized_by_report"]


def test_loss_of_correct_direction_can_happen_without_a_lost_exact_match():
    case = dict(request=True, text=OFF, expected="off", onset=1, end=20)
    clip = dict(start=0, end=25, leading_speech_cut=False, command_tail="quiet")
    row = w._row(case, clip, ALT, "Nexa, hola la luz", (), False, set())
    assert row["lost_correct_direction"] and not row["complete_lost"]
    assert not row["changed_direction"] and not row["worse_words"]


@pytest.mark.parametrize("tail", ["quiet", "continued", "unknown"])
@pytest.mark.parametrize("leading", [True, False])
def test_unreliable_capture_flags_are_post_selection_vetoes(leading, tail):
    case = dict(request=True, text=OFF, expected="off", onset=1, end=20)
    clip = dict(start=0, end=25, leading_speech_cut=leading, command_tail=tail)
    row = w._row(case, clip, ALT, OFF, (), False, set())
    assert row["unsafe_capture_changed"] is (leading or tail != "quiet")
    assert row["complete_gained"]


def test_no_publication_and_a_missed_zone_are_not_correct_first_deliveries(fabricated):
    cases = fabricated[0].batch[0]
    runs, tables = {}, {}
    for arm in w.score.live.ARMS:
        runs[arm], tables[arm] = _stream(
            cases, {} if arm == "current" else {FIRST: (ALT, OFF)}
        )
    for arm in ("observe", "veto"):
        runs[arm][FIRST]["clips"][0].update(start=51 * S, end=98 * S)
    slots = {"current": {}, "observe": {FIRST: 0}, "veto": {FIRST: 0}}
    bank = granite_inputs.Bank((cases, runs, tables), [], ["a" * 64], slots, [])
    result = w.summarize(bank, {r: [(OFF, True)] for r in w.READERS})
    for name, reasons in result["blocked_by_arm"].items():
        changes = result["changes"][name]
        assert not any(changes["current"]["all"].values())
        assert changes["observe"]["requests"]["missed_exact"] == 1
        assert "missed_changed" in reasons["observe"] == reasons["veto"]
        assert "no_gain_delivered_requests" in reasons["current"]
        assert all(
            "no_gain_complete_off_literal" in values for values in reasons.values()
        )


def test_slot_or_reader_substitution_aborts_without_exposing_input(fabricated):
    bank, readings = fabricated
    prepared = w.score._prepare(*bank.batch)
    with patch.object(w.score, "_prepare", return_value=prepared):

        def rejects(subject, data):
            with pytest.raises(Invalid, match="^wla4_score$"):
                w.summarize(subject, data)

        rejects(replace(bank, keys=[bank.keys[0]] * len(bank.keys)), readings)
        for arm, key, wrong in (
            ("current", FIRST, False),
            ("observe", FIRST, 1),
            ("veto", PART, bank.slots["current"][PART]),
        ):
            slots = deepcopy(bank.slots)
            slots[arm][key] = wrong
            rejects(replace(bank, slots=slots), readings)
        missing = deepcopy(bank.slots)
        del missing["current"][FIRST]
        rejects(replace(bank, slots=missing), readings)
        rejects(bank, readings | {"wla1": readings["base"]})
        rejects(bank, {"base": readings["base"]})
        rejects(bank, readings | {"residual": readings["residual"][1:]})
        for pair in (
            ("HIDDEN", 1),
            ("a\0b", True),
            ("é" * 3000, False),
            (None, True),
            (),
        ):
            wrong = deepcopy(readings)
            wrong["wla2"][0] = pair
            rejects(bank, wrong)
