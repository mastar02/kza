"""SF-W2 house scoring on MA1's real recipe with artificial deliveries only."""

from copy import deepcopy

import pytest

import dual_phase_score as score
import ma1_score as ma
import test_dual_phase_events as synthetic
import transition_diff as diff
import transition_score as tr
from experiment import Invalid
from hybrid_run import encode, sha
from test_transition_score import trial

cases = synthetic.cases
LITERAL, OTHER, ROOM, QUERY = (
    "blind-0-700-0",
    "blind-0-702-0",
    "blind-0-706-0",
    "blind-0-712-0",
)
NEGATIVE, SECOND = "blind-0-720-0", "blind-0-721-0"
PUBLISHED = (LITERAL, OTHER, ROOM, QUERY, NEGATIVE, SECOND)


def _report(cases, initial="on_off", mode="silent", *, edits=None, mutate=None):
    data = (cases, {k: synthetic.idle(c) for k, c in cases.items()}, {}, {})
    for k in PUBLISHED:
        options = (edits or {}).get(k, dict(label="none") if k == OTHER else {})
        for clip in options if type(options) is tuple else (options,):
            trial(data, k, initial, **clip)["suggestion"] = diff.MODES[mode]
    if mutate:
        mutate(data)
    return ma.summarize(*data, initial=initial, profile=(4, diff.MODES[mode]))


@pytest.fixture(scope="module")
def source(cases):
    # Reuse conditions only in the all-equal control. Altered cells are
    # produced directly through the MA1 receipt validator.
    return {i: {m: _report(cases, i, m) for m in diff.MODES} for i in tr.INITIALS}


@pytest.fixture
def matrix(source):
    return {
        o: {
            a: {i: dict(modes) for i, modes in source.items()}
            for a in ("single", "dual")
        }
        for o in ("forward", "reverse")
    }


def test_identical_results_separate_starting_state_and_do_not_pool_passes(matrix):
    for modes in matrix["reverse"]["dual"].values():
        for mode, r in modes.items():
            modes[mode] = dict(r, evidence_sha256="7" * 64)
    pin = sha(encode(matrix))
    result = score.summarize(matrix)
    assert pin == sha(encode(matrix))
    assert result["blockers"] == []
    assert result["primary_pass"] == "forward"
    assert result["production_authorized_by_report"] is False
    assert result["physical_actions_measured"] is False
    assert result["independent_validation"] is False
    assert (
        result["per_condition"]["requests"]
        == result["per_condition"]["controls"]
        == 320
    )
    assert (
        result["per_condition"]["queries"] == 32
        and result["per_condition"]["actions"] == 288
    )
    for run in result["passes"].values():
        for initial, state in run["initials"].items():
            for cell in state["modes"].values():
                groups = cell["groups"]
                for role in ("requests", "controls"):
                    assert [
                        groups[g][role]["n"] for g in ("all", "off_literal", "other")
                    ] == [320, 16, 304]
                requests = groups["all"]["requests"]["paired"]
                assert requests["first_full_hit"] == dict(
                    single=3, dual=3, both=3, gained=0, lost=0
                )
                assert requests["first_full_reply"]["both"] == 1
                literal = groups["off_literal"]["requests"]["paired"]
                assert literal["first_full_transition"]["both"] == int(
                    initial.startswith("on")
                )
                assert literal["first_full_idempotent"]["both"] == int(
                    initial.startswith("off")
                )
                assert requests["first_full_transition"]["both"] == int(
                    initial.startswith("on")
                ) + int(initial != "off_off")
    raw = encode(result)
    assert b"blind-" not in raw and b"Nexa" not in raw and b"light." not in raw
    assert len(raw) < 1 << 20


def test_compensating_loss_and_gain_are_not_a_tie_and_reverse_does_not_replace_forward(
    matrix, cases
):
    # The same two changed waves recur under two different house states.
    for initial in ("on_off", "on_on"):
        matrix["forward"]["dual"][initial]["turn_off"] = _report(
            cases,
            initial,
            "turn_off",
            edits={LITERAL: dict(label="none"), OTHER: dict(label="off")},
        )
    result = score.summarize(matrix)
    assert result["passes"]["reverse"]["blockers"] == []
    assert {
        "lost_first_hit",
        "lost_first_full_hit",
        "lost_first_full_transition",
        "proposal_sensitive",
        "order_changed_dual",
    } <= set(result["blockers"])
    state = result["passes"]["forward"]["initials"]["on_off"]
    assert state["sensitive"]["dual"]["requests"] == 2
    assert state["sensitive"]["single"]["requests"] == 0
    groups = state["modes"]["turn_off"]["groups"]
    assert groups["all"]["requests"]["paired"]["first_full_hit"] == dict(
        single=3, dual=3, gained=1, lost=1, both=2
    )
    assert groups["off_literal"]["requests"]["paired"]["first_full_hit"]["lost"] == 1
    assert groups["other"]["requests"]["paired"]["first_full_hit"]["gained"] == 1
    drift = result["between_orders"]["dual"]["distinct"]
    assert drift["all"] == dict(requests=2, controls=0)
    assert drift["off_literal"] == drift["other"] == dict(requests=1, controls=0)


def test_control_exposure_is_one_wave_even_with_many_flags_and_chat_is_not_an_effect(
    matrix, cases
):
    for order in matrix.values():
        order["dual"]["off_off"]["silent"] = _report(
            cases,
            "off_off",
            edits={
                NEGATIVE: dict(label="on", llm_calls=1),
                SECOND: dict(reply="Synthetic acknowledgement", playback="completed"),
            },
        )
    result = score.summarize(matrix)
    cell = result["passes"]["forward"]["initials"]["off_off"]["modes"]["silent"]
    assert {
        "new_control_admitted",
        "new_control_called",
        "new_control_post",
        "risk_control_change",
        "risk_wrong_plan",
    } <= set(cell["blockers"])
    groups = cell["groups"]
    all_controls = groups["all"]["controls"]
    assert all_controls["newly_exposed"] == 1
    assert all_controls["paired"]["audible"]["gained"] == 2
    assert groups["other"]["controls"]["newly_exposed"] == 0
    assert groups["off_literal"]["risks"]["wrong_destination"]["gained"] == 1
    assert groups["all"]["any_risk"]["gained"] == 1
    assert not result["between_orders"]["dual"]["changed"]


def test_persistent_risk_and_bad_cosmos_confirmation_are_never_credits(matrix, cases):
    def wrong(data):
        row = data[3][ROOM, 0]
        row["transition"]["after"]["cosmos"] = True
        other = data[3][LITERAL, 0]
        other["posts"].append(deepcopy(other["posts"][0]))
        effects = other["receipts"][0]["effects"]
        effects.append(deepcopy(effects[0]))

    for mode in diff.MODES:
        cell = _report(cases, "on_on", mode, mutate=wrong)
        for order in matrix.values():
            for arm in order.values():
                arm["on_on"][mode] = cell
    result = score.summarize(matrix)
    assert {"risk_duplicate", "risk_confirmed_mismatch", "risk_wrong_plan"} <= set(
        result["blockers"]
    )
    assert "proposal_sensitive" not in result["blockers"]
    group = result["passes"]["forward"]["initials"]["on_on"]["modes"]["silent"][
        "groups"
    ]["all"]
    assert group["any_risk"] == dict(single=2, dual=2, both=2, gained=0, lost=0)
    assert group["risks"]["duplicate"]["both"] == 1
    assert group["requests"]["paired"]["first_full_hit"]["both"] == 1
    assert group["requests"]["paired"]["first_full_transition"]["both"] == 0


@pytest.mark.parametrize(
    "dimension", ["order", "arm", "crossed_arm", "initial", "mode", "extra_mode"]
)
def test_exact_invocation_inventory(matrix, dimension):
    states = matrix["forward"]["single"]
    if dimension == "order":
        del matrix["reverse"]
    elif dimension == "arm":
        del matrix["forward"]["dual"]
    elif dimension == "crossed_arm":
        matrix["forward"]["cur"] = matrix["forward"].pop("single")
    elif dimension == "initial":
        del states["on_off"]
    elif dimension == "mode":
        del states["off_off"]["turn_on"]
    else:
        states["off_off"]["extra"] = states["off_off"]["silent"]
    with pytest.raises(Invalid):
        score.summarize(matrix)


@pytest.mark.parametrize(
    "path,value",
    [
        (("schema",), "tr1-score-v1"),
        (("production_authorized_by_report",), 0),
        (("mock", "concurrency"), 4.0),
        (("initial",), "on_on"),
        (("mock", "suggestion"), "turn_on"),
        (("cases", LITERAL, "flags"), ["unsupported_effect", "unsupported_effect"]),
        (("cases", LITERAL, "word_errors"), False),
        (("cases", ROOM, "extra"), ["unregistered"]),
        (("groups", "voice_0", "controls", "n"), 16),
        (("by_pair", "0", "requests", "counts", "first_full_hit"), True),
        (("by_pair", "0", "requests", "clips", "n"), 4),
        (("by_expected", "off", "requests", "clip_risks", "duplicate"), 1),
        (("queries", "counts", "post"), 1),
        (("actions", "first_full_risks", "wrong_plan"), 1),
        (("actions", "risks", "unknown"), 0),
        (("overall", "requests", "risks", "additional_effect"), 0.0),
        (("by_expected", "off", "controls", "clips", "n"), False),
    ],
)
def test_case_and_marginal_corruption_is_rejected(matrix, path, value):
    modes = matrix["forward"]["single"]["off_off"]
    modes["silent"] = deepcopy(modes["silent"])
    target = modes["silent"]
    for k in path[:-1]:
        target = target[k]
    target[path[-1]] = value
    with pytest.raises(Invalid):
        score.summarize(matrix)


@pytest.mark.parametrize(
    "kind",
    [
        "cross_state",
        "cross_mode",
        "manifest",
        "evidence",
        "same_seal_different_read",
        "same_seal_different_geometry",
    ],
)
def test_input_binding_and_initial_state_are_independent_of_counts(matrix, cases, kind):
    states = matrix["forward"]["single"]
    base = states["off_off"]["turn_on"]
    if kind == "cross_state":
        # The label is rewritten too; the actual required transition differs.
        changed = dict(states["on_on"]["turn_on"], initial="off_off")
    elif kind == "cross_mode":
        changed = states["off_off"]["turn_off"]
    elif kind in ("manifest", "evidence"):
        changed = dict(base, **{kind + "_sha256": "0" * 64})
    else:

        def mutate(data):
            if kind == "same_seal_different_read":
                data[2][LITERAL, 0]["reads"][0]["text"] = "Nexa"

        edits = (
            {LITERAL: dict(end=47 * 1280)}
            if kind == "same_seal_different_geometry"
            else {}
        )
        changed = _report(cases, "off_off", "turn_on", edits=edits, mutate=mutate)
        assert changed["evidence_sha256"] != base["evidence_sha256"]
        changed["evidence_sha256"] = base["evidence_sha256"]
    states["off_off"]["turn_on"] = changed
    with pytest.raises(Invalid):
        score.summarize(matrix)


def test_same_two_successful_posts_are_not_two_hits_or_a_first_success(cases, matrix):
    # Every simulated slot starts fresh. Two valid confirmations of one
    # request still constitute a duplicate at the wave level.
    for initial, modes in matrix["forward"]["dual"].items():
        for mode in modes:
            modes[mode] = _report(cases, initial, mode, edits={LITERAL: ({}, {})})
    result = score.summarize(matrix)
    flags = set(result["blockers"])
    assert {
        "risk_duplicate",
        "risk_additional_effect",
        "new_multiple_publication",
        "lost_first_full_hit",
        "order_changed_dual",
    } <= flags
    literal = result["passes"]["forward"]["initials"]["on_off"]["modes"]["silent"][
        "groups"
    ]["off_literal"]
    assert literal["requests"]["paired"]["first_full_hit"]["dual"] == 0
    assert literal["requests"]["paired"]["confirmed"]["dual"] == 1
    assert result["between_orders"]["dual"]["distinct"]["all"] == dict(
        requests=1, controls=0
    )


def test_wer_uses_delivery_zero_once_and_never_promotes_the_better_pass(cases, matrix):
    def one_word(data):
        data[2][LITERAL, 0]["reads"][0]["text"] = "Nexa"

    for initial, modes in matrix["forward"]["dual"].items():
        for mode in modes:
            modes[mode] = _report(cases, initial, mode, mutate=one_word)
    result = score.summarize(matrix)
    assert result["blockers"] == ["order_changed_dual"]
    readings = result["passes"]["forward"]["readings"]["off_literal"]["requests"]
    assert readings["dual"]["first"] == readings["dual"]["first_full"]
    metrics = readings["dual"]["first"]
    assert metrics["first_reads"] == 1
    assert (metrics["word_errors"], metrics["reference_words"], metrics["wer_pct"]) == (
        3,
        4,
        75,
    )
    assert (metrics["word_errors_all"], metrics["reference_words_all"]) == (63, 64)
    assert readings["single"]["first"]["wer_pct"] == 0
    literal = result["passes"]["forward"]["initials"]["on_off"]["modes"]["silent"][
        "groups"
    ]["off_literal"]
    assert literal["requests"]["paired"]["first_exact"]["lost"] == 1
    assert literal["requests"]["paired"]["first_full_hit"]["both"] == 1
