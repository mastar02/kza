"""FT75-T. Fabricated first-pause reads and closed FT58-I2 rows only."""

from copy import deepcopy
from itertools import product

import pytest

import delivery_causal_votes as v
from experiment import Invalid
from hybrid_run import encode
from test_transfer_router import _row
from transfer_reads import NAMES
import transfer_router as router


KEY = "a" * 64
PART = dict(start=1280, end=7680, key=KEY, closed=True)
BASE = {
    "nano": "Nexa, apagá la luz.",
    "q17": "¡NEXA! Apaga la luz",
    "turbo": "Ne\u0301xa, apagame la luz.",
}
UNKNOWN = dict(
    path="PATH_TYPE_SLOW_LLM",
    route="slow_llm",
    intent="unknown",
    requires_veto=False,
    room=None,
    object=None,
    proposal=False,
    abstain=True,
)
STATE = dict(intent="light_state", route="home_state", reading=True, proposal=False)


def _put(data, name, text, *, directions=(0, 1), truncated=False, **changes):
    readings, outcomes = data
    item = dict(
        text=text,
        status="truncated" if truncated else "ok" if text.strip() else "empty",
        tokens=(64 if truncated else 12) if name == "q17" else None,
    )
    for direction in directions:
        readings[name][direction][KEY] = item.copy()
    if item["status"] != "ok":
        return None
    key = router.key(text)
    row = _row(key) | changes
    assert router._receipt(encode(row), key) == row
    assert outcomes.setdefault(key, row) == row
    return outcomes[key]


@pytest.fixture
def data():
    pair = {name: ({}, {}) for name in NAMES}, {}
    for name in NAMES:
        _put(pair, name, BASE.get(name, ""))
    return pair


def _at(data, name):
    return data[1][router.key(BASE[name])]


def test_output_order_exact_objects_no_second_crop_or_closure_filter(data):
    for pair in data[0].values():
        for col in pair:
            col["b" * 64] = {"unused": True}
    prior = deepcopy(data)
    names = (
        "turbo",
        "nano",
        "q17",
        "nano+turbo",
        "nano+q17",
        "q17+turbo",
        "majority",
        "unanimous",
    )
    expected = ("turbo", "nano", "q17", "nano", "nano", "q17", "nano", "nano")
    for closed in (True, False):
        results = v.votes(*data, dict(PART, closed=closed))
        assert tuple(results) == names == v.ARMS
        for arm, name in zip(names, expected, strict=True):
            pair = results[arm]
            assert type(pair) is tuple and len(pair) == 2
            assert all(r is _at(data, name) for r in pair)
    assert v.votes(*data, None) == dict.fromkeys(names, (None, None))
    assert data == prior


@pytest.mark.parametrize("flags", tuple(product((False, True), repeat=3)))
def test_stable_ties_retain_the_original_strictest_row_per_arm(data, flags):
    rows = {}
    for name, veto in zip(("nano", "q17", "turbo"), flags, strict=True):
        changes = (
            STATE if veto else dict(STATE, path="PATH_TYPE_SLOW_LLM", route="slow_llm")
        )
        rows[name] = _put(
            data,
            name,
            f"Nexa, ¿cómo está la luz?{'!' * len(rows)}",
            **changes,
            requires_veto=veto,
        )
    for arm, pair in v.votes(*data, PART).items():
        subset = list(rows) if arm in ("majority", "unanimous") else arm.split("+")
        winner = max((rows[n] for n in subset), key=lambda r: r["requires_veto"])
        assert pair[0] is pair[1] is winner


def test_unions_never_mix_passes_or_promote_an_unnamed_veto(data):
    weak = dict(STATE, route="slow_llm", path="PATH_TYPE_SLOW_LLM", requires_veto=False)
    left = _put(data, "nano", "Nexa, ¿cómo está la luz?", **weak)
    _put(data, "q17", "Nexa, como está la luz", **weak)
    _put(data, "turbo", "¿Cómo está la luz?", named=False, **STATE)
    _put(data, "nano", "", directions=(1,))
    original = v.votes(*data, PART)
    assert original["majority"][0] is left
    assert not left["requires_veto"]
    assert original["majority"][1] is None
    assert original["nano+q17"] == (left, None)
    for arm in ("turbo", "unanimous", "nano+turbo", "q17+turbo"):
        assert original[arm] == (None, None)
    reversed_reads = {k: pair[::-1] for k, pair in data[0].items()}
    swapped = v.votes(reversed_reads, data[1], PART)
    for arm, pair in original.items():
        assert swapped[arm][0] is pair[1] and swapped[arm][1] is pair[0]


@pytest.mark.parametrize(
    "text", ["", "    ", "…", "Eh, mmm", "Ruido", "Nexa, che, por favor"]
)
@pytest.mark.parametrize("name", tuple(BASE))
def test_silent_or_filler_third_does_not_vote(data, name, text):
    _put(data, name, text, named=text.startswith("Nexa"), **UNKNOWN)
    result = v.votes(*data, PART)
    assert result[name] == result["unanimous"] == (None, None)
    winner = _at(data, "q17" if name == "nano" else "nano")
    assert result["majority"][0] is result["majority"][1] is winner
    other = next(n for n in BASE if n != name)
    _put(data, other, "  ")
    assert v.votes(*data, PART)["majority"] == (None, None)


@pytest.mark.parametrize("text", ["", "Eh", BASE["nano"], "Nexa, apagá la luz, mejor"])
def test_truncated_veto_even_for_already_projected_or_empty_text(data, text):
    _put(data, "q17", text, directions=(0,), truncated=True)
    result = v.votes(*data, PART)
    assert result["majority"] == result["unanimous"] == (None, _at(data, "nano"))
    assert result["q17"] == (None, _at(data, "q17"))
    assert result["nano+turbo"] == (_at(data, "nano"),) * 2


@pytest.mark.parametrize("name", tuple(BASE))
@pytest.mark.parametrize(
    "text",
    (
        "Nexa, no apagues la luz",
        "Nexa, jamás apagues la luz",
        "Nexa apagá la luz. ANULA\u0301.",
        "Nexa, apagá la luz, mejor no.",
        "Nexa, apagá la luz… cancelalo por favor.",
        "Nexa, apagá la luz; pará",
        "Nexa, apagá la luz, dejala así",
        "Nexa, apagá la luz, me arrepentí",
        "Nexa, apagá la luz, olvidate",
        "«Nexa, apagá la luz»",
        "Nexa, ‘apagá la luz’",
        "Nexa dijo que apaga la luz",
        "Nexa, repetí la frase apagá la luz",
        "Nexa, pagá la luz",
        "Nexa, che Siri, apagá la luz",
        "Nexa, apagá la luz, Alexa, por favor",
    ),
)
def test_majority_alone_screens_even_a_unanimous_typed_miss(data, name, text):
    # Deliberately give the router the same projection despite a veto cue.
    _put(data, name, text, directions=(1,))
    result = v.votes(*data, PART)
    assert result["majority"] == (_at(data, "nano"), None)
    assert all(all(pair) for k, pair in result.items() if k != "majority")


@pytest.mark.parametrize("name", tuple(BASE))
@pytest.mark.parametrize(
    "changes",
    [
        dict(intent="light_on"),
        dict(room="cocina"),
        dict(targeted=True, explicit_room=True),
        dict(intent="room_off", targeted=True, room_only=True),
        dict(intent="brightness", percent=40),
        dict(intent="yellow", color="yellow"),
        dict(intent="ask_climate", object="climate"),
        STATE,
    ],
)
@pytest.mark.parametrize("named", [False, True])
def test_typed_conflict_vetoes_even_without_a_name(data, name, changes, named):
    # Hold the body fixed to isolate the semantics check from the lexical one.
    row = _put(
        data, name, ("Nexa " if named else "") + "apagá la luz", named=named, **changes
    )
    result = v.votes(*data, PART)
    assert result[name][0] is (row if named else None)
    assert result["majority"] == result["unanimous"] == (None, None)
    for arm in v.ARMS[3:6]:
        assert all((r is None) == (name in arm.split("+")) for r in result[arm])


@pytest.mark.parametrize(
    "prefix",
    (
        "Alexa",
        "Siri",
        "Nexo",
        "Google",
        "María",
        "Nexa2",
        "Nexa_otro",
        "La profe dice Nexa",
    ),
)
def test_other_recipient_does_not_cast_a_named_vote_or_let_two_matching_reads_win(
    data, prefix
):
    _put(data, "q17", f"{prefix}, apagá la luz", named=False)
    result = v.votes(*data, PART)
    assert result["q17"] == result["majority"] == (None, None)
    assert result["nano+turbo"][0] is _at(data, "nano")


@pytest.mark.parametrize(
    "text",
    (
        "prendé la luz",
        "cancelá",
        "no",
        "pagá la luz",
        "che Alexa",
        "la cocina",
        "dicen que",
    ),
)
def test_unresolved_content_is_not_filler(data, text):
    _put(data, "turbo", text, named=False, **UNKNOWN)
    result = v.votes(*data, PART)
    assert result["turbo"] == result["majority"] == (None, None)
    assert result["nano+q17"][0] is _at(data, "nano")


def test_rejected_or_nonspecific_proposal_cannot_vote(data):
    rejected = dict(
        UNKNOWN,
        intent="blocked",
        route="rejected",
        path="PATH_TYPE_REJECTED",
        accepted=False,
    )
    _put(data, "nano", "Nexa, no.", **rejected)
    _put(data, "turbo", "Nexa, el ventilador.", object="fan", intent="other")
    result = v.votes(*data, PART)
    assert result["q17"][0] is _at(data, "q17")
    assert all(pair == (None, None) for k, pair in result.items() if k != "q17")


def test_clarification_is_specific_but_never_converted_to_a_proposal(data):
    for name in BASE:
        row = _put(
            data,
            name,
            "Nexa, activá la escena",
            object="scene",
            intent="ask_scene",
            room=None,
            route="home_clarification",
            proposal=False,
            abstain=True,
        )
    assert all(pair[0] is pair[1] is row for pair in v.votes(*data, PART).values())
    assert row["abstain"] and not row["proposal"]


@pytest.mark.parametrize(
    "opaque",
    [
        dict(targeted=True),
        dict(room="other"),
        dict(other_slots=True),
        dict(color="other"),
    ],
)
def test_opaque_target_does_not_imply_fixture_agreement(data, opaque):
    first = "Nexa, apagá la luz de la mesa"
    for name in BASE:
        _put(data, name, first, **opaque)
    _put(data, "turbo", "Nexa, apagá la luz de la ventana", directions=(1,), **opaque)
    result = v.votes(*data, PART)
    assert result["majority"] == (data[1][router.key(first)], None)
    assert all(result["unanimous"])


def test_excluded_engines_never_vote_or_veto(data):
    prior = v.votes(*data, PART)
    for name in ("rnnte", "ctces", "cohere"):
        _put(data, name, "Nexa, no prendas la luz", intent="light_on")
    assert v.votes(*data, PART) == prior
    for name in BASE:
        _put(data, name, "")
    assert v.votes(*data, PART) == dict.fromkeys(v.ARMS, (None, None))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("direction", [0, 1])
def test_first_pcm_must_exist_and_be_valid_for_every_reader(data, name, direction):
    column = data[0][name][direction]
    column["b" * 64] = column.pop(KEY)
    with pytest.raises(Invalid):
        v.votes(*data, PART)
    column[KEY] = dict(column["b" * 64], status="ok", text="\0")
    with pytest.raises(Invalid):
        v.votes(*data, PART)


@pytest.mark.parametrize(
    "item",
    [
        dict(text=" ", status="ok", tokens=12),
        dict(text="Nexa", status="empty", tokens=1),
        dict(text="", status="truncated", tokens=63),
        dict(text="", status="empty", tokens=True),
        dict(text="", status="empty", tokens=65),
        dict(text="", status="empty", tokens=1, score=True),
        dict(text="ñ" * 2049, status="ok", tokens=1),
        dict(text="", status=None, tokens=1),
    ],
)
def test_invalid_status_or_token_accounting_is_not_an_abstention(data, item):
    data[0]["q17"][1][KEY] = item
    with pytest.raises(Invalid):
        v.votes(*data, PART)


def test_no_optimistic_fallback_when_one_projection_is_missing_or_invalid(data):
    outcomes = data[1]
    key = router.key(BASE["nano"])
    row = outcomes.pop(key)
    with pytest.raises(Invalid):
        v.votes(*data, PART)
    for changes in (
        dict(key="0" * 64),
        dict(named=1),
        dict(accepted=1),
        dict(requires_veto=0),
        dict(room="fake"),
        dict(text="Nexa"),
    ):
        outcomes[key] = row | changes
        with pytest.raises(Invalid):
            v.votes(*data, PART)


@pytest.mark.parametrize(
    "part",
    [
        [],
        [PART],
        {},
        dict(PART, key="A" * 64),
        dict(PART, end=1280),
        dict(PART, start=False),
        dict(PART, end=7681),
        dict(PART, closed=0),
        dict(PART, start=0, end=81 * 1280),
        dict(PART, expected="off"),
    ],
)
def test_only_one_unlabelled_interval(data, part):
    with pytest.raises(Invalid):
        v.votes(*data, part)


def test_full_reader_schedule_required(data):
    reads, outcomes = data
    for bad in (
        dict(reversed(reads.items())),
        {k: reads[k] for k in BASE},
        dict(reads, nano=reads["nano"][:1]),
        dict(reads, turbo=list(reads["turbo"])),
        dict(reads, cohere=(reads["cohere"][0], None)),
    ):
        with pytest.raises(Invalid):
            v.votes(bad, outcomes, PART)


@pytest.mark.parametrize(
    "text", ["Nexa, apagá la luz para dormir", "Nexa, mejor apagá la luz"]
)
def test_even_a_possible_benign_word_costs_the_lexical_arm_a_vote(data, text):
    for name in BASE:
        _put(data, name, text)
    result = v.votes(*data, PART)
    assert result["majority"] == (None, None)
    assert all(result["unanimous"])
