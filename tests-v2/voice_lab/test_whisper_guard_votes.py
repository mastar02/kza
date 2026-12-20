"""WLA7-V. One synthetic first-pause column, with no expected user request."""

from copy import deepcopy
from itertools import product

import pytest

from experiment import Invalid
from hybrid_run import encode
from test_delivery_causal_votes import STATE, UNKNOWN
from test_transfer_router import _row
import transfer_router as router
import whisper_guard_votes as w

NAMES = ("base", "wla1", "wla2", "turbo", "nano", "q17")
OTHERS = ("base", "wla2", "turbo", "nano", "q17")
GUARDS = ("guard_one", "guard_both", "guard_abstain")
ARMS = ("wla1", *(f"wla1+{name}" for name in OTHERS), *GUARDS)


def _put(data, name, text, **changes):
    obs, outcomes = data
    obs[name] = text, True
    key = router.key(text)
    row = _row(key) | changes
    assert router._receipt(encode(row), key) == row
    assert outcomes.setdefault(key, row) == row
    return outcomes[key]


@pytest.fixture
def data():
    data = {}, {}
    texts = (
        "Nexa, apagá la luz.",
        "Nexa… apagame la luz",
        "NEXA! Apaga la luz.",
        "Ne\u0301xa, ¡apagá la luz!",
        "Nexa, apaga la luz",
        "Nexa, apagá la luz, por favor.",
    )
    for name, text in zip(NAMES, texts, strict=True):
        _put(data, name, text)
    return data


def _guards(data):
    result = w.votes(*data)
    return tuple(result[arm] is not None for arm in GUARDS)


def test_one_blind_column_never_rewrites_or_uses_other_positions(data, capsys):
    obs, outcomes = data
    outcomes[router.key("Nexa, no")] = {"unrelated": True}
    before = deepcopy(data)
    result = w.votes(*data)
    assert w.NAMES == NAMES and tuple(result) == w.ARMS == ARMS
    assert all(row is outcomes[router.key(obs["wla1"][0])] for row in result.values())
    assert data == before
    assert capsys.readouterr() == ("", "")


def test_names_never_borrowed_even_with_full_typed_agreement():
    for flags in product((False, True), repeat=6):
        named = dict(zip(NAMES, flags, strict=True))
        data = {}, {}
        for name in NAMES:
            prefix = "Nexa, " if named[name] else ""
            _put(data, name, prefix + "apagá la luz", named=named[name])
        got = {arm: row is not None for arm, row in w.votes(*data).items()}
        one = named["wla1"] and (named["nano"] or named["q17"])
        assert got == {
            "wla1": named["wla1"],
            **{f"wla1+{n}": named["wla1"] and named[n] for n in OTHERS},
            "guard_one": one,
            "guard_both": one and named["nano"] and named["q17"],
            "guard_abstain": one,
        }


def test_all_arms_retain_the_strictest_voting_query_unmodified():
    weak = dict(STATE, route="slow_llm", path="PATH_TYPE_SLOW_LLM", requires_veto=False)
    for flags in product((False, True), repeat=6):
        data = {}, {}
        rows = {}
        for i, (name, veto) in enumerate(zip(NAMES, flags, strict=True)):
            text = "Nexa, ¿cómo está la luz?" + " " * i
            rows[name] = _put(data, name, text, **(STATE if veto else weak))
        for arm, row in w.votes(*data).items():
            participants = ("wla1", *OTHERS) if arm in GUARDS else arm.split("+")
            strict = max(participants, key=lambda n: rows[n]["requires_veto"])
            assert row is rows[strict]


@pytest.mark.parametrize("text", ["", "  ", "eh", "mmm", "Nexa", "ruido"])
def test_silence_is_only_an_abstention_and_never_a_quorum(data, text):
    for name in ("nano", "q17"):
        _put(data, name, text, named=text == "Nexa", **UNKNOWN)
        assert w.votes(*data)[f"wla1+{name}"] is None
        assert _guards(data) == (False, False, name == "nano")


def test_rejected_silence_and_rejected_content_are_distinct(data):
    rejected = dict(
        UNKNOWN,
        accepted=False,
        route="rejected",
        path="PATH_TYPE_REJECTED",
        intent="blocked",
    )
    _put(data, "base", "", named=False, **rejected)
    assert _guards(data) == (False, False, True)
    _put(data, "base", "Nexa, cancelá.", **rejected)
    assert not any(_guards(data))
    _put(data, "wla1", "Nexa, cancelá.", **rejected)
    assert not any(w.votes(*data).values())


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("text", ["", "Nexa, apagá la luz."])
def test_truncated_is_uncertain_even_if_an_identical_text_was_projected(
    data, name, text
):
    data[0][name] = text, False
    result = w.votes(*data)
    assert all(result[arm] is None for arm in GUARDS)
    for arm in ARMS[:6]:
        assert (result[arm] is None) == (name in arm.split("+"))


@pytest.mark.parametrize(
    "text",
    (
        "Nexa, no apagá la luz",
        "Nexa, apagá la luz, mejor no.",
        "Nexa, apagá la luz. Cancelalo.",
        "Nexa, apagá la luz, anulá eso.",
        "Nexa, apagá la luz. Nexia, prendé la luz",
        "Nexa, apagá la luz. Nexus",
        "Nexa, apagá la luz, Mexa",
        "Nexa, repite «apagá la luz»",
        "Nexa, apagá la luz y cerrá la puerta",
        "Nexa, apagá la luz. Apagá la lámpara",
        "Nexa, prendé la luz",
        "Nexa, prendele la luz",
        "Nexa, pagame la luz",
        "Nexa, apagá la luz. Abrí la puerta.",
        "Nexa, apagá la luz, en el living",
        "Nexa, apagá la luz. Nexa",
        "Nexa, apagá la luz…",
        "Nexa, apagá la luz del",
        "Nexa, apagá la luz cuando",
        "Nexa, apagá la luz,",
        "Nexa, n\u200bo apagá la luz",
    ),
)
def test_even_one_accepted_matching_projection_cannot_hide_a_marker(data, text):
    _put(data, "base", text)
    result = w.votes(*data)
    assert all(result[arm] is not None for arm in ARMS[:6])
    assert all(result[arm] is None for arm in GUARDS)


@pytest.mark.parametrize(
    "text", ["Nexia, apagá la luz", "Nexus, apagá la luz", "nunca", "eh luz"]
)
def test_an_unresolved_read_is_not_silence(data, text):
    _put(data, "turbo", text, named=False, **UNKNOWN)
    assert not any(_guards(data))


@pytest.mark.parametrize(
    "change",
    [
        dict(room="living"),
        dict(targeted=True, explicit_room=True),
        dict(intent="room_off", targeted=True, room_only=True),
        dict(intent="light_on"),
        dict(intent="yellow", color="yellow"),
        dict(other_slots=True),
        dict(intent="compound", route="compound", path="PATH_TYPE_COMPOUND"),
        STATE,
    ],
)
@pytest.mark.parametrize("named", [True, False])
def test_clash_cannot_be_repaired_by_the_other_five(data, named, change):
    text = ("Nexa, " if named else "") + "apagá la luz!"
    _put(data, "q17", text, named=named, **change)
    result = w.votes(*data)
    assert result["wla1+nano"] and result["wla1+q17"] is None
    assert not any(_guards(data))


def test_percent_and_opaque_fixture_are_never_spliced(data):
    for name in NAMES:
        _put(data, name, "Nexa, poné la luz al 40%", intent="brightness", percent=40)
    assert all(_guards(data))
    _put(data, "nano", "Nexa, poné la luz al 41%", intent="brightness", percent=41)
    assert not any(_guards(data))
    for name in NAMES:
        _put(data, name, "Nexa, apagá la luz de pie", targeted=True)
    assert all(_guards(data))
    _put(data, "nano", "Nexa, apagá la luz de mesa", targeted=True)
    assert w.votes(*data)["wla1+nano"]
    assert not any(_guards(data))


@pytest.mark.parametrize(
    "bad",
    [None, ["", True], ("",), ("", 1), (1, True), ("\0", False), ("á" * 2049, True)],
)
def test_reject_inexact_observations_even_after_missing_anchor(data, bad):
    data[0]["wla1"] = "", False
    data[0]["q17"] = bad
    with pytest.raises(Invalid):
        w.votes(*data)


def test_require_one_closed_schedule_and_only_the_supplied_text_keys(data):
    obs, outcomes = data
    for damaged in (
        dict(reversed(obs.items())),
        dict(obs, label="off"),
        {k: v for k, v in obs.items() if k != "wla1"},
    ):
        with pytest.raises(Invalid):
            w.votes(damaged, outcomes)
    with pytest.raises(Invalid):
        w.votes(obs, None)
    obs["base"] = "", True
    with pytest.raises(Invalid):
        w.votes(*data)


@pytest.mark.parametrize(
    "bad",
    [
        dict(key="a" * 64),
        dict(accepted=1),
        dict(named=False),
        dict(requires_veto=False),
        dict(intent="blocked"),
        dict(percent=True),
        dict(room=[]),
        dict(label=True),
    ],
)
def test_reject_malformed_receipt_instead_of_silently_abstaining(data, bad):
    obs, outcomes = data
    outcomes[router.key(obs["base"][0])].update(bad)
    with pytest.raises(Invalid):
        w.votes(*data)
