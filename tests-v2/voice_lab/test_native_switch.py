"""Synthetic reader and FT58-I2 doubles. No audio, model, route or action."""

from copy import deepcopy
from unicodedata import normalize

import pytest

from experiment import Invalid
from native_switch import decisions
from test_transfer_router import _row
import transfer_proposals as typed
import transfer_router as router

OFF, ON = "light_off", "light_on"
A, B, P = "Nexa, apagá la luz", "Nexa apaga la luz.", "¡Nexa, apagá luz!"
EMPTY = dict(base=None, adapted=None, joint=None, peer=None, bridge=None)


def _record(text, intent=OFF, **changes):
    digest = router.key(text)
    return {digest: _row(digest) | dict(intent=intent) | changes}


def _ok(text):
    return dict(text=text, status="ok")


@pytest.mark.parametrize(
    "text, label",
    [
        (A, OFF),
        (normalize("NFD", A), OFF),
        (" NEXA  ,\t APAGA   LUZ  ! ", OFF),
        ("¡Nexa, por favor, apagá la luz!", OFF),
        ("Nexa, ¡apagá luz, porfa!", OFF),
        ("nexa prendé luz", ON),
        ("Nexa, prende la luz por favor.", ON),
        ("Nexa,encendé la luz.", ON),
        ("Nexa porfa enciende la luz!", ON),
    ],
)
def test_one_complete_surface_and_one_shared_receipt(text, label):
    receipts = _record(text, label)
    peer = _ok(text)
    before = deepcopy((receipts, peer))
    result = decisions(text, text, peer, receipts)
    assert tuple(result) == tuple(EMPTY)
    assert result == dict.fromkeys(EMPTY, label)
    assert (receipts, peer) == before


def test_surface_agreement_is_not_required_for_two_complete_named_votes():
    a, b, p = "Nexa prende la luz", "Nexa, encendé luz", "Nexa enciende la luz, porfa."
    receipts = _record(a, ON) | _record(b, ON) | _record(p, ON)
    assert decisions(a, b, _ok(p), receipts) == dict.fromkeys(EMPTY, ON)


def test_every_agreement_needs_the_typed_comparator(monkeypatch):
    bare = "prendé la luz"
    b, p = "Nexa, prende la luz.", "Nexa, encendé luz"
    receipts = _record(bare, ON, named=False) | _record(b, ON) | _record(p, ON)
    assert decisions(bare, b, _ok(p), receipts) == EMPTY | dict(
        adapted=ON, peer=ON, bridge=ON
    )
    monkeypatch.setattr(
        typed, "same", lambda left, right: left["named"] and right["named"]
    )
    assert decisions(bare, b, _ok(p), receipts) == EMPTY | dict(adapted=ON, peer=ON)
    monkeypatch.setattr(typed, "same", lambda left, right: False)
    assert decisions(b, b, _ok(p), receipts) == EMPTY | dict(base=ON, adapted=ON)


def test_opposite_votes_do_not_cross_corroborate():
    on = "Nexa, prendé la luz"
    receipts = _record(A) | _record(B) | _record(on, ON)
    assert decisions(on, B, _ok(A), receipts) == EMPTY | dict(
        base=ON, adapted=OFF, peer=OFF
    )
    assert decisions(A, on, _ok(B), receipts) == EMPTY | dict(base=OFF, adapted=ON)
    assert decisions(A, B, _ok(on), receipts) == EMPTY | dict(
        base=OFF, adapted=OFF, joint=OFF
    )


@pytest.mark.parametrize(
    "text",
    [
        "Nexá, apagá la luz",
        "Alexa, apagá la luz",
        "Nexa, Alexa, apagá la luz",
        "apagá la luz, Nexa",
        "Nexa, no apagá la luz",
        "Nexa, no, apagá la luz",
        "Nexa, si podés, apagá la luz",
        "Nexa, me podés apagar la luz",
        "Nexa, ¿apagá la luz?",
        "Nexa apagá la luz?",
        "Nexa ¿apagá la luz",
        "«Nexa, apagá la luz»",
        'Nexa, "apagá la luz"',
        "Nexa, dijo que apagá la luz",
        "Nexa: apagá la luz",
        "Nexa. Apagá la luz",
        "Nexa, apagá la luz; prendé la luz",
        "Nexa, apagá la luz y apagá el aire",
        "Nexa apagá la luz, mejor no",
        "Nexa apagá la luz. Cancelá.",
        "Nexa apagá la luz, Nexa",
        "Nexa apagá apagá la luz",
        "Nexa, por favor, apagá la luz, porfa",
        "Nexa, pagá la luz",
        "Nexa, apagá el escritorio",
        "Nexa, apagá la luz del escritorio",
        "Nexa, apagá las luces",
        "Nexa, apagá la luz amarilla",
        "Nexa, apagá la luz al 40%",
        "Nexa, apagá la",
        "Nexa,, apagá la luz",
        "Nexa apagá la luz...",
        "Nexa apagá la luz?!",
        "¡Nexa apagá la luz.",
        "¡Nexa, ¡apagá la luz!",
        "Nexa, apagá\nla luz",
    ],
)
def test_a_favorable_router_cannot_erase_an_objection(text):
    assert decisions(text, text, _ok(text), _record(text)) == EMPTY


@pytest.mark.parametrize(
    "change",
    [
        dict(named=False),
        dict(intent=ON),
        dict(room=None),
        dict(room="living"),
        dict(targeted=True),
        dict(targeted=True, explicit_room=True),
        dict(room_only=True, targeted=True, intent="room_off"),
        dict(percent=0),
        dict(color="other"),
        dict(other_slots=True),
        dict(
            path="PATH_TYPE_REJECTED",
            route="rejected",
            accepted=False,
            requires_veto=False,
            intent="blocked",
            proposal=False,
            abstain=True,
        ),
        dict(path="PATH_TYPE_FAST_HOUSEHOLD", route="household", intent="other"),
    ],
)
def test_well_formed_receipt_must_agree_with_surface_and_local_scope(change):
    assert decisions(A, A, _ok(A), _record(A, **change)) == EMPTY


@pytest.mark.parametrize(
    "base, wla2",
    [
        ("apagá la luz", B),
        ("APAGA LA LUZ!", normalize("NFD", A)),
        (" ¡Apagá la luz, porfa! ", "Nexa, apagá la luz porfa."),
    ],
)
def test_bridge_credits_only_a_missing_vocative(base, wla2):
    receipts = _record(base, named=False) | _record(wla2) | _record(P)
    assert decisions(base, wla2, _ok(P), receipts) == EMPTY | dict(
        adapted=OFF, peer=OFF, bridge=OFF
    )


@pytest.mark.parametrize(
    "base",
    [
        "",
        "apagá luz",
        "porfa, apagá la luz",
        "no apagá la luz",
        "apagá la luz?",
        "“apagá la luz”",
        "apagá la luz del living",
        "apagá la luz, cancelá",
        "Alexa, apagá la luz",
        "apagá la luz, Nexa",
    ],
)
def test_bridge_does_not_supply_missing_or_different_body_or_ignore_signs(base):
    receipts = _record(A) | _record(P)
    if base:
        receipts.update(_record(base, named=False))
    assert decisions(base, A, _ok(P), receipts) == EMPTY | dict(adapted=OFF, peer=OFF)


def test_bridge_denies_a_synonym_even_with_the_same_intent():
    a, b = "prendé la luz", "Nexa, encendé la luz"
    receipts = _record(a, ON, named=False) | _record(b, ON)
    assert decisions(a, b, _ok(b), receipts) == EMPTY | dict(adapted=ON, peer=ON)


@pytest.mark.parametrize(
    "change",
    [dict(named=True), dict(intent=ON), dict(room="hall"), dict(targeted=True)],
)
def test_bridge_never_repairs_a_conflicting_base_receipt(change):
    bare = "apagá la luz"
    receipts = _record(bare, **(dict(named=False) | change)) | _record(A)
    assert decisions(bare, A, _ok(A), receipts) == EMPTY | dict(adapted=OFF, peer=OFF)


def test_only_the_first_reader_can_omit_the_name_and_only_with_peer():
    bare = "apagá la luz"
    receipts = _record(bare, named=False) | _record(A)
    assert decisions(bare, A, None, receipts) == EMPTY | dict(adapted=OFF)
    assert decisions(A, bare, _ok(A), receipts) == EMPTY | dict(base=OFF)
    assert decisions(A, A, _ok(bare), receipts) == EMPTY | dict(
        base=OFF, adapted=OFF, joint=OFF
    )
    assert decisions("", "", None, {}) == EMPTY


@pytest.mark.parametrize(
    "peer",
    [
        None,
        dict(text="", status="empty"),
        dict(text=P, status="truncated"),
        dict(text=A, status="truncated"),
    ],
)
def test_incomplete_peer_never_borrows_a_receipt_or_requires_one(peer):
    assert decisions(A, A, peer, _record(A)) == EMPTY | dict(
        base=OFF, adapted=OFF, joint=OFF
    )


@pytest.mark.parametrize("missing", [A, B, P])
def test_all_complete_nonempty_readings_need_their_exact_receipt(missing):
    receipts = _record(A) | _record(B) | _record(P)
    del receipts[router.key(missing)]
    with pytest.raises(Invalid, match="^wt277_receipt$"):
        decisions(A, B, _ok(P), receipts)


def test_a_digest_without_a_complete_receipt_is_invalid():
    receipts = _record(A)
    del receipts[router.key(A)]["requires_veto"]
    with pytest.raises(Invalid):
        decisions(A, "", None, receipts)


def test_no_short_circuit_on_bad_surface_or_missing_partner():
    with pytest.raises(Invalid, match="^wt277_receipt$"):
        decisions("¿Nexa?", "", None, {})
    with pytest.raises(Invalid, match="^wt277_receipt$"):
        decisions("", "", _ok(A + " "), _record(A))


@pytest.mark.parametrize(
    "change",
    [
        dict(key=router.key(B)),
        dict(named=1),
        dict(accepted=1),
        dict(proposal=1),
        dict(requires_veto=False),
        dict(requires_veto=1),
        dict(targeted=0),
        dict(explicit_room=0),
        dict(other_slots=0),
        dict(room_only=0),
        dict(percent=False),
        dict(room=[]),
        dict(unexpected="synthetic-canary"),
    ],
)
def test_invalid_wire_is_not_a_vote(change):
    with pytest.raises(Invalid) as error:
        decisions(A, A, _ok(A), _record(A, **change))
    assert "synthetic-canary" not in str(error.value)


@pytest.mark.parametrize(
    "peer",
    [
        {},
        False,
        [],
        A,
        _ok(""),
        _ok("x\x00"),
        _ok("x" * 4097),
        _ok("á" * 2049),
        dict(text="\x00", status="truncated"),
        dict(text="á" * 2049, status="truncated"),
        dict(text=" ", status="ok"),
        dict(text=A, status="empty"),
        dict(text=A, status="other"),
        dict(text=1, status="truncated"),
        _ok(A) | dict(tokens=3),
    ],
)
def test_peer_projection_requires_consistent_types_and_status(peer):
    with pytest.raises(Invalid, match="^wt277_peer$"):
        decisions("", "", peer, {})


@pytest.mark.parametrize("bad", [None, False, 0, b"", "\x00", "x" * 4097])
def test_validate_exact_inputs_even_on_empty_pairs(bad):
    with pytest.raises(Invalid):
        decisions(bad, "", None, {})
    with pytest.raises(Invalid):
        decisions("", bad, None, {})
    with pytest.raises(Invalid):
        decisions("", "", None, bad)


@pytest.mark.parametrize(
    "field, value, reason",
    [
        ("object", "fan", "ft58i_flags"),
        ("accepted", False, "ft58i_class"),
        ("proposal", False, "ft58i_class"),
        ("requires_veto", False, "ft58i_flags"),
        ("route", "home_state", "ft58i_class"),
        ("explicit_room", True, "ft58i_flags"),
        ("room_only", True, "ft58i_class"),
        ("color", "synthetic-canary", "ft58i_fields"),
        ("intent", "synthetic-canary", "ft58i_class"),
    ],
)
def test_single_field_contradictions_are_stopped_by_ft58_before_voting(
    field, value, reason
):
    # Keep the same path even for home_state. It cannot carry light_off.
    # Explicit rooms also require targeted, and room_only requires a room intent.
    receipts = _record(A)
    assert decisions(A, "", None, receipts)["base"] == OFF
    receipts[router.key(A)][field] = value
    with pytest.raises(Invalid) as error:
        decisions(A, "", None, receipts)
    assert error.value.args == (reason,)


def test_balancing_abstention_does_not_make_domotics_without_a_proposal_legal():
    # One reading/proposal/abstention is required before the command check.
    with pytest.raises(Invalid, match="^ft58i_flags$"):
        decisions(A, "", None, _record(A, proposal=False, abstain=True))


@pytest.mark.parametrize(
    "fault", ["unserializable", "cycle", "unhashable", "nonfinite"]
)
def test_bad_known_field_discards_serializer_details(fault):
    receipts = _record(A)
    row = receipts[router.key(A)]
    row["object"] = {
        "unserializable": {"synthetic-canary"},
        "cycle": ["synthetic-canary", row],
        "unhashable": ["synthetic-canary"],
        "nonfinite": float("nan"),
    }[fault]
    with pytest.raises(Invalid, match="^wt277_receipt$") as error:
        decisions(A, "", None, receipts)
    assert error.value.__cause__ is error.value.__context__ is None


@pytest.mark.parametrize("text", ["", " ", "\t \n"])
def test_empty_peer_has_an_exact_upstream_receipt_but_no_vote(text):
    peer = dict(text=text, status="empty")
    column = {"0" * 64: dict(peer, tokens=1)}
    assert router._texts({"q17": (column, column)}) == {router.key(text): text}
    expected = EMPTY | dict(base=OFF, adapted=OFF, joint=OFF)
    assert decisions(A, A, peer, _record(A) | _record(text)) == expected
    # The caller checks the inventory. This projection skips the empty
    # peer, whereas a CT2 whitespace string still binds its exact bytes.
    assert decisions(A, A, peer, _record(A)) == expected
    assert decisions(text, text, None, _record(text)) == EMPTY
    if text:
        with pytest.raises(Invalid, match="^wt277_receipt$"):
            decisions(text, "", None, {})


@pytest.mark.parametrize("text", ["", " \t", A])
def test_token_limit_precedes_empty_status_and_no_truncation_can_bridge(text):
    peer = dict(text=text, status="truncated")
    column = {"0" * 64: dict(peer, tokens=64)}
    assert router._texts({"q17": (column, column)}) == {}
    bare = "apagá la luz"
    receipts = _record(bare, named=False) | _record(A)
    assert decisions(bare, A, peer, receipts) == EMPTY | dict(adapted=OFF)
    assert decisions(bare, A, _ok(A), receipts)["bridge"] == OFF
