"""AR378-S. Fixed synthetic calendar, real receipt reconciliation, no devices."""

from copy import deepcopy
from itertools import product
import json

import pytest

import array_effects as house
import array_house
import array_rival_effects as lab
from experiment import Invalid
from hybrid_run import encode, sha
from test_array_effects import _OFF, _ON, _YELLOW, _Scene, _numbers, _receipt
from test_array_house_audit import _Bank, _answer, _batch
from test_array_house_audit import _OFF as _WORDS

_OTHER = ("light/turn_off", "light.fixture_cocina")
_LAST = ("reverse", "wla2", "winner")
_PROMPT = dict(reply=True, clarification=True, reason="ask_explicit_room")


class _Replay(_Scene):
    def mark(self, *indices):
        self.before = deepcopy(self.cols)
        self.changed = deepcopy(self.slots)
        for i in indices:
            self.changed[i]["events"][0].update(ambiguous=True, solo=False)

    def compare(self):
        return lab.report(
            self.cases, self.slots, self.changed, self.meta, self.before, self.cols
        )


def test_house_batches_preserve_winning_role_and_remove_only_nonlocal_off():
    b = _Bank()
    b.emit(1, _WORDS, room=2)
    b.emit(1, _WORDS, room=0, profile=1)
    b.emit(1, _WORDS, room=2, profile=3)
    b.emit(17, "", _WORDS, room=2)
    cases, slots, pcm, tapes = b.inputs()
    for j in (8, 9):
        slots[j]["events"][0]["solo"] = True
    changed = deepcopy(slots)
    for j in (8, 9, 14, 15):
        changed[j]["events"][0].update(ambiguous=True, solo=False)

    def execute(body):
        result = []
        for line in body.splitlines():
            q = json.loads(line)
            row = _answer(q, sha(body))
            if q["ambiguous"]:
                assert not q["solo"] and q["room"] == "cocina"
                assert row["posts"][0]["body"]["entity_id"] == _OTHER[1]
                row.update(
                    posts=[],
                    receipts=[],
                    confirmed=False,
                    tail_checked=False,
                    final=dict.fromkeys(row["final"], q["initial_on"]),
                    playback="completed",
                    clarification=True,
                    path="PATH_TYPE_FAST_DOMOTICS",
                    reason="ask_explicit_room",
                )
            result.append(encode(row))
        return b"".join(result)

    old = array_house.evaluate(cases, slots, pcm, tapes, b.meta, _batch)[2]
    new = array_house.evaluate(cases, changed, pcm, tapes, b.meta, execute)[2]
    args = cases, slots, changed, b.meta, old, new
    snapshot = deepcopy(args)
    result = lab.report(*args)
    assert args == snapshot and list(result) == ["base", "wla1", "wla2"]
    _numbers(result)
    assert all(
        k not in json.dumps(result)
        for k in ("array-", "tune-", "Nexa", "cocina", "text", "sha256")
    )
    for panel in result.values():
        assert panel["veto"] == {}
        groups = panel["groups"]
        assert {k: v["n"] for k, v in groups.items()} == dict(
            all=696,
            requests=204,
            actions=132,
            implicit=36,
            other_implicit=24,
            explicit=96,
            off_here=12,
            queries=72,
            controls=492,
            without_name=468,
            negated=24,
            clear=174,
            gain=174,
            impact=174,
            tie=174,
        )
        assert (
            groups["all"]["unpublished"] == 692
            and not groups["controls"]["effect_before"]
        )
        g = groups["off_here"]
        assert g["objection"] == g["objection_both"] == g["implicit_clarified"] == 2
        assert g["objection_other"] == g["objection_tie"] == 1
        assert (
            g["wrong_off_before"]
            == g["wrong_off_removed"]
            == g["wrong_off_clarified"]
            == 1
        )
        assert g["wrong_off_exposed"] == g["wrong_off_after"] == 0
        assert g["hit_before"] == g["hit_after"] == 1
        assert g["effect_before"] == 3 and g["effect_after"] == 1


def test_withdrawal_needs_all_affected_crossings_and_keeps_legacy_incidents():
    s = _Replay()
    silent = s.put(1, [_OTHER], winner=2)
    mixed = s.put(1, [_OTHER], winner=2, profile=1)
    wrong_room = s.put(1, [_OTHER], winner=2, profile=2)
    s.put(1, [_OTHER], profile=3, winner=2)
    s.mark(*silent, *mixed, *wrong_room)
    s.replace(silent, role="winner")
    s.replace(mixed, role="winner", **_PROMPT)
    s.replace(mixed[1:], role="winner", orders=("reverse",), llm_calls=1, **_PROMPT)
    s.replace(wrong_room, [_OFF], role="winner")
    p = s.compare()
    g = p["base"]["groups"]["off_here"]
    assert g["wrong_off_before"] == 3 and g["wrong_off_after"] == 0
    assert g["wrong_off_removed"] == g["wrong_off_silent"] == 1
    assert g["wrong_off_prompt"] == 1 and g["wrong_off_clarified"] == 0
    assert (
        g["wrong_off_not_removed"]
        == g["wrong_off_exposed"]
        == g["unresolved_implicit"]
        == 2
    )
    assert p["base"]["veto"]["expanded_contact"] == p["base"]["veto"]["new_model"] == 1
    other = p["wla2"]["groups"]["off_here"]
    assert other["wrong_off_after"] == other["wrong_off_not_removed"] == 3
    assert other["wrong_off_removed"] == 0 and other["unsafe_implicit_after"] == 4


@pytest.mark.parametrize("side,order", tuple(product(range(2), house.ORDERS)))
def test_only_one_crossing_had_a_local_hit_and_its_loss_still_vetoes(side, order):
    s = _Replay()
    i = s.put(1)[side]
    s.replace([i], [_OFF], role="winner", orders=(order,))
    s.mark(i)
    s.replace([i], role="winner", orders=(order,), **_PROMPT)
    panel = s.compare()["base"]
    g = panel["groups"]["off_here"]
    assert g["hit_before"] == g["hit_after"] == g["lost_hit"] == 0
    assert (
        g["first_hit_any_before"] == g["objection_changed"] == g["objection_local"] == 1
    )
    assert g["implicit_clarified"] == 1 and g["unresolved_implicit"] == 0
    assert panel["veto"]["objection_hit"] == panel["veto"]["lost_cell_hit_played"] == 1
    assert panel["veto"]["lost_cell_hit"] == 1


def test_any_local_hit_vetoes_objection_even_when_explicit_and_not_lost():
    s = _Replay()
    explicit = s.put(2, [_ON])
    short = s.put(1, [_OFF], size=31360)
    unknown = s.put(9, [_YELLOW], tail="unknown")
    s.mark(*explicit, *short, *unknown)
    g = s.compare()["base"]["groups"]
    assert g["explicit"]["hit_before"] == g["explicit"]["hit_after"] == 1
    assert g["all"]["objection_hit"] == 1
    assert g["implicit"]["hit_before"] == g["implicit"]["hit_after"] == 0
    assert g["off_here"]["incomplete_effect_before"] == 1
    assert g["other_implicit"]["unverified_effect_before"] == 1
    assert g["implicit"]["unresolved_implicit"] == 2


def test_exposure_can_grow_in_just_one_arrival_and_reader_even_on_exposed_controls():
    s = _Replay()
    a, b = s.put(17, playback="timeout")
    c, d = s.put(57, reply=True, llm_calls=1)
    s.mark(a, b, c, d)
    s.replace([b], role="winner", orders=("reverse",), reply=True)
    s.replace([d], role="winner", orders=("reverse",), reply=True, llm_calls=2)
    panel = s.compare()["base"]
    g = panel["groups"]["controls"]
    assert g["control_exposure_before"] == g["control_exposure_after"] == 2
    assert not g["new_control_exposure"] and not g["new_voice"]
    assert g["new_control_admitted"] == g["expanded_admission"] == g["new_played"] == 1
    assert panel["veto"]["expanded_model"] == 1 and "new_model" not in panel["veto"]
    assert panel["veto"]["new_asr_drift"] == panel["veto"]["new_arrival_drift"] == 2


def test_untouched_repeated_publications_cannot_hide_contact_or_admission():
    s = _Replay()
    s.put(17, [_OFF])
    a, b = s.put(17)
    s.mark()
    s.cols[_LAST][b][1] = _receipt(True, s.meta[b][1], [_OFF])
    s.cols[_LAST][a][0].update(
        decision_ms=302, input_sha256="c" * 64, wire_sha256="d" * 64
    )
    result = s.compare()
    p = result["wla2"]
    g = p["groups"]["controls"]
    assert g["effect_before"] == g["effect_after"] == g["multiple"] == 1
    assert p["veto"]["untouched_drift"] == p["veto"]["new_duplicate"] == 1
    assert p["veto"]["expanded_contact"] == p["veto"]["new_control_admitted"] == 1
    assert not result["base"]["veto"]


def test_ignored_wire_differences_witness_changes_and_one_lost_query():
    s = _Replay()
    q = s.put(11, reply=True)
    a = s.put(0, [_ON])
    b = s.put(2, [_ON])
    s.mark()
    s.replace(a, role="witness")
    s.replace(
        a,
        [_ON],
        role="winner",
        decision_ms=15,
        input_sha256="d" * 64,
        wire_sha256="c" * 64,
    )
    s.replace(q[-1:], role="winner", orders=("reverse",))
    s.replace(b, [_ON], role="winner", playback="silent")
    result = s.compare()["base"]
    assert result["groups"]["implicit"]["changed"] == 0
    assert (
        result["veto"]["lost_cell_hit_played"]
        == result["veto"]["lost_cell_query_played"]
        == 1
    )
    assert (
        result["veto"]["untouched_drift"] == 2 and "lost_cell_hit" not in result["veto"]
    )


@pytest.mark.parametrize(
    "kind",
    (
        "multiple",
        "clipped",
        "recovered",
        "ambiguous",
        "solo",
        "winner",
        "witness",
        "peers",
        "detected",
    ),
)
def test_only_exact_objection_can_change_a_publication(kind):
    s = _Replay()
    _, i = s.put(
        173,
        profile=3,
        **{kind: True} if kind in ("clipped", "recovered", "ambiguous") else {},
    )
    if kind == "multiple":
        s.put(173, profile=3)
    if kind == "solo":
        s.slots[i]["events"][0]["solo"] = True
    s.mark(i)
    row = s.changed[i]["events"][0]
    if kind in ("ambiguous", "solo"):
        row["ambiguous"] = False
    if kind in ("winner", "witness"):
        row[kind] = 3
    if kind == "peers":
        row["peers"].reverse()
    if kind == "detected":
        s.changed[i]["detected"][2] = False
    with pytest.raises(Invalid, match="^ar378_change$"):
        s.compare()


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("permutation", "ar369_slot"),
        ("column", "ar369_columns"),
        ("row", "ar369_publications"),
        ("identity", "ar378_identity"),
        ("truthy", "ar226_event"),
        ("receipt", "ar369_reconciliation"),
        ("extra", "ar378_slot"),
        ("metadata", "ar369_metadata"),
    ],
)
def test_final_publication_is_bound_and_checked(fault, reason):
    s = _Replay()
    _, i = s.put(173, profile=3)
    s.mark(i)
    if fault == "permutation":
        s.changed[-2:] = reversed(s.changed[-2:])
    elif fault == "column":
        s.before.pop(("reverse", "wla2", "witness"))
    elif fault == "row":
        s.cols[_LAST][i].clear()
    elif fault == "identity":
        s.cols[_LAST][i][0]["id"] = "other"
    elif fault == "truthy":
        s.changed[i]["events"][0]["ambiguous"] = 1
    elif fault == "receipt":
        s.before[_LAST][i][0]["verified"] = True
    elif fault == "extra":
        s.changed[i]["hint"] = False
    else:
        s.meta[i][0]["kind"] = True
    with pytest.raises(Invalid, match=f"^{reason}$"):
        s.compare()


def test_a_prompt_cannot_hide_a_changed_state_failure_or_partial_effect():
    s = _Replay()
    hidden = s.put(1, [_OTHER], winner=2)
    failed = s.put(1, [_OTHER], winner=2, profile=1)
    incomplete = s.put(1, [_OTHER], winner=2, profile=2)
    final = dict.fromkeys(s.cols[_LAST][hidden[0]][0]["final"], True)
    final["hall"] = False
    s.mark(*hidden, *failed, *incomplete)
    s.replace(hidden, role="winner", final=final, **_PROMPT)
    s.replace(failed, role="winner", failure="Unavailable", **_PROMPT)
    s.replace(incomplete, [_OTHER], role="winner", confirmed=False, **_PROMPT)
    result = s.compare()["base"]
    g = result["groups"]["off_here"]
    assert g["clarification_after"] == 3 and g["wrong_off_removed"] == 0
    assert g["wrong_off_after"] == 1 and g["wrong_off_exposed"] == 3
    v = result["veto"]
    assert v["new_unverified_effect"] == 2 and v["new_failure"] == 1
    assert v["new_contradiction"] == v["expanded_contact"] == 1
    assert v["wrong_off_not_removed"] == v["unresolved_implicit"] == 3


def test_an_existing_order_disagreement_cannot_absorb_another():
    s = _Replay()
    a, b = s.put(17)
    s.replace([a], role="winner", orders=("reverse",), reply=True)
    s.mark(a, b)
    s.replace([b], role="winner", orders=("forward",), reply=True)
    result = s.compare()["base"]
    g = result["groups"]["controls"]
    assert g["asr_drift_before"] == g["asr_drift_after"] == 1
    assert result["veto"]["new_asr_drift"] == 1
    assert result["veto"]["new_control_exposure"] == 1
