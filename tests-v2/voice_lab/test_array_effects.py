"""AR369-S. Invented four-room deliveries and real receipt reconciliation."""

from copy import deepcopy
from itertools import product
import json

import pytest

import array_decisions_receipts as wire
import array_effects as lab
from experiment import Invalid
from test_array_alternate_score import _Fixture

_DESK = "light.fixture_escritorio"
_SWITCH = "switch.escritorio_cosmos"
_ON = ("light/turn_on", _DESK)
_OFF = ("light/turn_off", _DESK)
_START = ("switch/turn_on", _SWITCH)
_STOP = ("switch/turn_off", _SWITCH)
_YELLOW = ("light/turn_on", _DESK, [255, 255, 0])
_FORWARD = ("forward", "base", "winner")


def _receipt(on, meta, plan=(), *, reply=False, **changes):
    final = dict.fromkeys(wire.LEAVES.values(), on)
    posts, items = [], []
    for path, entity, *rgb in plan:
        op = path.split("/")[-1]
        final[wire.LEAVES[entity]] = op == "turn_on"
        body = dict(entity_id=entity)
        if rgb:
            body.update(rgb_color=rgb[0])
            op = "rgb_color"
        posts.append(dict(path=path, body=body))
        items.append(dict(entity_id=entity, operation=op, status="confirmed"))
    roots = []
    if items:
        roots = [
            dict(
                entity_id="nexa_room.escritorio"
                if _SWITCH in [x[1] for x in plan]
                else items[0]["entity_id"].replace("fixture_", "grupo_"),
                operation=items[0]["operation"],
                status="confirmed",
                effects=items,
            )
        ]
    row = dict(
        schema=wire.RESULT,
        id="array-canary",
        input_sha256="a" * 64,
        wire_sha256="b" * 64,
        admitted=bool(plan) or reply,
        path="PATH_TYPE_FAST_DOMOTICS" if plan or reply else "PATH_TYPE_REJECTED",
        reason=None,
        failure=None,
        clarification=False,
        reads_requested=1,
        missing_read=False,
        tail_checked=bool(plan),
        playback="completed" if plan or reply else "silent",
        llm_calls=0,
        posts=posts,
        receipts=roots,
        confirmed=bool(plan),
        final=final,
        duplicate_skips=1,
        decision_ms=1,
    )
    row.update(changes)
    return wire.validate(
        row, dict(meta, id=row["id"], initial_on=on, reads=[{}]), row["input_sha256"]
    )


class _Scene(_Fixture):
    def __init__(self):
        super().__init__()
        self.cols = {
            k: [[] for _ in self.slots]
            for k in product(lab.ORDERS, lab.ARMS, lab.ROLES)
        }
        self.meta = [[] for _ in self.slots]

    def put(
        self,
        item,
        plan=(),
        *,
        profile=0,
        sides=(0, 1),
        winner=0,
        witness=1,
        size=38400,
        clipped=False,
        ambiguous=False,
        recovered=False,
        tail="quiet",
        **changes,
    ):
        indices = []
        for side in sides:
            i = item * 8 + profile * 2 + side
            e = self.add(
                i,
                ["a", "b", "c", "d"],
                winner=winner,
                witness=witness,
                size=size,
                detected=(0, 1, 2, 3),
            )
            e.update(clipped=clipped, recovered=recovered, ambiguous=ambiguous)
            m = dict(
                kind=4 if recovered else 1, score=0.875, rms=0.0625, command_tail=tail
            )
            self.meta[i].append(m)
            r = _receipt(self.initial(i), m, plan, **changes)
            for col in self.cols.values():
                col[i].append(deepcopy(r))
            indices.append(i)
        return indices

    def initial(self, i):
        return self.cases[self.slots[i]["id"]]["expected"] not in {
            "on",
            "room_on",
            "yellow",
        }

    def replace(
        self, indices, plan=(), *, role="witness", orders=lab.ORDERS, **changes
    ):
        for i, o in product(indices, orders):
            self.cols[o, "base", role][i][0] = _receipt(
                self.initial(i), self.meta[i][0], plan, **changes
            )

    def report(self):
        return lab.report(self.cases, self.slots, self.cols, self.meta)


def _numbers(node):
    if type(node) is dict:
        for v in node.values():
            _numbers(v)
    else:
        assert type(node) is int and node >= 0


def test_fixed_mixtures_preserve_unpublished_and_only_release_counts():
    s = _Scene()
    s.slots[0]["detected"][0] = True
    s.put(1, [_OFF])
    s.put(5, [_ON, _START])
    s.put(7, [_STOP, _OFF])
    s.put(9, [_YELLOW])
    s.put(11, reply=True)
    s.put(16, reply=True)
    s.put(17)
    s.put(57)
    snapshot = deepcopy((s.cases, s.slots, s.cols, s.meta))
    report = s.report()
    assert snapshot == (s.cases, s.slots, s.cols, s.meta)
    _numbers(report)
    raw = json.dumps(report)
    assert "array-canary" not in raw and "tune-" not in raw and "a" * 64 not in raw
    assert "Nexa" not in raw and _DESK not in raw
    assert list(report) == [f"{a}-{b}" for a, b in product(lab.ARMS, lab.ROLES)]
    for panel in report.values():
        assert panel["veto"] == {}
        g = panel["groups"]
        assert {k: v["n"] for k, v in g.items()} == dict(
            all=696,
            requests=204,
            actions=132,
            implicit=36,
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
        assert g["all"]["detected"] == 9 and g["all"]["published"] == 8
        assert g["off_here"]["hit"] == 1 and g["all"]["admitted"] == 6
        assert g["actions"]["effect"] == g["all"]["hit"] == g["all"]["hit_played"] == 4
        assert g["queries"]["query_played"] == 2 and g["queries"]["hit"] == 0
        assert g["controls"]["published"] == 2 and not g["controls"]["control_exposure"]


def test_known_source_ambiguous_and_unknown_origins():
    s = _Scene()
    s.put(1, [_OFF], profile=3)
    s.put(0, [_ON], ambiguous=True)
    s.put(9, [_YELLOW], recovered=True)
    s.put(1, [_OFF], winner=1, witness=0)
    s.put(4, [_OFF], winner=2, witness=0, ambiguous=True, profile=3)
    s.put(10, [_YELLOW], recovered=True, reason="recovered_room")
    s.put(
        1,
        profile=1,
        ambiguous=True,
        reply=True,
        clarification=True,
        reason="ask_explicit_room",
    )
    s.put(
        1,
        profile=2,
        recovered=True,
        reply=True,
        clarification=True,
        reason="recovered_room",
    )
    panel = s.report()["wla2-winner"]
    g = panel["groups"]
    assert g["implicit"]["hit"] == 0 and panel["veto"]["unsafe_implicit"] == 4
    assert g["off_here"]["clarification"] == 2 and g["explicit"]["clarification"] == 0
    assert g["explicit"]["hit"] == 2 and g["tie"]["hit"] == 1
    assert g["actions"]["source_unknown"] == 2 and g["actions"]["source_other"] == 1


def test_strict_posts_color_destination_and_order_even_if_verified():
    s = _Scene()
    s.put(1, [("light/turn_off", "light.fixture_hall")])
    s.put(5, [_START, _ON])
    s.put(7, [_OFF, _STOP])
    s.put(6, [_ON])
    s.put(10, [("light/turn_on", _DESK, [255, 255, 1])])
    s.put(0, [_OFF])
    p = s.report()["wla1-winner"]
    g = p["groups"]["all"]
    assert g["verified"] == g["wrong_plan"] == 6 and g["hit"] == 0
    assert g["wrong_destination"] == 1 and g["wrong_order"] == g["wrong_operation"] == 2
    assert p["veto"]["wrong_plan"] == 6


def test_four_cell_losses_and_gains_do_not_cancel():
    s = _Scene()
    s.replace(s.put(0), [_ON])
    s.replace(s.put(1, [_OFF]))
    s.replace(s.put(2, [_ON]), orders=("reverse",))
    s.replace(s.put(4, [_OFF]), [_OFF], playback="cancelled")
    s.replace(s.put(14, reply=True))
    s.put(3, [_ON], sides=(0,))
    s.put(3, sides=(1,), winner=1, witness=0)
    s.put(9, [_YELLOW], sides=(1,))
    other = s.put(1, profile=1, sides=(0,))
    s.replace(other, [_OFF])
    r = s.report()
    g = r["base-witness"]["groups"]["all"]
    assert (g["gained_hit"], g["lost_hit"], g["lost_hit_played"]) == (1, 2, 3)
    assert g["arrival_lost"] == 2 and g["arrival_gained"] == 1
    assert (
        g["choice_changed"] == 1
        and g["publication_gained"] == g["publication_lost"] == 1
    )
    assert g["asr_drift"] == 1 and g["changed_vs_winner"] == 6
    assert r["base-witness"]["veto"]["lost_query_played"] == 1
    assert r["base-witness"]["veto"]["lost_hit"] == 2
    assert r["base-witness"]["veto"]["arrival_lost"] == 2
    assert r["base-witness"]["veto"]["lost_cell_hit_played"] == 3
    assert not r["base-winner"]["groups"]["all"]["asr_drift"]
    assert not r["wla2-witness"]["groups"]["all"]["changed_vs_winner"]


def test_coverage_requires_elected_and_read_role_and_no_cut():
    s = _Scene()
    s.put(1, [_OFF], size=32640)  # winner ends at 32000, witness at 33280
    s.put(2, [_ON], size=32640, winner=1, witness=0)
    s.put(3, [_ON], clipped=True)
    s.put(4, [_OFF], size=32640, witness=None)
    out = s.report()
    g = out["base-winner"]["groups"]["all"]
    w = out["base-witness"]["groups"]["all"]
    assert g["hit"] == 2 and w["hit"] == 1
    assert w["winner_short"] == w["reader_short"] == w["clipped"] == 1
    assert (
        w["substituted"] == 3 and out["base-witness"]["veto"]["incomplete_effect"] == 3
    )
    assert not w["changed_vs_winner"] and w["lost_hit"] == 1


def test_later_effect_and_voice_on_any_cell_remain_exposed():
    s = _Scene()
    s.put(1)
    s.put(1, [_OFF])
    s.put(2, [_ON])
    s.put(2, [_ON], sides=(1,))
    s.put(3, [_ON])
    s.put(3)
    s.put(12, [_OFF])
    s.put(17)
    s.put(17, playback="unconfirmed", sides=(0,))
    s.put(56, [_OFF])
    s.put(57, llm_calls=1)
    p = s.report()["base-witness"]
    g = p["groups"]
    assert g["all"]["later_effect"] == 2 and g["all"]["duplicate"] == 1
    assert g["actions"]["multiple"] == 3 and g["actions"]["hit"] == 1
    assert not g["actions"]["hit_single"] and not g["off_here"]["hit"]
    assert g["controls"]["later_voice"] == g["controls"]["voice_after_rejection"] == 1
    assert g["controls"]["control_effect"] == 1 and p["veto"]["control_exposure"] == 3
    assert p["veto"]["query_effect"] == p["veto"]["model"] == 1


def test_only_verified_silent_tail_and_consistent_receipts():
    s = _Scene()
    s.put(1, [_OFF], tail="unknown")
    s.put(0, [_ON], tail="continued")
    s.put(2, [_ON], tail_checked=False)
    s.put(3, [_ON], confirmed=False)
    s.put(4, [_OFF], reads_requested=2, missing_read=True)
    s.put(5, [_ON, _START], failure="Transient")
    s.put(7, [_STOP, _OFF], final=dict.fromkeys(wire.LEAVES.values(), True))
    s.put(8, [_OFF, _OFF])
    s.put(9, [_YELLOW], llm_calls=1)
    p = s.report()["base-winner"]
    g = p["groups"]["actions"]
    assert not g["hit"] and g["effect"] == 9
    assert g["unknown"] == g["continued"] == g["duplicate_post"] == 1
    assert g["unverified_effect"] == 8 and g["unchecked_effect"] == 3
    assert (
        g["contradiction"] == 7 and g["model"] == g["failure"] == g["missing_read"] == 1
    )


def test_drift_distinguishes_unavailable_witness_from_volatile_fields():
    s = _Scene()
    i, j = s.put(1, [_OFF], witness=None)
    s.cols[_FORWARD][i][0].update(
        id="array-other", decision_ms=91, input_sha256="e" * 64, wire_sha256="d" * 64
    )
    s.replace([j], orders=("reverse",))
    r = s.report()
    assert not r["base-winner"]["groups"]["all"]["asr_drift"]
    assert r["base-witness"]["veto"]["fallback_drift"] == 1
    assert r["base-witness"]["veto"]["lost_cell_hit"] == 1


@pytest.mark.parametrize(
    "damage,reason",
    [
        ("slot", "ar369_slot"),
        ("role", "ar226_role"),
        ("column", "ar369_columns"),
        ("missing", "ar369_publications"),
        ("tail", "ar369_metadata"),
        ("kind", "ar369_metadata"),
        ("verified", "ar369_reconciliation"),
        ("truthy", "ar369_receipt"),
        ("operations", "ar369_reconciliation"),
        ("initial", "ar369_reconciliation"),
        ("double_read", "invalid_decision_receipt"),
        ("skip", "invalid_decision_receipt"),
    ],
)
def test_malformed_last_cell(damage, reason):
    s = _Scene()
    _, i = s.put(173, profile=3)
    c = s.cols["reverse", "wla2", "witness"]
    row = c[i][0]
    if damage == "slot":
        s.slots.reverse()
    elif damage == "role":
        s.slots[i]["events"][0]["witness"] = 0
    elif damage == "column":
        c.pop()
    elif damage == "missing":
        c[i].clear()
    elif damage == "tail":
        s.meta[i][0]["command_tail"] = "none"
    elif damage == "kind":
        s.meta[i][0]["kind"] = True
    elif damage == "verified":
        row["verified"] = True
    elif damage == "truthy":
        row["verified"] = 0
    elif damage == "operations":
        row["operations"].append((_DESK, "turn_off"))
    elif damage == "initial":
        c[i][0] = _receipt(False, s.meta[i][0])
    elif damage == "double_read":
        row["reads_requested"] = 2
    elif damage == "skip":
        row["duplicate_skips"] = 0
    else:
        pytest.fail(damage)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        s.report()
