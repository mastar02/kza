"""AR372-V. Independent wire scripts on the complete synthetic tune grid.

No captured data, simulator, model or socket. The double sees only the
JSONL sent by array_house, never a case label or an arbitration reference.
"""

from copy import deepcopy
from itertools import product
import json

import pytest

import array_effects as effects
import array_house as house
from experiment import Invalid
from hybrid_run import encode, sha
from test_array_alternate_score import _Fixture


_ORDERS = ("forward", "reverse")
_ARMS = ("base", "wla1", "wla2")
_ROLES = ("winner", "witness")
_ROOMS = ("escritorio", "living", "cocina", "hall")
_ON = "Nexa, prendé la luz"
_OFF = "Nexa, apagá la luz"
_DESK = "Nexa, prendé el escritorio"
_STOP = "Nexa, apagá el escritorio"
_YELLOW = "Nexa, poné la luz amarilla"
_QUERY = "Nexa, ¿qué hora es?"
_RAW = set(
    "schema id room kind solo ambiguous score rms samples shadow leading_speech_cut command_tail initial_on reads".split()
)
_LAMP = "light.fixture_escritorio"
_COSMOS = "switch.escritorio_cosmos"


def _answer(q, digest):
    assert q.keys() == _RAW and q["schema"] == "nexa-array-brain-v1"
    assert q["room"] in _ROOMS and q["shadow"] == "" and len(q["reads"]) == 1
    (read,) = q["reads"]
    assert read.keys() == {"text", "avg_logprob", "no_speech_prob", "compression_ratio"}
    word = read["text"]
    row = dict(
        schema="nexa-array-brain-result-v1",
        id=q["id"],
        input_sha256=digest,
        wire_sha256=sha(q["id"].encode()),
        admitted=False,
        path="PATH_TYPE_REJECTED",
        reason=None,
        failure=None,
        clarification=False,
        reads_requested=1,
        missing_read=False,
        tail_checked=False,
        playback="silent",
        llm_calls=0,
        posts=[],
        receipts=[],
        confirmed=False,
        final=dict.fromkeys((*_ROOMS, "cosmos"), q["initial_on"]),
        duplicate_skips=1,
        decision_ms=25,
    )
    if not word:
        return row
    row.update(admitted=True, path="PATH_TYPE_FAST_DOMOTICS", playback="completed")
    if word in (
        _QUERY,
        "timeout",
        "llm",
        "fail",
        "admitted",
        "voice",
        "missing",
    ):
        row.update(path="PATH_TYPE_FAST_TIME")
        if word == "fail":
            row.update(failure="Unavailable", admitted=False, playback="silent")
        if word == "missing":
            row.update(reads_requested=2, missing_read=True)
        if word == "llm":
            row.update(path="PATH_TYPE_SLOW_LLM", llm_calls=1)
        if word == "voice":
            row.update(path="PATH_TYPE_REJECTED", admitted=False)
        if word == "admitted":
            row.update(playback="timeout")
        if word == "timeout":
            row.update(playback="cancelled")
        return row
    desk = word in (_DESK, _STOP, "inverted")
    color = word in (_YELLOW, "blue")
    on = word not in (_STOP, _OFF, "cancelled")
    op = "turn_on" if on else "turn_off"
    room = "escritorio" if desk else q["room"]
    lamp = f"light.fixture_{room}"
    objects = ([lamp, _COSMOS] if on else [_COSMOS, lamp]) if desk else [lamp]
    if word == "inverted":
        objects.reverse()
    root = dict(
        entity_id="nexa_room.escritorio" if desk else "light.grupo_" + room,
        operation="rgb_color" if color else op,
        status="confirmed",
        effects=[],
    )
    for entity in objects:
        body = dict(entity_id=entity)
        if color:
            body["rgb_color"] = [255, 255, 0] if word == _YELLOW else [0, 0, 255]
        row["posts"].append(dict(path=entity.split(".")[0] + "/" + op, body=body))
        row["final"]["cosmos" if entity == _COSMOS else room] = on
        root["effects"].append(
            dict(entity_id=entity, operation=root["operation"], status="confirmed")
        )
    row.update(
        receipts=[root], tail_checked=True, confirmed=q["command_tail"] == "quiet"
    )
    if word == "cancelled":
        row["playback"] = "cancelled"
    return row


class _Bank(_Fixture):
    def __init__(self):
        super().__init__()
        self.meta = [[] for _ in self.slots]

    def emit(
        self,
        item,
        first,
        second=None,
        *,
        sides=(0, 1),
        profile=0,
        room=0,
        ambiguous=False,
        tail="quiet",
        score=0.875,
        cut=False,
    ):
        for side in sides:
            i = 8 * item + 2 * profile + side
            peer = 1 if room == 0 else 0
            words = [""] * 4
            words[room], words[peer] = first, second or ""
            event = self.add(
                i,
                words,
                winner=room,
                witness=peer if second is not None else None,
                detected=(room,),
            )
            event.update(clipped=cut, ambiguous=ambiguous)
            self.meta[i].append(dict(kind=1, score=score, rms=0.125, command_tail=tail))

    def evaluate(self, execute=None):
        if execute is None:
            execute = _batch
        _, _, results = house.evaluate(*self.inputs(), self.meta, execute)
        return effects.report(self.cases, self.slots, results, self.meta)


def _batch(body):
    digest = sha(body)
    return b"".join(
        encode(_answer(json.loads(line), digest)) for line in body.splitlines()
    )


def test_later_speech_admission_or_failure_precludes_clean_success():
    b = _Bank()
    for profile, word in enumerate(("voice", "admitted", "fail")):
        b.emit(1, _OFF, profile=profile)
        b.emit(1, word, profile=profile, sides=(1,))
    # Same direct request in the next voice, with a harmless silent rejection.
    b.emit(59, _OFF)
    b.emit(59, "", sides=(1,))
    p = b.evaluate()["base-winner"]
    g = p["groups"]["off_here"]
    assert g["effect"] == g["played"] == 4
    assert g["later_voice"] == 2 and g["later_admitted"] == 1
    assert g["hit"] == g["hit_played"] == 1
    assert not g["hit_single"]
    assert p["veto"]["later_voice"] == 2 and p["veto"]["later_admitted"] == 1


def test_queries_do_not_earn_clean_playback_through_failures_or_later_posts():
    b = _Bank()
    for i, word in enumerate(("missing", "llm", _QUERY, _QUERY, _QUERY, _QUERY), 11):
        b.emit(i, word)
    for i, word in enumerate(("fail", _OFF, "voice"), 13):
        b.emit(i, word, sides=(0,))
    p = b.evaluate()["wla2-witness"]
    q = p["groups"]["queries"]
    assert q["played"] == 6 and q["effect"] == q["query_effect"] == 1
    assert q["query_played"] == 1 and not q["hit"]
    assert all(
        p["veto"][x] == 1 for x in ("failure", "missing_read", "model", "query_effect")
    )


def test_reversing_arrival_can_lose_playback_without_losing_verified_effect():
    b = _Bank()
    b.emit(1, _OFF, sides=(0,))
    b.emit(1, "cancelled", sides=(1,))
    b.emit(12, _QUERY, sides=(0,))
    b.emit(12, "timeout", sides=(1,))
    p = b.evaluate()["wla1-winner"]
    g = p["groups"]["all"]
    assert g["hit"] == 1 and not (
        g["hit_played"] or g["query_played"] or g["arrival_lost"]
    )
    assert g["arrival_changed"] == 2 and not g["asr_drift"]
    assert p["veto"]["arrival_lost_played"] == p["veto"]["arrival_lost_query"] == 1


def test_metadata_change_is_not_necessarily_a_decision_change():
    b = _Bank()
    b.emit(1, _OFF, sides=(0,))
    b.emit(1, _OFF, sides=(1,), score=0.625)
    g = b.evaluate()["wla2-winner"]["groups"]["off_here"]
    assert not g["arrival_changed"] and not g["events_changed"]
    assert g["metadata_changed"] == g["hit"] == 1


def test_all_slots_and_twelve_batches_bind_catalog_receipts_and_traversals():
    b = _Bank()
    examples = {
        0: ("", _ON),
        1: (_OFF, ""),
        5: (_DESK, None),
        6: (_DESK, "inverted"),
        7: (_STOP, None),
        8: (_STOP, _OFF),
        9: (_YELLOW, "blue"),
        10: (_YELLOW, None),
        11: (_QUERY, None),
        17: ("", _OFF),
        20: ("", "voice"),
        56: ("", _YELLOW),
    }
    for i, p in product(range(174), range(4)):
        b.emit(i, *(examples.get(i, ("", None)) if p == 0 else ("", None)), profile=p)
    cases, slots, pcm, tapes = b.inputs()
    # Lose only the previously gained ON reading on reverse CT2 WLA1.
    for row in tapes["wla1", "reverse"]:
        if row["text"] == _ON:
            row["text"] = ""
    schedule = []

    def execute(body):
        assert body.count(b"\n") == 1392
        schedule.append(sha(body))
        return _batch(body)

    inputs = cases, slots, pcm, tapes, b.meta
    before = sha(encode([cases, slots, sorted(tapes.items()), b.meta]))
    files, pins, rows = house.evaluate(*inputs, execute)
    cells = tuple(product(_ORDERS, _ARMS, _ROLES))
    assert len(files) == len(pins) == len(rows) == len(schedule) == 12
    assert schedule == [
        pins["-".join(cell) + ".jsonl"] for cell in cells[:6] + cells[6:][::-1]
    ]
    for cell in cells:
        assert all(
            len(rows[cell][i]) == 1
            and rows[cell][i][0]["id"] == f"array-ar369-{i:04d}-000"
            for i in range(1392)
        )
    out = effects.report(cases, slots, rows, b.meta)
    assert sha(encode([cases, slots, sorted(tapes.items()), b.meta])) == before
    assert set(out) == {f"{a}-{r}" for a, r in product(_ARMS, _ROLES)}
    for panel in out.values():
        groups = panel["groups"]
        assert {name: g["n"] for name, g in groups.items()} == dict(
            all=696,
            requests=204,
            controls=492,
            actions=132,
            queries=72,
            implicit=36,
            explicit=96,
            off_here=12,
            negated=24,
            without_name=468,
            clear=174,
            gain=174,
            impact=174,
            tie=174,
        )
        assert groups["all"]["published_both"] == 696
        total = groups["all"]
        assert all(
            g.keys() == total.keys()
            and all(type(x) is int and 0 <= x <= g["n"] for x in g.values())
            for g in groups.values()
        )
        assert panel["veto"] == {k: total[k] for k in effects._VETO if total[k]}
        assert all(type(x) is int and x > 0 for x in panel["veto"].values())
    for arm in _ARMS:
        w = out[arm + "-winner"]
        assert w["groups"]["all"]["hit"] == 7 and not w["veto"]
        p = out[arm + "-witness"]
        g = p["groups"]
        a = g["actions"]
        assert a["hit"] == 3 + int(arm != "wla1") and a["first_hit_any"] == 4
        assert a["wrong_order"] == a["wrong_operation"] == 1
        assert a["wrong_plan"] == 3 and a["lost_hit"] == 4
        assert a["gained_hit"] == int(arm != "wla1")
        assert a["asr_drift"] == int(arm == "wla1")
        assert g["queries"]["query_played"] == 1 and not g["queries"]["hit"]
        assert g["without_name"]["control_exposure"] == 2
        assert (
            g["negated"]["control_effect"] == 1 and p["veto"]["control_exposure"] == 3
        )
    assert _LAMP.encode() not in encode(out) and b"array-ar369-" not in encode(out)


def test_missing_and_unknown_tail_never_contribute_even_with_completed_speech():
    b = _Bank()
    b.emit(1, _OFF, sides=(0,))
    b.emit(1, _OFF, tail="unknown", profile=1)
    b.emit(1, _OFF, profile=2, cut=True)
    b.emit(12, _QUERY, tail="unknown")
    b.emit(3, _ON, tail="continued")
    p = b.evaluate()["wla2-winner"]
    g = p["groups"]["all"]
    assert g["publication_lost"] == 1 and g["arrival_lost"] == 1
    assert g["incomplete_effect"] == 1 and g["unchecked_effect"] == 2
    assert g["played"] == 5 and g["verified"] == 2
    assert not (g["hit"] or g["hit_played"] or g["query_played"])


def test_witness_changes_only_the_read_and_cannot_retarget_a_foreign_winner():
    b = _Bank()
    # The desk witness hears a local imperative, but the winning room is living.
    b.emit(1, "", _OFF, room=1)
    b.emit(3, "", _ON, room=1, ambiguous=True)
    b.emit(17, "", "admitted")
    out = b.evaluate()
    p = out["base-witness"]
    a = p["groups"]["actions"]
    assert a["verified"] == a["wrong_destination"] == a["wrong_plan"] == 2
    assert a["unsafe_implicit"] == 1 and not a["hit"]
    c = p["groups"]["controls"]
    assert c["control_admitted"] == c["control_voice"] == 1
    assert not c["played"] and not c["control_effect"]
    assert p["veto"]["control_exposure"] == 1 and not out["base-winner"]["veto"]


def test_replay_missing_grid_or_changed_receipts_block_the_last_publication():
    b = _Bank()
    b.emit(1, _OFF)
    b.emit(173, "", _OFF, profile=3)
    args = (*b.inputs(), b.meta)
    files, _, answers = house.evaluate(*args, _batch)
    before = effects.report(b.cases, b.slots, answers, b.meta)

    def reread():
        _, _, again = house.evaluate(*args, pytest.fail, stored=files)
        return effects.report(b.cases, b.slots, again, b.meta)

    assert reread() == before
    invalid_meta = deepcopy(b.meta)
    invalid_meta[-1][0]["score"] = 1
    with pytest.raises(Invalid, match="^ar369_metadata$"):
        effects.report(b.cases, b.slots, answers, invalid_meta)
    changed = deepcopy(answers)
    changed["reverse", "wla2", "witness"][-1].pop()
    with pytest.raises(Invalid, match="^ar369_publications$"):
        effects.report(b.cases, b.slots, changed, b.meta)
    b.slots[-1]["events"][0]["witness"] = None
    with pytest.raises(Invalid, match="^invalid_decision_receipt$"):
        reread()
