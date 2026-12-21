"""LP206-V. Invented repeated crops, including shared keys across margins."""

import json

import numpy as np
import pytest

import edge_bank as bank
import edge_middle
import edge_repeat as repeat
from experiment import Invalid
from hybrid_run import encode
from test_ct2_outcome import _tapes

F = 1280
CANARY = "Palabra inventada"


@pytest.fixture
def trial():
    wave = np.arange(32 * F, dtype="<i2").astype("<f4") / 32768
    wave.flags.writeable = False
    groups, pcm = dict.fromkeys(bank.BANKS, ()), {}
    for suite, positions in (
        ("vd54", [(2, 6), (4, 7), (8, 6), (12, 9)]),
        ("ba1", [(19, 6)]),
    ):
        rows = []
        for i, start in positions:
            case = dict(split="guard", cohort="control", request=False)
            marks = dict(profile="near", samples=wave.size, onset=5 * F, end=20 * F)
            slot = case, wave, marks
            tags = tuple(bank.replay.ft97._groups(suite, i, slot))
            clips = [dict(start=n * F, end=25 * F) for n in (start, start - 3)]
            rows.append((i, slot, tags, bank.selector._parts(pcm, wave, clips)))
        groups[suite] = tuple(rows)
    outer = groups, pcm, bank.fingerprint(groups, pcm)
    inner = edge_middle.middle(*outer)
    assert len(pcm) == len(inner[1]) == 5
    return outer, inner, _tapes(pcm, CANARY), _tapes(inner[1], CANARY)


def _reverse(tape, arm, start):
    return next(r for r in tape["reverse"][arm] if r["samples"] == (25 - start) * F)


def _quiet(n):
    return dict(n=n, text=[], words=[], scores=[], any_changed=[])


def test_changed_keys_count_every_occurrence_only_in_their_traversal(trial):
    outer, inner, a, b = trial
    # Frame 6 starts S0 twice in VD54, S3 once and S0 in BA1. The same
    # bytes also start S1 of slot 4 but that traversal remains stable.
    _reverse(a, "wla1", 6).update(text=CANARY.upper() + "!", avg_logprob=-0.5)
    _reverse(a, "wla1", 7).update(text="")
    _reverse(b, "wla2", 5).update(text="Cambio", no_speech_prob=0.25)
    _reverse(b, "wla2", 8).update(compression_ratio=1.5)
    before = encode((a, b))
    result = repeat.report(*trial)
    assert encode((a, b)) == before
    assert result == repeat.report(outer, inner, *json.loads(before))
    assert tuple(result) == ("base", "wla1", "wla2")
    for panels in result.values():
        assert tuple(panels) == ("s0", "s1", "s2", "s3")
        for panel in panels.values():
            assert tuple(panel) == ("vd54", "ba1", "vd86")
            assert panel["vd86"] == _quiet(0)
    assert result["wla1"]["s0"]["vd54"] == dict(
        n=4, text=[2, 4, 8], words=[4], scores=[2, 8], any_changed=[2, 4, 8]
    )
    assert result["wla1"]["s3"]["vd54"] == dict(
        n=4, text=[12], words=[], scores=[12], any_changed=[12]
    )
    assert result["wla1"]["s0"]["ba1"] == dict(
        n=1, text=[19], words=[], scores=[19], any_changed=[19]
    )
    assert result["wla1"]["s1"]["vd54"] == _quiet(4)
    assert result["wla2"]["s1"]["vd54"] == dict(
        n=4, text=[2, 8], words=[2, 8], scores=[2, 8, 12], any_changed=[2, 8, 12]
    )
    assert result["wla2"]["s2"]["vd54"] == dict(
        n=4, text=[4], words=[4], scores=[4], any_changed=[4]
    )
    assert result["wla2"]["s1"]["ba1"]["any_changed"] == [19]
    assert all(result["base"][s]["vd54"] == _quiet(4) for s in result["base"])
    raw = encode(result)
    assert b"inventada" not in raw and b"Cambio" not in raw
    assert all(k.encode() not in raw for k in outer[1].keys() | inner[1].keys())


@pytest.mark.parametrize(
    "field", ("avg_logprob", "no_speech_prob", "compression_ratio")
)
def test_only_a_score_differs_even_on_empty_readings(trial, field):
    outer, inner, *_ = trial
    a, b = _tapes(outer[1], ""), _tapes(inner[1], "")
    row = _reverse(b, "base", 4)
    row[field] += 0.125
    _reverse(a, "base", 6).update(wall_ns=9_000_000, worker_ms=7, no_speech_prob=-0.0)
    panels = repeat.report(outer, inner, a, b)["base"]
    assert panels["s0"]["vd54"] == _quiet(4)
    assert panels["s2"]["vd54"] == dict(
        n=4, text=[], words=[], scores=[2, 8], any_changed=[2, 8]
    )
    assert panels["s2"]["ba1"]["scores"] == [19]


@pytest.mark.parametrize("which", [2, 3])
@pytest.mark.parametrize(
    "fault,code",
    [
        ("order", "cr195_cost_grid"),
        ("extra_arm", "cr195_cost_grid"),
        ("missing_arm", "cr195_cost_grid"),
        ("extra_row", "wt102_count"),
        ("missing_row", "wt102_count"),
        ("direction", "wt102_row"),
        ("duplicate", "wt102_row"),
        ("mix", "wt102_row"),
        ("samples", "wt102_row"),
        ("score", "fa1_float"),
    ],
)
def test_all_columns_must_cover_their_own_plan(trial, which, fault, code):
    tape = trial[which]
    arms = tape["reverse"]
    rows = arms["wla2"]
    if fault == "order":
        del tape["forward"]
    elif fault == "extra_arm":
        arms["other"] = rows
    elif fault == "missing_arm":
        del arms["base"]
    elif fault == "extra_row":
        rows.append(rows[-1])
    elif fault == "missing_row":
        rows.pop()
    elif fault == "direction":
        rows.reverse()
    elif fault == "duplicate":
        rows[-1] = rows[0]
    elif fault == "mix":
        arms["wla2"] = trial[5 - which]["reverse"]["wla2"]
    elif fault == "samples":
        rows[-1]["samples"] += 1
    elif fault == "score":
        rows[-1]["avg_logprob"] = float("nan")
    with pytest.raises(Invalid, match=f"^{code}$"):
        repeat.report(*trial)


@pytest.mark.parametrize(
    "fault,code",
    [
        ("grid", "lp206v_inventory"),
        ("key", "lp206v_input"),
        ("order", "lp200_row"),
        ("unreferenced", "lp200_order"),
        ("slot", "lp206v_alignment"),
        ("different_position", "lp206v_alignment"),
        ("swap", "lp206v_alignment"),
        ("omitted_suite", "lp206v_length"),
    ],
)
def test_inventory_and_alignment_are_separate_checks(trial, fault, code):
    outer, (groups, pcm, grid), a, b = trial
    i, slot, tags, parts = groups["ba1"][0]
    if fault == "grid":
        grid["distinct"] += 1
    elif fault == "key":
        del parts["candidate"]["key"]
    elif fault == "order":
        groups["vd54"] = groups["vd54"][::-1]
    elif fault == "unreferenced":
        key = next(k for k in outer[1] if k not in pcm)
        pcm[key] = outer[1][key]
    elif fault == "slot":
        groups["ba1"] = ((i, tuple(list(slot)), tags, parts),)
    elif fault == "different_position":
        groups["ba1"] = ((i + 1, slot, tags, parts),)
        grid = bank.fingerprint(groups, pcm)
    elif fault == "swap":
        parts["current"], parts["candidate"] = parts["candidate"], parts["current"]
        grid = bank.fingerprint(groups, pcm)
    elif fault == "omitted_suite":
        groups["ba1"] = ()
        grid = bank.fingerprint(groups, pcm)
    with pytest.raises(Invalid, match=f"^{code}$"):
        repeat.report(outer, (groups, pcm, grid), a, b)


def test_disagreement_with_distinct_stability_blocks_the_result(trial, monkeypatch):
    original = repeat.cost._stability

    def drift(*args):
        result = original(*args)
        result["any_changed"] += 1
        return result

    monkeypatch.setattr(repeat.cost, "_stability", drift)
    with pytest.raises(Invalid, match="^lp206v_coverage$"):
        repeat.report(*trial)
