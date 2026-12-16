"""Boundaries and proof obligations for SP1."""

import copy

import pytest

import late_pressure_inputs as lp
import silent_trigger as sp
from experiment import Invalid


def tick(vad=0.0, rms=0.004, score=0.4):
    return lp.Tick(lp.bits(vad), lp.bits(score), lp.native_score(rms))


def test_crossing_counts_only_after_quiet_history_and_never_bridges_voice():
    assert sp.exposure([tick()] * 14)["quiet"] == 0
    assert sp.exposure([tick()] * 15)["quiet"] == 1
    assert sp.exposure([tick()] * 100)["quiet"] == 86
    assert sp.exposure([tick(score=0.39)] * 100)["crossed"] == 0
    for x in (tick(vad=0.2), tick(rms=0.00401)):
        assert sp.exposure([tick()] * 14 + [x] + [tick()] * 14)["affected"] == 0


def sample():
    row = dict(id="x", natural="a", slots=[dict(why="wav", gap=31, p=1, served="b")])
    ref = dict(
        gap=0, p=None, served="a", timeline={"detected": [42]}, clips=[{"cut": False}]
    )
    result = dict(id="x", runs=[ref, {**ref, "gap": 31, "p": 1, "served": "b"}, ref])
    return row, ref, copy.deepcopy(result)


@pytest.mark.parametrize(
    "key,change",
    [
        ("timeline", {"detected": [1]}),
        ("timeline", {"detected": [42.0]}),
        ("clips", []),
        ("clips", [{"cut": 0}]),
        ("served", "a"),
        ("p", True),
        ("gap", 0),
        ("unexpected", None),
    ],
)
def test_neutral_outcome_and_injected_input_are_both_required(key, change):
    row, ref, record = sample()
    assert sp.conservation(record, row, ref) == 3
    record["runs"][1][key] = change
    with pytest.raises(Invalid):
        sp.conservation(record, row, ref)


def test_missing_and_extra_controls_cannot_pass():
    for n in [2, 4]:
        row, ref, record = sample()
        record["runs"] = (record["runs"] + [ref])[:n]
        with pytest.raises(ValueError):
            sp.conservation(record, row, ref)
