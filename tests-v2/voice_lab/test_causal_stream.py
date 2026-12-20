"""Synthetic bridge fixtures, including values that would round across a vote."""

import pytest

import causal_stream as bridge
from experiment import Invalid

PIN = "a" * 64


def _waves():
    return ([[0.0, 0.5, 1.0]] * 236 + [None] * 4) * 2


def test_one_schedule_for_both_replicas():
    root = bridge.schedule("vd54", PIN, _waves())
    assert len(root["scores"]) == 240
    assert root["scores"].count(None) == 4
    assert root["scores"][0] == [0, 1056964608, 1065353216]
    different = bridge.schedule("vd54", "0" * 64, _waves())
    assert root["expected"] != different["expected"]


def test_python_and_rust_share_the_decision_digest():
    waves = ([None] * 4 + [[0.0, 0.5, 1.0] + [0.0] * 14] * 236) * 2
    receipt = bridge.schedule("vd54", PIN, waves)
    assert (
        receipt["expected"]
        == "267d0b4eef2a33941fce9213a6bdaa1d1694a6787bf994679faa217abfdfcfef"
    )
    assert receipt["scores"][4][:3] == [0, 1056964608, 1065353216]


def test_decision_includes_unretained_quiet_frames():
    rows = bridge._trace([0.5, 0.5] + [0.0] * 14)
    assert rows[0] == [[0, 4, True, 8]]
    assert rows[5] == [[0, 6, True, 16]]
    assert rows[7] == [[0, 16, False, 16]]


@pytest.mark.parametrize(
    "bad", [0, True, None, -0.2, 1.01, float("nan"), 0.4999999999, "0.5"]
)
def test_no_conversion_from_invalid_or_rounded_votes(bad):
    with pytest.raises(Invalid):
        bridge._bits(bad)


def test_schedule_never_replaces_a_missing_wave():
    data = _waves()
    data[-1] = [0.0]
    with pytest.raises(Invalid):
        bridge.schedule("vd54", PIN, data)
    data[239] = [0.0]
    with pytest.raises(Invalid):
        bridge.schedule("vd54", PIN, data)
    with pytest.raises(Invalid):
        bridge.schedule("ba1", PIN, [[0.5]] * 1203 + [None])
    with pytest.raises(Invalid):
        bridge.schedule("ba1", PIN, [[0.5]] * 1203 + [[0.5] * 513])
    assert bridge.schedule("ba1", PIN, [[0.5]] * 1204)["scores"][-1] == [1056964608]


def test_load_requires_canonical_receipt_before_any_output(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setattr(
        bridge.inputs, "load", lambda *_: (_ for _ in ()).throw(Invalid("fixture"))
    )
    assert bridge.main([str(tmp_path), "--bank", "vd54", "--inventory", PIN]) == 2
    assert capsys.readouterr().out == ""
