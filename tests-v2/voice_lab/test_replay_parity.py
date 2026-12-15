"""Numerical contract of the synthetic REVIEW regression test."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

import replay_parity as parity
from experiment import Invalid

NATIVE = [[0.4, 1], [0.89, 11]]


def test_tiny_rounding_errors_at_the_same_frame_are_allowed():
    result = parity.compare(NATIVE, [[0.4000002, 1], [0.89, 11]], 1280)
    assert result == {"primary": pytest.approx(2e-7), "probe": 0.0}


@pytest.mark.parametrize(
    "head,index,value,reason",
    [
        (0, 0, 0.39999999, "threshold_changed"),
        (1, 0, 0.91, "threshold_changed"),
        (0, 1, 2, "peak_position_changed"),
        (1, 1, 10, "peak_position_changed"),
        (0, 0, 0.5, "score_changed"),
        (1, 0, float("nan"), "invalid_peak"),
        (1, 0, True, "invalid_peak"),
        (1, 1, True, "invalid_peak"),
        (1, 1, 12, "invalid_peak"),
        (0, 1, 0, "invalid_peak"),
    ],
)
def test_drift_never_produces_a_passing_report(head, index, value, reason):
    other = deepcopy(NATIVE)
    other[head][index] = value
    with pytest.raises(Invalid, match=reason):
        parity.compare(NATIVE, other, 1280)


def test_missing_detector_is_not_a_match():
    with pytest.raises(Invalid, match="missing_head"):
        parity.compare(NATIVE, NATIVE[:1], 1280)


@pytest.mark.parametrize("size", parity.EDGES)
def test_last_block_is_never_lost_or_repeated(size):
    result = SimpleNamespace(
        primary_peak=0.4,
        primary_frame=1,
        probe_peak=0.89,
        probe_frame=11,
        recipe="test",
    )
    n = (size + 1279) // 1280
    row = {"blocks": n, "peaks": NATIVE}
    assert parity.check_peaks(row, result, "test", size) == {"primary": 0, "probe": 0}
    row["blocks"] -= 1
    with pytest.raises(Invalid, match="wrong_block_count"):
        parity.check_peaks(row, result, "test", size)


def test_error_report_has_no_input_and_is_never_replaced(tmp_path, monkeypatch):
    def fail(*_):
        raise RuntimeError("example details must not appear")

    monkeypatch.setattr(parity, "run_check", fail)
    out = tmp_path / "result"
    argv = [str(tmp_path), str(tmp_path), str(out), "--ort", str(tmp_path)]
    assert parity.main(argv) == 2
    data = (out / "run.json").read_text()
    assert "example details" not in data
    assert json.loads(data)["status"] == "failed"
    with pytest.raises(SystemExit):
        parity.main(argv)
    assert (out / "run.json").read_text() == data
