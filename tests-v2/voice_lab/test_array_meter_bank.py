"""AR380. Replay synthetic shifted columns without sending private audio."""

import json

import pytest

import array_meter_bank as d
from experiment import Invalid
from test_array_rivals import _data, F
from test_array_objection import _scene
from test_array_meter_wire import runner


@pytest.mark.parametrize(
    "at,n,limit,expected",
    [(28, 36, 72, 7), (28, 36, 63, 1), (28, 32, 64, 7), (28, 31, 62, 0)],
)
def test_window_is_not_the_closure_and_cannot_be_extended(at, n, limit, expected):
    case = _data(at=at)
    s, mixes, hits, vads = case
    s["events"][0]["samples"] = limit * 640
    vote, (clock, views) = d._sample(
        s, [x[: n * F] for x in mixes], hits, [x[:n] for x in vads]
    )
    assert clock == dict(winner=0, at=at, half=limit, complete=n >= 32)
    assert views["base"]["expected"] == expected
    assert vote["short"] == (limit < 64)
    for r in range(1, 4):
        assert (views["early" + str(r)] is None) == (n < 33)
        assert (views["late" + str(r)] is None) == (n < 32)


def test_rejected_or_protected_without_evidence():
    s, *rest = _data()
    s["events"][0]["clipped"] = True
    assert d._sample(s, *rest)[1] is None
    assert d._sample(dict(s, clock_ok=False), *rest)[1] is None
    with pytest.raises(Invalid, match="ar380_exclusion"):
        d._match(s, *rest, dict(one=True), None)


@pytest.mark.parametrize("key", ["early1", "late3", "trim"])
def test_omitted_crossing_is_missing_not_a_negative(key):
    s, w, h, v = _data()
    h[1] = [0]
    s["detected"][1] = True
    _, (_, views) = d._sample(s, w, h, v)
    assert views[key] is None and views["late1"] is not None


@pytest.mark.parametrize(
    "damage",
    ["support", "keys", "bit", "level", "vad", "late", "time", "winner", "base"],
)
def test_reject_grid_corruption_before_inference(damage):
    data = _data()
    vote, (_, views) = d._sample(*data)
    r = views["early1"]
    if damage == "support":
        views["late2"] = None
    if damage == "keys":
        views.pop("trim")
    if damage == "bit":
        r["signal"] = r["signal"][:-1] + bytes([2])
    if damage == "level":
        r["signal"] = bytes(4) + r["signal"][4:]
    if damage == "vad":
        r["signal"] = r["signal"][:16] + b"\0\0\x80?" + r["signal"][20:]
    if damage == "late":
        r["signal"] = r["signal"][:-29] + bytes(4) + r["signal"][-25:]
    if damage == "time":
        r["at"] -= 1
    if damage == "winner":
        r["winner"] = 1
    if damage == "base":
        views["base"]["expected"] = 0
    with pytest.raises(Invalid):
        d._match(*data, vote, views)


def _decl(label="clear_source"):
    slot = dict(id="tune-0-001-1", profile="clear", order="forward", rotation=2)
    row = d._room(dict(request=True), slot, label, False)
    assert row["group"] == "off_here" and row["rotation"] == 0
    assert d._room(dict(request=True), slot, label, True)["group"] == "request"
    assert d._room(dict(request=False), slot, label, True)["rotation"] == 2
    return row


def test_associate_masks_by_clock_and_do_not_serialize_signals(monkeypatch):
    rows = [_decl("protected"), _decl(), _decl("multiple")]
    data = d._sample(*_data())[1]
    tracks = [None, data, None]
    monkeypatch.setattr(d.wire, "_run", lambda root, body: runner(body))
    out, proof = d._bind(None, rows, tracks)
    assert rows[1]["clock"] is None and out[0] == rows[0] and out[2] == rows[2]
    assert out[1]["clock"]["base"] == 7
    assert set(out[1]["clock"]["offsets"].values()) == {7}
    assert proof["runs"][0]["forward"]["cases"] == 8
    assert "signal" not in json.dumps([out, proof])


@pytest.mark.parametrize(
    "bad", ["missing", "state", "reordered", "mutated", "wrong", "short"]
)
def test_cannot_relabel_the_native_outcome(monkeypatch, bad):
    rows = [_decl()]
    tracks = [d._sample(*_data(_scene()))[1]]
    if bad == "missing":
        tracks[0] = None
    if bad == "state":
        rows[0]["state"] = "ambiguous"

    def mock(root, records):
        values = [x["expected"] for x in records]
        if bad == "reordered":
            records[0]["delivery"] += 1
        if bad == "mutated":
            rows[0]["group"] = "control"
        if bad == "wrong":
            values[-1] = 7
        if bad == "short":
            values.pop()
        return values, {}

    monkeypatch.setattr(d.wire, "compare", mock)
    with pytest.raises(Invalid):
        d._bind(None, rows, tracks)
