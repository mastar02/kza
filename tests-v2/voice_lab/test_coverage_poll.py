"""HF529. Real status, PC2 and HF12 parsers with invented wires and time."""

from asyncio import CancelledError
import json

import pytest

import coverage_overlap
import coverage_poll as lab
from test_room_coverage_read import _projection
from test_room_energy_read import _field, _mic, watch

_ROOMS = ("escritorio", "living", "cocina", "hall")
_ERROR = "^coverage_poll_invalid$"


def _health(i, *, service=b"nexa-audiod", state=1, up=None, edit=None):
    counts = dict.fromkeys(lab.trial._HEALTH, 9)
    counts.update(edit or {})
    suffix = "".join(f"; {k}={v}" for k, v in counts.items() if v is not None)
    return (
        _field(1, service)
        + _field(3, state)
        + _field(4, 100_000 + 1001 * i if up is None else up)
        + _field(5, b"synthetic-canary" + suffix.encode())
    )


def _metrics(i):
    return dict(
        frames=3000 + 12 * i,
        selected=30 + i // 7,
        published=20 + i // 9,
        recovered=4 + i // 11,
        playback_frames=456 + 8 * i,
        age_ms=10 + i % 80,
    )


def _public(i, *, rooms=_ROOMS, edit=None):
    v = _metrics(i)
    wake = b"".join(
        _field(watch.WAKE.index(k) + 1, n) for k, n in v.items() if k in watch.WAKE
    )
    common = {6: v["frames"], 10: v["age_ms"], 16: wake}
    return b"".join(
        _mic(i, room, common | (edit if edit and room == "hall" else {}))
        for room in rooms
    )


def _position(room, i):
    if room == "hall":
        return (None, None) if 8 <= i < 11 else (None, 750)
    if room == "living":
        return 750, 1500
    if room == "cocina":
        return 750, None
    return 750, 750


def _private(i, mode, rooms=_ROOMS):
    parts = []
    for room in reversed(rooms):
        n = _position(room, i)[int(mode == "hf12")]
        block = _projection(mode, n) if n is not None else None
        parts.append(_mic(i, room, {6: 3000 + 12 * i, 18: block}))
    return b"".join(parts)


class Channel:
    def __init__(self):
        self.ns = self.checked = 0
        self.calls = []
        self.extra = {}
        self.responses = {}
        self.deny = {}
        self.skew = 0

    def allow(self):
        self.checked += 1
        return self.deny.get(self.checked, True)

    def wait(self, seconds):
        self.ns += round(seconds * 1e9) + self.skew

    def unary_unary(self, path):
        assert self.checked

        def fetch(body, *, timeout, wait_for_ready, metadata=None):
            index = len(self.calls)
            i, step = divmod(index, 4)
            pair = ("hf12", "pc2") if i % 2 else ("pc2", "hf12")
            mode = ("health", "public", *pair)[step]
            method = "GetHealth" if step == 0 else "GetMicrophones"
            assert path == "/nexa.v1.AudioService/" + method
            assert body == b"" and wait_for_ready is False
            assert timeout == (1 if step < 2 else 2)
            assert metadata == (
                None if step < 2 else (("x-nexa-probe-coverage", mode),)
            )
            assert self.checked == index + 2
            self.calls.append((self.ns, mode))
            self.ns += self.extra.get(index, 0)
            if index in self.responses:
                value = self.responses[index]
                if isinstance(value, BaseException):
                    raise value
                return value
            if step == 0:
                return _health(i)
            if step == 1:
                return _public(i)
            return _private(i, mode)

        return fetch

    def run(self, n=33):
        return lab.observe(
            watch, self, n, self.allow, now=lambda: self.ns / 1e9, wait=self.wait
        )


@pytest.mark.parametrize("n", [33, 1800])
def test_real_decoders_and_summary_with_alternating_private_order(n, capsys):
    wire = Channel()
    wire.extra[3] = 649_999_999
    out = wire.run(n)
    assert len(wire.calls) == 4 * n and wire.checked == 4 * n + 2
    assert [ns for ns, _ in wire.calls[::4]] == [i * 1_001_000_000 for i in range(n)]
    assert out == {
        r: coverage_overlap.summarize(
            [(1001 * i, _metrics(i), *_position(r, i)) for i in range(n)]
        )
        for r in _ROOMS
    }
    assert out["hall"]["neither"] == 3
    assert out["living"]["different"] == n
    assert out["cocina"]["pc_only"] == out["escritorio"]["matching"] == n
    assert all(type(x) is int for row in out.values() for x in row.values())
    assert "synthetic-canary" not in json.dumps(out)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("n", [32, 1801, True, 33.0, "33"])
def test_bounds_before_permission_or_reads(n):
    wire = Channel()
    with pytest.raises(ValueError, match=_ERROR):
        wire.run(n)
    assert wire.checked == 0 and not wire.calls


@pytest.mark.parametrize("at", [1, 2, 3, 4, 5, 8, 9, 133, 134])
@pytest.mark.parametrize("grant", [False, 1, None])
def test_permission_at_start_before_each_read_and_after_last_summary(at, grant):
    wire = Channel()
    wire.deny[at] = grant
    with pytest.raises(ValueError, match=_ERROR):
        wire.run()
    assert len(wire.calls) == max(0, at - 2) and wire.checked == at


@pytest.mark.parametrize("index", [0, 1, 2, 3, 131])
def test_round_deadline_and_no_more_reads(index):
    wire = Channel()
    wire.extra[index] = 650_000_000
    with pytest.raises(ValueError, match=_ERROR):
        wire.run()
    assert len(wire.calls) == index + 1


@pytest.mark.parametrize("skew", [-1, 800_000_000])
def test_no_early_read_or_catchup_burst(skew):
    wire = Channel()
    wire.skew = skew
    with pytest.raises(ValueError, match=_ERROR):
        wire.run()
    assert len(wire.calls) == 4


@pytest.mark.parametrize("t", [-1, True, float("nan"), float("inf")])
def test_bad_clock(t):
    wire = Channel()
    with pytest.raises(ValueError, match=_ERROR):
        lab.observe(watch, wire, 33, wire.allow, now=lambda: t, wait=wire.wait)
    assert not wire.calls


@pytest.mark.parametrize(
    "bad",
    [
        _health(1, state=2),
        _health(1, service=b"wrong"),
        _health(1, up=0),
        _health(1, up=99_999),
        _health(1, up=100_000),
        _health(1, edit={"capture_xruns": None}),
        _health(1, edit={"capture_xruns": -1}),
        _health(1, edit={"ring_overruns": 1 << 64}),
        *(_health(1, edit={k: 10}) for k in lab.trial._HEALTH),
    ],
)
def test_health_must_be_continuous_even_when_one_projection_is_absent(bad):
    wire = Channel()
    wire.responses[4] = bad
    with pytest.raises(ValueError, match=_ERROR):
        wire.run()
    assert len(wire.calls) == 5


@pytest.mark.parametrize(
    "bad",
    [
        _public(1, rooms=_ROOMS[:-1]),
        _public(1, rooms=(*_ROOMS, "hall")),
        _public(1, edit={19: _field(1, 1)}),
        _public(1, edit={6: 3000}),
        _public(1, edit={7: 1}),
        _public(1, edit={11: 1}),
        _public(1, edit={9: 1}),
        _public(1, edit={10: 2000}),
        _public(1, edit={14: 1}),
        _public(1, edit={18: b"unexpected"}),
        _public(1) + _field(1, 1) * 2,
    ],
)
def test_public_trace_is_independently_checked_for_every_room(bad):
    wire = Channel()
    wire.responses[5] = bad
    with pytest.raises(ValueError, match=_ERROR):
        wire.run()
    assert len(wire.calls) == 6


@pytest.mark.parametrize("mode", ["pc2", "hf12"])
@pytest.mark.parametrize("fault", ["wrong_mode", "duplicate", "missing", "no_blocks"])
def test_bad_private_wire_is_not_a_room_gap(mode, fault):
    wire = Channel()
    if fault == "wrong_mode":
        raw = _private(0, "hf12" if mode == "pc2" else "pc2")
    elif fault == "duplicate":
        raw = _private(0, mode) + _mic(0, "hall", {})
    elif fault == "missing":
        raw = _private(0, mode, _ROOMS[:-1])
    else:
        raw = _public(0)
    wire.responses[2 if mode == "pc2" else 3] = raw
    with pytest.raises(ValueError, match=_ERROR):
        wire.run()


@pytest.mark.parametrize(
    "raw, edit",
    [
        (False, {"measured_frames": True}),
        (False, {"measured_frames": 749}),
        (True, {"measured_frames": 750, "unexpected": 0}),
        (True, {"raw_live_zero": False}),
    ],
)
def test_projection_corruption_after_decode(monkeypatch, raw, edit):
    original = watch.coverage_snapshot

    def corrupt(*a, **kw):
        rows = original(*a, **kw)
        if bool(kw.get("raw_pairs")) == raw:
            rows["escritorio"].update(edit)
        return rows

    monkeypatch.setattr(watch, "coverage_snapshot", corrupt)
    with pytest.raises(ValueError, match=_ERROR):
        Channel().run()


@pytest.mark.parametrize(
    "error, expected",
    [
        (RuntimeError, ValueError),
        (OSError, ValueError),
        (KeyboardInterrupt, KeyboardInterrupt),
        (CancelledError, CancelledError),
    ],
)
def test_late_failure_retains_no_reader_message_chain_or_trace(error, expected, capsys):
    wire = Channel()
    wire.responses[131] = error("synthetic-canary")
    try:
        raise LookupError("caller")
    except LookupError:
        with pytest.raises(expected) as stop:
            wire.run()
    exc = stop.value
    assert (
        "synthetic-canary" not in str(exc) and exc.__context__ is exc.__cause__ is None
    )
    trace = exc.__traceback__
    while trace.tb_next:
        trace = trace.tb_next
    assert trace.tb_frame.f_code is lab.observe.__code__
    assert not trace.tb_frame.f_locals
    assert capsys.readouterr() == ("", "")


def test_revoke_during_reduction_drops_every_room(monkeypatch):
    wire = Channel()
    summarize = coverage_overlap.summarize
    reduced = []

    def revoke(seq):
        answer = summarize(seq)
        reduced.append(answer["polls"])
        if len(reduced) == 4:
            wire.deny[wire.checked + 1] = False
        return answer

    monkeypatch.setattr(coverage_overlap, "summarize", revoke)
    with pytest.raises(ValueError, match=_ERROR):
        wire.run()
    assert reduced == [33] * 4 and wire.checked == 134


def test_healthy_capture_cannot_hide_public_counter_regression():
    wire = Channel()
    wire.responses[129] = _public(32, edit={16: b""})
    with pytest.raises(ValueError, match=_ERROR):
        wire.run()
    assert len(wire.calls) == 132


def test_reused_health_dict_cannot_hide_a_change(monkeypatch):
    wire = Channel()
    original = watch.service_info
    shared = {}

    def reused(*args):
        up, state, counts, stream = original(*args)
        shared.update(counts)
        return up, state, shared, stream

    monkeypatch.setattr(watch, "service_info", reused)
    wire.responses[4] = _health(1, edit={"capture_dc_runs": 10})
    with pytest.raises(ValueError, match=_ERROR):
        wire.run()
    assert len(wire.calls) == 5
