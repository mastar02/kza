"""HF143-U. The real status wire parser, a scripted clock and no microphones."""

from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import struct

import pytest

import room_energy as meter
import room_energy_read as lab

_path = Path(__file__).resolve().parents[2] / "deploy/nexa/watch_audio.py"
_spec = spec_from_file_location("hf143_watch", _path)
watch = module_from_spec(_spec)
_spec.loader.exec_module(watch)


def _var(n):
    return bytes([n]) if n < 128 else bytes([128 + n % 128]) + _var(n >> 7)


def _field(k, v):
    if type(v) is bytes:
        return _var(k * 8 + 2) + _var(len(v)) + v
    if type(v) is float:
        return _var(k * 8 + 5) + struct.pack("<f", v)
    return _var(k * 8) + _var(v)


def _mic(i, k, opts):
    data = {
        1: k.encode(),
        2: b"discard",
        3: b"ignored",
        4: 2,
        5: (0.5 if k == "hall" else 40.0 / 32768),
        6: 1280 + i * 3,
        8: 128000 + i * 239,
        10: 33,
        16: b"",
        19: b"",
    }
    return _field(
        3, b"".join(_field(t, v) for t, v in (data | opts).items() if v is not None)
    )


def _snap(i, *, keys=meter.ROOMS, extra=b"", count=1, edits=None, header=None):
    meta = {1: 128000 + i * 239, 4: 2000, 5: count} | (header or {})
    return (
        b"".join(_field(k, v) for k, v in meta.items() if v is not None)
        + extra
        + b"".join(_mic(i, k, (edits or {}) if k == "living" else {}) for k in keys)
    )


class Wire:
    def __init__(self):
        self.time = 1000
        self.sent = self.checked = 0
        self.before_stop = None
        self.extra = 0
        self.payload = _snap

    def guard(self):
        self.checked += 1
        return self.checked != self.before_stop

    def unary_unary(self, name):
        assert name == "/nexa.v1.AudioService/GetMicrophones"

        def read(body, *, timeout, wait_for_ready):
            assert not body and timeout == 0.35 and not wait_for_ready
            self.sent += 1
            self.time += self.extra
            return self.payload(self.sent)

        return read

    def wait(self, amount):
        assert amount == (0.239 if self.sent else 0.320)
        self.time += round(amount * 1e9)

    def run(self):
        return lab.measure(
            watch, self, self.guard, now=lambda: self.time, wait=self.wait
        )


def test_all_mics_one_interval_and_one_status_per_poll():
    channel = Wire()
    out = channel.run()
    assert channel.sent == out["polls"] == 600
    assert channel.checked == 1202
    assert out["rooms"]["living"]["histogram_s16"]["40"] == 600
    assert out["rooms"]["hall"]["upper_s16"]["p20"] == 16384
    assert out["rooms"]["cocina"]["peers"]["hall"]["peer_ge328_local_le72"] == 600
    raw = json.dumps(out)
    assert not any(
        label in raw for label in ("discard", "ignored", "128000", "frames", "wake")
    )


def test_scalar_default_is_exact_zero():
    _, r = lab._read(watch, _snap(0, edits={5: None}), None)
    assert r["living"] == 0.0


@pytest.mark.parametrize(
    "opts",
    [
        {4: 1},
        {5: float("inf")},
        {5: float("nan")},
        {5: -0.01},
        {5: 1.001},
        {6: 1280},
        {6: 1293},
        {7: 1},
        {8: None},
        {8: 128000},
        {8: 128238},
        {10: 34},
        {8: 129020},
        {8: 128059},
        {9: 1},
        {10: 180},
        {10: None},
        {11: 1},
        {14: 1},
        {16: None},
        {18: b""},
        {19: None},
        {19: _field(1, 1)},
        {19: _field(2, 1)},
        {1: b"cocina"},
        {1: b"unexpected"},
        {20: 4},
    ],
)
def test_invalid_facts_or_broken_continuity_abort_every_room(opts):
    previous, _ = lab._read(watch, _snap(0), None)
    with pytest.raises(ValueError, match="^room_energy_invalid$") as exc:
        lab._read(watch, _snap(1, edits=opts), previous)
    assert exc.value.__context__ is None


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(extra=_field(5, 1)),
        dict(extra=_field(2, 1)),
        dict(count=0),
        dict(count=2),
        dict(header={5: None}),
        dict(header={1: None}),
        dict(header={1: 127999}),
        dict(header={1: 128034}),
        dict(header={4: None}),
        dict(header={4: 1999}),
        dict(keys=("escritorio", "hall", "cocina")),
        dict(keys=[*meter.ROOMS, "hall"]),
    ],
)
def test_full_snapshot_or_nothing(kwargs):
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        lab._read(watch, _snap(0, **kwargs), None)


def test_last_writer_may_be_an_older_frame_with_the_same_age_clock():
    previous, _ = lab._read(watch, _snap(0), None)
    later, _ = lab._read(
        watch, _snap(1, edits={8: 128238, 10: 34}, header={1: 128238}), previous
    )
    assert later["living"][1] == 128238
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        lab._read(watch, _snap(2, header={1: 128238}), later)


@pytest.mark.parametrize(
    "stop,expected", [(1, 0), (2, 0), (3, 1), (8, 3), (9, 4), (1201, 600), (1202, 600)]
)
def test_no_result_if_review_stops_even_at_completion(stop, expected):
    wire = Wire()
    wire.before_stop = stop
    with pytest.raises(ValueError):
        wire.run()
    assert wire.sent == expected


@pytest.mark.parametrize("delta", [-1, 441_000_001, 39_000_000])
def test_time_regression_pause_or_sustained_pressure(delta):
    wire = Wire()
    wire.extra = delta
    with pytest.raises(ValueError):
        wire.run()
    # At 278 ms per poll plus 81 ms initially, 596 end at 165.769 s. The next wait
    # crosses the ceiling before a request can go onto the socket.
    assert wire.sent == (1 if delta <= 0 or delta > 441_000_000 else 596)
