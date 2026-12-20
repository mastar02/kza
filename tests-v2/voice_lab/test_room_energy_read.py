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
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        wire.run()
    assert wire.sent == expected


@pytest.mark.parametrize("delta", [-1, 360_000_001, 39_000_000])
def test_time_regression_pause_or_sustained_pressure(delta):
    wire = Wire()
    wire.extra = delta
    if delta == 39_000_000:
        # Maintain agreement between wall and monotonic time here so
        # that only the cumulative run budget can end this trial.
        wire.payload = lambda i: _at(i * 3, 128000 + 278 * i, 0)
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        wire.run()
    # At 278 ms per poll plus 81 ms initially, 596 end at 165.769 s. The next wait
    # crosses the ceiling before a request can go onto the socket.
    assert wire.sent == (1 if delta <= 0 or delta > 360_000_000 else 596)


def _at(frame, stamp, age):
    return (
        _field(1, stamp)
        + _field(4, 2000)
        + _field(5, 1)
        + b"".join(_mic(0, k, {6: frame, 8: stamp, 10: age}) for k in meter.ROOMS)
    )


@pytest.mark.parametrize("age", [0, 179])
def test_snapshot_age_and_frame_clock_are_checked_independently(age):
    first, _ = lab._read(watch, _at(100, 128000, age), None)
    lab._read(watch, _at(112, 128960, age), first)
    for sample in (
        _at(101, 128001, 180),
        _at(101, 128000, age + 1),
        _at(101, 128961, 0),
        _at(112, 128959, age + 2),
    ):
        with pytest.raises(ValueError, match="^room_energy_invalid$"):
            lab._read(watch, sample, first)


@pytest.mark.parametrize("step", [0, 1, 80, 179])
def test_polls_require_progress_of_the_rpc_clock(step):
    first, _ = lab._read(watch, _at(100, 128000, 179), None)
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        lab._read(watch, _at(101, 128000 + step, 0), first)


@pytest.mark.parametrize("drift", [-15, 15])
def test_wall_time_cannot_advance_outside_the_local_rpc_bracket(drift):
    wire = Wire()
    wire.payload = lambda i: _at(3 * i, 128000 + (239 + drift) * i, 0)
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        wire.run()
    assert wire.sent == 2


@pytest.mark.parametrize("difference", [-1, 360_000_001])
def test_initial_wait_has_bounds_before_rpc(difference):
    wire = Wire()
    wire.wait = lambda seconds: setattr(
        wire, "time", wire.time + round(seconds * 1e9) + difference
    )
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        wire.run()
    assert wire.sent == 0


@pytest.mark.parametrize("now", [True, 1.0, -1])
def test_bad_local_clock_never_opens_rpc(now):
    wire = Wire()
    wire.time = now
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        wire.run()
    assert wire.sent == 0


def test_non_boolean_permission_is_not_a_grant():
    wire = Wire()
    wire.guard = lambda: 1
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        wire.run()
    assert wire.sent == 0


@pytest.mark.parametrize("bad", [None, [], True, b"x" * 65537, bytearray(_snap(0))])
def test_invalid_payload_aborts_at_first_bad_rpc_with_only_a_constant_error(bad):
    wire = Wire()
    wire.payload = lambda i: bad if i == 4 else _snap(i)
    with pytest.raises(ValueError, match="^room_energy_invalid$") as exc:
        wire.run()
    assert wire.sent == 4 and exc.value.__context__ is None


def _dense(i, *, broken=None, elapsed=None):
    # Idle at the start. Hall then alternates (high raw level, VAD true)
    # with (low raw level, VAD false). Frame n carries the vote for n-1.
    n, age = divmod((i - 1) * 55 if elapsed is None else elapsed, 80)
    stamp = 128000 + 80 * n

    def data(room):
        high = room == "hall" and n % 2 == 0
        normal = 1279 + n
        wake = _field(11, normal) + _field(18, (n + 1) // 2 if room == "hall" else 0)
        fields = {
            5: (512 if high else 1) / 32768,
            6: normal + 1,
            8: stamp,
            10: age,
            16: wake,
        }
        if room == "living" and broken is not None:
            fields.update(broken)
        return _mic(0, room, fields)

    return (
        _field(1, stamp)
        + _field(4, 2000)
        + _field(5, 1)
        + b"".join(map(data, meter.ROOMS))
    )


class Dense(Wire):
    def __init__(self):
        super().__init__()
        self.payload = _dense

    def wait(self, amount):
        assert amount == (0.055 if self.sent else 0.32)
        self.time += round(amount * 1e9)

    def run(self):
        return lab.measure_voice(
            watch, self, self.guard, now=lambda: self.time, wait=self.wait
        )


def test_denser_reader_respects_the_one_frame_delay_and_counts_only_once():
    channel = Dense()
    rooms = channel.run()
    assert channel.sent == 2400 and channel.checked == 4802
    assert set(rooms) == set(meter.ROOMS)
    for room, r in rooms.items():
        assert r["polls"] == 2400 and r["span_frames"] == r["observations"] == 1649
        assert r["duplicates"] == 750 and r["unconfirmed"] == 1
        assert r["aligned"] == 1648 and r["gaps"] == 0
        assert r["voice_observations"] == (825 if room == "hall" else 0)
        assert r["aligned_voice"] == r["voice_ge328"] == (824 if room == "hall" else 0)
        assert r["voice_windows_3"] == r["voice_ge36_windows_10"] == 0


@pytest.mark.parametrize(
    "edits",
    [
        {16: b""},
        {16: _field(11, 1279) + _field(21, 0)},
        {16: _field(11, 1279) + _field(11, 1279)},
        {16: _field(11, 1279) + _field(13, b"")},
        {6: 1281},
        {8: 128001, 10: 54},
        {5: 0.125},
    ],
)
def test_dense_duplicate_must_agree_and_carry_a_known_wire_format(edits):
    wire = Dense()
    wire.payload = lambda i: _dense(i, broken=edits if i == 2 else None)
    with pytest.raises(ValueError, match="^room_energy_invalid$") as exc:
        wire.run()
    assert wire.sent == 2 and exc.value.__context__ is None


def test_dense_votes_cannot_escape_a_grant_revoked_at_the_end():
    wire = Dense()
    wire.before_stop = 4802
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        wire.run()
    assert wire.sent == 2400


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("slip", [-7, 7])
def test_individually_valid_polls_cannot_accumulate_slew(dense, slip):
    wire = Dense() if dense else Wire()
    if dense:
        wire.payload = lambda i: _dense(i, elapsed=(i - 1) * (55 + slip))
    else:
        wire.payload = lambda i: _at(3 * i, 128000 + (239 + slip) * i, 0)
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        wire.run()
    assert wire.sent == 3


def test_clock_windows_must_also_intersect_away_from_the_first_poll():
    wire = Dense()
    # Every reading is within 7 ms of the first and its predecessor.
    # The last is 14 ms off the second.
    wire.payload = lambda i: _dense(i, elapsed=(i - 1) * 55 + {2: -7, 4: 7}.get(i, 0))
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        wire.run()
    assert wire.sent == 4


def test_identical_frame_with_later_snapshot_only_permitted_in_dense_mode():
    previous, _ = lab._read(watch, _dense(1), None)
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        lab._read(watch, _dense(2), previous)
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        lab._read(watch, _dense(2), previous, voice=1)
    lab._read(watch, _dense(2), previous, voice=True)


@pytest.mark.parametrize("dense", [False, True])
def test_rms_reader_rejects_negative_wire_zero(dense):
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        lab._read(watch, _dense(1, broken={5: -0.0}), None, voice=dense)


@pytest.mark.parametrize("index", [1, 2, 3, 4, 7, 255, 256])
@pytest.mark.parametrize("denied", [False, 1, None])
def test_dense_grant_loss_never_leaves_partial_results(index, denied):
    wire = Dense()
    wire.before_stop = index
    with pytest.raises(ValueError, match="^room_energy_invalid$") as error:
        lab.measure_voice(
            watch,
            wire,
            lambda: wire.guard() or denied,
            now=lambda: wire.time,
            wait=wire.wait,
        )
    assert wire.sent == (index - 1) // 2
    assert error.value.__context__ is None
    tb = error.value.__traceback__
    while tb:
        if tb.tb_frame.f_globals is vars(lab):
            variables = tb.tb_frame.f_locals
            assert {"raw", "levels", "previous", "stamps", "reports"}.isdisjoint(
                variables
            )
        tb = tb.tb_next


@pytest.mark.parametrize("offset", [0, 1])
def test_dense_guard_cells_survive_wire_parsing(offset):
    # A normal vote, then one blocked voiced frame, then one voiced
    # unblocked frame for each of strict and cooldown modes.
    wire = Dense()

    def mixed(i):
        n = ((i - 1) * 55) // 80
        gates = [
            (9, min(n, 1)),
            (11, 1279 + max(0, n - 2)),
            (12 + offset, min(n, 2)),
            (14 + offset, min(n, 1)),
            (16 + offset, min(n, 1)),
            (19 + offset, min(n, 2)),
        ]
        return _dense(i, broken={16: b"".join(_field(k, v) for k, v in gates)})

    wire.payload = mixed
    row = wire.run()["living"]
    assert row["blocked"] == row["blocked_voice"] == 1
    assert row["voice_observations"] == 2
    assert row["aligned_voice"] == 1 and row["aligned"] == 1647


def test_dense_reader_charges_sustained_io_even_if_its_clock_is_consistent():
    wire = Dense()
    wire.extra = 20_000_000
    wire.payload = lambda i: _dense(i, elapsed=(i - 1) * 75)
    with pytest.raises(ValueError, match="^room_energy_invalid$"):
        wire.run()
    assert wire.sent == 2210


@pytest.mark.parametrize("event", ["revoke", "payload", "clock", "transport", "finish"])
def test_dense_reader_releases_all_four_meters_even_on_error(monkeypatch, event):
    import room_voice_level as levels

    made = []

    class Track(levels.Alignment):
        def __init__(self):
            super().__init__()
            made.append(self)

    monkeypatch.setattr(levels, "Alignment", Track)
    wire = Dense()

    def sample(i):
        if i != 32:
            return _dense(i)
        if event == "transport":
            raise OSError("no data")
        if event == "clock":
            wire.time -= 1
        return _dense(i, broken={16: b""} if event == "payload" else None)

    wire.payload = sample
    if event == "revoke":
        wire.before_stop = 65
    if event == "finish":
        assert wire.run()["hall"]["aligned_voice"] == 824
    else:
        with pytest.raises(OSError if event == "transport" else ValueError):
            wire.run()
        assert wire.sent == 32
    assert len(made) == 4
    for obj in made:
        assert obj._last is obj._pending is None
        assert not obj._counts and not obj._states and not obj._runs
        with pytest.raises(ValueError, match="^alignment$"):
            obj.report()


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("event", ["transport", "clock", "end", "api"])
def test_failed_collection_does_not_retain_samples_or_charge_a_late_poll(
    monkeypatch, dense, event
):
    from room_voice_level import Alignment

    base = Dense if dense else Wire
    wire = base()
    called = 0
    inject = 15
    payload = wire.payload
    cls = Alignment if dense else meter.Energy
    add = cls.add

    def record(obj, *args):
        nonlocal called
        called += 1
        add(obj, *args)

    def sample(i):
        if i == inject:
            if event == "transport":
                raise OSError("synthetic-private")
            if event == "api":
                raise AttributeError("synthetic-private")
            if event == "clock":
                wire.time -= 1
        return payload(i)

    monkeypatch.setattr(cls, "add", record)
    wire.payload = sample
    if event == "end":
        wire.before_stop = 4802 if dense else 1202
    exc = {"transport": OSError, "api": RuntimeError}.get(event, ValueError)
    with pytest.raises(exc) as failure:
        wire.run()
    n = (2400 if dense else 600) if event == "end" else inject - 1
    assert called == n * (4 if dense else 1)
    err = failure.value
    assert err.__context__ is None and err.__cause__ is None
    assert "synthetic-private" not in str(err)
    tb = err.__traceback__
    while tb:
        frame = tb.tb_frame
        if frame.f_globals is vars(lab):
            assert frame.f_code.co_name in {"_collect", "measure", "measure_voice"}
            assert {
                "raw",
                "levels",
                "stamps",
                "previous",
                "accept",
                "report",
                "reports",
            }.isdisjoint(frame.f_locals)
        tb = tb.tb_next
