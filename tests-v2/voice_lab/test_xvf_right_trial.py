"""HF110. A tested register double only. No use of host hardware in tests."""

from contextlib import contextmanager
from types import SimpleNamespace
import struct

import pytest

import xvf_right_trial as trial


class Board:
    def __init__(self, n=1):
        self.bus, self.address, self.port_numbers = 1, n, (n, 1)
        self.idVendor, self.idProduct = 0x2886, 0x001A
        self.route = (7, 3)
        self.registers = dict(
            trial._EXPECT, GPI_READ_VALUES=(1, 1, 1), GPO_READ_VALUES=(0, 0, 1, 1, 1)
        )
        self.writes = []
        self.lost = {}
        self.missing = False

    def ctrl_transfer(self, request, code, cmd, resource, data, *, timeout):
        if self.missing:
            raise OSError
        if request == 0x40:
            assert (code, cmd, resource, timeout) == (0, 19, 35, 350)
            assert data in (b"\x07\x03", b"\x06\x02", b"\x06\x03")
            self.writes.append(data)
            mode = self.lost.get(len(self.writes))
            if mode == "unapplied":
                raise TimeoutError
            self.route = tuple(data)
            if mode == "unacknowledged":
                raise TimeoutError
            return 1 if mode == "short" else 2
        assert request == 0xC0 and code == 0 and timeout == 250
        (key,) = [
            k
            for k, (r, c, fmt) in trial.status.REGISTERS.items()
            if (r, 0x80 | c) == (resource, cmd)
        ]
        vals = self.route if key == "AUDIO_MGR_OP_R" else self.registers[key]
        seq = vals if type(vals) is tuple else (vals,)
        out = b"\x00" + struct.pack("<" + trial.status.REGISTERS[key][2], *seq)
        assert len(out) == data
        return out


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    monkeypatch.setattr(trial, "time", SimpleNamespace(sleep=lambda t: None))


def test_bind_unique_four():
    rooms = [
        dict(room_id=r, mic_usb_port=f"1-{i}.1", mic_channel=0)
        for i, r in enumerate(sorted(trial._ROOMS), 1)
    ]
    devices = [Board(i) for i in range(1, 5)]
    for d, room in zip(devices, rooms, strict=True):
        assert trial._bind(rooms, room["room_id"], reversed(devices)) is d
    for bad in [
        rooms[:-1],
        rooms + [rooms[-1]],
        rooms[:-1] + [rooms[1]],
        *[
            rooms[:-1] + [rooms[-1] | delta]
            for delta in (
                dict(mic_channel=1),
                dict(mic_channel=False),
                dict(mic_usb_port="1-1.1"),
                dict(room_id="garage"),
            )
        ],
    ]:
        with pytest.raises(ValueError):
            trial._bind(bad, "hall", devices)
    for bad in (devices[1:], devices + [Board(1)], devices + [Board(6)]):
        with pytest.raises(ValueError):
            trial._bind(rooms, "hall", bad)
    devices[1].idProduct = 0
    with pytest.raises(ValueError):
        trial._bind(rooms, "living", devices)
    assert all(not dev.writes for dev in devices)


@pytest.mark.parametrize(
    "key",
    list(trial._EXPECT) + ["GPI_READ_VALUES", "GPO_READ_VALUES", "AUDIO_MGR_OP_R"],
)
def test_wrong_state_never_writes(key):
    d = Board()
    if key == "AUDIO_MGR_OP_R":
        d.route = (6, 2)
    else:
        before = d.registers[key]
        d.registers[key] = (
            tuple(1 - (n % 2) if n in (0, 1) else 0 for n in before)
            if type(before) is tuple
            else 1 - before
        )
    with pytest.raises(ValueError), trial._route(d, "auto", lambda: True):
        pytest.fail()
    assert d.writes == []


@pytest.mark.parametrize("profile", ["auto", "fast", "reference"])
def test_only_expected_pair(profile):
    d = Board()
    with trial._route(d, profile, lambda: True) as route:
        assert d.route == route == trial._PROFILES[profile]
    assert d.writes == ([] if profile == "reference" else [bytes(route), b"\x07\x03"])
    assert d.route == (7, 3)


@pytest.mark.parametrize(
    "bad", [(1, 0), (7, 1), (6, 0), (6, True), (6, 2.0), [6, 2], None, "fast"]
)
def test_no_other_route(bad):
    d = Board()
    with pytest.raises(ValueError):
        trial._write(d, bad)
    assert d.writes == []


@pytest.mark.parametrize("position", [1, 2, 3, 4])
def test_loss_of_review_aborts_and_restores(position):
    n = 0

    def guard():
        nonlocal n
        n += 1
        return n != position

    d = Board()
    with pytest.raises(ValueError), trial._route(d, "auto", guard):
        pass
    assert d.route == (7, 3) and len(d.writes) == (0 if position <= 2 else 2)


@pytest.mark.parametrize("mode", ["unacknowledged", "unapplied", "short"])
def test_failed_write_may_already_have_changed_the_device(mode):
    d = Board()
    d.lost = {1: mode}
    with (
        pytest.raises((TimeoutError, ValueError)),
        trial._route(d, "fast", lambda: True),
    ):
        pytest.fail()
    assert d.route == (7, 3) and len(d.writes) == (1 if mode == "unapplied" else 2)


@pytest.mark.parametrize(
    "failure", [ValueError, TimeoutError, KeyboardInterrupt, SystemExit]
)
@pytest.mark.parametrize("mode", ["unacknowledged", "unapplied", "short"])
def test_failed_observation_and_retry(failure, mode):
    d = Board()
    d.lost = {2: mode}
    with pytest.raises(failure), trial._route(d, "fast", lambda: True):
        raise failure()
    assert d.route == (7, 3) and len(d.writes) == (3 if mode == "unapplied" else 2)


@pytest.mark.parametrize("reason", ["unplug", "foreign", "write_failure"])
def test_no_false_restore_and_no_overwrite(reason):
    d = Board()
    with pytest.raises(trial.UnverifiedRestore), trial._route(d, "fast", lambda: True):
        if reason == "unplug":
            d.missing = True
        if reason == "foreign":
            d.route = (6, 3)
        if reason == "write_failure":
            d.lost = {2: "unapplied", 3: "unapplied", 4: "unapplied"}
    assert len(d.writes) == (4 if reason == "write_failure" else 1)


def test_measure_checks_guard_and_allows_no_partial_output(monkeypatch):
    d = Board()

    @contextmanager
    def devices(rooms, room):
        assert room == "escritorio"
        yield d

    monkeypatch.setattr(trial, "device", devices)
    monkeypatch.setattr(trial, "_probe", lambda *args: lambda: {"ok": True})

    def fail(*args):
        raise OSError

    monkeypatch.setattr(trial, "_observe", fail)
    args = None, None, [], "escritorio"
    for profile, n, valid in [
        ("unknown", 2, True),
        ("auto", True, True),
        ("fast", 1, True),
        ("auto", 2, 1),
    ]:
        with pytest.raises(ValueError):
            trial.measure(*args, profile, n, lambda: valid)
        assert not d.writes
    with pytest.raises(OSError):
        trial.measure(*args, "fast", 2, lambda: True)
    assert d.route == (7, 3)


def test_whole_blocks_only_and_abort_on_cut(monkeypatch):
    clock = [0]
    watch = SimpleNamespace(_RAW_PAIRS=("live_unit", "peer_unit"))

    def inc(t):
        clock[0] += t

    def delta(watch, left, right, raw):
        assert right - left == 1 and raw
        return dict(
            measured_frames=750,
            paired_frames=750,
            raw_live_unit=right,
            raw_peer_unit=17 * right,
        )

    monkeypatch.setattr(trial.monitor, "delta", delta)

    def observe(fetch, guard=lambda: None):
        clock[0] = 0
        return trial._observe(
            Board(), (7, 3), watch, fetch, guard, 2, lambda: clock[0], inc
        )

    assert observe(lambda: clock[0] // 60) == dict(
        measured_frames=1500, paired_frames=1500, raw_live_unit=7, raw_peer_unit=119
    )
    for period in (50, 67):
        with pytest.raises(ValueError):
            observe(lambda: clock[0] // period)

    def stop():
        if clock[0] >= 205:
            raise ValueError

    with pytest.raises(ValueError):
        observe(lambda: clock[0] // 60, stop)
