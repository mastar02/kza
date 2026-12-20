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
            raw_live_unit=int(right),
            raw_peer_unit=17 * int(right),
        )

    monkeypatch.setattr(trial.monitor, "delta", delta)

    def observe(fetch, guard=lambda: True):
        clock[0] = 0
        return trial._observe(
            Board(), (7, 3), watch, fetch, guard, 2, lambda: clock[0], inc
        )

    assert observe(lambda: clock[0] // 60) == dict(
        measured_frames=1500, paired_frames=1500, raw_live_unit=7, raw_peer_unit=119
    )
    for period, reason in ((50, "hf110_invalid"), (67, "hf110_timeout")):
        with pytest.raises(ValueError, match=reason):
            observe(lambda: clock[0] // period)

    def stop():
        if clock[0] >= 205:
            raise ValueError
        return True

    with pytest.raises(ValueError):
        observe(lambda: clock[0] // 60, stop)


@pytest.mark.parametrize(
    ("register", "after"),
    [("GPI_READ_VALUES", (0, 1, 1)), ("GPO_READ_VALUES", (0, 1, 1, 1, 1))],
)
def test_mute_at_close_restores_but_aborts(register, after):
    dev = Board()
    with pytest.raises(ValueError), trial._route(dev, "auto", lambda: True):
        dev.registers[register] = after
    assert dev.route == trial._REF
    assert dev.writes == [b"\x06\x03", b"\x07\x03"]


@pytest.mark.parametrize(
    "problem", ["counter", "uptime", "state", "empty", "bad_peer", "peer_missing"]
)
def test_probe_rejects_health_change(monkeypatch, problem):
    watch, audio, rows = probe_doubles(monkeypatch)
    get = trial._probe(watch, audio, "living")
    assert get() == rows["living"]
    if problem == "counter":
        audio.counters = {**audio.counters, trial._HEALTH[-1]: 1}
    if problem == "uptime":
        audio.uptime -= 1
    if problem == "state":
        audio.state = 0
    if problem == "empty":
        rows["hall"] = {}
    if problem == "bad_peer":
        rows["cocina"]["measured_frames"] = 749
    if problem == "peer_missing":
        del rows["escritorio"]
    with pytest.raises(ValueError):
        get()


def test_other_block_can_be_absent_only_during_observation(monkeypatch):
    watch, audio, rows = probe_doubles(monkeypatch)
    gaps = {}
    get = trial._probe(watch, audio, "living", gaps)
    get()
    rows["hall"] = None
    with pytest.raises(ValueError):
        get()
    gaps["hall"] = 0
    assert get() == rows["living"]
    assert gaps == {"hall": 1}
    gaps.clear()
    with pytest.raises(ValueError):
        get()
    gaps["living"] = 0
    rows["hall"] = rows["living"]
    rows["living"] = None
    with pytest.raises(ValueError):
        get()


@pytest.mark.parametrize("which", ["hall", "living"])
@pytest.mark.parametrize(
    "change",
    [
        "stale",
        "state",
        "bad",
        "removed",
        "age",
        "unknown_age",
        "recoveries",
        "failed",
        "clipping",
        "frozen",
        "no_progress",
        "reset",
    ],
)
def test_monitor_all_rooms_while_one_other_block_absent(monkeypatch, which, change):
    watch, audio, rows = probe_doubles(monkeypatch)
    gaps = {"hall": 0}
    get = trial._probe(watch, audio, "living", gaps)
    get()
    rows["hall"] = None
    a = audio.ports[which]
    if change == "stale":
        a["stale"] = True
    if change == "state":
        a["state"] = 1
    if change == "bad":
        a["bad"] = True
    if change == "removed":
        del audio.ports[which]
    if change == "age":
        a["age_ms"] = 2000
    if change == "unknown_age":
        a["age_ms"] = None
    if change in ("recoveries", "failed"):
        a[change] += 1
    if change in ("clipping", "frozen"):
        a["signal_faults"][change] += 1
    if change == "reset":
        a["frames"] -= 1
    if change == "no_progress":
        audio.uptime += 999
        get()
        audio.uptime += 1
        for r, d in audio.ports.items():
            if r != which:
                d["frames"] += 12
    with pytest.raises(ValueError):
        get()


def probe_doubles(monkeypatch):
    rows = {room: {"measured_frames": 750} for room in trial._ROOMS}
    audio = SimpleNamespace(
        counters=dict.fromkeys(trial._HEALTH, 0), uptime=10, state=1
    )
    audio.ports = {
        name: dict(
            frames=500,
            age_ms=10,
            state=2,
            stale=False,
            bad=False,
            recoveries=0,
            failed=0,
            signal_faults=dict(clipping=0, frozen=0, near_zero=14),
        )
        for name in trial._ROOMS
    }

    def unary(path):
        assert path in (
            "/nexa.v1.AudioService/GetHealth",
            "/nexa.v1.AudioService/GetMicrophones",
        )

        def call(request, *, timeout, wait_for_ready):
            assert request == b"" and timeout == 1 and wait_for_ready is False
            if path.endswith("GetHealth"):
                return b"health"
            return [(3, item) for item in audio.ports.items()]

        return call

    def service(msg, service, keys):
        assert (msg, service, keys) == (b"health", b"nexa-audiod", trial._HEALTH)
        return audio.uptime, audio.state, audio.counters, None

    def coverage(channel, *, raw_pairs):
        assert raw_pairs and channel is audio
        return rows

    def check(watch, data, raw):
        if not raw or data["measured_frames"] != 750:
            raise ValueError

    audio.unary_unary = unary
    watch = SimpleNamespace(
        fields=lambda x, *args: x,
        service_info=service,
        coverage_snapshot=coverage,
        _PC2_SNAPSHOT={},
        microphone_fields=lambda x: x,
        room_metrics_from_fields=lambda x: x,
    )
    monkeypatch.setattr(trial.monitor, "check", check)
    return watch, audio, rows


@pytest.mark.parametrize(
    ("profile", "blocks", "late_mute"),
    [
        ("reference", 2, False),
        ("auto", 10, False),
        ("fast", 20, False),
        ("auto", 10, True),
        ("fast", 20, True),
    ],
)
def test_measure_usb_binding_and_postcondition(monkeypatch, profile, blocks, late_mute):
    import sys

    watch, audio, rows = probe_doubles(monkeypatch)
    rooms = [
        dict(room_id=r, mic_usb_port=f"1-{i}.1", mic_channel=0)
        for i, r in enumerate(sorted(trial._ROOMS), 1)
    ]
    selected = rooms[1]["room_id"]
    devices = [Board(i) for i in range(1, 5)]
    disposed = []
    backend = object()

    def find(**kw):
        assert kw == dict(
            idVendor=0x2886, idProduct=0x001A, find_all=True, backend=backend
        )
        return iter(reversed(devices))

    monkeypatch.setitem(
        sys.modules,
        "usb",
        SimpleNamespace(
            core=SimpleNamespace(find=find),
            util=SimpleNamespace(dispose_resources=disposed.append),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "usb.backend",
        SimpleNamespace(libusb1=SimpleNamespace(get_backend=lambda: backend)),
    )
    totals = {"measured_frames": blocks * 750, "paired_frames": blocks * 750}

    def observe(dev, route, provided, fetch, guard, n):
        assert (
            dev is devices[1]
            and provided is watch
            and route == dev.route == trial._PROFILES[profile]
        )
        assert guard() is True and fetch() and n == blocks
        other = rooms[0]["room_id"]
        saved = rows[other]
        rows[other] = None
        assert fetch() == rows[selected]
        assert fetch() == rows[selected]
        rows[other] = saved
        return totals

    monkeypatch.setattr(trial, "_observe", observe)

    def permission():
        if late_mute and len(devices[1].writes) == 2:
            pytest.fail("mute after restore must precede final permission check")
        return True

    old = trial._restore

    def restore(dev, route):
        old(dev, route)
        if late_mute:
            dev.registers["GPI_READ_VALUES"] = (0, 1, 1)

    monkeypatch.setattr(trial, "_restore", restore)
    args = watch, audio, rooms, selected, profile, blocks, permission
    if late_mute:
        with pytest.raises(ValueError):
            trial.measure(*args)
    else:
        assert trial.measure(*args) == dict(
            schema="xvf-right-hf110-v4",
            other_room_unavailable_polls=2,
            room=selected,
            profile=profile,
            blocks=blocks,
            counts=totals,
            reference_confirmed=True,
            trial_route_written=profile != "reference",
            recognized_speech_measured=False,
        )
    assert disposed == devices
    assert all(d.route == trial._REF for d in devices)
    assert sum(len(d.writes) for d in devices) == (0 if profile == "reference" else 2)


@pytest.mark.parametrize(
    "bad", ["balanced", "negative", "bool", "oversize", "late", "permission"]
)
def test_reject_each_bad_block_even_when_totals_balance(monkeypatch, bad):
    d = Board()
    clock = [0]

    def wait(t):
        clock[0] += t

    def fetch():
        if bad == "late" and clock[0] >= 239:
            d.registers["GPI_READ_VALUES"] = (0, 1, 1)
        return int(clock[0] // 60)

    def delta(watch, left, right, raw):
        n = 750
        val = 1
        if bad == "balanced" and right >= 3:
            n += -1 if right == 3 else 1
        if right == 3:
            val = {"negative": -1, "bool": True, "oversize": 3001}.get(bad, 1)
        return dict(measured_frames=n, paired_frames=n, raw_live_unit=val)

    monkeypatch.setattr(trial.monitor, "delta", delta)
    with pytest.raises(ValueError):
        trial._observe(
            d,
            (7, 3),
            SimpleNamespace(_RAW_PAIRS=("live_unit",)),
            fetch,
            lambda: bad != "permission" or clock[0] < 222,
            2,
            lambda: clock[0],
            wait,
        )
