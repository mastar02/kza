"""HF111. Wire and USB doubles, with the actual trial state machine."""

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace
import sys

import pytest

import xvf_right_trial as trial
from test_xvf_right_trial import Board, probe_doubles


@pytest.mark.parametrize(
    "key",
    ["stale", "bad", "recoveries", "failed", "clipping", "frozen", "age_ms", "frames"],
)
@pytest.mark.parametrize("value", [None, 0.0])
def test_missing_capture_fact_is_not_healthy(monkeypatch, key, value):
    watch, audio, _ = probe_doubles(monkeypatch)
    data = audio.ports["cocina"]
    if key in ("clipping", "frozen"):
        data = data["signal_faults"]
    data[key] = value
    with pytest.raises(ValueError):
        trial._probe(watch, audio, "living")()


@pytest.mark.parametrize(
    "key", ["uptime", "state", "key", "counter", "type", "negative", "over"]
)
def test_reject_incomplete_or_noninteger_health(monkeypatch, key):
    watch, audio, _ = probe_doubles(monkeypatch)
    if key in ("uptime", "state"):
        setattr(audio, key, True)
    if key == "key":
        audio.counters.pop(trial._HEALTH[-1])
    if key == "counter":
        audio.counters = {}
    if key == "type":
        audio.counters[trial._HEALTH[0]] = False
    if key == "negative":
        audio.counters[trial._HEALTH[0]] = -1
    if key == "over":
        audio.counters[trial._HEALTH[0]] = 2**64
    with pytest.raises(ValueError):
        trial._probe(watch, audio, "living")()


@pytest.mark.parametrize(
    "bad", ["vendor", "port", "bool", "bus", "backend", "discovery", "room"]
)
def test_bad_inventory_closes_every_device_seen(monkeypatch, bad):
    devices = [Board(i) for i in range(1, 5)]
    rooms = [
        dict(room_id=r, mic_usb_port=f"1-{i}.1", mic_channel=0)
        for i, r in enumerate(sorted(trial._ROOMS), 1)
    ]
    released = []
    if bad == "vendor":
        devices[-1].idVendor = 0
    if bad == "port":
        devices[-1].port_numbers = (256,)
    if bad == "bool":
        devices[-1].address = True
    if bad == "bus":
        devices[-1].bus = 0
    if bad == "room":
        rooms[0]["room_id"] = "other"
    seen = []

    def discover(**kwargs):
        for d in devices:
            if len(seen) == 2 and bad == "discovery":
                raise OSError
            seen.append(d)
            yield d

    monkeypatch.setitem(
        sys.modules,
        "usb",
        SimpleNamespace(
            core=SimpleNamespace(find=discover),
            util=SimpleNamespace(dispose_resources=released.append),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "usb.backend",
        SimpleNamespace(
            libusb1=SimpleNamespace(
                get_backend=lambda: None if bad == "backend" else object()
            )
        ),
    )
    with (
        pytest.raises(OSError if bad == "discovery" else ValueError),
        trial.device(rooms, "hall"),
    ):
        pytest.fail()
    assert released == seen[::-1]
    assert all(not d.writes for d in devices)


@pytest.mark.parametrize("profile", ["reference", "auto", "fast"])
@pytest.mark.parametrize(
    "failure", ["none", "mute", "lost", "foreign_left", "pause", "fault", "unverified"]
)
def test_end_to_end_two_blocks_with_fake_clocks(monkeypatch, profile, failure):
    watch, audio, rows = probe_doubles(monkeypatch)
    dev = Board()
    watch._RAW_PAIRS = ("live_unit", "peer_unit")
    clock = [0]

    def tick(seconds):
        clock[0] += seconds
        audio.uptime += int(seconds * 1000)
        for port in audio.ports.values():
            port["frames"] += 12
        for name in rows:
            rows[name] = {"block": int(clock[0] // 60), "measured_frames": 750}
        if 75 <= clock[0] < 85:
            rows["hall"] = None
        if clock[0] == 158:
            if failure == "mute":
                dev.registers["GPO_READ_VALUES"] = (0, 1, 1, 1, 1)
            if failure == "lost":
                rows["escritorio"] = None
            if failure == "foreign_left":
                dev.registers["AUDIO_MGR_OP_L"] = (7, 3)
            if failure == "fault":
                audio.ports["hall"]["failed"] += 1
            if failure == "unverified":
                dev.registers["SHF_BYPASS"] = 1

    def guard():
        return 1 if failure == "pause" and clock[0] == 171 else True

    tick(0)
    original_check = trial.monitor.check

    def check(watch, trace, raw):
        if failure == "mute" and clock[0] >= 158:
            pytest.fail("queried after detecting mute")
        original_check(watch, trace, raw)

    def delta(watch, left, right, raw):
        assert raw and right["block"] == 1 + left["block"]
        return dict(
            measured_frames=750,
            paired_frames=750,
            raw_live_unit=right["block"],
            raw_peer_unit=0,
        )

    @contextmanager
    def select(rooms, room):
        assert room == "escritorio"
        yield dev

    monkeypatch.setattr(trial, "device", select)
    monkeypatch.setattr(trial, "time", SimpleNamespace(sleep=lambda t: None))
    monkeypatch.setattr(trial.monitor, "check", check)
    monkeypatch.setattr(trial.monitor, "delta", delta)
    monkeypatch.setattr(
        trial, "_observe", partial(trial._observe, now=lambda: clock[0], wait=tick)
    )
    args = watch, audio, [], "escritorio", profile, 2, guard
    if failure == "none":
        out = trial.measure(*args)
        assert out["counts"] == dict(
            measured_frames=1500, paired_frames=1500, raw_live_unit=7, raw_peer_unit=0
        )
        assert out["other_room_unavailable_polls"] == 10 and clock[0] == 240
    else:
        unverified = profile != "reference" and failure in (
            "unverified",
            "foreign_left",
        )
        with pytest.raises(trial.UnverifiedRestore if unverified else ValueError):
            trial.measure(*args)
    assert dev.route == trial._REF
    assert dev.writes == (
        []
        if profile == "reference"
        else [bytes(trial._PROFILES[profile]), bytes(trial._REF)]
    )
