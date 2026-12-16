"""Synthetic UDS channel and clock. No sockets, wall-clock sleep or external input."""

from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import runpy
import struct
import sys
from types import SimpleNamespace

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "deploy/nexa"
SPEC = spec_from_file_location("quiet_levels", SCRIPTS / "quiet_levels.py")
qd = module_from_spec(SPEC)
SPEC.loader.exec_module(qd)

EPOCH = 1_800_000_000_000
ARGS = ["--pc2-10min"]
ROOMS = (b"escritorio", b"cocina", b"living", b"hall")
SECRET = b"internal_message_never_return"


def varint(n):
    encoded = bytearray()
    while n >= 128:
        encoded.append(128 | (n & 127))
        n >>= 7
    encoded.append(n)
    return bytes(encoded)


def field(tag, value):
    if isinstance(value, dict):
        value = message(value)
    if type(value) is bytes:
        return varint(tag << 3 | 2) + varint(len(value)) + value
    if type(value) is float:
        return varint(tag << 3 | 5) + struct.pack("<f", value)
    return varint(tag << 3) + varint(value)


def message(data):
    return b"".join(field(k, v) for k, v in data.items())


def snapshot(i, edit=None, *, frozen=False):
    stamp = EPOCH + i * 1000
    header = {1: stamp - 15, 4: 2000, 5: 1}
    rows = []
    blocks = 2 if frozen else 2 + i // 60
    levels = [
        None,
        i,
        (0, 0.25, 0.5, 130.5, 131, 511.75, 512, 32768)[i % 8],
        0,
    ]
    for k, name in enumerate(ROOMS):
        frames = 500_000 + 25 * i // 2
        pc = {
            1: blocks * 750,
            2: blocks * 8,
            3: blocks * 4,
            4: blocks * 2,
            5: blocks * 2,
            6: blocks,
            7: blocks,
            11: {1: blocks * 4, 2: blocks * 4, 5: blocks * k, 6: blocks * k},
        }
        row = {
            1: name,
            2: SECRET,
            3: SECRET,
            4: 2,
            6: frames,
            7: 1,
            8: stamp - 20 - k,
            10: 20 + k,
            11: 2,
            15: 1,
            16: {1: 100, 2: 10, 11: frames - 3, 12: 2, 18: 10},
            17: {1: 0.1, 2: 0.4, 3: 500},
            18: pc,
        }
        if not i:
            row[5] = 1.0  # Baseline is deliberately unlike the following levels.
        elif levels[k] is not None:
            row[5] = levels[k] / 32768
        rows.append(row)
    if edit:
        edit(header, rows)
    # Force matching by room rather than repeated-field position.
    if i % 2:
        rows.reverse()
    return message(header) + b"".join(field(3, row) for row in rows)


class Clock:
    def __init__(self):
        self.ns = 0
        self.sleeps = 0

    def monotonic_ns(self):
        return self.ns

    def time_ns(self):
        return EPOCH * 1_000_000 + self.ns

    def sleep(self, seconds):
        assert 0 < seconds <= 1
        self.ns += round(seconds * 1e9)
        self.sleeps += 1


class Channel:
    def __init__(self, read):
        self.clock = Clock()
        self.read = read
        self.calls = self.methods = 0

    def unary_unary(self, path):
        self.methods += 1
        assert path == "/nexa.v1.AudioService/GetMicrophones"

        def rpc(body, *, timeout, wait_for_ready, metadata):
            assert body == b"" and timeout == 0.75 and wait_for_ready is False
            assert metadata == (("x-nexa-probe-coverage", "pc2"),)
            i = self.calls
            self.calls += 1
            assert self.clock.ns == i * 1_000_000_000
            self.clock.ns += 5_000_000
            return self.read(i)

        return rpc

    def run(self):
        return qd.main(ARGS, connect=lambda: nullcontext(self), clock=self.clock)


@pytest.mark.parametrize("with_faults", [False, True])
def test_one_opt_in_rpc_per_tick_and_only_final_room_aggregates(capsys, with_faults):
    def extend(_, rows):
        for k, row in enumerate(rows):
            row[19] = {1: 13, 2: 1, 3: 2} if k else {}

    channel = Channel(lambda i: snapshot(i, extend if with_faults else None))
    assert channel.run() == 0
    assert (channel.methods, channel.calls, channel.clock.sleeps) == (1, 601, 600)
    out, err = capsys.readouterr()
    assert not err and out.count("\n") == 1 and SECRET.decode() not in out
    zero = dict(n=600, zeros=600, ge_131=0, ge_512=0, p10=0, p50=0, p90=0, p95=0, p99=0)
    assert json.loads(out) == {
        "escritorio": dict(**zero, delta_quiet_no_speech=0, delta_measured_frames=7500),
        "cocina": dict(
            n=600,
            zeros=0,
            ge_131=470,
            ge_512=89,
            p10=60,
            p50=300,
            p90=540,
            p95=570,
            p99=594,
            delta_quiet_no_speech=10,
            delta_measured_frames=7500,
        ),
        "living": dict(
            n=600,
            zeros=75,
            ge_131=300,
            ge_512=150,
            p10=0,
            p50=131,
            p90=32768,
            p95=32768,
            p99=32768,
            delta_quiet_no_speech=20,
            delta_measured_frames=7500,
        ),
        "hall": dict(**zero, delta_quiet_no_speech=30, delta_measured_frames=7500),
    }


@pytest.mark.parametrize(
    "edit",
    [
        lambda h, r: r.pop(),
        lambda h, r: r.append(r[0]),
        lambda h, r: r[2].update({1: SECRET}),
        lambda h, r: h.pop(5),
        lambda h, r: h.update({5: 0}),
        lambda h, r: h.update({5: 2}),
        lambda h, r: h.update({5: 1 << 32}),
        lambda h, r: h.update({2: 1}),
        lambda h, r: h.update({4: 4000}),
        lambda h, r: h.update({1: EPOCH + 1050}),
        lambda h, r: h.update({1: EPOCH - 100}),
        lambda h, r: r[1].update({4: 3}),
        lambda h, r: r[1].update({4: 4}),
        lambda h, r: r[1].update({4: 5}),
        lambda h, r: r[1].update({9: 1}),
        lambda h, r: r[1].pop(10),
        lambda h, r: r[1].update({10: 2000, 8: EPOCH - 1000}),
        lambda h, r: r[1].update({10: 1111, 8: EPOCH - 111}),
        lambda h, r: r[1].update({10: 19}),
        lambda h, r: r[2].pop(8),
        lambda h, r: r[2].update({6: 500_000}),
        lambda h, r: r[2].update({6: 500_033}),
        lambda h, r: r[2].update({6: 3}),
        lambda h, r: r[2].update({7: 0}),
        lambda h, r: r[2].update({7: 2}),
        lambda h, r: r[2].update({11: 1}),
        lambda h, r: r[2].update({15: 0}),
        lambda h, r: r[0].update({5: float("nan")}),
        lambda h, r: r[0].update({5: float("inf")}),
        lambda h, r: r[0].update({5: -0.01}),
        lambda h, r: r[0].update({5: 1.01}),
        lambda h, r: r[0].update({5: bytes(4)}),
        lambda h, r: r[0].pop(16),
        lambda h, r: r[0][16].update({2: 9}),
        lambda h, r: r[0][16].update({16: 1}),
        lambda h, r: r[0][16].update({11: 500_099}),
        lambda h, r: r[0][16].update({2: 1.0}),
        lambda h, r: r[0][16].update({1: (1 << 64) - 1}),
        lambda h, r: r[0][17].update({1: float("nan")}),
        lambda h, r: r[0][17].update({3: 15000}),
        lambda h, r: r[0].update({19: {1: 300_000, 3: 300_000}}),
        lambda h, r: r[0].update({19: {2: 500_033}}),
        lambda h, r: r[0].update({19: {4: 1}}),
        lambda h, r: r[0].update({19: 1}),
        lambda h, r: r[0].update({20: 0}),
        lambda h, r: r[3].pop(18),
        lambda h, r: r[3][18].pop(11),
        lambda h, r: r[3][18].update({11: SECRET}),
        lambda h, r: r[3][18].update({1: 0}),
        lambda h, r: r[3][18].update({1: 750}),
        lambda h, r: r[3][18].update({1: 751}),
        lambda h, r: r[3][18].update({1: 270000}),
        lambda h, r: r[3][18].update({1: 3000}),
        lambda h, r: r[3][18].update({2: 17}),  # Counters moved inside a sealed block.
        lambda h, r: r[3][18].update({1: 2250, 2: 15}),
        lambda h, r: r[3][18].update({1: 2250, 2: 770}),
        lambda h, r: r[3][18].update({1: 2250, 4: 5}),
        lambda h, r: r[3][18][11].update({6: 7}),
        lambda h, r: r[3][18][11].update({5: 5, 6: 5}),
        lambda h, r: r[3][18][11].update({6: b""}),
        lambda h, r: r[3][18].update({1: 2250, 11: {1: 9, 2: 9, 5: 7, 6: 7}}),
        lambda h, r: r[3][18].update({1: 2250, 11: {1: 8, 2: 8, 5: 7, 6: 7}}),
    ],
)
def test_abort_at_first_unwitnessed_or_inconsistent_room(edit, capsys):
    channel = Channel(lambda i: snapshot(i, edit if i else None))
    assert channel.run() == 1
    assert channel.calls == 2
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "invalid",
    [
        b"",
        b"\x80",
        b"\x08\x80\x00",
        b"X" * 65537,
        snapshot(1) + field(5, 1),
        snapshot(1) + field(6, SECRET),
        snapshot(1) + b"\x1a\x81\x00x",
        snapshot(0),
        snapshot(2),
        SECRET,
        None,
    ],
)
def test_duplicate_replayed_or_malformed_reply_is_not_reported(invalid, capsys):
    channel = Channel(lambda i: snapshot(0) if not i else invalid)
    assert channel.run() == 1
    assert channel.calls == 2
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("fault", ["rpc", "pause", "timeout", "interrupt", "frozen"])
def test_last_poll_can_still_abort_without_leaking_or_retrying(fault, capsys):
    def read(i):
        if i == 600:
            if fault == "rpc":
                raise RuntimeError(SECRET)
            if fault == "interrupt":
                raise KeyboardInterrupt(SECRET)
            if fault == "pause":
                return snapshot(i, lambda h, r: r[2].pop(18))
            if fault == "timeout":
                channel.clock.ns += 1_000_000_000
        return snapshot(i, frozen=fault == "frozen")

    channel = Channel(read)
    assert channel.run() == 1
    assert channel.calls == 601
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("args", [[], ["private-starts"], [*ARGS, "extra"], ARGS])
def test_cli_has_one_fixed_audio_uds_and_explicit_mode(args, monkeypatch, capsys):
    opened = []

    def connect(target, *, options):
        opened.append(target)
        assert ("grpc.default_authority", "localhost") in options
        raise RuntimeError(SECRET)

    monkeypatch.setitem(sys.modules, "grpc", SimpleNamespace(insecure_channel=connect))
    monkeypatch.setattr(sys, "argv", ["quiet_levels.py", *args])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPTS / "quiet_levels.py"), run_name="__main__")
    if args == ARGS:
        assert exc.value.code == 1
        assert opened == [f"unix:///run/user/{os.getuid()}/nexa/audio.sock"]
    else:
        assert exc.value.code == 2
        assert not opened
    assert capsys.readouterr() == ("", "")


def test_stdin_bundle_uses_supplied_reader_only(monkeypatch, capsys):
    source = (SCRIPTS / "quiet_levels.py").read_bytes()
    monkeypatch.delitem(sys.modules, "watch_audio", raising=False)
    namespace = {"__name__": "isolated_probe", "__file__": "<stdin>"}
    with pytest.raises(SystemExit) as exc:
        exec(compile(source, "<stdin>", "exec"), namespace)
    assert exc.value.code == 1
    monkeypatch.setitem(sys.modules, "watch_audio", qd.watch)
    exec(compile(source, "<stdin>", "exec"), namespace)
    channel = Channel(snapshot)
    assert (
        namespace["main"](
            ARGS, connect=lambda: nullcontext(channel), clock=channel.clock
        )
        == 0
    )
    out, err = capsys.readouterr()
    assert not err and json.loads(out)["cocina"]["n"] == 600


def test_sealed_blocks_cannot_outpace_capture_even_with_monotone_totals(capsys):
    def read(i):
        def edit(header, rows):
            rows[0][18][1] += i * 750

        return snapshot(i, edit)

    channel = Channel(read)
    assert channel.run() == 1
    assert channel.calls == 3
    assert capsys.readouterr() == ("", "")


def test_one_pending_endpoint_can_close_across_a_block_boundary():
    def read(i, newly_closed):
        def edit(header, rows):
            block = rows[3][18]
            block[1] += i * 750
            block[11][2] -= 2 - newly_closed
            block[11][6] -= 2 - newly_closed

        return snapshot(i, edit)

    first = qd._snapshot(read(0, 0), EPOCH, EPOCH, 0, None, {})
    assert qd._snapshot(read(1, 1), EPOCH + 1000, EPOCH + 1000, *first[:3])
    with pytest.raises(ValueError):
        qd._snapshot(read(1, 2), EPOCH + 1000, EPOCH + 1000, *first[:3])


def test_explicit_empty_starts_is_consent_and_not_an_absent_grant(capsys):
    def edit(header, rows):
        for row in rows:
            row[18] = {1: row[18][1], 11: {}}

    channel = Channel(lambda i: snapshot(i, edit))
    assert channel.run() == 0
    out, err = capsys.readouterr()
    assert not err and all(
        row["delta_quiet_no_speech"] == 0 for row in json.loads(out).values()
    )


def test_scheduler_never_catches_up_with_a_burst_after_a_gap(capsys):
    channel = Channel(snapshot)
    channel.clock.sleep = lambda seconds: setattr(channel.clock, "ns", 1_500_000_000)
    assert channel.run() == 1
    assert channel.calls == 1
    assert capsys.readouterr() == ("", "")


def test_failure_closing_channel_still_suppresses_entire_report(capsys):
    channel = Channel(snapshot)

    class BrokenClose:
        def __enter__(self):
            return channel

        def __exit__(self, *args):
            raise RuntimeError(SECRET)

    assert qd.main(ARGS, connect=BrokenClose, clock=channel.clock) == 1
    assert channel.calls == 601
    assert capsys.readouterr() == ("", "")
