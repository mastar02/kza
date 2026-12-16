"""Artificial protobufs and isolated transports for the passive read-only probe."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import struct
import subprocess
from tempfile import TemporaryDirectory

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "deploy/nexa"
SPEC = spec_from_file_location("watch_audio", SCRIPTS / "watch_audio.py")
watch = module_from_spec(SPEC)
SPEC.loader.exec_module(watch)


def encode(n):
    buf = bytearray()
    while n >= 128:
        buf.append(128 | (n & 127))
        n >>= 7
    buf.append(n)
    return bytes(buf)


def field(tag, value):
    if type(value) is bytes:
        return encode(tag << 3 | 2) + encode(len(value)) + value
    if type(value) is float:
        return encode(tag << 3 | 5) + struct.pack("<f", value)
    return encode(tag << 3) + encode(value)


def health(service, ms=200, state=1, omit=None, extra=b""):
    brain = service == b"nexa-brain"
    keys = watch.BRAIN if brain else watch.AUDIO
    detail = b"private_do_not_return; token=private_do_not_return"
    if brain:
        detail += b"; voice_stream=connected"
    for i, name in enumerate(keys):
        if name != omit:
            detail += f"; {name}={i}".encode()
    return field(1, service) + field(3, state) + field(4, ms) + field(5, detail + extra)


def mic(room=b"escritorio", rms=0.02, state=2, age=30, more=b"", wake_extra=b""):
    data = (
        field(1, room)
        + field(2, b"private_do_not_return")
        + field(3, b"private_do_not_return")
    )
    data += field(4, state) + field(5, rms) + field(6, 123456) + field(7, 1)
    data += field(8, 135790) + field(9, 0)
    if age is not None:
        data += field(10, age)
    data += (
        field(11, 1)
        + field(14, 1)
        + field(16, field(1, 25) + field(7, 3) + field(10, 7) + wake_extra)
    )
    data += field(17, b"private_do_not_return")
    return field(3, data + more)


def coverage(n=750, p=11, q=8, both=3, a=4, b=1, pair=2, ca=1, cb=2, cab=1):
    values = (n, p, q, both, a, b, pair, ca, cb, cab)
    return b"".join(field(i, v) for i, v in enumerate(values, 1) if v)


def pc_client(snapshot):
    class Client:
        def unary_unary(self, path):
            assert path == "/nexa.v1.AudioService/GetMicrophones"

            def call(body, *, timeout, wait_for_ready, metadata):
                assert not body and timeout == 2 and not wait_for_ready
                assert metadata == (("x-nexa-probe-coverage", "pc1"),)
                if isinstance(snapshot, Exception):
                    raise snapshot
                return snapshot

            return call

    def connect(name):
        assert name == "audio"
        return nullcontext(Client())

    return connect


def test_private_wake_coverage_is_opt_in_and_missing_is_not_zero(capsys):
    empty = field(18, field(1, 1500))
    block = field(18, coverage())
    rows = [mic(name, more=block) for name in watch.ROOMS]
    full = b"".join(rows)
    assert watch.private_coverage(pc_client(full)) == 0
    output = capsys.readouterr()
    assert not output.err and "private" not in output.out
    assert json.loads(output.out) == {
        name.decode(): watch.coverage_block(coverage()) for name in watch.ROOMS
    }
    assert watch.private_coverage(pc_client(mic() + b"".join(rows[1:]))) == 3
    assert json.loads(capsys.readouterr().out)["escritorio"] is None
    snap = mic(more=empty) + b"".join(rows[1:])
    assert watch.private_coverage(pc_client(snap)) == 0
    quiet = json.loads(capsys.readouterr().out)["escritorio"]
    assert quiet["measured_frames"] == 1500 and quiet["probe_frames"] == 0
    # The passive public monitor cannot accidentally forward an opt-in value.
    assert observe(full + field(5, 1)) == observe(
        b"".join(mic(room) for room in watch.ROOMS) + field(5, 1)
    )


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        coverage(n=749),
        coverage(p=600, q=152, both=1),
        coverage(both=9),
        coverage(a=8),
        coverage(b=4),
        coverage(pair=6),
        coverage() + field(1, 750),
        coverage() + field(11, b"private"),
        field(1, b"private"),
        field(1, 1 << 64),
        bytes([8, 128]),
    ],
)
def test_private_wake_coverage_rejects_inconsistent_blocks(bad):
    with pytest.raises((ValueError, IndexError)):
        watch.coverage_block(bad)


def test_private_wake_coverage_failure_is_silent(capsys):
    block = field(18, coverage())
    rest = b"".join(mic(name) for name in watch.ROOMS[1:])
    for payload in (
        RuntimeError("private"),
        rest,
        mic(more=block + block) + rest,
        mic(more=block, age=2000) + rest,
        mic(more=block, state=4) + rest,
        mic(b"private", more=block) + rest,
        mic(more=block) + mic() + rest,
    ):
        assert watch.private_coverage(pc_client(payload)) == 1
        assert capsys.readouterr() == ("", "")


def observe(rooms, before=None, after=None, brain=None):
    regular = health(b"nexa-audiod")
    replies = iter([before or regular, after or regular])
    return watch.observe(
        lambda: watch.fields(next(replies)),
        lambda: watch.fields(rooms),
        lambda: watch.fields(brain or health(b"nexa-brain")),
    )


def test_guard_extension_uses_numeric_tags_only_and_old_rooms_stay_unknown():
    values = [1810, 522, 269, 9, 12, 6, 5, 420, 85, 70]
    extra = field(9, 21) + b"".join(field(n, v) for n, v in enumerate(values, 11))
    extra += field(21, b"private_do_not_return")
    data = observe(mic(wake_extra=extra) + mic(b"hall") + field(5, 1))
    assert "guard" not in data["rooms"]["hall"]
    assert data["rooms"]["escritorio"]["guard"] == {
        "normal": 1810,
        "strict": 522,
        "cooldown": 269,
        "strict_blocked": 9,
        "cooldown_blocked": 12,
        "strict_blocked_voice": 6,
        "cooldown_blocked_voice": 5,
        "normal_voice": 420,
        "strict_voice": 85,
        "cooldown_voice": 70,
    }
    assert "private_do_not_return" not in json.dumps(data)


@pytest.mark.parametrize(
    "invalid",
    [
        field(11, 10) + field(11, 20),
        field(13, b"private_do_not_return"),
        field(12, 3) + field(14, 1),
        field(9, 2) + field(13, 1) + field(15, 2),
        field(12, 1) + field(16, 1),
        field(13, 5) + field(20, 6),
        field(9, 1) + field(13, 5) + field(15, 1) + field(17, 1),
    ],
)
def test_guard_invalid_projection_cannot_be_reported_as_a_healthy_snapshot(invalid):
    with pytest.raises(ValueError):
        observe(mic(wake_extra=invalid) + field(5, 1))


def test_projects_only_expected_typed_fields_and_preserves_missing_rooms():
    data = observe(mic() + mic(b"hall", 0.0, 4, None) + field(5, 0))
    assert data["listeners"] == 0 and data["connected"] is True
    assert set(data["rooms"]) == {"hall", "escritorio"}
    assert data["rooms"]["escritorio"] == {
        "state": 2,
        "signal": True,
        "age_ms": 30,
        "frames": 123456,
        "stale": False,
        "recoveries": 1,
        "failed": 1,
        "bad": True,
        "detected": 25,
        "silent": 0,
        "incomplete": 0,
        "yielded": 0,
        "selected": 0,
        "published": 0,
        "dropped": 3,
        "recovered": 0,
        "guard_frames": 0,
        "playback_frames": 7,
    }
    assert data["rooms"]["hall"]["age_ms"] is None
    assert data["rooms"]["hall"]["signal"] is False
    assert data["brain"]["stale_captures"] == 9
    assert data["audio"]["playbacks_failed"] == 9
    assert not any(
        t in json.dumps(data) for t in ("private_do_not_return", "token", "135790")
    )


@pytest.mark.parametrize(
    "message",
    [
        mic(),
        mic() + mic() + field(5, 1),
        mic(b"office") + field(5, 1),
        mic(rms=float("nan")) + field(5, 1),
        mic(state=6) + field(5, 1),
        mic(more=field(1, b"hall")) + field(5, 1),
        field(5, 1 << 32),
        field(5, 1) * 2,
        field(5, 1) + b"\x1a\x40abc",
        b"\x80" * 11,
    ],
)
def test_no_false_success_for_malformed_snapshots(message):
    with pytest.raises((ValueError, KeyError, IndexError, struct.error)):
        observe(message)


@pytest.mark.parametrize(
    "override",
    [
        dict(after=health(b"nexa-audiod", ms=1)),
        dict(before=health(b"nexa-audiod", omit="capture_dc_runs")),
        dict(brain=health(b"nexa-audiod")),
        dict(brain=health(b"nexa-brain", extra=b"; voice_stream=offline")),
        dict(brain=health(b"nexa-brain", extra=b"; queue_full=0")),
        dict(brain=health(b"nexa-brain", state=4)),
    ],
)
def test_restart_missing_gauge_or_repeated_counter_is_unknown(override):
    with pytest.raises((ValueError, KeyError)):
        observe(mic() + field(5, 1), **override)


def test_retry_is_a_new_sample_without_journal_or_voice_rpc(capsys, monkeypatch):
    paths = []

    class Client:
        def unary_unary(self, name):
            paths.append(name)

            def call(request, **options):
                assert request == b""
                assert options == {"timeout": 1, "wait_for_ready": False}
                if name == "/nexa.v1.AudioService/GetHealth":
                    return health(b"nexa-audiod")
                if name == "/nexa.v1.AudioService/GetMicrophones":
                    return mic() + field(5, 1)
                assert name == "/nexa.v1.BrainControlService/GetHealth"
                return health(b"nexa-brain")

            return call

    def forbidden(*_):
        pytest.fail("should not be called in sample mode")

    monkeypatch.setattr(watch, "command", forbidden)
    assert watch.collect(1, 10, lambda _: nullcontext(Client())) == 0
    record = json.loads(capsys.readouterr().out)
    assert len(paths) == 3 and record["v"] == 1 and record["ms"] >= 0
    assert record["rooms"]["escritorio"]["frames"] == 123456

    clock = [0]

    def now():
        return clock[0]

    def wait(seconds):
        clock[0] += round(seconds * 1e9)

    def read():
        clock[0] += 15_000_000
        if clock[0] < 1e9:
            raise ValueError("private_do_not_return")
        return observe(mic() + field(5, 1))

    assert watch.series(3, 10, read, now=now, wait=wait) == 3
    output = capsys.readouterr()
    assert not output.err and "private_do_not_return" not in output.out
    rows = list(map(json.loads, output.out.splitlines()))
    assert [r["ms"] for r in rows] == [0, 10000, 20000]
    assert rows[0] == {"v": 1, "ms": 0, "error": True, "cause": "payload"}
    assert clock[0] == 20_015_000_000
    assert watch.series(1, 10, lambda: 1 / 0, now=now, wait=wait) == 1
    assert json.loads(capsys.readouterr().out) == {
        "v": 1,
        "ms": 0,
        "error": True,
        "cause": "transport",
    }


@pytest.mark.parametrize(
    "cause",
    ["audio_rpc", "brain_rpc", "microphones_rpc", "restart", "payload", "transport"],
)
def test_each_poll_reconnects_and_exposes_only_closed_error_causes(capsys, cause):
    opened, closed = [], []

    class Client:
        def __init__(self, name, fail):
            self.name, self.fail, self.calls = name, fail, 0

        def unary_unary(self, path):
            def rpc(*args, **kwargs):
                self.calls += 1
                mic_call = path.endswith("GetMicrophones")
                key = "microphones_rpc" if mic_call else self.name + "_rpc"
                if self.fail:
                    if key == cause:
                        raise RuntimeError("private_do_not_return")
                    if cause == "restart" and self.calls == 3:
                        return health(b"nexa-audiod", ms=10)
                    if cause == "payload":
                        return b"\x80"
                if mic_call:
                    return mic() + field(5, 1)
                return health(b"nexa-brain" if self.name == "brain" else b"nexa-audiod")

            return rpc

    @contextmanager
    def connect(name):
        opened.append(name)
        try:
            if cause == "transport" and len(opened) == 2:
                raise RuntimeError("private_do_not_return")
            yield Client(name, len(opened) <= 2)
        finally:
            closed.append(name)

    assert watch.collect(2, 0, connect) == 3
    output = capsys.readouterr()
    assert not output.err and "private_do_not_return" not in output.out
    failed, recovered = map(json.loads, output.out.splitlines())
    assert failed["cause"] == cause and failed["error"] is True
    assert recovered["connected"] and recovered["rooms"]["escritorio"]["state"] == 2
    assert opened == ["audio", "brain"] * 2 and closed == ["brain", "audio"] * 2


@pytest.mark.parametrize("failed", ["audio", "brain"])
def test_unix_reconnects_on_the_next_poll_without_waiting_for_backoff(capsys, failed):
    grpc = pytest.importorskip("grpc")
    # A real, private Unix socket is absent for just the first poll. Keep
    # a stale channel alive as if another client were still using this UDS.
    with TemporaryDirectory(dir="/tmp") as d, ThreadPoolExecutor(2) as pool:
        paths = {name: Path(d) / name for name in ("audio", "brain")}
        servers = {}
        calls = []

        def handler(name, reply):
            def read(request, context):
                calls.append((name, request))
                return reply

            return grpc.unary_unary_rpc_method_handler(read)

        def start(name):
            server = grpc.server(pool)
            routes = {
                "GetHealth": handler(
                    name,
                    health(b"nexa-" + (b"audiod" if name == "audio" else b"brain")),
                )
            }
            if name == "audio":
                routes["GetMicrophones"] = handler("mic", mic() + field(5, 1))
            service = "AudioService" if name == "audio" else "BrainControlService"
            server.add_generic_rpc_handlers(
                (grpc.method_handlers_generic_handler("nexa.v1." + service, routes),)
            )
            assert server.add_insecure_port("unix://" + str(paths[name]))
            server.start()
            servers[name] = server

        opened = 0

        @contextmanager
        def connect(name):
            nonlocal opened
            opened += 1
            if opened == 3:
                start(failed)
            with watch.local_channel(grpc, paths[name]) as channel:
                yield channel

        try:
            start("audio" if failed == "brain" else "brain")
            with grpc.insecure_channel(
                "unix://" + str(paths[failed]),
                options=[("grpc.default_authority", "localhost")],
            ) as stale:
                with pytest.raises(grpc.RpcError):
                    stale.unary_unary("/test/Health")(b"", timeout=1)
                assert watch.collect(2, 0, connect) == 3
        finally:
            for server in servers.values():
                server.stop(0).wait(timeout=2)
    output = capsys.readouterr()
    assert "private_do_not_return" not in output.out
    previous, current = map(json.loads, output.out.splitlines())
    assert previous["cause"] == failed + "_rpc"
    assert current["connected"] and current["rooms"]["escritorio"]["frames"] == 123456
    expected = [(name, b"") for name in ("audio", "mic", "audio", "brain")]
    assert calls == (expected[:-1] if failed == "brain" else []) + expected


@pytest.mark.parametrize(
    "opts",
    [
        ["--samples", "0"],
        ["--samples", "8642"],
        ["--once", "--samples", "1"],
        ["--interval", "3601", "--samples", "2"],
        ["--samples", "1.1"],
        ["--samples", "3", "--host", "--bad"],
        ["--interval", ""],
        ["--samples", ""],
        ["--samples", "001"],
        ["--samples", "11 2"],
    ],
)
def test_bad_arguments_fail_before_ssh(opts, tmp_path):
    done = subprocess.run(
        ["/bin/bash", SCRIPTS / "watch-audiod-arch.sh", *opts],
        env={"PATH": str(tmp_path)},
        capture_output=True,
        timeout=3,
    )
    assert done.returncode == 2 and not done.stdout
