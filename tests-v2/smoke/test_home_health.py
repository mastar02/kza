"""Passive HA health checks with synthetic local Brain responses only."""

from contextlib import contextmanager
import json
import os
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

from test_watch_audio import SCRIPTS, field, watch


def reply(
    ha=b"ok",
    failures=b"0",
    stream=b"connected",
    state=1,
    extra=b"",
    service=b"nexa-brain",
    age=2048,
    losses=b"2",
    subscriptions=b"3",
):
    detail = (
        b"ha="
        + ha
        + b"; consecutive_failures="
        + failures
        + b"; voice_stream="
        + stream
        + b"; stream_losses="
        + losses
        + b"; subscribe_failures="
        + subscriptions
        + b"; voice_admitted=4"
        + extra
    )
    return (
        field(1, service)
        + field(2, b"private_version")
        + field(3, state)
        + field(4, age)
        + field(5, detail)
    )


def run(capsys, *values):
    sequence = iter(values)
    calls = []

    @contextmanager
    def connect(service):
        item = next(sequence)
        calls.append(service)

        def unary(method):
            calls.append(method)

            def call(data, **options):
                calls.append((data, options))
                if isinstance(item, BaseException):
                    raise item
                return item

            return call

        yield SimpleNamespace(unary_unary=unary)

    status = watch.collect_home(len(values), 0, connect)
    assert calls == [
        "brain",
        "/nexa.v1.BrainControlService/GetHealth",
        (b"", {"timeout": 1, "wait_for_ready": False}),
    ] * len(values)
    captured = capsys.readouterr()
    assert not captured.err and "private" not in captured.out
    rows = [json.loads(line) for line in captured.out.splitlines()]
    assert len(rows) == len(values)
    for row in rows:
        assert row.pop("v") == "home-health-v2"
        assert row.pop("ms") >= 0
    return status, rows


@pytest.mark.parametrize(
    "code",
    ["unauthorized", "forbidden", "credentials_paused"],
)
def test_denial_is_not_audio_failure_and_cannot_be_erased_by_recovery(capsys, code):
    status, rows = run(capsys, reply(code.encode(), b"135", state=2), reply())
    assert status == 3
    assert rows == [
        dict(
            brain_state=2,
            stream_losses=2,
            subscribe_failures=3,
            continuity="initial",
            brain_ms=2048,
            ha=code,
            consecutive_failures=135,
            access_denied=True,
            voice_stream="connected",
            healthy=False,
        ),
        dict(
            brain_state=1,
            stream_losses=2,
            subscribe_failures=3,
            continuity="stable",
            brain_ms=2048,
            ha="ok",
            consecutive_failures=0,
            access_denied=False,
            voice_stream="connected",
            healthy=True,
        ),
    ]


@pytest.mark.parametrize(
    "status",
    [
        dict(ha=b"disabled"),
        dict(ha=b"starting", state=2),
        dict(ha=b"stale", state=2),
        dict(ha=b"transport", failures=b"1", state=2),
        dict(ha=b"invalid_response", failures=b"2", state=2),
        dict(ha=b"http_error", failures=b"3", state=2),
        dict(state=3),
        dict(stream=b"offline", state=2),
        dict(stream=b"connecting"),
        dict(failures=b"1"),
        dict(failures=str(2**64 - 1).encode()),
    ],
)
def test_degraded_does_not_imply_denied(capsys, status):
    rc, (row,) = run(capsys, reply(**status))
    assert rc == 3 and not row["access_denied"] and not row["healthy"]
    assert row["ha"] == status.get("ha", b"ok").decode()
    assert row["voice_stream"] == status.get("stream", b"connected").decode()
    assert row["consecutive_failures"] == int(status.get("failures", b"0"))


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        b"\x8a\x00" + reply()[1:],
        field(1, b"nexa-brain") + field(3, 1),
        field(1, b"nexa-brain") + field(5, b"ha=forbidden"),
        reply(service=b"nexa-audiod"),
        reply(ha=b"private_detail"),
        reply(ha=b"ok\nprivate"),
        reply(stream=b"offline\nprivate"),
        reply(stream=b"private"),
        reply(losses=b"-1"),
        reply(subscriptions=b"00"),
        reply(losses=str(2**64).encode()),
        reply(subscriptions=str(2**64).encode()),
        reply().replace(b"stream_losses=", b"voice_lossesx="),
        reply().replace(b"subscribe_failures=", b"subscribe_xxxxxxxx="),
        reply(extra=b"; stream_losses=2"),
        reply(extra=b"; subscribe_failures=2"),
        reply(failures=b"-1"),
        reply(failures=b"00"),
        reply(failures=b"0\n"),
        reply(failures=str(2**64).encode()),
        reply(state=0),
        reply(state=4),
        reply(state=b"\x01"),
        reply(extra=b"; ha=private"),
        reply(extra=b"; voice_stream=connected"),
        reply(extra=b"; consecutive_failures=0"),
        reply(extra=b"; extra=private"),
        reply(extra=b"; x=" + b"1" * 5000),
        reply().replace(b"ha=ok", b"xx=ok"),
        reply().replace(b"voice_stream=", b"voice_prefix="),
        reply() + field(1, b"nexa-brain"),
        reply() + field(5, b"private"),
        reply() + field(6, 7),
        reply()[:-1],
    ],
)
def test_unknown_data_cannot_turn_green_or_expose_a_detail(capsys, bad):
    rc, rows = run(capsys, bad)
    assert rc == 1 and rows == [{"error": True, "cause": "payload"}]


def test_only_a_healthy_uninterrupted_series_passes(capsys):
    good = reply(extra=b"; extra_counter=5")
    rc, rows = run(capsys, good, good)
    assert not rc and all(row["healthy"] for row in rows)
    failure = RuntimeError("private_transport")
    rc, rows = run(capsys, failure, good, b"private")
    assert rc == 3
    assert rows[0] == {"error": True, "cause": "brain_rpc"}
    assert rows[1]["healthy"]
    assert rows[2] == {"error": True, "cause": "payload"}


@pytest.mark.parametrize(
    "args",
    [[], ["1"], ["0", "2"], ["01", "1"], ["8642", "1"], ["1", "3601"], ["1", "2", "3"]],
)
def test_parser_rejects_invalid_bounds_before_opening_any_channel(monkeypatch, args):
    monkeypatch.setitem(sys.modules, "grpc", SimpleNamespace())
    monkeypatch.setattr(sys, "argv", ["watch_audio.py", "home-health", *args])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPTS / "watch_audio.py"), run_name="__main__")
    assert exc.value.code == 2


def test_only_local_read_and_no_service_metadata(monkeypatch, capsys):
    called = []

    @contextmanager
    def connect(target, *, options):
        called.append(target)
        assert ("grpc.use_local_subchannel_pool", 1) in options
        yield SimpleNamespace(unary_unary=lambda _: lambda *a, **kw: reply())

    monkeypatch.setitem(sys.modules, "grpc", SimpleNamespace(insecure_channel=connect))
    monkeypatch.setattr(sys, "argv", ["watch_audio.py", "home-health", "1", "1"])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPTS / "watch_audio.py"), run_name="__main__")
    assert exc.value.code == 0
    assert called == [f"unix:///run/user/{os.getuid()}/nexa/brain.sock"]
    assert json.loads(capsys.readouterr().out)["healthy"] is True


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ([], "home-health 1 10"),
        (["--once"], "home-health 1 10"),
        (["--samples", "3", "--interval", "25"], "home-health 3 25"),
        (["--samples", "8641", "--interval", "3600"], "home-health 8641 3600"),
        (["--interval", "3700"], ""),
        (["--samples", "1", "--once"], ""),
        (["--samples", "2 2"], ""),
        (["--host", "-option"], ""),
    ],
)
def test_shell_mode_opens_only_one_bounded_probe(args, expected, tmp_path):
    fake = tmp_path / "ssh"
    fake.write_text("#!/bin/sh\nprintf '%s\\n' \"$*\"\nexit 3\n")
    fake.chmod(0o700)
    result = subprocess.run(
        ["/bin/bash", SCRIPTS / "watch-audiod-arch.sh", "--home-health", *args],
        env={"PATH": f"{tmp_path}:/bin:/usr/bin"},
        capture_output=True,
        timeout=5,
        text=True,
    )
    if expected:
        assert result.returncode == 3
        assert result.stdout.count("\n") == 1
        assert result.stdout.rstrip().endswith("/python -IB - " + expected)
    else:
        assert result.returncode == 2 and not result.stdout


@pytest.mark.parametrize(
    ("change", "continuity"),
    [
        (dict(losses=b"3"), "loss"),
        (dict(subscriptions=b"5"), "loss"),
        (dict(losses=b"5", subscriptions=b"9"), "loss"),
        (dict(age=23), "reset"),
        (dict(losses=b"0", subscriptions=b"5"), "reset"),
        (dict(subscriptions=b"1"), "reset"),
        (dict(losses=str(2**64 - 1).encode()), "saturated"),
        (dict(subscriptions=str(2**64 - 1).encode()), "saturated"),
    ],
)
def test_failure_between_healthy_polls_survives_recovery(capsys, change, continuity):
    rc, rows = run(capsys, reply(), reply(**change), reply(**change))
    assert rc == 3
    assert rows[0]["continuity"] == "initial" and rows[0]["healthy"]
    assert rows[1]["ha"] == "ok" and rows[1]["voice_stream"] == "connected"
    assert not rows[1]["healthy"] and rows[1]["continuity"] == continuity
    assert rows[1]["stream_losses"] == int(change.get("losses", 2))
    assert rows[1]["subscribe_failures"] == int(change.get("subscriptions", 3))
    assert rows[2]["continuity"] == (
        "saturated" if continuity == "saturated" else "stable"
    )
    assert rows[2]["healthy"] is (continuity != "saturated")
    assert not any(row["access_denied"] for row in rows)


def test_transport_error_does_not_clear_the_last_good_counters(capsys):
    rc, rows = run(
        capsys, reply(), RuntimeError("private"), b"malformed", reply(losses=b"9")
    )
    assert rc == 3
    assert rows[1]["cause"] == "brain_rpc" and rows[2]["cause"] == "payload"
    assert rows[3]["continuity"] == "loss" and not rows[3]["healthy"]


def test_missing_baseline_cannot_hide_saturation(capsys):
    rc, (row,) = run(capsys, reply(losses=str(2**64 - 1).encode()))
    assert rc == 3 and row["continuity"] == "saturated" and not row["healthy"]


@pytest.mark.parametrize(
    ("args", "expected"), [(["0", "1"], 2), (["1", "0"], 2), (["1", "1"], 1)]
)
def test_bad_bounds_and_missing_grpc_have_distinct_exit_codes(
    monkeypatch, capsys, args, expected
):
    monkeypatch.setitem(sys.modules, "grpc", None)
    monkeypatch.setattr(sys, "argv", ["watch_audio.py", "home-health", *args])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(SCRIPTS / "watch_audio.py"), run_name="__main__")
    assert exc.value.code == expected
    out = capsys.readouterr()
    assert not out.out and not out.err
