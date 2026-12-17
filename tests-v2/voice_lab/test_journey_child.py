"""Synthetic POSIX children only. No scripts on disk and no native test binary."""

import asyncio
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from experiment import Invalid
import journey_child as child

CWD = Path(__file__).resolve().parent
BINARY = "synthetic test;never interpreted"
OK = b"test result: ok. 1 passed; 0 failed;"
FULL = OK + b" 0 ignored; 0 measured; 12 filtered out; finished in 0.27s"

# Only the executable is doubled. Use the actual pipes, process groups and
# wait4 status. No fixture string, command or output is interpreted by a shell.
PROGRAM = r"""
import os, signal, sys, time
signal.alarm(8)
assert os.getsid(0) == os.getpgrp() == os.getpid()
assert os.getcwd() == os.environ["CWD"]
assert os.read(0, 1) == b"" and "INHERITED_CANARY" not in os.environ
assert sys.argv[1:] == ["--ignored", "--exact", os.environ["TEST"], "--test-threads=1", "--nocapture"]
case = os.environ["CASE"]
if case == "busy":
    start = time.process_time_ns()
    while time.process_time_ns() - start < 100_000_000:
        pass
if case == "memory":
    buf = bytearray(16 * 1024 * 1024)
    buf[::4096] = b"x" * 4096
if case in ("silent", "closed"):
    if case == "closed":
        os.close(1)
        os.close(2)
    signal.pause()
if case == "flood":
    while True:
        os.write(1, b"x" * 8192)
os.write(1, os.environ["OUT"].encode())
os.write(2, os.environ["ERR"].encode())
sys.exit(3 if case == "failed" else 0)
"""


@pytest.fixture
def rig(monkeypatch):
    monkeypatch.setenv("INHERITED_CANARY", "forbidden")
    r = SimpleNamespace(
        children={},
        usage={},
        sent=[],
        simultaneous=0,
        waiting=asyncio.Event(),
        started=asyncio.Event(),
    )

    def spawn(argv, **kwargs):
        case = kwargs["env"]["CASE"]
        assert argv[0] == BINARY and not kwargs.get("shell")
        p = subprocess.Popen(
            [sys.executable, "-IBS", "-c", PROGRAM, *argv[1:]], **kwargs
        )
        r.children[case] = p
        r.simultaneous = max(r.simultaneous, len(r.children) - len(r.usage))
        r.started.set()
        return p

    def wait4(pid, options):
        assert options == os.WNOHANG and pid > 0
        result = os.wait4(pid, options)
        if result[0]:
            assert result[0] == pid and pid not in r.usage
            r.usage[pid] = result[2]
        else:
            r.waiting.set()
        return result

    def killpg(pid, sig):
        assert pid in {p.pid for p in r.children.values()} - r.usage.keys()
        r.sent.append((pid, sig))
        os.killpg(pid, sig)

    monkeypatch.setattr(
        child,
        "subprocess",
        SimpleNamespace(
            Popen=spawn,
            SubprocessError=subprocess.SubprocessError,
            DEVNULL=subprocess.DEVNULL,
            PIPE=subprocess.PIPE,
            STDOUT=subprocess.STDOUT,
        ),
    )
    monkeypatch.setattr(
        child,
        "os",
        SimpleNamespace(
            wait4=wait4,
            killpg=killpg,
            kill=os.kill,
            WNOHANG=os.WNOHANG,
            waitstatus_to_exitcode=os.waitstatus_to_exitcode,
        ),
    )
    yield r
    for p in r.children.values():
        assert p.returncode is not None and p.stdout.closed
        assert p.pid in r.usage
        with pytest.raises(ChildProcessError):
            os.waitpid(p.pid, os.WNOHANG)


async def invoke(case, out=b"", err=OK, *, test=child.src.TEST, count=8):
    env = dict(CWD=str(CWD), CASE=case, TEST=test, OUT=out.decode(), ERR=err.decode())
    return await child.native(BINARY, CWD, env, count, test=test)


def test_parallel_accounting_is_per_pid_and_digest_includes_stderr(rig, capsys):
    cases = ("busy", "memory", "quick", "other")
    inputs = [case.encode() + b"\r\nFJ1 complete 8\n" for case in cases]

    async def run():
        async with asyncio.timeout(6):
            return await asyncio.gather(
                *(
                    invoke(
                        case,
                        data,
                        FULL,
                        test=child.src.MARGIN_TEST if i % 2 else child.src.TEST,
                    )
                    for i, (case, data) in enumerate(zip(cases, inputs, strict=True))
                )
            )

    reports = asyncio.run(run())
    assert not rig.sent and len(rig.usage) == rig.simultaneous == 4
    for case, report, data in zip(cases, reports, inputs, strict=True):
        ru = rig.usage[rig.children[case].pid]
        child.provenance.native(report, child.CLOCK)
        assert report["cpu_user_s"] == ru.ru_utime
        assert report["cpu_sys_s"] == ru.ru_stime
        kib = (
            (ru.ru_maxrss + 1023) // 1024 if sys.platform == "darwin" else ru.ru_maxrss
        )
        assert report["child_peak_rss_kib"] == kib
        assert report["stdout_sha256"] == hashlib.sha256(data + FULL).hexdigest()
    assert reports[0]["cpu_user_s"] + reports[0]["cpu_sys_s"] >= 0.09
    assert len({(row["cpu_user_s"], row["cpu_sys_s"]) for row in reports}) > 1
    assert capsys.readouterr() == ("", "journey 8\n" * 4)


def test_exact_stream_limits(rig, capsys):
    data = b"x" * 4095 + b"\n" * 511
    result = asyncio.run(invoke("limits", data, OK))
    assert result["stdout_sha256"] == hashlib.sha256(data + OK).hexdigest()
    assert not any(capsys.readouterr())


@pytest.mark.parametrize(
    ("case", "out", "err", "code"),
    [
        ("failed", b"canary\n", OK, "fj_native"),
        ("missing", b"canary", b"", "fj_native"),
        ("forged", b"canary ", OK, "fj_native"),
        ("malformed", OK + b" canary\n", OK, "fj_native"),
        ("duplicate", OK + b"\n", OK, "fj_native"),
        ("overshoot", b"FJ1 complete 9\n", OK, "fj_native"),
        ("excess", b"x" * 4096 + b"\n", OK, "fj_stdout"),
        ("lines", b"\n" * 512, OK, "fj_stdout"),
        ("flood", b"", b"", "fj_stdout"),
    ],
)
def test_bad_stream_or_status_is_closed(rig, capsys, case, out, err, code):
    with pytest.raises(Invalid, match=f"^{code}$"):
        asyncio.run(invoke(case, out, err))
    assert not any(capsys.readouterr())


@pytest.mark.parametrize("case", ["silent", "closed"])
def test_cancel_stops_own_group_before_or_after_eof(rig, case):
    async def run():
        async with asyncio.timeout(5):
            task = asyncio.create_task(invoke(case))
            await (rig.waiting if case == "closed" else rig.started).wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(run())
    p = rig.children[case]
    assert rig.sent == [(p.pid, signal.SIGKILL)]
    assert p.returncode == -signal.SIGKILL


def test_deadline_after_eof_kills_hung_process(monkeypatch, rig):
    async def run():
        deadline = asyncio.timeout(None)

        def capture(seconds):
            assert seconds == 120 + 60 * 8
            return deadline

        async with asyncio.timeout(5):
            monkeypatch.setattr(child.asyncio, "timeout", capture)
            task = asyncio.create_task(invoke("closed"))
            await rig.waiting.wait()
            deadline.reschedule(asyncio.get_running_loop().time())
            await task

    with pytest.raises(Invalid, match="^fj_timeout$"):
        asyncio.run(run())
    assert rig.children["closed"].returncode == -signal.SIGKILL


def test_repeat_cancel_during_cleanup_preserves_sibling(monkeypatch, rig):
    wait4 = child.os.wait4
    interrupted = False

    async def run():
        def interrupt(pid, options):
            nonlocal interrupted
            if rig.sent and pid == rig.sent[0][0] and not interrupted:
                interrupted = True
                task.cancel()
                return 0, 0, None
            return wait4(pid, options)

        monkeypatch.setattr(child.os, "wait4", interrupt)
        async with asyncio.timeout(5):
            task = asyncio.create_task(invoke("closed"))
            await rig.waiting.wait()
            other = asyncio.create_task(invoke("busy"))
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert (await other)["stdout_sha256"] == hashlib.sha256(OK).hexdigest()

    asyncio.run(run())
    assert interrupted and rig.sent == [(rig.children["closed"].pid, signal.SIGKILL)]
    assert rig.children["busy"].returncode == 0


def test_invalid_batch_and_wire_test_never_spawn(rig):
    for count in (0, 81, True, 1.0):
        with pytest.raises(Invalid, match="^fj_batch$"):
            asyncio.run(invoke("invalid", count=count))
    with pytest.raises(Invalid, match="^fj_binary$"):
        asyncio.run(invoke("invalid", test="journey::live_synthetic"))
    assert not rig.children


def test_spawn_error_suppresses_diagnostics(monkeypatch, rig, capsys):
    def fail(*args, **kwargs):
        raise OSError("canary")

    monkeypatch.setattr(child.subprocess, "Popen", fail)
    with pytest.raises(Invalid, match="^fj_native$"):
        asyncio.run(invoke("invalid"))
    assert not any(capsys.readouterr())


def test_lost_status_cannot_signal_or_report_success(monkeypatch, rig):
    wait4 = child.os.wait4

    def steal(pid, options):
        result = wait4(pid, options)
        if result[0]:
            raise ChildProcessError("canary")
        return result

    monkeypatch.setattr(child.os, "wait4", steal)
    with pytest.raises(Invalid, match="^fj_native$"):
        asyncio.run(invoke("quick"))
    assert not rig.sent
