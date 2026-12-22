"""AR372. Only synthetic files and a subprocess double, including failure paths."""

import hashlib
import os
from pathlib import Path
import subprocess

import pytest

import array_house_exec as run
from experiment import Invalid

BODY = b"opaque input\x00\n"
OUTPUT = b"opaque result\xff\n"
SUMMARY = (
    b"test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; "
    b"7 filtered out; finished in 0.68s\n"
)
NORMAL = b"\nrunning 1 test\n.\n" + SUMMARY + b"\n"


@pytest.fixture
def harness(tmp_path, monkeypatch):
    assert run.BINARY == (
        "target/release/build/nexa-brain/99f236c716e65cbf/out/"
        "array_brain-99f236c716e65cbf"
    )
    assert run.PIN == "21ff1c65303f8bdaf597965789b687170e93f5d7a456d7c3ff1e7062d3e7b3e0"
    assert run.LIMIT == 64 << 20
    wt = tmp_path.resolve() / "checkout"
    root = wt.parent / "private"
    root.mkdir(mode=0o700)
    binary = wt / run.BINARY
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"fake binary")
    binary.chmod(0o700)
    monkeypatch.setattr(run.exp, "ROOT", wt)
    monkeypatch.setattr(run, "PIN", hashlib.sha256(binary.read_bytes()).hexdigest())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "9")
    monkeypatch.setenv("UNRELATED", "canary")
    calls = []

    def child(argv, **kwargs):
        start = Path(kwargs["env"]["NEXA_ARRAY_INPUT"])
        finish = Path(kwargs["env"]["NEXA_ARRAY_OUTPUT"])
        assert argv == [
            str(binary),
            "--exact",
            "synthetic_array_brain",
            "--ignored",
            "--quiet",
            "--test-threads=1",
        ]
        assert kwargs == dict(
            stdin=subprocess.DEVNULL,
            cwd=wt,
            capture_output=True,
            env={
                "PATH": "/usr/bin:/bin",
                "LC_ALL": "C",
                "CUDA_VISIBLE_DEVICES": "",
                "NEXA_ARRAY_INPUT": str(start),
                "NEXA_ARRAY_OUTPUT": str(finish),
            },
            check=False,
            timeout=900,
            start_new_session=True,
            umask=0o077,
        )
        assert start.parent == finish.parent and start.parent.parent == root
        assert start.suffix == finish.suffix == ".jsonl"
        assert set(start.parent.iterdir()) == {start}
        assert not os.path.lexists(finish)
        run.stage.private(start.parent, folder=True)
        run.stage.private(start)
        calls.append(start.read_bytes())
        return simulate(start, finish)

    def success(start, finish):
        run.stage.publish(finish, OUTPUT)
        return subprocess.CompletedProcess([], 0, NORMAL, b"")

    monkeypatch.setattr(run.subprocess, "run", child)
    selected, stamp = run.target()
    assert selected == binary
    assert stamp == run.runner._stamp(binary)

    def invoke(action=success, **changes):
        nonlocal simulate
        simulate = action
        args = dict(root=root, binary=selected, stamp=stamp, body=BODY)
        try:
            return run.execute(**(args | changes))
        finally:
            assert not list(root.iterdir())

    simulate = success
    return root, binary, stamp, calls, invoke


@pytest.mark.parametrize(
    "log",
    [
        SUMMARY,
        NORMAL,
        NORMAL.replace(
            b".\n",
            b"test synthetic_array_brain has been running for over 60 seconds\n.\n",
        ),
    ],
)
def test_pinned_profile_and_exact_bytes(harness, log):
    root, _, _, calls, invoke = harness

    def ok(start, finish):
        run.stage.publish(finish, OUTPUT)
        return subprocess.CompletedProcess([], 0, log, b"")

    assert invoke(ok) == OUTPUT
    assert invoke() == OUTPUT
    assert calls == [BODY, BODY]
    assert root.is_dir()


@pytest.mark.parametrize(
    "bad", ["pin", "missing", "dir", "fifo", "mode", "noexec", "link", "parent"]
)
def test_bad_target(harness, bad):
    _, binary, _, calls, _ = harness
    if bad == "pin":
        binary.write_bytes(b"unverified")
    elif bad == "mode":
        binary.chmod(0o720)
    elif bad == "noexec":
        binary.chmod(0o600)
    elif bad in ("link", "parent"):
        path = binary if bad == "link" else binary.parent
        dest = path.rename(path.with_name("real"))
        path.symlink_to(dest)
    else:
        binary.unlink()
        if bad == "dir":
            binary.mkdir()
        if bad == "fifo":
            os.mkfifo(binary)
    with pytest.raises(Invalid):
        run.target()
    assert not calls


def test_binary_drift_while_hashing(harness, monkeypatch):
    _, binary, _, _, _ = harness
    digest = hashlib.file_digest

    def replace(*args):
        found = digest(*args)
        binary.write_bytes(b"changed")
        return found

    monkeypatch.setattr(run.hashlib, "file_digest", replace)
    with pytest.raises(Invalid, match="ar372_binary"):
        run.target()


@pytest.mark.parametrize(
    "bad",
    [
        "binary",
        "root",
        "permissions",
        "stale",
        "stamp",
        "forged",
        "empty",
        "type",
        "oversize",
    ],
)
def test_no_launch_on_invalid_binding(harness, bad, monkeypatch):
    root, binary, stamp, calls, invoke = harness
    kwargs = {}
    if bad == "binary":
        alt = binary.with_name("other")
        os.link(binary, alt)
        kwargs["binary"] = alt
    elif bad == "root":
        kwargs["root"] = root.with_name("alias")
        kwargs["root"].symlink_to(root)
    elif bad == "permissions":
        root.chmod(0o755)
    elif bad == "stale":
        binary.rename(binary.with_name("old"))
        binary.write_bytes(b"fake binary")
        binary.chmod(0o700)
    elif bad == "stamp":
        kwargs["stamp"] = (*stamp[:2], float(stamp[2]), *stamp[3:])
    elif bad == "forged":
        binary.write_bytes(b"unverified")
        kwargs["stamp"] = run.runner._stamp(binary)
    elif bad == "empty":
        kwargs["body"] = b""
    elif bad == "type":
        kwargs["body"] = bytearray(BODY)
    elif bad == "oversize":
        monkeypatch.setattr(run, "LIMIT", len(BODY) - 1)
    with pytest.raises(Invalid):
        invoke(**kwargs)
    assert not calls


@pytest.mark.parametrize("spoof", ["alter", "preexisting", "dangling"])
def test_staging_precedes_launch(harness, monkeypatch, spoof):
    _, _, _, calls, invoke = harness
    publish = run.stage.publish

    def inject(start, body):
        publish(start, body)
        finish = start.with_name("output.jsonl")
        if spoof == "alter":
            start.write_bytes(b"changed")
        elif spoof == "preexisting":
            publish(finish, OUTPUT)
        else:
            finish.symlink_to("missing")

    monkeypatch.setattr(run.stage, "publish", inject)
    with pytest.raises(Invalid):
        invoke()
    assert not calls


@pytest.mark.parametrize(
    "bad",
    [
        "binary",
        "input",
        "replace",
        "extra",
        "public",
        "empty",
        "missing",
        "oversize",
        "fifo",
        "link",
        "hardlink",
    ],
)
def test_reject_changed_or_unbound_results(harness, bad):
    _, binary, _, calls, invoke = harness

    def mutate(start, finish):
        if bad == "missing":
            pass
        elif bad == "fifo":
            os.mkfifo(finish, mode=0o600)
        elif bad == "link":
            finish.symlink_to(start)
        elif bad == "hardlink":
            os.link(start, finish)
        else:
            run.stage.publish(finish, OUTPUT)
            if bad == "binary":
                binary.write_bytes(b"changed")
            elif bad == "input":
                start.write_bytes(b"changed")
            elif bad == "replace":
                with start.open("rb"):
                    start.unlink()
                    run.stage.publish(start, BODY)
            elif bad == "extra":
                finish.with_suffix(".log").touch()
            elif bad == "public":
                finish.chmod(0o644)
            elif bad == "empty":
                finish.write_bytes(b"")
            elif bad == "oversize":
                with finish.open("wb") as f:
                    f.truncate((64 << 20) + 1)
        return subprocess.CompletedProcess([], 0, NORMAL, b"")

    with pytest.raises(Invalid):
        invoke(mutate)
    assert calls == [BODY]


def test_limit_inclusive(harness, monkeypatch):
    *_, invoke = harness
    monkeypatch.setattr(run, "LIMIT", len(OUTPUT))
    assert invoke(body=b"x" * len(OUTPUT)) == OUTPUT


@pytest.mark.parametrize(
    ("rc", "stdout", "stderr"),
    [
        (1, NORMAL, b""),
        (0, NORMAL, b"canary"),
        (0, b"", b""),
        (0, SUMMARY * 2, b""),
        (0, b"canary\n" + SUMMARY, b""),
        (0, SUMMARY.replace(b"1 passed", b"0 passed"), b""),
        (0, SUMMARY.replace(b"1 passed", b"2 passed"), b""),
        (0, SUMMARY.replace(b"0 failed", b"1 failed"), b""),
        (0, SUMMARY.replace(b"0 ignored", b"1 ignored"), b""),
        (0, SUMMARY + b"test result: FAILED\n", b""),
    ],
)
def test_only_clean_test_result(harness, capsys, rc, stdout, stderr):
    *_, invoke = harness

    def bad(start, finish):
        run.stage.publish(finish, OUTPUT)
        return subprocess.CompletedProcess([], rc, stdout, stderr)

    with pytest.raises(Invalid, match="^ar372_runner$"):
        invoke(bad)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "error", [OSError("canary"), subprocess.TimeoutExpired("canary", 900)]
)
def test_failed_launch_discards_partial_files_and_child_messages(
    harness, capsys, error
):
    *_, invoke = harness

    def fail(start, finish):
        run.stage.publish(finish, OUTPUT)
        raise error

    with pytest.raises(Invalid, match="^ar372_launch$") as caught:
        invoke(fail)
    assert caught.value.__context__ is None
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("which", ["input", "output"])
def test_reject_drift_during_receipt_read(harness, monkeypatch, which):
    *_, invoke = harness
    read = run.stage.read

    def mutate(path, limit):
        data = read(path, limit)
        if path.name == "output.jsonl":
            path.with_name(which + ".jsonl").write_bytes(b"changed")
        return data

    monkeypatch.setattr(run.stage, "read", mutate)
    with pytest.raises(Invalid):
        invoke()


def test_interrupt_also_cleans_without_swallowing_cancellation(harness):
    *_, invoke = harness

    def stop(start, finish):
        run.stage.publish(finish, OUTPUT)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        invoke(stop)
