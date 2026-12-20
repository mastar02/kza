"""Isolate output and CLI checks from FT82’s in-memory archive fixtures."""

import logging
import os

import pytest

import ct2_delivery_run as lab
from experiment import Invalid
from hybrid_run import encode, sha

PINS = [sha(encode(i)) for i in range(6)]


def test_targets_are_external_clean_and_pinned(tmp_path, monkeypatch):
    wt = tmp_path.resolve()
    binary = wt / "target/release/deps/voice_lab-0123456789abcdef"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"fake test fixture")
    binary.chmod(0o700)
    monkeypatch.setattr(lab, "BINARY", lab.exp.digest(binary))
    monkeypatch.setattr(lab.reference, "TARGET", lab.BINARY)
    state = {"status": "", "head": lab.PRODUCER, "top": str(wt)}

    def git(path, *args):
        assert path == wt
        if args == ("rev-parse", "--show-toplevel"):
            return state["top"]
        if args == ("rev-parse", "HEAD"):
            return state["head"]
        assert args == ("status", "--porcelain", "--untracked-files=all")
        return state["status"]

    monkeypatch.setattr(lab, "git", git)
    info, stamp = lab._target(wt, binary)
    assert info == dict(git=lab.PRODUCER, binary=lab.BINARY, test=lab.echo.TEST)
    assert stamp == lab.echo.runner._stamp(binary)
    for field, value in (
        ("status", "dirty"),
        ("head", "a" * 40),
        ("top", str(wt.parent)),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(state, field, value)
            with pytest.raises(Invalid):
                lab._target(wt, binary)
    with pytest.raises(Invalid):
        lab._target(wt, wt / "other")
    with pytest.raises(Invalid):
        lab._target(wt, binary.relative_to(wt))
    binary.write_bytes(b"altered")
    with pytest.raises(Invalid, match="wt127_target"):
        lab._target(wt, binary)


def test_preflight_never_writes_and_replay_reexecutes(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    output = root / lab.FOLDER / lab.evidence.SUMMARY
    calls = []
    doc = {"synthetic_only": True, "n": 11}

    def measure(r, wt, binary, pins):
        assert r == root
        calls.append(pins)
        return doc

    monkeypatch.setattr(lab, "_exercise", measure)

    def run(tapes, **opts):
        return lab.run(root, None, None, tapes, **opts)

    expected = sha(encode(doc))
    assert run([], preflight=True) == expected
    assert calls == [None] and not output.parent.exists()
    for tapes, opts in (
        ([], {}),
        (PINS[:-1], {}),
        (PINS[:-1] + PINS[:1], {}),
        (PINS, {"preflight": True}),
        ([], {"preflight": True, "verify": expected}),
        (PINS, {"verify": "invalid"}),
    ):
        with pytest.raises(Invalid):
            run(tapes, **opts)
    assert calls == [None] and not output.parent.exists()
    assert run(PINS) == expected
    assert calls[-1] == dict(zip(lab.reader.SCHEDULE, PINS, strict=True))
    assert output.read_bytes() == encode(doc)
    with pytest.raises(Invalid, match="wt127_exists"):
        run(PINS)
    assert run(PINS, verify=expected) == expected
    assert len(calls) == 3
    doc["n"] = 12
    with pytest.raises(Invalid, match="wt127_replay"):
        run(PINS, verify=expected)
    assert len(calls) == 4 and sha(output.read_bytes()) == expected
    output.write_bytes(encode(doc))
    with pytest.raises(Invalid):
        run(PINS, verify=expected)
    assert len(calls) == 4


def test_drift_rejected_even_when_hashes_stay_equal(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    raw = encode(dict(synthetic_only=True))

    def replace(*args):
        previous = root / lab.FOLDER / lab.evidence.SUMMARY
        if previous.exists():
            before = previous.stat()
            temp = previous.with_suffix(".partial")
            temp.write_bytes(raw)
            temp.chmod(0o600)
            os.utime(temp, ns=(before.st_atime_ns, before.st_mtime_ns))
            os.replace(temp, previous)
        return dict(synthetic_only=True)

    monkeypatch.setattr(lab, "_exercise", replace)
    assert lab.run(root, None, None, PINS) == sha(raw)
    with pytest.raises(Invalid, match="wt127_replay"):
        lab.run(root, None, None, PINS, verify=sha(raw))


@pytest.mark.parametrize(
    ("error", "code", "message"),
    [
        (Invalid, 1, "wt127_invalid"),
        (RuntimeError, 1, "wt127_failed"),
        (KeyboardInterrupt, 130, ""),
    ],
)
def test_cli_limits_errors_and_restores_caller(
    capsys, monkeypatch, error, code, message
):
    def fail(**kwargs):
        assert kwargs["tapes"] == PINS
        assert kwargs["verify"] is None
        assert logging.root.manager.disable >= logging.CRITICAL
        raise error("fixture: keep this local")

    monkeypatch.setattr(lab, "run", fail)
    saved = logging.root.manager.disable
    mask = os.umask(0o027)
    try:
        assert lab.main(["/tmp", "/lab", "/empty", *PINS]) == code
        assert os.umask(0o027) == 0o027
        assert logging.root.manager.disable == saved
        streams = capsys.readouterr()
        assert not streams.out and streams.err.strip() == message
    finally:
        os.umask(mask)
