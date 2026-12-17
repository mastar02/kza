"""BA15 CLI tests. Only sealed stand-ins, no ASR or physical services."""

from pathlib import Path
from types import SimpleNamespace
import os
import subprocess
import sys

import pytest

import addressed_matrix as matrix
import addressed_reads as reader
import addressed_run as cli
import addressed_words as words
from experiment import Invalid
from hybrid_run import encode, sha

REPLAY, HEADER, FORWARD, REVERSE, SCORE = (ch * 64 for ch in "abcde")
BASE = ["--replay", REPLAY]
PAIR = ["--identity", HEADER, "--forward", FORWARD, "--reverse", REVERSE]


def _args(root, *extra):
    return cli.options([str(root), *BASE, *extra])


@pytest.mark.parametrize(
    "extra",
    [
        ("read", "forward"),
        ("read", "reverse", "--identity", HEADER, "--verify", "0" * 63),
        ("read", "forward", "--identity", HEADER, "--verify", "a" * 64 + "\n"),
        ("read", "forward", "--identity", HEADER, "--identity", FORWARD),
        ("score", *PAIR, "--reverse=" + FORWARD),
        ("score", *PAIR[:-1], FORWARD),
        ("preflight", "forward", "--verify", SCORE),
        ("preflight", "REVERSE"),
        ("house", "50", *PAIR, "--summary", SCORE),
        ("house", "50", *PAIR, "--summary", SCORE, "--verify", SCORE, "--brain", "/a"),
        ("house", "51", *PAIR, "--summary", SCORE, "--brain", "/a"),
    ],
)
def test_invalid_options_do_not_select_an_inference(tmp_path, extra):
    with pytest.raises((SystemExit, Invalid)):
        _args(tmp_path, *extra)


def test_exclusive_gpu_only_for_acquisition(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    calls = []

    def run(*a, **kw):
        calls.append((a, kw))
        return HEADER

    monkeypatch.setattr(reader, "run", run)
    with cli._device(root):
        with pytest.raises(BlockingIOError):
            cli.execute(_args(root, "read", "forward", "--identity", HEADER))
        cli.execute(_args(root, "preflight", "reverse"))
        cli.execute(
            _args(root, "read", "reverse", "--identity", HEADER, "--verify", REVERSE)
        )
    cli.execute(_args(root, "read", "forward", "--identity", HEADER))
    assert [k for _, k in calls] == [
        dict(preflight=True),
        dict(verify=REVERSE, header=HEADER),
        dict(header=HEADER),
    ]
    assert all(
        a[:3] == (root, cli.NATIVE, ("rc51ba15r1", REPLAY, *cli.PRODUCER))
        for a, _ in calls
    )
    assert [x[-1] for x, _ in calls] == ["reverse", "reverse", "forward"]
    lock = root / "one-offline-gpu0.lock"
    lock.chmod(0o644)
    with pytest.raises(Invalid):
        cli.execute(_args(root, "read", "forward", "--identity", HEADER))
    name = root / "elsewhere"
    lock.rename(name)
    lock.symlink_to(name)
    with pytest.raises(OSError):
        cli.execute(_args(root, "read", "forward", "--identity", HEADER))
    assert len(calls) == 3


@pytest.fixture
def evidence(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    checkout = dict(reader="x")
    header = sha(encode(checkout))
    pair = ["--identity", header, *PAIR[2:]]
    calls = []
    batch = ({"synthetic": True}, {}, {})

    def paired(*args):
        assert args == (
            root,
            cli.NATIVE,
            cli._spec(REPLAY),
            dict(forward=FORWARD, reverse=REVERSE),
        )
        return batch, {"frames": 100}, dict(identity=checkout), ["internal_control"]

    def report(*args, **kwargs):
        calls.append((args, kwargs))
        return SCORE

    def validate(b):
        assert b == batch

    monkeypatch.setattr(reader, "paired", paired)
    monkeypatch.setattr(words, "summarize", lambda *args: dict(wer=1.2))
    monkeypatch.setattr(matrix, "_columns", validate)
    monkeypatch.setattr(matrix, "run", report)
    return SimpleNamespace(root=root, pair=pair, checkout=checkout, calls=calls)


def test_score_requires_the_same_inputs_before_house_and_after_replay(evidence):
    e = evidence
    score = _args(e.root, "score", *e.pair)
    pin = cli.execute(score)
    assert cli.execute(_args(e.root, "score", *e.pair, "--verify", pin)) == pin
    assert not e.calls
    with pytest.raises(Invalid):
        cli.execute(_args(e.root, "score", *PAIR, "--verify", pin))
    with pytest.raises(Invalid):
        cli.execute(score)
    base = ["house", "50", *e.pair, "--summary", pin]
    assert cli.execute(_args(e.root, *base, "--brain", str(e.root))) == SCORE
    assert cli.execute(_args(e.root, *base, "--verify", SCORE)) == SCORE
    assert [kw for _, kw in e.calls] == [
        dict(brain=e.root, verify=None),
        dict(brain=None, verify=SCORE),
    ]
    assert all(
        a[3]["summary_sha256"] == pin and a[4] == ["internal_control"]
        for a, _ in e.calls
    )
    p = e.root / cli.SCORE / cli.INDEX
    p.write_bytes(b"changed")
    with pytest.raises(Invalid):
        cli.execute(_args(e.root, *base, "--brain", str(e.root)))
    assert len(e.calls) == 2


def test_matrix_cannot_succeed_after_a_moving_source(evidence, monkeypatch):
    e = evidence
    pin = cli.execute(_args(e.root, "score", *e.pair))

    def mutate(*args, **kwargs):
        e.checkout["other"] = True
        return SCORE

    monkeypatch.setattr(matrix, "run", mutate)
    with pytest.raises(Invalid, match="ba15_header"):
        cli.execute(
            _args(e.root, "house", "49", *e.pair, "--summary", pin, "--verify", SCORE)
        )


@pytest.mark.parametrize("bad", ("none", "exception", "text", "stderr", "stdout"))
def test_native_worker_and_shutdown_output_never_reach_the_console(tmp_path, bad):
    # Only the standalone driver changes descriptors, never this interpreter.
    code = r"""
import atexit,os,sys,runpy,types
bad,path,*argv=sys.argv[1:]
sys.argv=[path,*argv]
def noisy():
    for stream in (1,2):
        os.write(stream,b"synthetic-marker")
def run(*args,**options):
    atexit.register(noisy)
    noisy()
    if bad == "exception":
        raise RuntimeError("synthetic-marker")
    if bad=="text":
        return "synthetic-marker"
    return "f"*64
sys.modules["addressed_reads"]=types.SimpleNamespace(run=run)
if bad in ("stdout","stderr"):
    os.close({"stdout":1,"stderr":2}[bad])
runpy.run_path(path,run_name="__main__")
"""
    name = str(Path(cli.__file__).resolve())
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            code,
            bad,
            name,
            str(tmp_path.resolve()),
            *BASE,
            "preflight",
            "forward",
        ],
        cwd=Path(name).parent,
        capture_output=True,
        timeout=30,
        env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
    )
    assert not result.stderr
    assert result.returncode == int(bad != "none")
    assert result.stdout == (b"f" * 64 + b"\n" if bad == "none" else b"")
