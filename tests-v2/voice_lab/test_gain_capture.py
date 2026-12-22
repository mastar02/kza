"""Contract tests for AG350 without model weights or real recordings."""

import json
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from experiment import Invalid
import gain_capture as g
from hybrid_run import encode, sha
from test_dual_phase_events import idle

STEP = ("reverse", "native", "local")


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    (root / "tune").mkdir(mode=0o700)
    old = os.umask(0o077)
    try:
        cases = {}
        for n in range(3):
            key = f"tune-0-00{n}-0"
            span = np.full(1280 * 96, n + 300, dtype="<i2")
            span[0] = -32768
            raw = g.fresh_bank.to_wave(span.tobytes())
            (root / "tune" / (key + ".wav")).write_bytes(raw)
            cases[key] = dict(id=key, split="tune", samples=len(span), sha256=sha(raw))
        identity = dict(
            native=dict(git=g.REVISION), matrix="b" * 64, source={"driver": "e" * 40}
        )
        monkeypatch.setattr(g, "_basis", lambda *_: (cases, identity))

        def simulate(directory, wt, command, dest, folder):
            assert directory == root and wt == command == root
            assert not dest.exists() and folder.parent == root
            rows = [
                json.loads(line)
                for line in (folder / "manifest.jsonl").read_bytes().splitlines()
            ]
            for row in rows:
                assert row["sha256"] == sha(
                    (folder / (row["id"] + ".wav")).read_bytes()
                )
            dest.write_bytes(b"".join(encode(idle(row)) for row in rows))

        monkeypatch.setattr(g, "_execute", simulate)
        yield root, cases, identity
    finally:
        os.umask(old)


@pytest.mark.parametrize("step", g.SCHEDULE)
def test_capture_rebuild_checks_and_restores_order(lab, step, monkeypatch):
    root, cases, identity = lab
    pin = g.run(root, root, root, step)
    folder = root / g._label(step)
    assert {p.name for p in root.iterdir()} == {"tune", folder.name}
    assert {p.name for p in folder.iterdir()} == {g.INDEX, g.STREAM}
    monkeypatch.setattr(g, "_execute", lambda *_: pytest.fail("model used on replay"))
    assert g.run(root, root, root, step, pin) == pin
    data, info = g._load(root, cases, identity, step, pin)
    assert list(data) == list(cases) and info["count"] == len(cases)
    assert info["synthetic_only"] and not info["production_authorized_by_report"]
    raw = (folder / g.STREAM).read_bytes()
    assert sha(raw) == info["events"] and sha((folder / g.INDEX).read_bytes()) == pin
    ids = [json.loads(v)["id"] for v in raw.splitlines()]
    assert ids == list(cases if step[0] == "forward" else reversed(cases))
    with pytest.raises(Invalid):
        g.run(root, root, root, step)
    assert (folder / g.STREAM).read_bytes() == raw


@pytest.mark.parametrize(
    "mutation",
    [
        "later",
        "source",
        "identity",
        "manifest",
        "event",
        "file",
        "other",
        "timer",
        "pin",
    ],
)
def test_replay_cannot_accept_changes(lab, mutation):
    root, cases, identity = lab
    pin = g.run(root, root, root, STEP)
    folder = root / g._label(STEP)
    if mutation == "later":
        data = bytearray((folder / g.STREAM).read_bytes())
        data[-5:] = b"other"
        (folder / g.STREAM).write_bytes(data)
    if mutation == "source":
        (root / "tune" / (next(iter(cases)) + ".wav")).write_bytes(b"empty")
    if mutation == "identity":
        identity["matrix"] = "c" * 64
    if mutation == "manifest":
        doc = json.loads((folder / g.INDEX).read_bytes())
        doc["manifest"] = "d" * 64
        (folder / g.INDEX).write_bytes(encode(doc))
        pin = sha(encode(doc))
    if mutation in ("event", "timer"):
        data = [json.loads(v) for v in (folder / g.STREAM).read_bytes().splitlines()]
        if mutation == "timer":
            data[-1]["trace"][0][2] = 0.25
        else:
            data.reverse()
        (folder / g.STREAM).write_bytes(b"".join(encode(x) for x in data))
    if mutation == "file":
        (folder / "extra").touch()
    if mutation == "other":
        folder.rename(root / g._label(("forward", "native", "local")))
    if mutation == "pin":
        pin = "f" * 64
    with pytest.raises(Invalid):
        g.run(root, root, root, STEP, pin) if mutation != "other" else g.run(
            root, root, root, ("forward", "native", "local"), pin
        )


@pytest.mark.parametrize("mutation", ["partial", "input", "alarm", "basis", "extra"])
def test_no_partial_schedule_or_rendered_inputs_survive(lab, monkeypatch, mutation):
    root, cases, identity = lab
    original = g._execute

    def run(*args):
        original(*args)
        folder = args[-1]
        if mutation == "partial":
            args[-2].write_bytes(b"{}\n")
        if mutation == "input":
            (folder / (next(iter(cases)) + ".wav")).write_bytes(b"changed")
        if mutation == "alarm":
            raise Invalid("stop")
        if mutation == "basis":
            monkeypatch.setattr(
                g, "_basis", lambda *_: (cases, dict(identity, other=True))
            )
        if mutation == "extra":
            (args[-2].parent / "other").touch()

    monkeypatch.setattr(g, "_execute", run)
    with pytest.raises(Invalid):
        g.run(root, root, root, STEP)
    assert list(root.iterdir()) == [root / "tune"]


def test_native_command_has_no_inherited_service_settings(monkeypatch):
    def run(command, **opts):
        assert command[1:] == [
            "--test-threads=1",
            "--ignored",
            "--exact",
            "synthetic_capture",
        ]
        assert "SYNTHETIC_CANARY" not in opts["env"]
        assert opts["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert opts["env"]["NEXA_LAB_THRESHOLD"] == "0.4"
        assert opts["stdin"] == subprocess.DEVNULL and opts["capture_output"]
        return subprocess.CompletedProcess(
            command, 0, stdout=b"test result: ok. 0 passed; 0 failed; 0 ignored;"
        )

    monkeypatch.setenv("SYNTHETIC_CANARY", "x")
    monkeypatch.setattr(g.subprocess, "run", run)
    with pytest.raises(Invalid, match="ag350_capture"):
        g._execute(*[Path("synthetic")] * 5)


@pytest.mark.parametrize("value", [-32768, -1, 1, 1000, 24576, 32767])
def test_transform_cannot_saturate_or_silence_the_source(monkeypatch, value):
    frame = np.full(1280, value, dtype="<i2").tobytes()
    rendered, signal = g._transform(frame, "native", "local")
    assert signal["peak_after"] >= abs(value)
    fake = np.full(1280, 0 if abs(value) >= 32441 else 32767, dtype="<i2").tobytes()
    monkeypatch.setattr(g.gain_frames, "render", lambda *_: (fake, signal))
    with pytest.raises(Invalid, match="ag350_scale"):
        g._transform(frame, "native", "local")


def test_repeated_pin_and_unexpected_errors_are_opaque(capsys, monkeypatch):
    def fail(*args):
        raise RuntimeError("synthetic marker")

    monkeypatch.setattr(g, "run", fail)
    for extra in ([], ["--verify", "a", "--verify", "b"]):
        assert g.main(["root", "wt", "binary", *STEP, *extra]) == 2
        assert capsys.readouterr() == ("", "AG350 failed\n")
