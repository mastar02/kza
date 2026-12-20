"""VD86-V with artificial arrays, sparse and fully unavailable schedules."""

import json

import pytest

from experiment import Invalid
import fresh_measure as lab
from hybrid_run import sha
from test_dual_phase_events import idle
from test_fresh_acoustic import _inputs
from test_fresh_detection import _streams


def _install(root, empty=False):
    root.chmod(0o700)
    base = _inputs(root, () if empty else ("vd86-v0-00", "vd86-v1-63"))
    base.append(lab.audio.prepare(root, *base))
    slots = lab.audio.load(root, *base)
    events = {
        i: idle(dict(m, id=lab.audio.label(i)))
        for i, (_, m, x) in enumerate(slots)
        if x is not None
    }
    out = root / lab.FOLDER
    out.mkdir(mode=0o700)
    lab.store.publish(out / "build", lab.BUILD)
    for k, b in zip(lab.ORDERS, _streams(events), strict=True):
        lab.store.publish(out / (k + ".jsonl"), b)
        base.append(sha(b))
    return base


@pytest.fixture
def root(tmp_path):
    return tmp_path.resolve()


def test_report(root, capsys):
    pins = _install(root)
    dest = root / lab.OUT / "summary.json"
    assert lab.main([str(root), *pins]) == 0
    pin = capsys.readouterr().out.strip()
    raw = lab.store.locked(dest, pin)
    data = json.loads(raw)
    assert data["result"]["readable"] == 7 and data["result"]["slots"] == 1536
    assert not data["result"]["binary_identity_verified"]
    assert data["inputs"]["captures"] == dict(zip(lab.ORDERS, pins[-2:], strict=True))
    assert data["executable_declared_by_launcher"] == dict(
        revision=lab.REVISION, sha256=lab.BINARY
    )
    assert lab.main([str(root), *pins, "--verify", pin]) == 0
    assert capsys.readouterr().out.strip() == pin
    assert lab.main([str(root), *pins]) == 2
    assert capsys.readouterr().out == ""
    dest.write_bytes(raw + b" ")
    with pytest.raises(Invalid):
        lab.evaluate(root, pins, sha(raw + b" "))


def test_missing_is_not_a_success(root):
    pins = _install(root, empty=True)
    pin = lab.evaluate(root, pins)
    data = json.loads(lab.store.locked(root / lab.OUT / "summary.json", pin))
    assert data["result"]["readable"] == 0
    assert data["result"]["repeats_match"] is None
    assert lab.evaluate(root, pins, pin) == pin


def test_pinned_sources_and_captures(root):
    pins = _install(root)
    for i in range(len(pins)):
        bad = pins.copy()
        bad[i] = "f" * 64
        with pytest.raises(Invalid):
            lab.evaluate(root, bad)
    with pytest.raises(Invalid):
        lab.evaluate(root, pins[:-1])
    with pytest.raises(Invalid):
        lab.evaluate(root, [*pins[:3], pins[-1], pins[-2]])
    folder = root / lab.FOLDER
    f = folder / "forward.jsonl"
    r = folder / "reverse.jsonl"
    f.write_bytes(r.read_bytes())
    with pytest.raises(Invalid):
        lab.evaluate(root, [*pins[:3], pins[-1], pins[-1]])
    assert not (root / lab.OUT).exists()


def test_limits_inventory_and_identity(root, monkeypatch):
    pins = _install(root)
    folder = root / lab.FOLDER
    build = folder / "build"
    for name in ("forward.jsonl", "build"):
        path = folder / name
        path.chmod(0o640)
        with pytest.raises(Invalid):
            lab.evaluate(root, pins)
        path.chmod(0o600)
    with monkeypatch.context() as patch:
        patch.setattr(lab, "LIMIT", 17)
        with pytest.raises(Invalid):
            lab.evaluate(root, pins)
    build.write_bytes(lab.BUILD + b"\n")
    with pytest.raises(Invalid):
        lab.evaluate(root, pins)
    build.write_bytes(lab.BUILD)
    lab.store.publish(folder / "extra", b"no")
    with pytest.raises(Invalid):
        lab.evaluate(root, pins)
    assert not (root / lab.OUT).exists()


def test_changed_during_validation(root, monkeypatch):
    pins = _install(root)
    validated = lab.detection.validated

    def drift(*args):
        result = validated(*args)
        f = root / lab.FOLDER / "forward.jsonl"
        old = f.read_bytes()
        f.unlink()
        lab.store.publish(f, old)
        return result

    monkeypatch.setattr(lab.detection, "validated", drift)
    with pytest.raises(Invalid, match="vd86v_changed"):
        lab.evaluate(root, pins)
    assert not (root / lab.OUT).exists()
