"""End-to-end HF19 report with a fake CPU observer and no access to a corpus."""

from types import SimpleNamespace

import numpy as np
import pytest

import peer_context as pc
from experiment import Invalid


def test_larger_than_the_ledger_is_rejected_before_reading(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    path = root / "hf19-test.jsonl"
    with path.open("xb") as f:
        f.truncate(pc.ledger.MAX_BYTES + 1)
    path.chmod(0o600)
    monkeypatch.setattr(pc.phase, "read", lambda *a: pytest.fail("oversize read"))
    with pytest.raises(Invalid, match="hf19_size"):
        pc._inputs(root, path, "0" * 64)


def test_same_width_different_count_fails():
    a = np.zeros((2, 25), "<f4")
    with pytest.raises(Invalid, match="hf19_peaks"):
        pc._cell(a, a[:1])


@pytest.mark.parametrize(
    "case,error",
    [
        ("ok", None),
        ("cuda", "device"),
        ("engine", "engine"),
        ("version", "engine"),
        ("dtype", "result"),
        ("width", "result"),
        ("native", "native"),
        ("data", "drift"),
        ("source", "drift"),
        ("regen", "drift"),
        ("plan", "plan"),
    ],
)
def test_run_all_arms_or_reject(monkeypatch, case, error):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    if case == "cuda":
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    if case == "plan":
        monkeypatch.setattr(pc.observer, "ARMS", pc.ARMS[::-1])
    windows = tuple(np.array([i], "<i2") for i in range(184))
    pins = tuple(pc.sha(v.tobytes()) for v in windows)
    raw = b"ledger"
    stamp = pc.sha(raw)
    poses = pc.GROUPS[:3] * 48 + ("control",) * 40
    body = dict(git="a" * 40)
    order = []
    calls = []

    def inputs(root, path, digest):
        assert (root, path, digest) == ("lab", "input", stamp)
        calls.append("inputs")
        changed = case == "source" and calls.count("inputs") > 1
        return body, dict(epoch=int(changed)), "model", raw

    def signals(root):
        assert root == "lab"
        calls.append("signals")
        changed = case == "regen" and calls.count("signals") > 1
        return pins[::-1] if changed else pins, windows, [dict(group=k) for k in poses]

    def load(data, key, inventory):
        assert data == raw and key == stamp and inventory == pins
        calls.append("load")
        arrays = {k: np.zeros((184, 25), "<f4") for k in pc.ARMS}
        arrays["phase"][3, :3] = 0.5
        if case == "native":
            arrays["edge25"][183, -1] = -0.0
        return arrays

    providers = ["CPUExecutionProvider"]
    if case == "engine":
        providers.append("other")
    session = SimpleNamespace(get_providers=lambda: providers)

    def engine(path):
        assert path == "model"
        calls.append("engine")
        return session, "other" if case == "version" else pc.phase.ORT

    def peaks(net, signals, idx, arm):
        assert net is session and signals is windows
        order.append((arm, idx))
        bad = idx == 183 and arm == "edge25"
        if bad and case == "data":
            signals[1][0] = 0
        vector = np.zeros(
            24 if bad and case == "width" else 25,
            "<f8" if bad and case == "dtype" else "<f4",
        )
        if arm == "phase" and idx == 3:
            vector[:3] = 0.5
        return vector

    monkeypatch.setattr(pc, "_inputs", inputs)
    monkeypatch.setattr(pc, "_signals", signals)
    monkeypatch.setattr(pc.ledger, "load", load)
    monkeypatch.setattr(pc.hf, "_engine", engine)
    monkeypatch.setattr(pc.observer, "peaks", peaks)
    if error:
        with pytest.raises(Invalid, match=f"^hf19_{error}$"):
            pc.run("lab", "input", stamp)
        return
    report = pc.run("lab", "input", stamp)
    assert order == [(a, i) for a in pc.ARMS for i in range(184)]
    assert calls == ["inputs", "signals", "load", "engine", "signals", "inputs"]
    assert report["report"]["phase"]["groups"]["main"]["gained_live"] == 1
    assert report["peaks_per_order"] == 46000 and report["native_orders"] == 2
    assert (
        report["ledger"] == stamp and report["source"] == body and report["exact_bits"]
    )
    assert not report["independent_validation"] and report["synthetic_only"]
    assert (
        not report["physical_actions_measured"]
        and not report["production_authorized_by_report"]
    )
