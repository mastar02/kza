"""WN10-I. Fully synthetic bridge. Neither online services nor ONNX are needed."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
import private_literal_inputs as w


@pytest.fixture
def pair(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    v = w.prior
    slots = []
    for i, part in enumerate(("ba15", "wn4v", "fj1")):
        # Same length, different bytes, both digital rails.
        clip = np.resize(np.array([i, -32768, 32767, 0], dtype="<f4") / 32768, (5120,))
        slots.append((part, 0, v.inputs.key(clip), clip))
    bank = SimpleNamespace(slots=slots)

    def posterior(_, x):
        prob = np.zeros((v.front.char.steps(len(x)), 41), dtype="<f4")
        prob[:, int(x[0] * 32768)] = 1.0
        return prob

    for module in (v, w):
        monkeypatch.setattr(module, "SIZE", 3)
    monkeypatch.setattr(w, "BLOCK", 2)
    monkeypatch.setattr(v, "STEP", 2)
    monkeypatch.setattr(w.exp, "source", lambda: dict(git=w.PRODUCER))
    monkeypatch.setattr(v, "source", lambda: {"test": 1})
    monkeypatch.setattr(v.front, "posterior", posterior)
    monkeypatch.setattr(
        v, "_start", lambda r: (None, {"onnxruntime": "1.24.3"}, v.source(), bank)
    )
    monkeypatch.setattr(v, "_end", lambda *a: None)
    monkeypatch.setattr(w, "PINS", tuple(v.run(root, i) for i in (1, 2)))
    monkeypatch.setattr(w, "SIGNATURE", v.verified(root, list(w.PINS), w.PRODUCER)[2])
    return root, slots


def test_roundtrip_binds_both_originals_without_opening_another_model(
    pair, monkeypatch
):
    root, slots = pair
    pin = w.produce(root)
    with pytest.raises(Invalid):
        w.produce(root)
    monkeypatch.setattr(w.prior, "_start", lambda r: pytest.fail("reloaded ORT"))
    for i in (1, 2):
        data, values = w.verified(root, pin, i)
        for j, (old, row, y) in enumerate(zip(slots, data, values, strict=True)):
            assert old[:3] == row[:3] and row[3].tobytes() == old[3].tobytes()
            assert not row[3].flags.writeable and not y.flags.writeable
            assert np.all(y[:, j] == 1)
    assert w.main([str(root), "--verify", pin]) == 0


@pytest.mark.parametrize(
    "bad",
    [
        "trailing",
        "truncated",
        "changed",
        "swapped",
        "dropped",
        "extra",
        "link",
        "manifest",
        "copy1",
        "copy2",
        "posterior",
        "order",
        "pretend",
        "digest",
        "origin",
    ],
)
def test_cannot_replace_windows_or_change_either_source(pair, bad, monkeypatch):
    root, _ = pair
    pin = w.produce(root)
    path = root / w.FOLDER / "batch-0000.s16le"
    raw = path.read_bytes()
    if bad in ("trailing", "truncated", "changed", "swapped"):
        half = len(raw) // 2
        path.write_bytes(
            dict(
                trailing=raw + b"x",
                truncated=raw[:-1],
                changed=b"x" + raw[1:],
                swapped=raw[half:] + raw[:half],
            )[bad]
        )
    elif bad == "dropped":
        path.unlink()
    elif bad == "extra":
        (path.parent / "extra").touch()
    elif bad == "link":
        backup = path.rename(root / "backup")
        path.symlink_to(backup)
    elif bad == "manifest":
        f = path.parent / w.INDEX
        f.write_bytes(f.read_bytes() + b" ")
        pin = w.sha(f.read_bytes())
    elif bad.startswith("copy"):
        folder = w.prior._folder(root, int(bad[-1]))
        (folder / w.prior.INDEX).write_bytes(b"{}")
    elif bad == "posterior":
        f = w.prior._folder(root, 2) / "block-0000.f32le"
        f.write_bytes(bytes(f.stat().st_size))
    elif bad == "order":
        monkeypatch.setattr(w, "PINS", w.PINS[::-1])
    elif bad == "pretend":
        monkeypatch.setattr(w, "PRODUCER", "1" * 40)
    elif bad == "digest":
        pin = "2" * 64
    else:
        monkeypatch.setattr(w.prior, "source", lambda: {"test": 2})
    with pytest.raises(Invalid):
        w.verified(root, pin, 1)


@pytest.mark.parametrize("bad", [0, True, 3, None, 1.0])
def test_strict_replica(pair, bad):
    root, _ = pair
    with pytest.raises(Invalid):
        w.verified(root, w.produce(root), bad)


@pytest.mark.parametrize("length", [3840, 112640])
def test_exclusions_are_never_silent(length):
    clip = np.zeros(length, dtype="<f4")
    ref = ["fj1", 0, w.prior.inputs.key(clip), w.prior.front.char.steps(length), "x"]
    with pytest.raises(Invalid):
        w._check((*ref[:3], clip), ref)
