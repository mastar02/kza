"""Closed inventory tests with artificial clips and CTC matrices only."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha, encode
import wake_literal_cache as w

GIT = "e" * 40


@pytest.fixture
def setup(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    log = []
    slots = []
    for i, part in enumerate(("ba15", "wn4v", "fj1"), 1):
        clip = np.full((i + 1) * 1280, i / 32768, dtype="<f4")
        slots.append((part, 0, w.inputs.key(clip), clip))
    p = SimpleNamespace(slots=slots)

    def posterior(session, clip):
        index = int(clip[0] * 32768)
        log.append(index)
        out = np.zeros((w.front.char.steps(len(clip)), 41), dtype="<f4")
        out[:, index] = 1.0
        return out

    monkeypatch.setattr(w, "SIZE", 3)
    monkeypatch.setattr(w, "STEP", 2)
    monkeypatch.setattr(w.front, "posterior", posterior)
    monkeypatch.setattr(w, "_start", lambda r: (None, {"runtime": "v"}, {}, p))
    monkeypatch.setattr(w, "_end", lambda *a: None)
    monkeypatch.setattr(w.exp, "source", lambda: dict(git=GIT))
    return root, p, log


def test_two_process_order_no_replacement_and_reconstruction(setup):
    root, p, order = setup
    pins = [w.run(root, i) for i in (1, 2)]
    assert order == [1, 2, 3, 3, 2, 1] and pins[0] != pins[1]
    first, x, sa = w.verified(root, pins, GIT)
    second, y, sb = w.verified(root, pins, GIT, replica=2)
    assert first is second is p and sa == sb
    assert all(
        np.array_equal(a, b) and not a.flags.writeable
        for a, b in zip(x, y, strict=True)
    )
    assert [a.shape for a in x] == [(7, 41), (11, 41), (15, 41)]
    with pytest.raises(Invalid, match="wn9_occupied"):
        w.run(root, 1)
    for receipts, producer in (
        (pins, "a" * 40),
        (pins[::-1], GIT),
        (pins[:1] * 2, GIT),
        (["0" * 64, pins[1]], GIT),
    ):
        with pytest.raises(Invalid):
            w.verified(root, receipts, producer)


@pytest.mark.parametrize(
    "bad",
    [
        "extra",
        "short",
        "file",
        "change",
        "out_of_range",
        "mixed",
        "stale",
        "producer",
        "stamp",
        "real",
        "purpose",
        "links",
        "time",
        "rss",
        "size",
        "agenda",
    ],
)
def test_stale_boundaries_and_forged_receipts(setup, bad):
    root, p, _ = setup
    pins = [w.run(root, i) for i in (1, 2)]
    path = w._folder(root, 2)
    file = path / "block-0000.f32le"
    index = path / w.INDEX
    body = w.store.record(index.read_bytes(), "test")
    if bad == "file":
        (path / "x").write_bytes(b"")
    elif bad == "short":
        file.write_bytes(file.read_bytes()[:-1])
    elif bad == "extra":
        file.write_bytes(file.read_bytes() + bytes(4))
    elif bad in ("change", "out_of_range", "mixed"):
        data = bytearray(file.read_bytes())
        row = np.frombuffer(data, "<f4", count=41)
        row[1] = 0.0
        row[3] = 2.0 if bad == "out_of_range" else 1.0
        file.write_bytes(data)
        if bad == "mixed":
            body["frames"][0][1] = sha(data)
            body["frames"][0][2][0][4] = sha(data[: 7 * 41 * 4])
            body["semantic_sha256"] = sha(encode(body["frames"]))
    elif bad == "stale":
        p.slots[0][3][0] = 0
    elif bad == "links":
        body["frames"][0][2][0][1] = False
        body["semantic_sha256"] = sha(encode(body["frames"]))
    elif bad == "time":
        body["performance"]["p95"] = False
    elif bad == "size":
        body["performance"]["n"] = 0
    else:
        k, v = {
            "producer": ("producer", "1" * 40),
            "stamp": ("replica", 1),
            "real": ("synthetic_only", False),
            "purpose": ("production_authorized", True),
            "rss": ("rss_kib", True),
            "agenda": ("agenda", "0" * 64),
        }[bad]
        body[k] = v
    index.write_bytes(encode(body))
    pins[1] = sha(index.read_bytes())
    with pytest.raises(Invalid) as exc:
        w.verified(root, pins, GIT)
    if bad == "mixed":
        assert str(exc.value) == "wn9_diverged"


@pytest.mark.parametrize("i", [True, "1", 0, 3])
def test_reject_replica(setup, i):
    root, _, _ = setup
    with pytest.raises(Invalid):
        w.run(root, i)


def test_failure_cleans_unpublished_data(monkeypatch, setup, capsys):
    root, _, _ = setup
    publish = w.store.publish

    def broken(path, body):
        if path.name == w.INDEX:
            raise OSError("private data")
        publish(path, body)

    monkeypatch.setattr(w.store, "publish", broken)
    assert w.main([str(root), "--replica", "1"]) == 2
    assert capsys.readouterr() == ("", "wn9_failed\n")
    assert not list(root.iterdir())


def test_verify_requires_producer_and_no_other_side_effects(setup, capsys):
    root, _, _ = setup
    assert w.main([str(root), "--verify", "a" * 64, "b" * 64]) == 2
    assert capsys.readouterr() == ("", "wn9_mode\n")
    assert not list(root.iterdir())
