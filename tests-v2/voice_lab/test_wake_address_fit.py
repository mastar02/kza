"""WN4. Verify group separation, augmentation and signed twin reports in memory."""

from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha
import wake_address_data as data
import wake_address_fit as fit


def test_group_assignment_uses_original_indices(monkeypatch):
    rows = [
        (
            SimpleNamespace(line=SimpleNamespace(role=role, group=group)),
            bytes([i + 1, 0]),
        )
        for i, (group, role) in enumerate(
            ((7, "negative"), (8, "rival"), (0, "off"), (11, "payment"))
        )
    ]
    indices = []

    def apply(raw, index):
        indices.append(index)
        return bytes([raw[0] + 5, 0])

    monkeypatch.setattr(data.noise, "apply", apply)
    monkeypatch.setattr(
        data.old.model.dec, "labels", lambda x: (1 if x.line.role != "rival" else 2,)
    )
    sources = list(data._entries(rows))
    assert indices == [1, 3]
    assert [x[2] for x in sources] == [
        "held",
        "train",
        "augmented",
        "held",
        "train",
        "augmented",
    ]
    assert [x[-1][0] for x in sources] == [1, 2, 7, 3, 4, 9]
    monkeypatch.setattr(data.noise, "apply", lambda *_: bytes(3))
    with pytest.raises(Invalid, match="wn4_timing"):
        list(data._entries(rows))
    monkeypatch.setattr(data.old.model.dec, "labels", lambda e: (5,))
    with pytest.raises(Invalid, match="wn4_labels"):
        list(data._entries(rows))


def test_no_window_is_an_abstention(monkeypatch):
    def window(engine, raw, internal):
        assert internal
        return {1: (None, None), 2: (3, None)}.get(raw[0], (1, raw[0]))

    monkeypatch.setattr(data.front, "window", window)
    monkeypatch.setattr(data.front, "features", lambda x: x)
    rows = [
        (1, "off", "held", b"\x01a"),
        (2, "rival", "held", b"\x02b"),
        (3, "on", "train", b"\x03c"),
        (3, "on", "augmented", b"\x04c"),
        (4, "bare", "held", b"\x05e"),
        (5, "negative", "held", b"\x06e"),
    ]
    split, labels = data._extract(None, rows)
    assert split.held == [(5, 0), (6, 1)]
    assert split.train == dict(original=[(3, 1), (3, 1)], augmented=[(3, 1), (4, 1)])
    assert split.inventory["missing"]["held"] == dict(no_vad=1, short=1)
    assert split.inventory["valid_train"] == dict(original=2, augmented=2)
    assert labels["held", "negative"] == 1
    tally = data.internal(split, lambda x: 0.99 if x == 6 else 0.98999)["by_role"]
    assert tally["negative"] == dict(total=1, missing=0, detected=1)
    assert tally["bare"] == dict(total=1, missing=0, detected=0)
    assert tally["off"] == dict(total=1, missing=1, detected=0)
    with pytest.raises(Invalid, match="wn4_score"):
        data.internal(split, lambda x: np.nan)
    with pytest.raises(Invalid, match="wn4_repetition"):
        data._extract(None, rows + [(12, "quote", "train", rows[0][-1] + b"\0\0")])
    with pytest.raises(Invalid, match="wn4_index"):
        data._extract(None, rows + [(1, "quote", "held", bytes([7, 0]))])


def test_empty_bank_never_trains(monkeypatch):
    monkeypatch.setattr(data.old, "bank", lambda root: ())
    monkeypatch.setattr(data.front, "engine", lambda root: None)
    with pytest.raises(Invalid, match="wn4_groups"):
        data.prepare(None)


def test_immutable_replica_and_inventory(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    split = data.Split({}, [], [], {"count": 324}, {"a"})
    monkeypatch.setattr(data, "prepare", lambda root: split)
    monkeypatch.setattr(fit.model, "restore", lambda torch, raw: ("weights", raw[0]))
    history = [[1.0, 0.5]] * 16
    pack = {}
    rec = {}
    for j, (arm, name) in enumerate(fit.BLOBS.items()):
        pack[name] = bytes([j + 2]) * fit.model.SIZE
        _, rec[arm] = fit._inspect(None, split, pack[name], history)
    src = fit.source()
    git = "a" * 40
    proof = fit._report(git, src, split.inventory, rec)
    doc = json.loads(proof)
    assert (
        doc["production_authorized"] is False and doc["independent_validation"] is False
    )
    pin = sha(proof)
    pack[fit.REPORT] = proof
    for i in (1, 2):
        folder = fit._dir(root, i)
        fit.store.store_new(root, folder, pack)
        assert fit.files(root, i, pin) == pack
        with pytest.raises(Invalid):
            fit.run(None, root, i)
    nets, exposures = fit.verified(None, root, pin, git, replica=2)
    assert exposures == {"a"}
    assert nets == dict(original=("weights", 2), augmented=("weights", 3))
    for idx, seal in ((True, pin), (3, pin), (1, "b" * 64), (1, None)):
        with pytest.raises(Invalid):
            fit.files(root, idx, seal)
    with pytest.raises(Invalid, match="wn4_changed"):
        fit.verified(None, root, pin, "e" * 40)
    monkeypatch.setattr(
        data, "prepare", lambda root: replace(split, inventory={"count": 323})
    )
    with pytest.raises(Invalid, match="wn4_changed"):
        fit.verified(None, root, pin, git)
    for bad in (
        history[:-1],
        [[True, 1.0]] * 16,
        [[1.0, float("nan")]] * 16,
        [[0.0, -0.1]] * 16,
    ):
        with pytest.raises(Invalid, match="wn4_history"):
            fit._report(
                git, src, {}, dict(rec, original=dict(rec["original"], objective=bad))
            )
    path = fit._dir(root, 2) / "augmented.f32le"
    path.write_bytes(pack["original.f32le"])
    with pytest.raises(Invalid):
        fit.verified(None, root, pin, git)
