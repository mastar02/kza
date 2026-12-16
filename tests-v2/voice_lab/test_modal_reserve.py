"""Synthetic LQ1-A fixtures only. No model files, audio sources or detectors."""

import json
import os
import stat
from itertools import product
from pathlib import Path

import numpy as np
import pytest

import measure
import modal_reserve as m
import test_endpoint_reserve as toy
from experiment import Invalid
from hybrid_run import encode, sha

# The EA3 fixture substitutes all assets, ONNX sessions and the Piper callback.
lab = toy.lab


@pytest.fixture
def bank(lab, monkeypatch):
    monkeypatch.setattr(m, "RECIPE", sha(encode(m.recipe())))
    lab.out = lab.root / "lq1-bank-a"
    return lab


def test_sealed_grid_and_pairing():
    assert sha(m.DOC.read_bytes()) == m.PROTOCOL
    assert sha(encode(m.recipe())) == m.RECIPE
    assert len(m.pins()) == 8
    rows = list(m.grid())
    assert len({r["id"] for r in rows}) == len(rows) == 288
    assert len({tuple(measure.words(r["text"])) for r in rows}) == 24
    assert len({t for i in range(24) for t in m.parts(i)}) == 25
    assert rows[0]["text"] == "Nexa, ¿podés apagar la luz?"
    assert rows[6 * 3]["text"] == "Nexa, apagá la luz"
    assert rows[9 * 3]["text"] == "Nexa, apagame el escritorio, por favor"
    labels = "off on on off off on off on room_on room_off room_off room_on".split()
    for row, (v, item, p) in zip(
        rows, product(range(4), range(24), range(3)), strict=True
    ):
        k = item % 12
        assert row["schema"] == "nexa-synthetic-v1" and row["suite"] == "lq1"
        assert row["room"] == "escritorio" and row["split"] == "blind"
        assert row["id"] == f"blind-{90+v}-{item:03d}-{p}"
        assert m.ID.fullmatch(row["id"])
        assert (row["voice_index"], row["item"], row["pair"]) == (v, item, k)
        assert row["seed"] == 2026121611000 + 100 * v + k
        assert row["profile"] == ("near", "far", "pause")[p]
        assert row["pause_ms"] == (0, 0, 600)[p]
        assert row["text"] == ", ".join(m.parts(item))
        assert row["request"] is row["action"] is (item < 12)
        assert row["named"] is (item not in (13, 20, 22))
        assert row["expected"] == (labels[k] if item < 12 else "none")
        assert (row["category"] == "request") == (item < 12)
    for i in range(12):
        assert (
            sum(a == b for a, b in zip(m.parts(i), m.parts(i + 12), strict=True)) == 1
        )


def test_reproducible_private_bank_and_transport(bank, capsys):
    root, out = bank.root, bank.out
    first = m.freeze(root, out)
    assert len(bank.calls) == 100 and set(bank.calls.values()) == {1}
    assert bank.models == [spec[0] for spec in m.VOICES]
    second = root / "lq1-bank-b"
    assert m.main([str(root), str(second)]) == 0
    assert capsys.readouterr() == (first + "\n", "")
    assert set(bank.calls.values()) == {2}
    data = (out / "manifest.jsonl").read_bytes()
    assert sha(data) == first and (second / "manifest.jsonl").read_bytes() == data
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    assert len(list(out.iterdir())) == 289
    for f in out.iterdir():
        assert f.stat().st_nlink == 1 and stat.S_IMODE(f.stat().st_mode) == 0o600
    rows = [json.loads(line) for line in data.splitlines()]
    assert len({r["sha256"] for r in rows}) == 288
    for c, r in zip(m.grid(), rows, strict=True):
        assert r.keys() == {*c, *m.COLS, "sha256"}
        assert encode({k: r[k] for k in c}) == encode(c)
        measure.check_case(c["id"], r)
        wav = out / (c["id"] + ".wav")
        assert (
            sha(wav.read_bytes())
            == sha((second / wav.name).read_bytes())
            == r["sha256"]
        )
        pcm, hz = toy.soundfile_double(wav, "float32")
        assert hz == 16000 and len(pcm) == r["samples"]
        assert np.any(pcm.reshape(-1, 1280), axis=1).all()
        assert (
            r["onset"]
            == 32 * 1280 + (113 + 79 * r["voice_index"] + 277 * r["pair"]) % 1280
        )
        assert r["second_start"] - r["first_end"] == 16 * r["pause_ms"]
        assert len(pcm) == ((r["end"] + 2192 + 1279) // 1280 + 66) * 1280
    # The 600 ms gap contains precisely the same continuous background, with
    # both direct parts retained at near gain and no added invocation.
    near, _, paused = rows[:3]
    assert near["first_end"] == paused["first_end"] == near["second_start"]
    assert paused["end"] == near["end"] + 9600
    x, y = (
        toy.soundfile_double(out / (r["id"] + ".wav"), "float32")[0]
        for r in (near, paused)
    )
    left, right = paused["first_end"], paused["second_start"]
    np.testing.assert_array_equal(x[:left], y[:left])
    noise = m.ea.fw._noise(paused["seed"], len(y), 0.0005)
    np.testing.assert_array_equal(
        y[left:right] * 32768, np.rint(noise[left:right] * 32768)
    )
    a = (x - noise[: len(x)])[left : near["end"]]
    b = (y - noise)[right : paused["end"]]
    np.testing.assert_allclose(a, b, rtol=0, atol=1 / 32768)
    assert m.main([str(root), str(out)]) == 1
    assert capsys.readouterr() == ("", "lq1_generation_failed\n")
    assert sha((out / "manifest.jsonl").read_bytes()) == first


@pytest.mark.parametrize(
    "fault",
    [
        "existing",
        "outside",
        "git",
        "alias",
        "nested",
        "bad_id",
        "model",
        "config",
        "symlink",
        "hardlink",
        "doc",
        "recipe",
    ],
)
def test_rejects_before_synthesis(bank, monkeypatch, fault):
    root, out = bank.root, bank.out
    model = root / "assets" / "voices" / next(iter(m.pins()))
    if fault == "existing":
        out.mkdir()
    elif fault == "outside":
        out = Path(out.name)
    elif fault == "git":
        (root / ".git").mkdir()
    elif fault == "alias":
        out.symlink_to(root / "missing")
    elif fault == "nested":
        out = root / "assets" / out.name
    elif fault == "bad_id":
        rows = list(m.grid())
        rows[0]["id"] = rows[1]["id"]
        monkeypatch.setattr(m, "grid", lambda: iter(rows))
    elif fault == "model":
        model.write_bytes(b"other model")
    elif fault == "config":
        model.with_suffix(".onnx.json").write_bytes(b"{}")
    elif fault == "symlink":
        model.symlink_to(model.rename(root / "model"))
    elif fault == "hardlink":
        os.link(model, root / "copy")
    elif fault == "doc":
        changed = root / "protocol"
        changed.write_bytes(m.DOC.read_bytes() + b"\n")
        monkeypatch.setattr(m, "DOC", changed)
    elif fault == "recipe":
        monkeypatch.setattr(m, "PAUSES", (0, 0, 200))
    with pytest.raises(Invalid):
        m.freeze(root, out)
    assert not bank.calls and not bank.models


@pytest.mark.parametrize("fault", ["label", "pause", "hash", "duplicate"])
def test_rejects_wrong_pair_or_repeated_audio(bank, monkeypatch, fault):
    generate = m.waves

    def changed(paths):
        original = generate(paths)
        row, wav = next(original)
        if fault == "duplicate":
            yield row, wav
            other, _ = next(original)
            row = dict(other, sha256=row["sha256"])
        else:
            row.update(
                {
                    "label": {"request": 1},
                    "pause": {"second_start": row["second_start"] + 1},
                    "hash": {"sha256": "e" * 64},
                }[fault]
            )
        yield row, wav

    monkeypatch.setattr(m, "waves", changed)
    with pytest.raises(
        Invalid,
        match={
            "label": "lq1_case",
            "pause": "lq1_geometry",
            "hash": "lq1_wav",
            "duplicate": "lq1_duplicate",
        }[fault],
    ):
        m.freeze(bank.root, bank.out)
    assert not (bank.out / "manifest.jsonl").exists()


@pytest.mark.parametrize("fault", ["link", "weights", "after_publish"])
def test_change_during_freeze_never_returns_a_seal(bank, monkeypatch, fault):
    publish = m.io.publish

    def corrupt(path, wav):
        publish(path, wav)
        if path.name == "blind-90-000-0.wav":
            if fault == "link":
                os.link(path, bank.root / "unexpected")
            if fault == "weights":
                model = bank.root / "assets" / "voices" / next(iter(m.pins()))
                model.write_bytes(b"changed")
        if fault == "after_publish" and path.name == "manifest.jsonl":
            (bank.out / "blind-90-000-0.wav").write_bytes(b"changed")

    monkeypatch.setattr(m.io, "publish", corrupt)
    with pytest.raises(
        Invalid,
        match={
            "link": "ks1_file",
            "weights": "ea3_pin",
            "after_publish": "lq1_manifest",
        }[fault],
    ):
        m.freeze(bank.root, bank.out)
    if fault != "after_publish":
        assert not (bank.out / "manifest.jsonl").exists()
