"""Miniature, in-memory GR5/BA15 and two independent synthetic training sets."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from fresh_bank import to_wave
import granite_inputs as gr
from hybrid_run import encode, sha
import whisper_contrast_cache as w
import whisper_lateral_inputs as lat


ROOT = Path("/synthetic")
F = gr.cpu.STEP


def _block(value):
    return np.full(F, value, dtype="<i2").tobytes()


@pytest.fixture
def scene(monkeypatch):
    # First occurrence order within one wave differs from time order. The
    # second wave is shared, and the uncut third still enters overlap counts.
    points = {
        "a": (_block(-32768) + _block(32767), "Nexa, prendé la luz.", 0),
        "b": (_block(2) + _block(3)[:-2] + b"\0\0", "Apagá la luz.", 1),
        "c": (_block(4), "Nexa PRENDE la luz!", 2),
    }
    cases, files = {}, {}
    checked = []
    for k, (pcm, text, voice) in points.items():
        wav = to_wave(pcm)
        cases[k] = dict(
            id=k,
            sha256=sha(wav),
            samples=len(pcm) // 2,
            clipped=0,
            text=text,
            voice=("model", "model", "different")[voice],
            speaker=voice,
        )
        for name in ("ba15-bank-a", "ba15-bank-b"):
            files[ROOT / name / (k + ".wav")] = wav
    manifest = b"".join(map(encode, cases.values()))

    def verify(root, out, pin):
        assert root == ROOT and out.parent == root and pin == gr.inputs.MANIFEST
        checked.append(out.name)
        return pin

    def read(folder, name, pin):
        assert folder == ROOT / "ba15-bank-a" and name == "manifest.jsonl"
        assert pin == gr.inputs.MANIFEST
        return manifest

    monkeypatch.setattr(gr.inputs.bank, "verify", verify)
    monkeypatch.setattr(gr.inputs.cache, "read", read)
    monkeypatch.setattr(gr.inputs, "CASES", 3)
    monkeypatch.setattr(gr.inputs, "FRAMES", 5)
    monkeypatch.setattr(gr.stage, "private", lambda path: None)
    monkeypatch.setattr(gr.stage, "read", lambda path, limit: files[path])
    runs, slots = {}, {}
    for arm, offset, index in (("current", F, 0), ("observe", 0, 1), ("veto", F, 0)):
        runs[arm] = {
            k: dict(id=k, sha256=c["sha256"], clips=[]) for k, c in cases.items()
        }
        runs[arm]["a"]["clips"] = [dict(start=offset, end=offset + F)]
        runs[arm]["b"]["clips"] = [dict(start=F, end=2 * F)]
        slots[arm] = {"a": index, "b": 2}
    pcm = [
        np.frombuffer(raw, "<i2").astype("<f4") / np.float32(32768)
        for raw in (points["a"][0][2 * F :], _block(-32768), points["b"][0][2 * F :])
    ]
    keys = list(map(sha, pcm))
    rows = [["a", F, 2 * F, keys[0]], ["a", 0, F, keys[1]], ["b", F, 2 * F, keys[2]]]
    raw = encode(rows)
    monkeypatch.setattr(gr, "COUNT", 3)
    monkeypatch.setattr(gr, "INTERVALS", sha(raw))
    bank = gr.Bank((cases, runs, object()), pcm, keys, slots, [])
    return SimpleNamespace(bank=bank, rows=rows, raw=raw, checked=checked, files=files)


@pytest.fixture
def trained(scene, monkeypatch):
    monkeypatch.setattr(w, "N", 2)
    monkeypatch.setattr(w.base, "LEARN", 2)
    monkeypatch.setattr(w.data.recipe, "VOICES", (("model", 0, 1.0),))
    monkeypatch.setattr(w.bank.text, "VOICES", w.data.recipe.VOICES)
    pcm = tuple(w.data._padded(_block(i))[0] for i in (-32768, 4))
    texts, mask = ("Nexa prendé la luz", "Otra frase"), (False, True)
    meta = w.data._train_meta(pcm, texts, mask, (0, 0), w.data._keys(pcm))
    monkeypatch.setattr(w.base, "TRAIN", sha(encode(meta)))
    monkeypatch.setattr(w.data, "training", lambda root: (pcm, texts, mask, meta))

    # The first hit exists only in the padded view of the second training bank.
    entries = (
        (
            SimpleNamespace(line=SimpleNamespace(text="Apaga la luz", label="off")),
            _block(3)[:-2],
        ),
        (
            SimpleNamespace(line=SimpleNamespace(text="Cita", label="reject")),
            _block(-32768) + _block(32767),
        ),
    )
    scene.copies = []

    def verified(root, folder, pin, producer):
        assert root == ROOT and folder.parent == ROOT
        assert (pin, producer) == (w.REPLICA, w.REPLICA_COMMIT)
        scene.copies.append(folder.name)
        return entries

    monkeypatch.setattr(w.bank, "verified", verified)
    monkeypatch.setattr(
        w.data, "evaluation", lambda *_: pytest.fail("unrelated evaluation")
    )
    monkeypatch.setattr(w.base, "from_cache", lambda *_: pytest.fail("unrelated cache"))
    signals = tuple(w.data._padded(x)[0] for _, x in entries)
    monkeypatch.setattr(w, "SIGNALS", sha(encode(w.data._keys(signals))))
    monkeypatch.setattr(w, "PADDING", sha(encode((1, 0))))
    labels = texts + ("Apaga la luz", "Cita"), mask + (False, True)
    monkeypatch.setattr(w.fit, "TRAINING", sha(encode(labels)))
    return scene


def test_exact_transport_and_disjoint_denominators(trained):
    s = trained
    assert lat.catalog(s.bank) == s.raw and not s.checked and not s.copies
    pcm, keys, counts = lat.restore(ROOT, s.raw)
    assert s.checked == ["ba15-bank-a", "ba15-bank-b"]
    assert tuple(s.copies) == w.bank.OUTPUTS
    assert type(pcm) is type(keys) is list
    assert s.bank.keys == keys == list(w.data._keys(tuple(pcm)))
    for a, b in zip(pcm, s.bank.pcm, strict=True):
        assert a.tobytes() == b.tobytes()
        with pytest.raises(ValueError):
            a.setflags(write=True)
    assert (counts["waves"], counts["clips"]) == (3, 3)
    for name, n, distinct, seen, cuts in (
        ("wla1", 1, 1, 2, 2),
        ("wla2_extra", 1, 1, 1, 1),
        ("wla2", 2, 2, 3, 3),
    ):
        assert counts[name] == dict(
            training=n * 2,
            wave_pcm=n,
            clip_pcm=n,
            normalized_text=dict(distinct=distinct, waves=seen, clips=cuts),
            voice=dict(distinct=1, waves=1, clips=2),
            model=dict(distinct=1, waves=2, clips=3),
        )


@pytest.mark.parametrize(
    "error,code",
    [
        ("unlisted", "coverage"),
        ("missing", "event"),
        ("extra", "event"),
        ("boolean", "slot"),
        ("swapped", "slot"),
        ("second", "event"),
        ("stamp", "event"),
        ("order", "population"),
        ("bounds", "bounds"),
        ("pcm", "pcm"),
        ("seal", "intervals"),
    ],
)
def test_catalog_rejects_single_drift(scene, monkeypatch, error, code):
    bank = scene.bank
    events = bank.batch[1]["current"]
    slots = bank.slots["current"]
    event = events["a"]
    if error == "unlisted":
        slots["absent"] = 0
    elif error == "missing":
        del slots["b"]
    elif error == "extra":
        slots["c"] = 0
    elif error == "boolean":
        slots["a"] = False
    elif error == "swapped":
        slots["b"] = 1
    elif error == "second":
        event["clips"] *= 2
    elif error == "stamp":
        event["sha256"] = events["b"]["sha256"]
    elif error == "order":
        events["a"] = events.pop("a")
    elif error == "bounds":
        event["clips"][0]["start"] = 1
    elif error == "pcm":
        bank.pcm[1][0] = 0
    elif error == "seal":
        monkeypatch.setattr(gr, "INTERVALS", "0" * 64)
    with pytest.raises(Invalid, match=f"^wla3_{code}$"):
        lat.catalog(bank)
    assert not scene.checked


def test_wrong_catalog_never_opens_banks(scene):
    for raw in (scene.raw.rstrip(), encode(scene.rows[::-1]), bytearray(scene.raw)):
        with pytest.raises(Invalid, match="^wla3_intervals$"):
            lat.restore(ROOT, raw)
    assert not scene.checked


@pytest.mark.parametrize(
    "fault,code",
    [
        ("hash", "slice"),
        ("repeat", "coverage"),
        ("order", "coverage"),
        ("future", "bounds"),
        ("bool", "bounds"),
        ("noncanonical", "encoding"),
    ],
)
def test_restore_checks_geometry_even_under_fixture_pin(
    scene, monkeypatch, fault, code
):
    rows = scene.rows
    if fault == "hash":
        rows[0][3] = rows[1][3]
    elif fault == "repeat":
        rows[1] = rows[0]
    elif fault == "order":
        rows.reverse()
    elif fault == "future":
        rows[0][2] += F
    elif fault == "bool":
        rows[1][1] = False
    raw = encode(rows) + (b" " if fault == "noncanonical" else b"")
    monkeypatch.setattr(gr, "INTERVALS", sha(raw))
    with pytest.raises(Invalid, match=f"^wla3_{code}$"):
        lat.restore(ROOT, raw)


@pytest.mark.parametrize("name", ["ba15-bank-a", "ba15-bank-b"])
def test_unpublished_wave_also_authenticated(scene, name):
    scene.files[ROOT / name / "c.wav"] += b"x"
    with pytest.raises(Invalid, match="^ac7_seal$"):
        lat.restore(ROOT, scene.raw)


@pytest.mark.parametrize(
    "module,attr",
    [
        (w.base, "TRAIN"),
        (w, "PADDING"),
        (w, "SIGNALS"),
        (w.fit, "TRAINING"),
    ],
)
def test_training_seals(trained, monkeypatch, module, attr):
    monkeypatch.setattr(module, attr, "0" * 64)
    reason = "original" if attr == "TRAIN" else "contrast"
    with pytest.raises(Invalid, match=f"^wla3_{reason}$"):
        lat.restore(ROOT, trained.raw)


def test_original_signal_drift_with_unchanged_meta(trained, monkeypatch):
    pcm, texts, mask, meta = w.data.training(ROOT)
    changed = (w.data._padded(_block(9))[0], pcm[1])
    monkeypatch.setattr(w.data, "training", lambda root: (changed, texts, mask, meta))
    with pytest.raises(Invalid, match="^wla3_original$"):
        lat.restore(ROOT, trained.raw)
    assert not trained.copies


def test_second_contrast_copy_disagrees(trained, monkeypatch):
    reader = w.bank.verified

    def changed(root, folder, pin, producer):
        rows = reader(root, folder, pin, producer)
        return rows if folder.name == w.bank.OUTPUTS[0] else rows[::-1]

    monkeypatch.setattr(w.bank, "verified", changed)
    with pytest.raises(Invalid, match="^wla2_contrast$"):
        lat.restore(ROOT, trained.raw)
    assert tuple(trained.copies) == w.bank.OUTPUTS
