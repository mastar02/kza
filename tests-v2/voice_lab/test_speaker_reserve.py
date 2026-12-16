"""KS1 contract with toy signals only. No TTS, model, detector, or real bank."""

import math
import os
import sys
import tempfile
from collections import Counter
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import corpus
import measure
import recognize
import speaker_reserve as ks
import test_endpoint_reserve as fake
from experiment import Invalid
from hybrid_run import encode, sha


def synth(voice, text, speed):
    data = fake.synth((voice, speed), text).astype(np.float32)
    data.flags.writeable = False
    return data


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.setattr(ks.exp, "source", lambda: dict(git="a" * 40))


def test_design_is_pinned_balanced_and_uses_a_disjoint_transport_range():
    rows = list(ks.grid())
    assert sha(encode(ks.recipe())) == ks.RECIPE
    assert len({c["id"] for c in rows}) == len(rows) == 216
    texts = {tuple(measure.words(c["text"])) for c in rows}
    old = {
        tuple(measure.words(t))
        for split in ("tune", "guard", "holdout")
        for t, _ in corpus.phrases(split)
    }
    assert len(texts) == 24 and texts & old == {("nexa", "apaga", "la", "luz")}
    assert Counter(c["expected"] for c in rows) == dict(
        off=36,
        on=18,
        room_off=9,
        room_on=9,
        yellow=9,
        forty=9,
        time=9,
        state=9,
        none=108,
    )
    assert Counter(c["category"] for c in rows if not c["request"]) == dict(
        negated=18, quote=18, conversation=18, correction=18, phonetic=18, assistant=18
    )
    for c, (v, item, p) in zip(
        rows, product(range(3), range(24), range(3)), strict=True
    ):
        assert c["id"] == f"blind-1-{900+v*24+item:03}-{p}" and recognize.ID.fullmatch(
            c["id"]
        )
        assert (c["suite"], c["split"], c["room"]) == ("ks1", "blind", "escritorio")
        assert c["voice"] == ("ef_dora", "em_alex", "em_santa")[v]
        assert c["voice_index"] == v and c["speed"] == (1.0, 1.10, 0.93)[p]
        assert c["item"] == item and c["pair"] == item % 12
        assert c["request"] is (item < 12)
        assert c["seed"] == 2026121605000 + 1000 * v + 10 * (item % 12) + p
        assert (
            c["onset"]
            == 32 * 1280 + (113 + 71 * v + 277 * (item % 12) + 320 * p) % 1280
        )


@pytest.fixture
def workspace():
    with tempfile.TemporaryDirectory(prefix="ks1-toy-") as directory:
        yield Path(directory).resolve()


def test_two_complete_toy_banks_agree_and_feed_standard_consumers(
    workspace, monkeypatch
):
    tmp_path = workspace
    a, b = (tmp_path / ("ks1-bank-" + letter) for letter in "ab")
    calls = []

    def record(voice, text, speed):
        calls.append((voice, text, speed))
        return synth(voice, text, speed)

    pin = ks.freeze(tmp_path, a, record)
    assert calls == [(c["voice"], c["text"], c["speed"]) for c in ks.grid()]
    assert ks.freeze(tmp_path, b, synth) == pin
    assert ks.verify(tmp_path, a, pin) == ks.verify(tmp_path, b, pin) == pin
    rows = recognize.indexed(a / "manifest.jsonl")
    assert len(rows) == len({r["source_sha256"] for r in rows.values()}) == 216
    assert all((b / p.name).read_bytes() == p.read_bytes() for p in a.iterdir())
    capture, reads, receipts = fake.ideal_mock(rows)
    result = measure.score(rows, capture, reads, receipts)
    assert result["complete_first_attempt"]["hits"] == 108
    assert result["confirmed_first_attempt"]["hits"] == 90
    assert result["queries_correct"]["hits"] == 18
    assert result["phases"]["control"] == 108
    assert not result["production_authorized_by_report"]
    monkeypatch.setitem(
        sys.modules, "soundfile", SimpleNamespace(read=fake.soundfile_double)
    )
    events = tmp_path / "toy-captures.jsonl"
    events.write_bytes(b"".join(map(encode, capture.values())))
    for (r, i, _, crop), (r2, j, _, oracle) in zip(
        recognize.bank(a, events), recognize.bank(a), strict=True
    ):
        assert r == r2 and i == j == 0
        assert len(crop) == reads[r["id"], 0]["samples"]
        assert len(oracle) == r["end"] - r["onset"] + 10240

    # Corrupt a real file, its permissions, and a re-signed transcript label.
    path = a / (next(iter(rows)) + ".wav")
    original = path.read_bytes()
    path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(Invalid, match="ks1_wav"):
        ks.verify(tmp_path, a, pin)
    path.write_bytes(original)
    path.chmod(0o644)
    with pytest.raises(Invalid, match="ks1_file"):
        ks.verify(tmp_path, a, pin)
    path.chmod(0o600)
    link = tmp_path / "extra-link"
    os.link(path, link)
    with pytest.raises(Invalid, match="ks1_file"):
        ks.verify(tmp_path, a, pin)
    link.unlink()
    rogue = a / "unexpected"
    rogue.touch()
    with pytest.raises(Invalid, match="ks1_listing"):
        ks.verify(tmp_path, a, pin)
    rogue.unlink()
    first = next(iter(rows.values()))
    first["expected"] = "on"
    altered = b"".join(map(encode, rows.values()))
    (a / "manifest.jsonl").write_bytes(altered)
    with pytest.raises(Invalid, match="ks1_pin"):
        ks.verify(tmp_path, a, pin)
    with pytest.raises(Invalid, match="ks1_case"):
        ks.verify(tmp_path, a, sha(altered))


@pytest.mark.parametrize("profile", range(3))
def test_exact_untrimmed_wave_with_paired_background_and_real_edges(profile):
    request, control = (list(ks.grid())[i] for i in (profile, 36 + profile))
    x = synth(request["voice"], request["text"], request["speed"])
    row, wav = ks._mix(request, x)
    assert row["source_sha256"] == sha(x.astype("<f4").tobytes())
    start = request["onset"] - 17
    stop = start + len(x)
    assert (row["source_start"], row["source_end"], row["end"]) == (
        start,
        stop,
        stop - 54,
    )
    echoes = [(19, 0.30), (61, -0.16), (137, 0.09)] if profile else []
    n = (math.ceil((stop + (2192 if profile else 0)) / 1280) + 66) * 1280
    direct = x.astype(float)
    direct *= (
        min(0.04 / np.sqrt(np.mean(direct**2)), 0.4 / np.max(abs(direct)))
        * (1, 0.7, 0.4)[profile]
    )
    fir = np.array([1.0, 0.73, 0.41, 0.20])
    noise = np.random.Generator(np.random.PCG64(request["seed"])).standard_normal(n)
    mixed = np.convolve(noise, fir)[:n] * (
        (0.0005, 0.0012, 0.0022)[profile] / np.linalg.norm(fir)
    )
    mixed[start:stop] += direct
    for delay, coeff in echoes:
        mixed[start + delay * 16 : stop + delay * 16] += coeff * direct
    assert wav[44:] == np.rint(mixed * 32768).astype("<i2").tobytes()
    _, other = ks._mix(
        control, synth(control["voice"], control["text"], control["speed"])
    )
    assert wav[44 : 44 + 2 * start] == other[44 : 44 + 2 * start]


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [1.0] * 320,
        np.ones(319, np.float32),
        np.ones(256001, np.float32),
        np.ones((2, 640), np.float32),
        np.ones(640, np.float64),
        np.full(320, np.nan, np.float32),
        np.full(320, np.inf, np.float32),
    ],
)
def test_invalid_source_never_publishes_manifest(workspace, bad):
    out = workspace / "ks1-bank-a"
    with pytest.raises(Invalid, match="^ks1_synthesis$"):
        ks.freeze(workspace, out, lambda *args: bad)
    assert not (out / "manifest.jsonl").exists()


@pytest.mark.parametrize(
    "bad,error",
    [
        (np.zeros(320, np.float32), "hf2_empty"),
        (np.r_[np.zeros(50000), np.ones(300)].astype(np.float32), "ks1_lead"),
    ],
)
def test_unusable_onset_never_publishes_manifest(workspace, bad, error):
    out = workspace / "ks1-bank-a"
    with pytest.raises(Invalid, match=f"^{error}$"):
        ks.freeze(workspace, out, lambda *args: bad)
    assert not (out / "manifest.jsonl").exists()


@pytest.mark.parametrize(
    "fault", ["existing", "link", "nested", "name", "recipe", "doc", "git"]
)
def test_reject_untrusted_path_or_recipe_before_callback(tmp_path, monkeypatch, fault):
    out = tmp_path / "ks1-bank-a"
    if fault == "existing":
        out.mkdir()
    elif fault == "link":
        out.symlink_to(tmp_path / "elsewhere")
    elif fault == "nested":
        out = tmp_path / "child" / out.name
    elif fault == "name":
        out = tmp_path / "blind"
    elif fault == "recipe":
        monkeypatch.setattr(ks, "VOICES", tuple(reversed(ks.VOICES)))
    elif fault == "doc":
        monkeypatch.setattr(ks, "PROTOCOL", "0" * 64)
    else:
        (tmp_path / ".git").mkdir()
    with pytest.raises(Invalid):
        ks.freeze(tmp_path, out, lambda *args: pytest.fail("unexpected callback"))


def test_identity_collision_and_callback_failure_are_closed(tmp_path):
    out = tmp_path / "ks1-bank-a"
    with pytest.raises(Invalid, match="ks1_reuse"):
        ks.freeze(tmp_path, out, lambda *args: synth("test", "one", 1.0))
    assert not (out / "manifest.jsonl").exists()

    def error(*args):
        raise RuntimeError("synthetic sentinel")

    with pytest.raises(Invalid, match="^ks1_callback$"):
        ks.freeze(tmp_path, tmp_path / "ks1-bank-b", error)


@pytest.mark.parametrize("noise, reason", [(0.0, "ks1_blank"), (1.0, "ks1_peak")])
def test_rejects_blank_frames_and_saturation(monkeypatch, noise, reason):
    monkeypatch.setattr(ks.fw, "_noise", lambda seed, n, rms: np.full(n, noise))
    with pytest.raises(Invalid, match=reason):
        ks._mix(next(ks.grid()), synth("test", "level", 1.0))


def test_changed_wave_during_freeze_blocks_publication(workspace):
    out = workspace / "ks1-bank-a"
    count = 0

    def tamper(*args):
        nonlocal count
        count += 1
        if count == 216:
            (out / "blind-1-900-0.wav").write_bytes(b"changed")
        return synth(*args)

    with pytest.raises(Invalid, match="ks1_wav"):
        ks.freeze(workspace, out, tamper)
    assert count == 216 and not (out / "manifest.jsonl").exists()


def test_adapter_checks_closed_bank_before_publishing_proof(workspace, monkeypatch):
    import speaker_model as model

    out = workspace / "ks1-bank-a"
    monkeypatch.setattr(model, "synthesizer", lambda _: synth)

    def after_manifest(_):
        assert (out / "manifest.jsonl").is_file()
        (out / "blind-1-900-0.wav").write_bytes(b"changed")

    monkeypatch.setattr(model, "preflight", after_manifest)
    with pytest.raises(Invalid, match="^ks1_wav$"):
        model.run(workspace, out)
    assert not out.with_suffix(".json").exists()
