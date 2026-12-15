"""Freeze the synthetic designs without Piper, inference, model files or WAV output."""

import hashlib
import json
import sys
from collections import Counter
from contextlib import nullcontext
from types import SimpleNamespace

import corpus
import experiment
import measure
import pytest
import recognize
import wake_training


# Counts, hash of labels and voice weights, hash of acoustic mixer inputs.
# The first three references were checked against commit 9233469c.
FROZEN_PLANS = {
    "tune": (
        348,
        "4a6ab5404e6c5b1def08a6fe37ffce81b35c8cc88409846e2abe2a9b8fb7a728",
        "47479165ad75b9eddba8fd11499fb7506355176e9a8a60312cd0ae50cf5dd7a0",
    ),
    "holdout": (
        280,
        "afe779205e65074e21e096ef6adf7deab386d10ffd1e0e6e977b63d5934b8d09",
        "474562e84d6b83c945af52f23d2f8747a23522c5eb0f11992e5684c00cacc3b0",
    ),
    "guard": (
        576,
        "56cf4af218e310ae85689278aa4c6618a51e341c470b607c07e601d9ba408608",
        "1a44e6158145459a370d9a653cd2b5ccb3dda11da0ae280480292f404c4abe69",
    ),
    "blind": (
        1760,
        "c058e0e0fef93c5a2bc1927aa7522fe4c6ec7de2e3c95d6c73aef0e1e113c297",
        "b31227007a289f12775d17ec0bcb2b5b7eaae3d9e987374aa56eadfb87f5f2b3",
    ),
}


def plan(module, directory, split, monkeypatch):
    trace = hashlib.sha256()
    original = module.digest

    def fake_hash(path):
        if path.name.endswith(".onnx.json"):
            return module.BLIND_CONFIG_HASHES[path.name.removesuffix(".onnx.json")]
        if path.suffix == ".onnx":
            return module.VOICE_HASHES[path.stem]
        if path.suffix == ".wav":
            return hashlib.sha256(path.name.encode()).hexdigest()
        return original(path)

    def mix(speech, background, seed, profile, pause):
        if pause:
            assert speech[1] == 16 * pause
            assert speech[0][0] == speech[2][0]
            assert speech[0][1] and speech[2][1]
        if profile == "overlap":
            assert background[0] != speech[0]
        record = [
            speech,
            background if profile == "overlap" else None,
            seed,
            profile,
            pause,
        ]
        trace.update(json.dumps(record, sort_keys=True, ensure_ascii=False).encode())
        return None, dict(
            onset=5120, end=7680, samples=12800, pause_ms=pause, clipped=0
        )

    monkeypatch.setitem(
        sys.modules, "numpy", SimpleNamespace(zeros=int, concatenate=list)
    )
    monkeypatch.setitem(
        sys.modules, "soundfile", SimpleNamespace(write=lambda *args, **kw: None)
    )
    monkeypatch.setitem(
        sys.modules,
        "piper_tts",
        SimpleNamespace(
            PiperVoice=SimpleNamespace(load=lambda path: path.stem),
            SynthesisConfig=dict,
        ),
    )
    monkeypatch.setattr(module, "digest", fake_hash)
    monkeypatch.setattr(
        module, "render", lambda voice, text, config: [voice, text, config]
    )
    monkeypatch.setattr(module, "mix", mix)
    monkeypatch.setattr(experiment, "digest", fake_hash)
    wav = SimpleNamespace(
        getframerate=lambda: 16000,
        getnchannels=lambda: 1,
        getsampwidth=lambda: 2,
        getnframes=lambda: 12800,
    )
    monkeypatch.setattr(experiment.wave, "open", lambda *args: nullcontext(wav))
    module.generate(directory / "models", directory / split, split)
    return trace.hexdigest()


@pytest.mark.parametrize("split", FROZEN_PLANS)
def test_predeclared_render_plans_and_complete_grids(split, tmp_path, monkeypatch):
    count, labels, expected = FROZEN_PLANS[split]
    voices = [
        (name, speaker, speed, corpus.VOICE_HASHES[name])
        for name, speaker, speed in corpus.VOICES[split]
    ]
    data = json.dumps((corpus.phrases(split), voices), ensure_ascii=False).encode()
    assert hashlib.sha256(data).hexdigest() == labels
    assert plan(corpus, tmp_path, split, monkeypatch) == expected
    bank = tmp_path / split
    assert not list(bank.glob("*.wav"))
    rows, summary = experiment.validate_bank(bank)
    assert len(rows) == summary["cases"] == count
    if split != "blind":
        return
    assert len({row["seed"] for row in rows.values()}) == count
    assert sum(row["request"] for row in rows.values()) == 800
    assert sum(row["action"] for row in rows.values()) == 512
    assert sum(row["named"] and not row["request"] for row in rows.values()) == 480
    for name, _, _ in corpus.VOICES[split]:
        voice = [row for row in rows.values() if row["voice"] == name]
        for profile in ("near", "far", "pause", "overlap"):
            group = [row for row in voice if row["profile"] == profile]
            assert Counter(r["length_scale"] for r in group) == dict.fromkeys(
                [0.88, 0.96, 1.04, 1.12], 55
            )
            assert {r["pause_ms"] for r in group} == (
                {180, 340, 500, 740} if profile == "pause" else {0}
            )
            if profile == "overlap":
                assert all(row["background"]["voice"] != name for row in group)
                assert {r["background"]["program"] for r in group} == set(range(4))
            else:
                assert all(row["background"] is None for row in group)
    key = next(k for k in rows if k.endswith("-3"))
    monkeypatch.setattr(recognize, "indexed", lambda _: rows)
    for field in (
        "background",
        "length_scale",
        "voice_config_sha256",
        "seed",
        "pause_ms",
    ):
        value = rows[key][field]
        rows[key][field] = None
        with pytest.raises(experiment.Invalid, match="blind_recipe_changed"):
            experiment.validate_bank(bank)
        rows[key][field] = value


def test_no_text_reuse_even_without_the_invocation_or_accents():
    def normalized(text):
        tokens = measure.words(text)
        return tuple(tokens[1:] if tokens[:1] == ["nexa"] else tokens)

    prior = {
        normalized(text)
        for split in ("tune", "guard", "holdout")
        for text, _ in corpus.phrases(split)
    }
    prior.update(normalized(text) for _, text in wake_training.samples())
    rows = corpus.phrases("blind")
    new = {normalized(text) for text, _ in rows}
    assert len(new) == len(rows) == 220
    assert not new.intersection(prior)
    assert sum(label == "none" for _, label in rows) == 120
    assert set(label for _, label in rows) == corpus.EFFECTS | {
        "time",
        "state",
        "temperature",
        "ask_climate",
        "ask_scene",
        "none",
    }
    assert all(text.startswith("Nexa, ") for text, label in rows if label != "none")
    assert all(normalized(t) not in prior | new for t in corpus.BLIND_PROGRAMS)


def test_config_and_model_hashes_bind_both_speakers(monkeypatch, tmp_path):
    known = {}
    for name, _, _ in corpus.VOICES["blind"]:
        known[tmp_path / f"{name}.onnx"] = corpus.VOICE_HASHES[name]
        known[tmp_path / f"{name}.onnx.json"] = corpus.BLIND_CONFIG_HASHES[name]
    assert len(known) == len(set(known.values())) == 4
    monkeypatch.setattr(corpus, "digest", known.__getitem__)
    corpus.verify_blind_assets(tmp_path)
    for path in known:
        value = known[path]
        known[path] = "0" * 64
        with pytest.raises(ValueError, match="configuration changed"):
            corpus.verify_blind_assets(tmp_path)
        known[path] = value


def test_blind_ids_do_not_accept_unknown_voices_or_profiles():
    assert recognize.ID.fullmatch("blind-1-219-3")
    for invalid in (
        "blind-0-0-0",
        "blind-2-001-0",
        "blind-0-003-4",
        "blind-00-001-2",
        "blind-1-002-1-more",
    ):
        assert not recognize.ID.fullmatch(invalid)
