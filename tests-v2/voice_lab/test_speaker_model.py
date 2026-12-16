"""KS1 model adapter tests do not require torch or a voice model."""

from types import SimpleNamespace

import numpy as np
import pytest

import speaker_model as sm
from experiment import Invalid


def stub(text="ensayo", phones="abc", n=481, dtype=np.float32):
    x = np.arange(n, dtype=dtype) / np.float32(n)
    return SimpleNamespace(
        graphemes=text, phonemes=phones, audio=SimpleNamespace(numpy=lambda: x)
    )


def convert(
    r, rate=lambda a, b, c: np.zeros((len(a) * b + c - 1) // c, dtype=np.float32)
):
    return sm.signal(r, "ensayo", set("abc"), rate)


def test_preserves_utterance_and_rate():
    assert convert(stub()).shape == (321,)
    assert convert(stub(n=480)).shape == (320,)


def test_spanish_opening_mark_does_not_excuse_unknown_speech_symbols():
    def render(phones):
        text = "¿ensayo?"
        return sm.signal(
            stub(text=text, phones=phones),
            text,
            set("abc?"),
            lambda a, b, c: np.zeros((len(a) * b + c - 1) // c, dtype=np.float32),
        )

    assert render("¿abc?").shape == (321,)
    for phones in ("¿", "¿¿abc?", "¿abcd?", "abc?", "¿¡abc?"):
        with pytest.raises(Invalid, match="ks_phones"):
            render(phones)


@pytest.mark.parametrize(
    "case",
    [
        stub(text="fragmento"),
        stub(phones=""),
        stub(phones="abcd"),
        stub(phones="a" * 510),
        stub(n=479),
        stub(dtype=np.float64),
    ],
)
def test_invalid_signal(case):
    with pytest.raises(Invalid):
        convert(case)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_bad_samples(value):
    a = stub()
    a.audio.numpy()[14] = value
    with pytest.raises(Invalid):
        convert(a)
    with pytest.raises(Invalid):
        convert(stub(), lambda *_: np.full(321, value, dtype=np.float32))


def test_voice_data_drift_changes_stamp(tmp_path, monkeypatch):
    from pathlib import Path

    voice = tmp_path / "espeakng_loader" / "lang" / "es"
    voice.parent.mkdir(parents=True)
    cache = tmp_path / "kokoro" / "__pycache__" / "model.pyc"
    cache.parent.mkdir(parents=True)
    cache.write_bytes(b"x")
    voice.write_bytes(b"a")
    dist = SimpleNamespace(
        files=[Path("espeakng_loader/lang/es"), Path("kokoro/__pycache__/model.pyc")],
        locate_file=lambda f: tmp_path / f,
    )
    monkeypatch.setattr(sm.metadata, "distribution", lambda _: dist)
    first = sm.front_end()
    cache.write_bytes(b"y")
    assert first == sm.front_end()
    voice.write_bytes(b"b")
    assert first != sm.front_end()


def test_pins_before_import(tmp_path):
    (tmp_path / "config.json").write_bytes(b"{}")
    with pytest.raises(Invalid, match="ks_model_pin"):
        sm.synthesizer(tmp_path)


def test_invalid_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "FILES", {})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(Invalid, match="ks_environment"):
        sm.preflight(tmp_path)


def test_no_render_outside_scope(tmp_path, monkeypatch, capsys):
    import sys

    monkeypatch.setitem(sys.modules, "speaker_reserve", SimpleNamespace())
    assert sm.main([str(tmp_path), str(tmp_path / "arbitrary")]) == 2
    assert capsys.readouterr().out.strip() == "ks_out"
