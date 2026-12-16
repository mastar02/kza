"""Model-free VP1-D tests. All output and test inputs live inside tmp_path."""

import hashlib
import json
import os
import sys
from collections import Counter
from types import SimpleNamespace as NS

import pytest

import corpus
import experiment as exp
import polarity_corpus as lab
import polarity_corpus_text as text
from nbest import fingerprint

np = pytest.importorskip("numpy")


def artificial(v, phrase):
    # A different dry signal per voice and text, without calling a TTS engine.
    vector = np.zeros(5120, dtype="f4")
    digest = hashlib.sha256(f"{v} {phrase}".encode()).digest()
    vector[:32] = np.frombuffer(digest, dtype=np.uint8).astype("f4") / 2048
    vector[32] = 0.25
    vector[-1] = -0.25
    return vector


def fake_mix(spoken, background, seed, profile, pause):
    assert background is None
    onset = lab.MARGIN + 11
    end = onset + len(spoken)
    out = np.zeros(end + lab.MARGIN + 7, dtype="f4")
    out[onset:end] = spoken
    out[onset - 1] = (seed % 1597 + 1) / 32768
    out[end] = 0.01 if profile == "near" else 0.02
    return out, dict(onset=onset, end=end, pause_ms=pause)


def test_margin_geometry_and_pause_are_shared_by_the_three_classes(monkeypatch):
    monkeypatch.setattr(corpus, "mix", fake_mix)
    for line in text.trio(8, 3):
        example = text.Example(line, 1, "near")
        assert example.pause_ms > 0
        words = []

        def synth(phrase):
            words.append(phrase)
            return artificial(1, phrase)

        dry = lab.speech(line, example.pause_ms, synth)
        assert words == list(line.parts())
        n = 16 * example.pause_ms
        assert len(dry) == 10240 + n and not dry[5120 : 5120 + n].any()
        for profile in text.PROFILES:
            signal = lab.mix(text.Example(line, 1, profile), dry)
            expected = np.rint(dry * 32768).astype("<i2").tobytes()
            assert len(signal) == len(expected) + 4 * lab.MARGIN
            assert signal[2 * lab.MARGIN : -2 * lab.MARGIN] == expected
        words.clear()
        assert len(lab.speech(line, 0, synth)) == 5120 and words == [line.text]


@pytest.mark.parametrize(
    "n,ok", [(12799, False), (12800, True), (112000, True), (112001, False)]
)
def test_boundaries_are_exact_and_never_crop_to_fit(n, ok, monkeypatch):
    e = text.Example(text.trio(0, 0)[0], 0, "near")

    def synth(phrase):
        return np.full(n - 2 * lab.MARGIN, 0.05, dtype="f4")

    monkeypatch.setattr(corpus, "mix", fake_mix)
    if not ok:
        with pytest.raises(exp.Invalid, match="duration_out_of_range"):
            lab.speech(e.line, 0, synth)
        with pytest.raises(exp.Invalid):
            lab.mix(e, synth(""))
        return
    out = lab.mix(e, lab.speech(e.line, 0, synth))
    assert lab.record(e, out)["samples"] == n
    assert len(out) == 2 * n


@pytest.mark.parametrize(
    "fault", ["silence", "nonfinite", "mix", "margin", "shift", "pause"]
)
def test_fails_closed_on_bad_dry_signal_or_manufacturing_marks(fault, monkeypatch):
    e = text.Example(text.trio(0, 0)[1], 0, "far")
    if fault in ("silence", "nonfinite"):
        v = 0 if fault == "silence" else float("nan")
        with pytest.raises(exp.Invalid):
            lab.speech(e.line, 0, lambda _: np.full(6000, v))
        return

    def broken(*args):
        signal, marks = fake_mix(*args)
        if fault == "mix":
            signal[marks["onset"] + 1] = float("nan")
        if fault == "margin":
            signal = signal[: marks["end"] + lab.MARGIN - 1]
        if fault == "shift":
            marks["onset"] += 1
        if fault == "pause":
            marks["pause_ms"] = 160
        return signal, marks

    monkeypatch.setattr(corpus, "mix", broken)
    with pytest.raises(exp.Invalid):
        lab.mix(e, artificial(0, "x"))


@pytest.fixture
def demo(tmp_path, monkeypatch):
    state = NS(
        root=tmp_path,
        voices=tmp_path / "voices",
        bank=tmp_path / "bank",
        calls=[],
        loaded=[],
    )
    state.voices.mkdir()
    pins = {}
    for key in lab.name_controls.voice_hashes():
        path = state.voices / key
        path.write_bytes(key.encode())
        pins[key] = corpus.digest(path)
    monkeypatch.setattr(lab.name_controls, "voice_hashes", lambda: pins)
    monkeypatch.setattr(lab, "VOICES", fingerprint(pins))
    monkeypatch.setattr(
        exp, "version", lambda cmd: "a" * 40 if "rev-parse" in cmd else ""
    )
    monkeypatch.setattr(lab, "version", lambda name: lab.PINS.get(name, "1.18.1"))
    monkeypatch.setitem(
        sys.modules, "onnxruntime", NS(disable_telemetry_events=lambda: None)
    )
    monkeypatch.setenv("NEXA_SECRET_FIXTURE", "never log")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")

    def loader(paths, spec):
        assert spec in text.VOICES and paths.keys() == pins.keys()
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert "NEXA_SECRET_FIXTURE" not in os.environ
        state.loaded.append(spec)
        v = text.VOICES.index(spec)

        def render(phrase):
            state.calls.append((v, phrase))
            return artificial(v, phrase)

        return render

    monkeypatch.setattr(lab.contrast, "voice", loader)
    monkeypatch.setattr(corpus, "mix", fake_mix)
    state.generate = ["generate", str(state.voices), str(state.bank)]
    return state


def test_full_matrix_publication_cpu_readback_no_dependency_on_training_label(
    demo, monkeypatch, capsys
):
    before = os.environ.copy()
    assert lab.main(demo.generate) == 0
    assert os.environ == before and tuple(demo.loaded) == text.VOICES
    assert len(demo.calls) == 1620
    pin = corpus.digest(demo.bank / "run.json")
    assert capsys.readouterr().out.splitlines()[-1] == f"complete 2160 {pin}"
    assert len(list(demo.bank.iterdir())) == 2161
    assert all(not p.stat().st_mode & 0o077 for p in (demo.bank, *demo.bank.iterdir()))
    assert not list(demo.root.glob(".vp1d-*"))
    assert lab.main(demo.generate) == 2
    monkeypatch.setattr(lab, "producer", lambda: pytest.fail("queried generator"))
    monkeypatch.setattr(lab, "voice_assets", lambda _: pytest.fail("checked model"))
    monkeypatch.setattr(lab.contrast, "voice", lambda *_: pytest.fail("loaded Piper"))
    monkeypatch.setattr(lab, "version", lambda _: pytest.fail("checked packages"))
    clips = lab.verified(demo.bank, pin)
    assert len(clips) == 2160 and len({row[0] for row in clips}) == 2160
    assert [row[0] for row in clips] == sorted(row[0] for row in clips)
    assert Counter(row[1] for row in clips) == dict.fromkeys(text.LABELS, 720)
    assert Counter(row[3] for row in clips)["d03-f07"] == 18
    for ident, label, v, phrase, pcm in clips:
        assert type(v) is int and 0 <= v < 3 and type(pcm) is bytes
        assert pcm == (demo.bank / (ident + ".s16le")).read_bytes()
        assert len(pcm) % 2 == 0 and len(pcm) >= 25600 and not pcm.startswith(b"RIFF")
    del clips
    assert lab.main(["verify", str(demo.bank), pin]) == 0
    assert lab.main(["verify", str(demo.bank), "0" * 64]) == 2


@pytest.fixture
def tiny(demo, monkeypatch):
    # A single complete trío keeps corruption tests cheap.
    grid, checks = text.grid()
    monkeypatch.setattr(text, "grid", lambda: (grid[:6], checks))
    monkeypatch.setattr(text, "ROWS", 6)
    return demo


@pytest.fixture
def saved(tiny):
    assert lab.main(tiny.generate) == 0
    tiny.index = tiny.bank / "run.json"
    tiny.pin = corpus.digest(tiny.index)
    tiny.log = exp.read_json(tiny.index)
    tiny.files = [tiny.bank / (r["id"] + ".s16le") for r in tiny.log["rows"]]
    return tiny


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "extra",
        "directory",
        "symlink",
        "hardlink",
        "changed",
        "wrong_pin",
        "source",
        "foreign_voice",
        "duration",
        "float",
        "flip",
        "template",
        "extra_column",
        "reorder",
        "duplicate_key",
        "nan",
        "extra_row",
        "consumer",
        "bad_json",
        "zero",
        "odd",
        "clone",
    ],
)
def test_reject_mutations_including_resealed_metadata(saved, fault):
    path = saved.files[-1]
    report = saved.log
    row = report["rows"][-1]
    if fault == "missing":
        path.unlink()
    if fault == "extra":
        (saved.bank / "report.txt").touch()
    if fault == "directory":
        (saved.bank / "extra").mkdir()
    if fault in ("symlink", "hardlink"):
        outside = saved.root / "outside"
        path.rename(outside)
        if fault == "symlink":
            path.symlink_to(outside)
        else:
            path.hardlink_to(outside)
    if fault == "changed":
        path.write_bytes(b"X" + path.read_bytes()[1:])
    if fault == "wrong_pin":
        with pytest.raises(exp.Invalid):
            lab.verified(saved.bank, "b" * 64)
        return
    if fault == "source":
        report["source"]["runners"]["polarity_corpus.py"] = "f" * 64
    if fault == "foreign_voice":
        row["voice"] = 4
    if fault == "duration":
        row["samples"] += 1
    if fault == "float":
        row["voice"] = float(row["voice"])
    if fault == "flip":
        row["label"] = "on" if row["label"] != "on" else "off"
    if fault == "template":
        row["phrase"] = "d07-f04"
    if fault == "extra_column":
        row["text"] = "unregistered"
    if fault == "reorder":
        report["rows"].reverse()
    if fault == "extra_row":
        report["rows"].append(row)
    if fault == "consumer":
        report["production_authorized"] = 0
    if fault in ("zero", "odd", "clone"):
        raw = (
            bytes(len(path.read_bytes()))
            if fault == "zero"
            else path.read_bytes() + b"x"
        )
        if fault == "clone":
            raw = saved.files[0].read_bytes()
        path.write_bytes(raw)
        row["pcm_s16le_sha256"] = corpus.digest(path)
        row["samples"] = len(raw) // 2
    encoded = json.dumps(report)
    if fault == "duplicate_key":
        encoded = '{"state":"complete",' + encoded[1:]
    if fault == "nan":
        encoded = '{"unbound":1e900,' + encoded[1:]
    if fault == "bad_json":
        encoded = "[]"
    saved.index.write_text(encoded)
    with pytest.raises(exp.Invalid):
        lab.verified(saved.bank, corpus.digest(saved.index))


@pytest.mark.parametrize(
    "fault",
    [
        "source",
        "voice",
        "runtime",
        "dirty",
        "mutate",
        "raised",
        "nonfinite",
        "collision",
        "overlap",
    ],
)
def test_no_partial_failure_or_private_exception(tiny, fault, monkeypatch, capsys):
    voice = next(iter(tiny.voices.glob("*.onnx")))
    if fault == "source":
        monkeypatch.setattr(lab, "PLAN", "a" * 64)
    if fault == "voice":
        voice.write_bytes(b"wrong")
    if fault == "runtime":
        monkeypatch.setattr(lab, "version", lambda _: "other")
    if fault == "dirty":
        monkeypatch.setattr(exp, "version", lambda _: "b" * 40)
    if fault == "collision":
        monkeypatch.setattr(text, "ROWS", 7)
    if fault == "overlap":
        tiny.generate[-1] = str(tiny.voices / "bank")
    original = corpus.mix

    def damaged(*args):
        if fault == "raised":
            raise ValueError("hidden fixture data")
        if fault == "mutate":
            voice.write_bytes(b"modified")
        signal, marks = original(*args)
        if fault == "nonfinite":
            signal[marks["end"]] = float("nan")
        return signal, marks

    monkeypatch.setattr(corpus, "mix", damaged)
    assert lab.main(tiny.generate) == 2
    assert not tiny.bank.exists() and not list(tiny.root.glob(".vp1d-*"))
    captured = capsys.readouterr()
    assert "hidden fixture" not in captured.err + captured.out
    if fault in ("source", "voice", "runtime", "dirty", "overlap"):
        assert not tiny.calls and not tiny.loaded


def test_real_profile_geometry_repeatability_and_margin_when_filter_is_optional(
    monkeypatch,
):
    # Only substitute the shaping filter if this test environment lacks SciPy.
    # The production mixing routine itself is the one used in either case.
    try:
        from scipy import signal
    except ImportError:
        signal = NS(lfilter=lambda b, a, samples: samples)
        monkeypatch.setitem(sys.modules, "scipy.signal", signal)
    assert callable(signal.lfilter)
    line = text.trio(0, 0)[0]
    spoken = lab.speech(line, 0, lambda _: artificial(0, line.text))
    raw = spoken.copy()
    outcomes = []
    for profile in text.PROFILES:
        e = text.Example(line, 0, profile)
        signal_a = lab.mix(e, spoken)
        assert signal_a == lab.mix(e, spoken)
        assert len(signal_a) == (len(raw) + 2 * lab.MARGIN) * 2
        assert any(signal_a[: lab.MARGIN * 2]) and any(signal_a[-lab.MARGIN * 2 :])
        outcomes.append(signal_a)
    assert outcomes[0] != outcomes[1] and np.array_equal(raw, spoken)


def test_reject_change_after_reading_a_previous_clip(saved, monkeypatch):
    checked = lab.checked

    def changed(path, pin, limit):
        raw = checked(path, pin, limit)
        if path == saved.files[-1]:
            saved.files[0].write_bytes(b"changed")
        return raw

    monkeypatch.setattr(lab, "checked", changed)
    with pytest.raises(exp.Invalid, match="changed_bank"):
        lab.verified(saved.bank, saved.pin)
