import io
import struct
import wave
from types import SimpleNamespace

import pytest

import solo_nano as subject
from experiment import Invalid


def fake_case(tmp_path, *, n=1280, rate=16000, channels=1, width=2):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as stream:
        stream.setparams((channels, width, rate, 0, "NONE", "NONE"))
        stream.writeframes(struct.pack("<h", -777) * n)
    raw = buf.getvalue()
    path = tmp_path / "test.wav"
    path.write_bytes(raw)
    return path, dict(
        id="test", schema="nexa-synthetic-v1", sha256=subject.sha(raw), samples=n
    )


def test_immutable_intervals(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("soundfile")
    path, case = fake_case(tmp_path)
    source = subject.waveform(path, case)
    clip = SimpleNamespace(start=1, end=100, row=dict(id="test", clip=0, samples=99))
    signal, h = subject.crop(source, clip, "test", 0)
    assert h == subject.sha(struct.pack("<f", -777 / 32768) * 99)
    np.testing.assert_array_equal(signal, source[1:100])
    assert len(signal.base) == 99 * 4
    with pytest.raises(ValueError):
        signal.flags.writeable = True
    with pytest.raises(Invalid):
        subject.waveform(path, dict(case, schema="unsealed"))
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(Invalid):
        subject.waveform(path, case)


@pytest.mark.parametrize("params", [{"rate": 8000}, {"channels": 2}, {"width": 1}])
def test_wave_headers(tmp_path, params):
    pytest.importorskip("numpy")
    pytest.importorskip("soundfile")
    with pytest.raises(Invalid):
        subject.waveform(*fake_case(tmp_path, **params))


@pytest.mark.parametrize(
    "edit",
    [
        dict(start=True),
        dict(start=-1),
        dict(end=6),
        dict(end=7),
        dict(start=1, end=1),
        dict(row={"id": "test", "clip": 0, "samples": 3, "pcm_f32le_sha256": "bad"}),
    ],
)
def test_bad_interval(edit):
    np = pytest.importorskip("numpy")
    opts = dict(start=0, end=3, row={"id": "test", "clip": 0, "samples": 3})
    opts.update(edit)
    with pytest.raises(Invalid):
        subject.crop(np.arange(6, dtype=np.float32), SimpleNamespace(**opts), "test", 0)


def test_shifted_and_wrong_position():
    np = pytest.importorskip("numpy")
    src = np.arange(6, dtype=np.float32)
    clip = SimpleNamespace(start=0, end=3, row={"id": "test", "clip": 0, "samples": 3})
    clip.row["pcm_f32le_sha256"] = subject.recognize.pcm_digest(src[1:4])
    with pytest.raises(Invalid):
        subject.crop(src, clip, "test", 0)
    del clip.row["pcm_f32le_sha256"]
    with pytest.raises(Invalid):
        subject.crop(src, clip, "test", False)


def test_bound_h90_agreement():
    base = dict(id="test", clip=0, samples=12, pcm_f32le_sha256="p", sha256="s")
    out = dict(base, text="luz")
    old = dict(base, reads=[dict(text="luz")])
    subject.verify_h90(old, out)
    for name in out:
        with pytest.raises(Invalid):
            subject.verify_h90(old, dict(out, **{name: "drift"}))


def test_time_not_in_identity():
    a = dict(clip=1, latency_ms=12, cpu_ms=24, samples=1600)
    b = dict(a, clip=2, latency_ms=7)
    assert subject.identity([a, b]) == subject.identity(
        [dict(a, latency_ms=42, cpu_ms=14), b]
    )
    assert subject.identity([a, b]) != subject.identity([b, a])
    assert subject.identity([a]) != subject.identity([dict(a, text="")])
    assert subject.timing([a, b])["real_time_factor"] == 0.095
    assert subject.timing([])["real_time_factor"] is None


def test_no_reuse_no_output_in_git(tmp_path):
    root = tmp_path.resolve()
    good = root / "si3-valid"
    subject.locations(root, good)
    good.mkdir()
    for out in [good, good / "si3-other", root / "other", subject.exp.ROOT / "si3-any"]:
        with pytest.raises(Invalid):
            subject.locations(root, out)


def test_native_error_stops_report(tmp_path, monkeypatch, capsys):
    def broken(*args):
        raise RuntimeError("never echo details")

    monkeypatch.setattr(subject.diagnostics, "monitored", broken)
    args = [
        s
        for name in ("root", "islands", "literal", "matrix", "output")
        for s in ("--" + name, str(tmp_path))
    ]
    assert subject.main(args) == 1
    captured = capsys.readouterr()
    assert not captured.out and captured.err == "si3_failed\n"
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("error", [True, 1, -1, None, "0"])
def test_nonzero_native_diagnostic_cannot_publish(tmp_path, monkeypatch, error):
    monkeypatch.setattr(
        subject.diagnostics,
        "monitored",
        lambda *_: ({}, {"errors": error}),
    )
    args = [
        s
        for name in ("root", "islands", "literal", "matrix", "output")
        for s in ("--" + name, str(tmp_path))
    ]
    assert subject.main(args) == 1
    assert not list(tmp_path.iterdir())


def test_independent_crops_are_not_cached_or_reordered(tmp_path, monkeypatch):
    np = pytest.importorskip("numpy")
    signal = np.arange(6, dtype=np.float32)
    monkeypatch.setattr(subject, "waveform", lambda *_: signal)
    calls = []

    def observe(recognizer, pcm, pin):
        assert not pcm.flags.writeable
        assert pin == subject.recognize.pcm_digest(pcm)
        calls.append(int(pcm[0]))
        return dict(text="ok", latency_ms=0.2, cpu_ms=0.15)

    monkeypatch.setattr(subject.sm, "observe", observe)

    def make(start, i):
        return SimpleNamespace(
            start=start, end=start + 3, row=dict(id="one", clip=i, samples=3)
        )

    views = {
        mode: {"one": [make(n, 0)], "two": []}
        for mode, n in zip(subject.METHODS, [2, 0, 0], strict=True)
    }
    views["speech"]["one"].append(make(3, 1))
    cases = {"one": {"sha256": "h"}, "two": {}}
    ref = dict(
        id="one",
        clip=0,
        sha256="h",
        samples=3,
        reads=[dict(text="ok")],
        pcm_f32le_sha256=subject.recognize.pcm_digest(signal[:3]),
    )
    rows, _ = subject.decode(None, tmp_path, cases, views, [ref])
    assert list(rows) == [
        ("cur", ("one", 0)),
        ("h90", ("one", 0)),
        ("speech", ("one", 0)),
        ("speech", ("one", 1)),
    ]
    assert calls == [2, 0, 0, 3]
    with pytest.raises(Invalid):
        subject.decode(None, tmp_path, cases, views, [ref, ref])
    with pytest.raises(Invalid):
        subject.decode(
            None, tmp_path, cases, views, [dict(ref, reads=[dict(text="different")])]
        )
    assert all((subject.exp.LAB / name).is_file() for name in subject.FILES)
