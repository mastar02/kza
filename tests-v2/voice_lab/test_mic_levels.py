"""The CLI sees a tiny generated bank, one fake detector and no installed ONNX."""

import json
import os
import sys
import wave
from types import SimpleNamespace

import corpus
import experiment as exp
import mic_levels as lab
import mic_levels_signal as audio
import pytest
import test_mic_levels_signal as samples
import test_wake_signal as fixture
import wake_signal as wake
from nbest import fingerprint

np = pytest.importorskip("numpy")


def miniature_bank(path):
    path.mkdir()
    split = path.name
    voice, speaker, speed = corpus.VOICES[split][0]
    phrase, label = corpus.phrases(split)[0]
    pcm = np.pad(samples.pcm(), (0, 6 * corpus.FRAME))
    profiles = (
        ("near", "far") if split == "tune" else ("near", "far", "pause", "overlap")
    )
    file = path / "manifest.jsonl"
    with file.open("x") as manifest:
        for i, profile in enumerate(profiles):
            key = f"{split}-0-000-{i}"
            wav = path / (key + ".wav")
            with wave.open(str(wav), "wb") as stream:
                stream.setparams((1, 2, corpus.HZ, len(pcm), "NONE", ""))
                stream.writeframes((pcm * 32768).astype("<i2").tobytes())
            row = dict(
                schema="nexa-synthetic-v1",
                id=key,
                split=split,
                room="escritorio",
                text=phrase,
                named=phrase.startswith("Nexa,"),
                request=label != "none",
                expected=label,
                action=label in corpus.EFFECTS,
                voice=voice,
                voice_sha256=corpus.VOICE_HASHES[voice],
                speaker=speaker,
                length_scale=speed,
                profile=profile,
                onset=audio.PREFIX,
                end=wake.SAMPLES + 1,
                samples=len(pcm),
                sha256=exp.digest(wav),
            )
            manifest.write(json.dumps(row) + "\n")
    return exp.digest(file)


@pytest.fixture
def demo(tmp_path, monkeypatch):
    state = SimpleNamespace(out=tmp_path / "out", calls=[], fault=None, root=tmp_path)
    state.args = [str(state.out)]
    assets = tmp_path / "assets"
    assets.mkdir()
    model = assets / "model"
    model.write_bytes(b"synthetic")
    pins = {"model": exp.digest(model)}
    state.assets = ["--assets", str(assets)]
    monkeypatch.setattr(lab, "_pins", lambda: pins)
    monkeypatch.setattr(lab, "NEAR", dict.fromkeys(wake.BANKS, 1))
    monkeypatch.setattr(
        corpus,
        "phrases",
        lambda split: [
            ("Sin llamada", "none")
            if split == "guard"
            else ("Nexa, apagá la luz", "off")
        ],
    )
    monkeypatch.setattr(
        exp, "version", lambda cmd: "e" * 40 if "rev-parse" in cmd else ""
    )
    for name in wake.BANKS:
        monkeypatch.setitem(corpus.VOICES, name, corpus.VOICES[name][:1])
        path = tmp_path / name
        monkeypatch.setitem(lab.frozen.binder.BANKS, name, miniature_bank(path))
        state.args += ["--" + name, str(path)]

    def infer(pcm):
        assert pcm.shape == (wake.SAMPLES,) and pcm.dtype == np.float32
        state.calls.append(bool(np.any(pcm)))
        if state.fault == "throw":
            raise RuntimeError("private synthetic marker")
        if state.fault == "mutate":
            pcm[0] = 1.5
        if state.fault == "nonfinite":
            return fixture.peaks(primary_peak=np.nan)
        if state.fault == "weight":
            model.write_bytes(b"changed")
        return fixture.peaks()

    def runtime(_):
        assert (
            os.environ["CUDA_VISIBLE_DEVICES"] == ""
            and os.environ["OMP_NUM_THREADS"] == "1"
        )
        assert "NEXA_BAD" not in os.environ
        meta = dict(
            sha256=pins,
            recipe=wake.RECIPE,
            python=sys.version.split()[0],
            numpy=np.__version__,
            onnxruntime="fixture",
        )
        return SimpleNamespace(evaluate=infer), {"model": model}, meta

    monkeypatch.setenv("NEXA_BAD", "unexpected")
    monkeypatch.setattr(wake, "runtime", runtime)
    monkeypatch.setattr(
        lab,
        "parallel",
        lambda banks, a, w, p: {b.name: lab._series(b, w, p, assets=a) for b in banks},
    )
    return state


def run(demo):
    return lab.main([*demo.args, *demo.assets])


def verify(demo):
    return lab.main([*demo.args, "--verify", exp.digest(demo.out / "run.json")])


def test_three_complete_banks_warmups_and_verification_without_runtime(
    demo, monkeypatch
):
    original = os.environ.copy()
    assert run(demo) == 0
    assert os.environ == original
    assert demo.calls == ([False] + [True] * 10) * 3
    report = exp.read_json(demo.out / "run.json")
    assert (
        report["state"] == "complete" and not report["production_authorized_by_report"]
    )
    assert report["protocol_sha256"] == fingerprint(report["protocol"])
    assert {p.name for p in demo.out.iterdir()} == {
        "run.json",
        *(k + ".jsonl" for k in wake.BANKS),
    }
    assert all(not p.stat().st_mode & 0o077 for p in [demo.out, *demo.out.iterdir()])
    for name in wake.BANKS:
        bank = report["banks"][name]
        assert bank["inputs"]["cases"] == (2 if name == "tune" else 4)
        overall = bank["overall"]
        assert overall["n"] == overall["end_outside"] == 1
        assert overall["views"]["original"]["probe"]["tail_above"] == 1
        row = exp.read_json(demo.out / (name + ".jsonl"))
        assert row.pop("row_sha256") == fingerprint(row)
        assert row["order"] == list(audio.VIEWS)
        assert "text" not in row
    assert run(demo) == 2
    monkeypatch.setattr(wake, "runtime", lambda *_: pytest.fail("loaded model"))
    monkeypatch.setattr(lab, "parallel", lambda *_: pytest.fail("spawned worker"))
    assert verify(demo) == 0
    path = demo.root / "assets/models/wakeword/model"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"synthetic")
    args = [*demo.args, *demo.assets, "--verify", exp.digest(demo.out / "run.json")]
    assert lab.main(args) == 0
    path.write_bytes(b"changed")
    assert lab.main(args) == 2
    assert lab.main([*demo.args, "--verify", "0" * 64]) == 2


@pytest.mark.parametrize(
    "fault",
    [
        "mutate",
        "nonfinite",
        "throw",
        "weight",
        "blind",
        "wrong_total",
        "unexpected_far",
        "manifest",
        "missing",
        "link",
        "gpu_only",
    ],
)
def test_fail_closed_including_out_of_profile_corruption(
    demo, monkeypatch, fault, capsys
):
    demo.fault = fault
    if fault == "blind":
        demo.args[2] = str(demo.root / "blind")
    elif fault == "wrong_total":
        monkeypatch.setitem(lab.NEAR, "tune", 2)
    elif fault == "unexpected_far":
        (demo.root / "tune/tune-0-000-1.wav").write_bytes(b"wrong")
    elif fault == "manifest":
        (demo.root / "tune/manifest.jsonl").write_text("{}")
    elif fault == "missing":
        demo.assets = []
    elif fault == "link":
        demo.out.symlink_to(demo.root / "tune")
    elif fault == "gpu_only":
        monkeypatch.setattr(
            wake, "runtime", lambda _: (_ for _ in ()).throw(exp.Invalid("unavailable"))
        )
    assert run(demo) == 2
    if demo.out.exists() and not demo.out.is_symlink():
        assert [p.name for p in demo.out.iterdir()] == ["run.json"]
        assert exp.read_json(demo.out / "run.json")["state"] == "error"
    if fault in (
        "blind",
        "wrong_total",
        "unexpected_far",
        "manifest",
        "missing",
        "link",
    ):
        assert not demo.calls
    assert "private synthetic marker" not in str(capsys.readouterr())


@pytest.mark.parametrize(
    "fault",
    [
        "gate",
        "nonfinite_time",
        "precision",
        "frame",
        "gain",
        "noise",
        "base",
        "pcm",
        "saturation",
        "order",
        "summary",
        "authority",
        "criteria",
        "registration",
        "trailing",
    ],
)
def test_cpu_rebuild_rejects_changed_evidence_after_outer_rehash(demo, fault):
    assert run(demo) == 0
    report_path = demo.out / "run.json"
    report = exp.read_json(report_path)
    path = demo.out / "guard.jsonl"
    row = exp.read_json(path)
    variant = row["views"]["A-6"]
    primary = variant["heads"]["primary"]
    if fault == "gate":
        primary["crossed"] = False
    elif fault == "nonfinite_time":
        variant["ms"] = -1
    elif fault == "precision":
        primary["peak"] = 0.40
    elif fault == "frame":
        primary["frame"] = 98
    elif fault == "gain":
        variant["gain_db"] = 6
    elif fault == "noise":
        row["mixing"]["noise_f64le_sha256"] = "0" * 64
    elif fault == "base":
        variant["mix_f64le_sha256"] = row["views"]["B0"]["mix_f64le_sha256"]
    elif fault == "pcm":
        variant["effective_s16le_sha256"] = "0" * 64
    elif fault == "saturation":
        variant["saturated"] += 1
    elif fault == "order":
        row["order"].reverse()
    elif fault == "summary":
        report["banks"]["guard"]["overall"]["n"] = 77
    elif fault == "authority":
        report["production_authorized_by_report"] = True
    elif fault == "criteria":
        report["criterion"]["probe"]["+6"]["additional_lab_test_only"] = True
    elif fault == "registration":
        report["protocol"]["pole"] = 0.9
        report["protocol_sha256"] = fingerprint(report["protocol"])
    del row["row_sha256"]
    row["row_sha256"] = fingerprint(row)
    path.write_text((json.dumps(row) + "\n") * (2 if fault == "trailing" else 1))
    report["banks"]["guard"]["rows_sha256"] = exp.digest(path)
    report_path.write_text(json.dumps(report))
    assert verify(demo) == 2


def child(bank, assets, work, pin):
    return os.getpid(), bank.name


def test_three_distinct_isolated_processes_without_running_onnx(monkeypatch, tmp_path):
    monkeypatch.setattr(lab, "_worker", child)
    banks = [tmp_path / name for name in wake.BANKS]
    results = lab.parallel(banks, tmp_path, tmp_path, "fake")
    assert results == {s: s for s in wake.BANKS}
