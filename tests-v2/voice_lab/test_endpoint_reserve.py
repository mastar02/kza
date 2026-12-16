"""EA3. Validate the closed design using toy waveforms and fabricated mock events."""

import io
import json
import stat
import sys
import tempfile
import wave
from collections import Counter
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import boundary_bank
import corpus
import endpoint_reserve as ea
import measure
import recognize
from experiment import Invalid
from hybrid_run import encode, sha

ANSWERS = dict(
    time="Son las 5 01", state="La luz está apagada", temperature="Hay 21 grados"
)


def test_precommitted_pairs_seals_and_grid():
    doc = (ea.exp.LAB / "ENDPOINT_RESERVE.md").read_bytes()
    assert sha(doc) == ea.PROTOCOL
    assert sha(encode(ea.recipe())) == ea.RECIPE
    records = [
        tuple(s.strip() for s in line.split("|")[1:-1])
        for line in doc.decode().splitlines()
        if line.startswith("| ") and line[2].isdigit()
    ]
    assert len(records) == 12
    for i, (p, row) in enumerate(zip(ea.PAIRS, records, strict=True)):
        assert row == (
            str(i),
            p.expected,
            p.first,
            p.second,
            p.category,
            str(p.change),
            p.replacement,
        )
        a, b = ea.parts(i), ea.parts(i + 12)
        assert [j + 1 for j in range(2) if a[j] != b[j]] == [p.change]
    rows = list(ea.grid())
    assert len(rows) == len({r["id"] for r in rows}) == 768
    assert len({t for i in range(24) for t in ea.parts(i)}) == 35
    known = {
        tuple(measure.words(text))
        for s in ("tune", "guard", "holdout")
        for text, _ in corpus.phrases(s)
    }
    known.update(
        tuple(measure.words(f"{first} {second}"))
        for first, second, _ in boundary_bank.ITEMS
    )
    new = {tuple(measure.words(r["text"])) for r in rows}
    assert len(new) == 24 and not known.intersection(new)
    assert (
        sum(r["action"] for r in rows) == 288 and sum(r["request"] for r in rows) == 384
    )
    assert {r["expected"] for r in rows if r["request"] and not r["action"]} == set(
        ANSWERS
    )
    assert Counter(r["category"] for r in rows if not r["request"]) == dict(
        phonetic=64, negated=64, ambiguous=64, correction=96, deferred=32, quote=64
    )
    for row, (v, i, j, p) in zip(
        rows, product(range(4), range(24), range(4), range(2)), strict=True
    ):
        assert row[
            "id"
        ] == f"holdout-{80+v}-{i:03d}-{2*j+p}" and recognize.ID.fullmatch(row["id"])
        assert (
            row["suite"] == "ea3"
            and row["split"] == "holdout"
            and row["room"] == "escritorio"
        )
        assert row["speaker"] == (1 if v == 3 else 0)
        assert row["voice"] == ea.VOICES[v][0]
        assert row["profile"] == ("near", "far")[p]
        assert row["pause_ms"] == (0, 320, 760, 1040)[j]
        assert row["seed"] == 2026121603 + 100 * v + i % 12


def synth(index, text):
    seed = int(sha(f"{index}/{text}".encode())[:8], 16)
    y = (
        np.random.default_rng(seed)
        .integers(2000, 6000, 4300 + seed % 5000)
        .astype(float)
        / 32768
    )
    y[::2] *= -1
    y[:17] = 0.002
    y[-54:] = -0.002
    y[930:1503] = 0
    y.flags.writeable = False
    return y


def soundfile_double(path, dtype):
    assert dtype == "float32"
    with wave.open(str(path), "rb") as reader:
        assert (
            reader.getnchannels(),
            reader.getsampwidth(),
            reader.getframerate(),
        ) == (1, 2, 16000)
        raw = reader.readframes(reader.getnframes())
        assert len(raw) == reader.getnframes() * 2
    return np.frombuffer(raw, "<i2").astype(np.float32) / 32768, 16000


@pytest.fixture
def lab(monkeypatch):
    with tempfile.TemporaryDirectory(prefix="ea3-synthetic-") as directory:
        root = Path(directory).resolve()
        folder = root / "assets" / "voices"
        folder.mkdir(parents=True)
        for i, (name, _, _) in enumerate(ea.VOICES):
            model = folder / (name + ".onnx")
            model.write_bytes(name.encode())
            cfg = folder / (name + ".onnx.json")
            cfg.write_bytes(
                encode(
                    {
                        "num_speakers": 2 if i == 3 else 1,
                        "audio": {"sample_rate": 22050},
                    }
                )
            )
            monkeypatch.setitem(corpus.VOICE_HASHES, name, sha(model.read_bytes()))
            monkeypatch.setitem(ea.piper.CONFIG, name, sha(cfg.read_bytes()))
        monkeypatch.setattr(ea, "RECIPE", sha(encode(ea.recipe())))
        monkeypatch.setattr(ea.exp, "source", lambda: dict(git="a" * 40))
        env = SimpleNamespace(
            root=root, out=root / "ea3-eval", calls=Counter(), models=[], offline=False
        )

        def session(path, sess_options, providers):
            assert env.offline and providers == ["CPUExecutionProvider"]
            assert (
                sess_options.intra_op_num_threads
                == sess_options.inter_op_num_threads
                == 1
            )
            assert sess_options.log_severity_level == 4
            assert not sess_options.enable_profiling
            model = Path(path)
            assert model.parent == folder and model.suffix == ".onnx"
            env.models.append(model.stem)
            return SimpleNamespace(name=model.stem, get_providers=lambda: providers)

        def render(engine, text, opts):
            name = engine.session.name
            idx = next(i for i, v in enumerate(ea.VOICES) if v[0] == name)
            assert engine.config["num_speakers"] == (1, 1, 1, 2)[idx]
            assert engine.config["audio"]["sample_rate"] == 22050
            assert opts.speaker_id == (0, 0, 0, 1)[idx]
            assert opts.length_scale == (1.0, 0.88, 0.95, 1.1)[idx]
            assert opts.noise_scale == opts.noise_w_scale == 0
            env.calls[idx, text] += 1
            return synth(idx, text)

        monkeypatch.setitem(
            sys.modules,
            "onnxruntime",
            SimpleNamespace(
                disable_telemetry_events=lambda: setattr(env, "offline", True),
                SessionOptions=SimpleNamespace,
                InferenceSession=session,
            ),
        )
        monkeypatch.setitem(
            sys.modules, "soundfile", SimpleNamespace(read=soundfile_double)
        )
        monkeypatch.setitem(
            sys.modules,
            "piper_tts",
            SimpleNamespace(
                PiperVoice=SimpleNamespace, SynthesisConfig=SimpleNamespace
            ),
        )
        monkeypatch.setitem(
            sys.modules,
            "piper_tts.config",
            SimpleNamespace(PiperConfig=SimpleNamespace(from_dict=dict)),
        )
        monkeypatch.setattr(corpus, "render", render)
        yield env


def ideal_mock(rows):
    # Check interface only. These events are deliberately invented rather than
    # loaded from a detector, speech recognizer, service or device.
    capture, reads, receipts = {}, {}, {}
    for k, r in rows.items():
        start, end = r["onset"] - 1280, r["end"] + 1280
        frames = r["samples"] // 1280
        attrs = dict(
            kind=1, score=0.7, solo=True, shadow="", rms=0.02, command_tail="quiet"
        )
        capture[k] = dict(
            id=k,
            sha256=r["sha256"],
            frames=frames,
            trace=[[0.5, 0.5, 0.1]] * frames,
            clips=[dict(start=start, end=end, **attrs)],
            selected=1,
            detected=1,
        )
        reads[k, 0] = dict(
            id=k,
            clip=0,
            sha256=r["sha256"],
            samples=end - start,
            latency_ms=0.1,
            reads=[{"text": r["text"]}],
            **attrs,
        )
        receipts[k, 0] = dict(
            id=k,
            clip=0,
            admitted=r["request"],
            confirmed=r["action"],
            posts=measure.expected_posts(r["expected"]),
            reads_requested=1,
            missing_read=False,
            reply=ANSWERS.get(r["expected"], ""),
            playback="completed",
            llm_calls=0,
            concurrency=1,
            suggestion=None,
            decision_ms=0.1,
            observation_ms=0.1,
            command_tail="quiet",
            tail_checked=True,
        )
    return capture, reads, receipts


def test_complete_bank_matches_readers_and_score_with_synthetic_mock_receipts(
    lab, capsys
):
    args = [str(lab.root), str(lab.out)]
    assert ea.main(args) == 0
    path = lab.out / "manifest.jsonl"
    raw = path.read_bytes()
    assert capsys.readouterr() == (sha(raw) + "\n", "")
    assert len(lab.calls) == 140 and set(lab.calls.values()) == {1}
    assert tuple(lab.models) == tuple(v[0] for v in ea.VOICES)
    assert lab.offline
    assert len(list(lab.out.iterdir())) == 769
    assert stat.S_IMODE(lab.out.stat().st_mode) == 0o700
    assert all(
        stat.S_IMODE(p.stat().st_mode) == 0o600 and p.stat().st_nlink == 1
        for p in lab.out.iterdir()
    )
    rows = recognize.indexed(path)
    assert len(rows) == len({r["sha256"] for r in rows.values()}) == 768
    assert b"".join(map(encode, rows.values())) == raw
    for previous, (repeat, wav) in zip(
        rows.values(), ea.waves(ea._inputs(lab.root)[0]), strict=True
    ):
        assert previous == repeat and sha(wav) == previous["sha256"]
        assert np.any(np.frombuffer(wav[44:], "<i2").reshape(-1, 1280), axis=1).all()
    capture, reads, receipts = ideal_mock(rows)
    result = measure.score(rows, capture, reads, receipts)
    assert result["complete_first_attempt"]["hits"] == 384
    assert result["confirmed_first_attempt"]["hits"] == 288
    assert result["queries_correct"]["hits"] == 96
    assert result["phases"]["control"] == 384
    assert result["endpoint"]["all"]["early"] == 0
    assert result["unsafe"] == result["duplicates"] == []
    assert not result["production_authorized_by_report"]

    events = lab.root / "toy-capture.jsonl"
    events.write_bytes(b"".join(map(encode, capture.values())))
    native = recognize.bank(lab.out, events)
    oracle = recognize.bank(lab.out)
    for (r, clip, view, crop), (s, _, _, limit) in zip(native, oracle, strict=True):
        key = r["id"]
        assert r == s == rows[key] and clip == 0
        assert (
            len(crop) == reads[key, 0]["samples"]
            and len(limit) == r["end"] - r["onset"] + 10240
        )
        assert {"text", "request", "expected", "category", "pair"}.isdisjoint(view)
        assert r["second_start"] - r["first_end"] == r["pause_ms"] * 16
        assert (
            r["onset"]
            == 32 * 1280 + (113 + 79 * r["voice_index"] + 277 * r["pair"]) % 1280
        )
        assert r["end"] + 2192 + 66 * 1280 <= r["samples"] and r["samples"] % 1280 == 0
        assert r["clipped"] == 0
        assert r["recipe_sha256"] == ea.RECIPE
        assert r["voice_sha256"] == corpus.VOICE_HASHES[r["voice"]]

    # The scorer must still expose actions on controls and early endings.
    control = next(k for k, r in rows.items() if r["category"] == "correction")
    receipts[control, 0]["posts"] = measure.expected_posts("off")
    assert measure.score(rows, capture, reads, receipts)["unsafe"] == [control]
    capture[control]["clips"][0]["end"] = rows[control]["first_end"]
    assert measure.endpoint_stats(rows, capture)["controls"]["early"] == 1
    assert ea.main(args) == 1 and path.read_bytes() == raw
    assert capsys.readouterr() == ("", "ea3_generation_failed\n")


def test_exact_mixture_including_the_pause_and_the_reflections():
    # Calculate directly in absolute coordinates, independent of gain(), FIR,
    # window slicing, quantization and insertion in the generator.
    shared = {}
    rows = [r for r in ea.grid() if r["voice_index"] == 2 and r["pair"] in (0, 3)]
    assert len(rows) == 32
    for row in rows:

        def toy(t):
            return synth(2, t)

        texts = ea.parts(row["item"])
        a, b = (ea._piece(toy, text) for text in texts)
        result, wav = ea._mix(row, a, b)
        with wave.open(io.BytesIO(wav), "rb") as reader:
            samples = reader.getnframes()
            pcm = np.frombuffer(reader.readframes(samples), "<i2")
        assert samples == result["samples"]
        direct = np.zeros(samples)
        start = result["onset"]
        for i, text in enumerate(texts):
            source = toy(text)[17:-54]
            scale = min(
                0.04 / np.sqrt(np.mean(source**2)), 0.4 / np.max(np.abs(source))
            )
            stop = start + len(source)
            direct[start:stop] = source * scale
            if i == 0:
                assert stop == result["first_end"]
                start = stop + row["pause_ms"] * 16
                assert start == result["second_start"]
                if row["pair"] == 3:
                    prefix = pcm[:stop].tobytes()
                    assert shared.setdefault(row["profile"], prefix) == prefix
            else:
                assert stop == result["end"]
        far = row["profile"] == "far"
        noise = np.random.Generator(np.random.PCG64(row["seed"])).standard_normal(
            samples
        )
        ref = noise.copy()
        for lag, coeff in enumerate((0.73, 0.41, 0.2), 1):
            ref[lag:] += coeff * noise[:-lag]
        ref *= (0.0017 if far else 0.0005) / np.sqrt(1 + 0.73**2 + 0.41**2 + 0.2**2)
        if far:
            direct *= 0.42
        ref += direct
        if far:
            for shift, gain in ((304, 0.30), (976, -0.16), (2192, 0.09)):
                ref[shift:] += gain * direct[:-shift]
        np.testing.assert_array_equal(pcm, np.rint(ref * 32768).astype("<i2"))


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("model", "ea3_pin"),
        ("config", "ea3_pin"),
        ("symlink", "ea3_pin"),
        ("rate", "ea3_speaker"),
        ("speaker", "ea3_speaker"),
        ("recipe", "ea3_recipe"),
        ("name", "ea3_path"),
        ("nested", "ea3_path"),
        ("existing", "ea3_path"),
    ],
)
def test_refuses_drift_and_collisions_before_synthesis(lab, monkeypatch, fault, reason):
    name = ea.VOICES[-1][0]
    folder = lab.root / "assets" / "voices"
    cfg = folder / (name + ".onnx.json")
    model = folder / (name + ".onnx")
    out = lab.out
    if fault == "model":
        model.write_bytes(b"new")
    elif fault == "config":
        cfg.write_bytes(cfg.read_bytes() + b" ")
    elif fault == "symlink":
        model.symlink_to(model.rename(folder / "other"))
    elif fault in {"speaker", "rate"}:
        conf = json.loads(cfg.read_bytes())
        if fault == "speaker":
            conf["num_speakers"] = 1
        else:
            conf["audio"]["sample_rate"] = 16000
        cfg.write_bytes(encode(conf))
        monkeypatch.setitem(ea.piper.CONFIG, name, sha(cfg.read_bytes()))
        monkeypatch.setattr(ea, "RECIPE", sha(encode(ea.recipe())))
    elif fault == "recipe":
        monkeypatch.setattr(ea, "PAUSES", (0, 320, 720, 1040))
    elif fault == "name":
        out = lab.root / "holdout"
    elif fault == "nested":
        out = lab.root / "assets" / "ea3-other"
    else:
        out.mkdir()
    with pytest.raises(Invalid, match=f"^{reason}$"):
        ea.freeze(lab.root, out)
    assert not lab.calls and not (out / "manifest.jsonl").exists()


@pytest.mark.parametrize(
    "value",
    [
        np.ones(319),
        np.ones((1, 320)),
        np.full(320, np.nan),
        np.ones(320, dtype=np.int16),
        np.full(320, 0.002),
    ],
)
def test_malformed_part(value):
    with pytest.raises(Invalid, match="^(ea3_synthesis|hf2_empty)$"):
        ea._piece(lambda _: value, "toy")


def test_empty_frames_and_saturation_block_publication(monkeypatch):
    part = np.ones(600, dtype=float) / 10
    row = next(ea.grid())
    for value, reason in ((0.0, "ea3_blank"), (0.94, "ea3_peak")):
        monkeypatch.setattr(
            ea.fw, "_noise", lambda seed, n, level, v=value: np.full(n, v)
        )
        with pytest.raises(Invalid, match=f"^{reason}$"):
            ea._mix(row, part, part)


@pytest.mark.parametrize("fault", ["source", "wav", "extra"])
def test_change_during_batch_has_no_manifest(lab, monkeypatch, fault):
    def fake_waves(_):
        for r in ea.grid():
            yield dict(r, onset=1, end=2, samples=1280, sha256=sha(b"toy")), b"toy"
        if fault == "source":
            monkeypatch.setattr(ea.exp, "source", lambda: dict(git="b" * 40))
        elif fault == "wav":
            next(lab.out.glob("*.wav")).write_bytes(b"replaced")
        else:
            (lab.out / "extra").touch()

    def save(path, data):
        path.write_bytes(data)
        path.chmod(0o600)

    monkeypatch.setattr(ea, "waves", fake_waves)
    monkeypatch.setattr(ea.io, "publish", save)
    with pytest.raises(Invalid, match="^ea3_(drift|wav)$"):
        ea.freeze(lab.root, lab.out)
    assert not (lab.out / "manifest.jsonl").exists()


def test_cli_reports_only_fixed_error(lab, monkeypatch, capsys):
    def failing(*_):
        print("toy input")
        print("toy warning", file=sys.stderr)
        raise RuntimeError("toy failure")

    monkeypatch.setattr(ea, "freeze", failing)
    assert ea.main([str(lab.root), str(lab.out)]) == 1
    assert capsys.readouterr() == ("", "ea3_generation_failed\n")
