"""OF8-P. No installed runtime or external synthetic files are needed."""

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

import followup_phones as fp
import followup_phones_signal as sig
from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha
from phase_repeat_inputs import parse
from test_followup_audio import bank as bank


@pytest.mark.parametrize(
    "actual, label",
    [
        ("neksaapaga", "same"),
        ("neksapaga", "single_matching_vowel"),
        ("neksopaga", "different"),
        ("mesapaga", "unresolved"),
        ("neksaapago", "unresolved"),
    ],
)
def test_localized_only_when_outer_symbols_match(actual, label):
    result = fp.compare.boundary(list("neksa"), list("apaga"), list(actual))
    assert result["status"] == label and result["two_vowels"]
    assert fp.compare.boundary([], ["a"], ["a"])["status"] == "insufficient"
    assert not fp.compare.boundary(list("neksa"), list("no"), list("neksano"))[
        "two_vowels"
    ]


def _fake_write(file, x, hz, subtype, format="WAV"):
    assert subtype == "PCM_16" and format == "WAV" and hz == 16000
    body = to_wave(np.clip(np.floor(x * 32768), -32768, 32767).astype("<i2").tobytes())
    if isinstance(file, Path):
        file.write_bytes(body)
    else:
        file.write(body)


@pytest.fixture
def dsp(monkeypatch):
    def resample(x, n, d):
        assert n == d == 1
        return x

    def lfilter(a, b, x):
        assert a == [1] and b == [1, -0.82]
        return x + 0.25 * np.r_[0.0, x[:-1]]

    monkeypatch.setitem(
        sys.modules, "soundfile", NS(write=_fake_write, __libsndfile_version__="toy")
    )
    monkeypatch.setitem(
        sys.modules, "scipy.signal", NS(lfilter=lfilter, resample_poly=resample)
    )


def test_matched_noise_and_fixed_gain_even_with_different_lengths(dsp):
    ramp = np.linspace(-0.1, 0.1, 8000, dtype=np.float32)
    sample = dict(head=ramp[:1000], body=ramp[1000:], original=ramp)
    _, marks = fp.corpus.mix(ramp, None, 10000, "near", 0)
    case = dict(profile="near", seed=10000, **marks)
    views = sig.variants(
        {
            "Nexa": sample["head"],
            "apagá": sample["body"],
            "Nexa, apagá": ramp,
            "Nexa. apagá": np.zeros(12000, dtype=np.float32),
        },
        "Nexa, apagá",
    )
    assert len(views["split240"]) == len(ramp) + 3840
    assert not views["split240"][1000:4840].any()
    np.testing.assert_array_equal(views["split240"][4840:], views["body"])
    raw, receipt = sig.paired_mix(views, case)
    values = {
        name: np.frombuffer(data[44:], dtype="<i2").astype(np.float64) / 32768
        for name, data in raw.items()
    }
    for key, a in views.items():
        difference = values[key] - values["period"][: len(values[key])]
        d = difference[marks["onset"] : marks["onset"] + len(a)]
        assert np.max(abs(d - a * receipt["gain"])) <= 1 / 32768
        assert not difference[: marks["onset"]].any()
        assert not difference[marks["onset"] + len(a) :].any()
    assert receipt["noise_samples"] > receipt["common_samples"]


class Graph:
    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, names, feed):
        length = 40 * len(feed["input"][0])
        t = np.arange(length)
        tone = (np.sin(t * 0.17) * 0.1).astype(np.float32)
        return [np.pad(tone, (160, 80)).reshape(1, 1, -1)]


class Voice:
    calls = []

    def __init__(self, session, config):
        self.session = session
        self.config = config

    @classmethod
    def load(cls, path):
        cfg = parse(Path(str(path) + ".json").read_bytes())
        return cls(Graph(), NS(sample_rate=16000, phoneme_id_map=cfg["phoneme_id_map"]))

    def synthesize(self, text, syn_config):
        self.calls.append(text)
        phones = text.lower().replace("x", "ks").replace("á", "ˈa").replace("é", "ˈe")
        # The double removes a vowel on comma contact, not with a full stop.
        phones = phones.replace("a, a", "a, ")
        for piece in phones.replace(". ", ".|").split("|"):
            ids = [1, *(ord(p) % 100 for p in piece), 2]
            feed = dict(
                input=np.array([ids], dtype=np.int64),
                input_lengths=np.array([len(ids)], dtype=np.int64),
                scales=np.array(
                    [
                        syn_config.noise_scale,
                        syn_config.length_scale,
                        syn_config.noise_w_scale,
                    ],
                    dtype=np.float32,
                ),
            )
            out = self.session.run(None, feed)[0]
            yield NS(
                phonemes=list(piece),
                phoneme_ids=ids,
                audio_float_array=out[0, 0],
                sample_rate=16000,
                sample_channels=1,
                sample_width=2,
            )


def _config(**kwargs):
    return NS(normalize_audio=True, volume=1, sentence_silence=0, **kwargs)


def _setup(request, monkeypatch):
    root = request.getfixturevalue("bank")[0]
    assets = root / "assets/voices"
    assets.mkdir(parents=True)
    mapping = {c: [ord(c)] for c in " abcdefghijklmnopqrstuvwxyz.ˈ"}
    mapping["z"] = []
    cfg = encode(dict(audio=dict(sample_rate=16000), phoneme_id_map=mapping))
    for name, _, _ in fp.corpus.VOICES["tune"]:
        model = name.encode()
        (assets / (name + ".onnx")).write_bytes(model)
        (assets / (name + ".onnx.json")).write_bytes(cfg)
        monkeypatch.setitem(fp.corpus.VOICE_HASHES, name, sha(model))
        monkeypatch.setitem(fp.name_controls.CONFIG, name, sha(cfg))
    monkeypatch.setitem(
        sys.modules, "piper_tts", NS(PiperVoice=Voice, SynthesisConfig=_config)
    )
    monkeypatch.setitem(
        sys.modules, "onnxruntime", NS(disable_telemetry_events=lambda: None)
    )
    monkeypatch.setattr(fp.metadata, "version", lambda k: fp.vp.PINS.get(k, "toy"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    git = "a" * 40
    monkeypatch.setattr(
        fp.exp, "version", lambda args: "" if args[1] in ("status", "diff") else git
    )
    folder = root / "tune"
    manifest = folder / "manifest.jsonl"
    cases = [parse(line) for line in manifest.read_bytes().splitlines()]
    for case in cases:
        name = case["voice"]
        case["voice_sha256"] = fp.corpus.VOICE_HASHES[name]
        key = case["id"]
        if key not in fp.of.KEYS:
            continue
        v, i = map(int, key.split("-")[1:3])
        seed = 10000 * (v + 1) + 100 * i
        options = _config(
            speaker_id=0,
            length_scale=case["length_scale"],
            noise_scale=0,
            noise_w_scale=0,
        )
        raw = fp.corpus.render(
            Voice.load(assets / (name + ".onnx")), case["text"], options
        )
        signal, marks = fp.corpus.mix(raw, None, seed, "near", 0)
        path = folder / (key + ".wav")
        _fake_write(path, signal, 16000, "PCM_16")
        case.update(**marks, seed=seed, sha256=fp.corpus.digest(path))
    manifest.write_bytes(b"".join(map(encode, cases)))
    monkeypatch.setattr(fp, "TUNE", fp.corpus.digest(manifest))
    Voice.calls.clear()
    return root, root / "of8-phones-toy"


def test_cli_full_replay_and_independent_offline_reader(
    dsp, request, monkeypatch, capsys
):
    root, out = _setup(request, monkeypatch)
    args = list(map(str, (root, out)))
    assert fp.main(args) == 0
    seal = capsys.readouterr().out.strip()
    assert seal == fp.corpus.digest(out / "report.json")
    first = Voice.calls.copy()
    assert len(first) == 33
    assert fp.main([*args, "--verify", seal]) == 0
    assert Voice.calls == first * 2
    assert fp.main(args) == 2
    assert fp.main([*args, "--verify", "f" * 64]) == 2
    with monkeypatch.context() as m:
        produce = fp._generate

        def changed(*a):
            waves, receipt = produce(*a)
            k = fp._names()[2]
            waves[k] = waves[k][:-1] + bytes([waves[k][-1] ^ 1])
            return waves, receipt

        m.setattr(fp, "_generate", changed)
        with pytest.raises(Invalid, match="of8_rerender"):
            fp._run(root, out, seal, True)
    extra = root / "tune" / "unlisted"
    extra.write_bytes(b"unused")
    with pytest.raises(Invalid, match="of8_grid"):
        fp.load_verified(root, out, seal)
    extra.unlink()
    for name in ("piper_tts", "onnxruntime", "scipy.signal", "soundfile"):
        monkeypatch.setitem(sys.modules, name, None)
    rows, report = fp.load_verified(root, out, seal)
    assert len(rows) == 48 and [r["id"] for r in rows] == list(fp._names())
    assert sha(b"".join(map(encode, rows))) == report["manifest"]
    assert report["source"]["git"] == "a" * 40
    for i in range(0, 48, 4):
        old, body, split, period = rows[i : i + 4]
        assert old["sha256"] == fp.corpus.digest(
            root / "tune" / (old["source"] + ".wav")
        )
        assert old["text"] == split["text"]
        assert body["text"] == old["text"].removeprefix("Nexa, ")
        assert period["text"] == old["text"].replace("Nexa, ", "Nexa. ")
        if old["item"] == "bare_off":
            assert all(
                not r["applicable"] and r["sha256"] == old["sha256"]
                for r in rows[i : i + 4]
            )
        else:
            assert all(r["applicable"] for r in rows[i : i + 4])
    for v in report["analysis"]["voices"].values():
        off = v["boundary"]["named_off"]
        assert off["original"]["status"] == "single_matching_vowel"
        assert off["period"]["status"] == "same"
        assert off["split240_edges"]["inserted"] == 3840
        markers = v["parts"]["Nexa, apagá la luz"]
        assert markers["unmapped"] == markers["empty_mapping"] == 1
        assert markers["stress"] == ["ˈ"] and markers["pause"] == [","]
        assert v["parts"]["Nexa. apagá la luz"]["chunks"] == 2
    # A new file, even if no row refers to it, invalidates the inventory.
    extra = out / "bank" / "ignored"
    extra.write_bytes(b"extra")
    with pytest.raises(Invalid, match="of8_inventory"):
        fp.load_verified(root, out, seal)
    extra.unlink()
    for name in ("manifest.jsonl", rows[-1]["id"] + ".wav"):
        path = out / "bank" / name
        saved = path.read_bytes()
        path.write_bytes(saved[:-1] + bytes([saved[-1] ^ 1]))
        with pytest.raises(Invalid):
            fp.load_verified(root, out, seal)
        path.write_bytes(saved)
    forged = deepcopy(report)
    forged["analysis"]["voices"]["0"]["parts"]["Nexa"]["chunks"] += 1
    (out / "report.json").write_bytes(encode(forged))
    with pytest.raises(Invalid, match="of8_receipt"):
        fp.load_verified(root, out, sha(encode(forged)))


def test_declared_tokens_do_not_replace_graph_input():
    chunk = NS(
        sample_rate=16000,
        sample_channels=1,
        sample_width=2,
        audio_float_array=np.ones(8, dtype=np.float32),
        phonemes=["x", "ˌ"],
        phoneme_ids=[3, 4],
    )
    call = ([1, 2], (0.0, 1.0, 0.0), False, 8)
    note = sig._chunk(chunk, call, NS(sample_rate=16000, phoneme_id_map={"x": [1]}))
    assert (
        note["ids"] == [3, 4]
        and note["effective_ids"] == [1, 2]
        and not note["ids_agree"]
    )
    assert note["unmapped"] == note["stress"] == [1]


def test_source_checks_the_actual_producer_diff(monkeypatch):
    previous = "b" * 40
    monkeypatch.setattr(fp.exp, "source", lambda: dict(git="a" * 40))

    def git(args):
        if args[1] == "diff":
            assert (
                previous in args
                and "tests-v2/voice_lab/followup_phones_signal.py" in args
            )
            return "tests-v2/voice_lab/followup_phones_signal.py"
        return previous

    monkeypatch.setattr(fp.exp, "version", git)
    with pytest.raises(Invalid, match="of8_revision"):
        fp._source(previous)
