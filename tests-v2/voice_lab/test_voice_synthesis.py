"""VQ2. Synthetic arrays and test doubles for Piper, sampling and inference."""

import json
import sys
from collections import Counter
from types import SimpleNamespace as NS

import numpy as np
import pytest

import voice_synthesis as vs
from experiment import Invalid
from hybrid_run import sha


def packet():
    return dict(
        input=np.array([[1, 4, 2]], dtype=np.int64),
        input_lengths=np.array([3], dtype=np.int64),
        scales=np.array([0.5, 1, 0.8], dtype=np.float32),
    )


def test_probe_forwards_exactly_the_original_feed_and_audio():
    values = packet()
    output = [np.full((1, 1, 672), 0.05)]
    calls = []

    def engine(names, input_feed):
        calls.append(input_feed)
        return output

    probe = vs._Probe(NS(run=engine))
    assert probe.run(None, input_feed=values) is output
    assert len(calls) == 1 and calls[0] is values
    assert probe.calls == [((1, 4, 2), tuple(values["scales"].tolist()), False, 672)]


@pytest.mark.parametrize(
    "field,damaged",
    [
        ("input", np.array([1, 2, 3])),
        ("input_lengths", np.array([4])),
        ("scales", np.array([0, 1, np.nan])),
    ],
)
def test_malformed_graph_arguments_refused(field, damaged):
    feed = packet()
    feed[field] = damaged
    probe = vs._Probe(NS(run=lambda *a: pytest.fail("graph reached")))
    with pytest.raises(Invalid, match="^vq2_inputs$"):
        probe.run(None, feed)


def test_stages_separate_block_edges_from_inner_quiet_and_native_duration():
    def chunk(lead, tail):
        return NS(
            sample_rate=16000,
            sample_width=2,
            sample_channels=1,
            phonemes=["s", "t"],
            phoneme_ids=[3, 7],
            audio_float_array=np.r_[
                np.zeros(lead), np.full(3200, 0.05), np.zeros(tail)
            ],
        )

    chunks = [chunk(80, 640), chunk(960, 400)]
    calls = [((3, 7), (), False, c.audio_float_array.size) for c in chunks]
    rendered = np.concatenate([c.audio_float_array for c in chunks])
    observed = vs._stats(chunks, calls, 16000, {"s": [3]}, rendered, rendered[80:-400])
    m = observed.metrics
    assert m["chunks"] == 2 and m["inter_chunk_ms"] == 100
    assert m["direct_ms"] == 500 and m["boundary_trim_ms"] == 30
    assert m["inside60_ms"] == 100 and m["edge60_ms"] == 0
    assert m["graph_ms"] == m["piper_ms"] == m["resampled_ms"] == 530
    assert m["graph_ms_symbol"] == 132.5 and m["unmapped"] == 2
    chunks[0].sample_rate = 22050
    with pytest.raises(Invalid, match="^vq2_chunk_format$"):
        vs._stats(chunks, calls, 16000, {}, rendered, rendered)


class Voice:
    def __init__(self, session, config):
        self.session = session
        self.config = config

    def synthesize(self, text, syn_config):
        self.config.renders.append((self.config.index, text))
        for sentence in text.split(", "):
            phones = list(sentence)
            ids = [2 + ord(c) % 62 for c in phones]
            if self.config.index == 3:
                ids = [i + 1 for i in ids]
            opt = syn_config
            x = self.session.run(
                None,
                dict(
                    input=np.asarray([ids], np.int64),
                    input_lengths=np.asarray([len(ids)], np.int64),
                    scales=np.array(
                        [opt.noise_scale, opt.length_scale, opt.noise_w_scale],
                        np.float32,
                    ),
                ),
            )[0]
            yield NS(
                sample_rate=self.config.sample_rate,
                sample_width=2,
                sample_channels=1,
                audio_float_array=x.ravel(),
                phonemes=phones,
                phoneme_ids=ids,
            )


def voice_config(index):
    return dict(
        index=index,
        audio=dict(sample_rate=16000 if index < 3 else 22050),
        num_speakers=1,
        num_symbols=130 if index < 3 else 256,
        espeak=dict(voice="es"),
        inference=dict(
            length_scale=1.0,
            noise_scale=0.667 if index < 3 else 0.5,
            noise_w=0.8 if index < 3 else 0.333,
        ),
        **({} if index < 3 else dict(phoneme_type="espeak")),
    )


class Engine:
    def __init__(self, index, seed):
        self.hz = voice_config(index)["audio"]["sample_rate"]
        self.seed = seed or 0

    def run(self, _, feed):
        noise, length, width = map(float, feed["scales"])
        n = round(self.hz * (0.35 * length + 0.01 * width * (self.seed % 3)))
        x = np.full(n, 0.06 + noise * 0.01, dtype=np.float32)
        x[1::2] *= -1
        x[:640] = 0
        x[-560:] = 0
        return [x[None, None, :]]


def scipy_standin(x, up, down):
    n = (len(x) * up + down - 1) // down
    return x[np.arange(n) * down // up]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    env = NS(renders=[], seeds=[], sessions=[], seed=None, root=root)
    voices = root / "assets" / "voices"
    voices.mkdir(parents=True)
    indices = {}
    for i, name in enumerate(vs.ea.bank.CONFIG):
        model = voices / (name + ".onnx")
        model.write_bytes(name.encode())
        indices[model] = i
        cfg = voices / (name + ".onnx.json")
        cfg.write_bytes(vs.encode(voice_config(i)))
        monkeypatch.setitem(vs.ea.bank.CONFIG, name, sha(cfg.read_bytes()))
        monkeypatch.setitem(vs.corpus.VOICE_HASHES, name, sha(model.read_bytes()))

    def options(**kwargs):
        return NS(**kwargs, sentence_silence=0.0, normalize_audio=True, volume=1.0)

    def configure(raw):
        return NS(
            index=raw["index"],
            sample_rate=raw["audio"]["sample_rate"],
            phoneme_id_map={c: [1] for text in vs.PARTS for c in text},
            renders=env.renders,
        )

    def open_session(path):
        env.sessions.append((indices[path], env.seed))
        return Engine(indices[path], env.seed)

    def set_seed(value):
        env.seed = value
        env.seeds.append(value)

    monkeypatch.setattr(vs.exp, "source", lambda: {"git": "b" * 40})
    monkeypatch.setattr(vs, "session", open_session)
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        NS(set_seed=set_seed, disable_telemetry_events=lambda: None, __version__="toy"),
    )
    monkeypatch.setitem(
        sys.modules, "piper_tts", NS(PiperVoice=Voice, SynthesisConfig=options)
    )
    monkeypatch.setitem(
        sys.modules, "piper_tts.config", NS(PiperConfig=NS(from_dict=configure))
    )
    monkeypatch.setitem(sys.modules, "scipy", NS(__version__="toy"))
    monkeypatch.setitem(sys.modules, "scipy.signal", NS(resample_poly=scipy_standin))
    return env


def test_complete_probe_no_extra_calls_or_text(lab, capsys, monkeypatch):
    def independent_synth(i, text, scale):
        parts = [
            Engine(i, None)
            .run(None, dict(scales=np.array([0, scale, 0], np.float32)))[0]
            .ravel()
            for _ in text.split(", ")
        ]
        pcm = scipy_standin(
            np.concatenate(parts), 16000, voice_config(i)["audio"]["sample_rate"]
        )
        usable = np.flatnonzero(abs(pcm) > 0.002)
        return pcm[max(0, usable[0] - 480) : usable[-1] + 481]

    expected = sha(b"".join(vs.encode(r) for r, _ in vs.ea.waves(independent_synth)))
    monkeypatch.setitem(vs.vq.PINS, "ea2", expected)
    assert vs.main([str(lab.root)]) == 0
    data, err = capsys.readouterr()
    assert (
        not err
        and str(lab.root) not in data
        and "Nexa" not in data
        and ".onnx" not in data
    )
    report = json.loads(data)
    assert report["ea2_match"] and report["ea2_sha256"] == expected
    assert report["renders"] == len(lab.renders) == 480
    assert Counter(lab.renders) == {(v, t): 8 for v in range(4) for t in vs.PARTS}
    assert not report["production_authorized_by_report"] and not report["uses_asr"]
    assert lab.sessions == [(v, s) for s in vs.SEEDS for v in range(4)]
    assert len(lab.seeds) == 28 and lab.seeds[-4:] == [20261218] * 4
    assert [p.name for p in lab.root.iterdir()] == ["assets"]
    for index, summary in report["voices"].items():
        assert summary["profile"]["native_hz"] == (22050 if index == "3" else 16000)
        arms = summary["arms"]
        assert set(arms) == set(vs.ARMS)
        assert arms["historical"]["requested"] == [0, vs.ea.fw.VOICES[int(index)][2], 0]
        assert arms["unit"]["name"]["inter_chunk_ms"] == 0
        hz = summary["profile"]["native_hz"]
        # 350 ms at 22,050 Hz falls between samples. Compare whole frames.
        native = round(0.35 * hz)
        assert arms["unit"]["name"]["graph_ms"] == round(1000 * native / hz, 4)
        for condition, factor in (("short", 0.8), ("long", 1.2)):
            frames = round(hz * 0.35 * factor)
            observed = arms[condition]["vs_unit"]["median_ratio"]["graph_ms"]
            assert observed == round(frames / native, 4)
        assert arms["latent"]["vs_unit"]["same_duration"] == 15
        assert arms["latent"]["vs_unit"]["same_pcm"] == 0
        for arm in arms.values():
            assert arm["with_boundaries"] and arm["chunks"] > 15
            assert arm["inter_chunk_total_ms"] >= arm["inter_chunk_max_ms"] > 0
            assert not arm["unmapped_total"]
            assert not (
                arm["scales_different"]
                or arm["ids_different"]
                or arm["sid_inputs"]
                or arm["changed_length"]
            )
        s = summary["duration_seeds"]
        assert s["duration_changed"] == s["pcm_changed"] == 15
        assert s["std_median_ms"] > 0 and s["span_median_ms"] > 0
    controls = report["voices"]["3"]["arms"]["unit"]["voice0_vs_this"]
    assert controls["same_phones"] == 15 and controls["same_ids"] == 0


def test_changed_assets_abort_before_synthesis(lab, capsys):
    first = next((lab.root / "assets" / "voices").glob("*.onnx"))
    first.write_bytes(b"changed")
    assert vs.main([str(lab.root)]) == 1 and not lab.renders
    assert capsys.readouterr() == ("", "vq2_failed\n")


def test_terminal_no_text_on_failure(lab, monkeypatch, capsys):
    def fail(*args):
        print("synthetic fragment")
        print("internal detail", file=sys.stderr)
        raise RuntimeError("sensitive value")

    monkeypatch.setattr(vs, "run", fail)
    assert vs.main([str(lab.root)]) == 1
    assert capsys.readouterr() == ("", "vq2_failed\n")


def test_audit_records_effective_scales_when_the_adapter_changes_duration(lab):
    paths = vs.ea._inputs(lab.root)[0]
    make, _ = vs._factory(paths)

    def wrong(*args):
        model, probe, cfg = make(*args)
        cfg.length_scale = 1.25
        return model, probe, cfg

    _, summary = vs._arm(wrong, 0, voice_config(0), "unit", 20261216, {})
    assert summary["requested"] == [0, 1, 0]
    assert summary["effective"] == [[0, 1.25, 0]]
    assert summary["scales_different"] == summary["chunks"] > 0
