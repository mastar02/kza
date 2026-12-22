"""WK232-E. Synthetic WAVs, a local graph double and no model packages."""

from hashlib import sha256
from io import BytesIO
import json
import sys
from types import SimpleNamespace as NS
import wave

import numpy as np
import pytest

from experiment import Invalid
import spanish_window_equivalence as lab
from test_boundary_trace import _manifest

F = 1280
NAMES = [f"/layers.{i}/norm_out/LayerNormalization_output_0" for i in (7, 12, 16)]


def _port(name, kind, shape):
    return NS(name=name, type=NS(tensor_type=NS(elem_type=kind, shape=NS(dim=shape))))


def _graph(rnnt):
    return NS(
        input=[_port("audio_signal", 1, [1, 80, 160]), _port("length", 7, [1])],
        output=[_port("outputs", 1, [1, 512, 20]), _port("encoded_lengths", 7, [1])]
        if rnnt
        else [NS(name="logprobs")],
        node=[NS(op_type="LayerNormalization", output=[name]) for name in NAMES],
    )


def _onnx():
    def load(data):
        assert data in (b"rnnte/encoder.int8.onnx", b"ctces/model.int8.onnx")
        rnnt = data.startswith(b"rnnte/")
        graph = _graph(rnnt)

        def render(*, deterministic):
            assert deterministic
            assert [v.name for v in graph.output[-3:]] == NAMES
            for v in graph.output[-3:]:
                tensor = v.type.tensor_type
                assert tensor.elem_type == 1
                assert tensor.shape.dim == ([1, 20, 512] if rnnt else [None, None, 512])
            return data + b"/exposed"

        return NS(graph=graph, SerializeToString=render)

    return NS(
        __version__="1.23.2",
        TensorProto=NS(FLOAT=1, INT64=7),
        helper=NS(make_tensor_value_info=_port),
        load_model_from_string=load,
    )


def _values(i):
    values = [np.full((1, 20, 512), i + layer, dtype="<f4") for layer in (7, 12, 16)]
    for value in values:
        value[0, 0, 0] = 0
    return values


def _install(monkeypatch, state):
    def session(body, sess_options, providers):
        assert state.off and providers == ["CPUExecutionProvider"]
        assert (
            not sess_options.enable_profiling and sess_options.inter_op_num_threads == 1
        )
        vad = type(body) is str
        assert sess_options.intra_op_num_threads == (1 if vad else 2)

        def run(names, fields):
            if vad:
                return [np.ones((1, 1), np.float32), fields["state"]]
            signal = fields["audio_signal"]
            assert signal.shape == (1, 80, 160) and not signal.flags.writeable
            assert fields["length"].dtype == np.int64 and fields["length"].tolist() == [
                160
            ]
            rnnt = body.startswith(b"rnnte/")
            assert names == (["outputs", "encoded_lengths"] if rnnt else []) + NAMES
            code = int(signal[0, 0, 0])
            values = _values(code)
            if not rnnt:
                state.calls.append(code)
                state.signal = signal
                return values
            assert signal is state.signal
            state.signal = None
            state.alter(values, code)
            return [
                values[-1].transpose(0, 2, 1).copy(),
                np.array([20], np.int64),
                *values,
            ]

        return NS(run=run, get_providers=lambda: providers)

    def features(knf, opts, pcm):
        assert pcm.size == 20 * F and not pcm.flags.writeable and not pcm[: 5 * F].any()
        return np.full((1, 80, 160), pcm[-1] * 32768, dtype="<f4")

    ort = NS(
        __version__="1.32.0",
        disable_telemetry_events=lambda: setattr(state, "off", True),
        SessionOptions=NS,
        InferenceSession=session,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "onnx", _onnx())
    monkeypatch.setitem(sys.modules, "kaldi_native_fbank", NS())
    monkeypatch.setattr(lab.frontend, "identity", lambda: dict(threads=2))
    monkeypatch.setattr(lab.frontend, "options", lambda knf: None)
    monkeypatch.setattr(lab.frontend, "features", features)
    monkeypatch.setattr(lab.exp, "source", lambda: dict(git=state.ref, dirty=False))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


@pytest.fixture
def bank(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    state = NS(root=root, ref="1" * 40, calls=[], off=False, alter=lambda *_: None)
    _install(monkeypatch, state)
    folder = root / "tune"
    folder.mkdir()
    cases = _manifest("tune")
    state.expected = []
    for i, row in enumerate(cases, 1000):
        if row["request"]:
            state.expected.append(i)
        data = BytesIO()
        with wave.open(data, "wb") as f:
            f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            f.writeframes(i.to_bytes(2, "little") * (15 * F))
        raw = data.getvalue()
        row.update(onset=4 * F, end=10 * F, samples=15 * F, sha256=lab.sha(raw))
        (folder / (row["id"] + ".wav")).write_bytes(raw)
    manifest = b"".join(lab.encode(row) for row in reversed(cases))
    (folder / "manifest.jsonl").write_bytes(manifest)
    monkeypatch.setitem(lab.ctc_crops.BANKS, "tune", lab.sha(manifest))
    vad = root / "assets/models/vad/silero_vad.onnx"
    vad.parent.mkdir(parents=True)
    vad.write_bytes(b"vad")
    monkeypatch.setattr(lab.w, "VAD", lab.sha(b"vad"))
    monkeypatch.setitem(lab.w.RULE, "silero", lab.w.VAD)
    for name in lab.ENGINES:
        folder = root / "assets/asr37" / name
        folder.mkdir(parents=True)
        for filename in lab.models.MODELS[name][2]:
            raw = f"{name}/{filename}".encode()
            (folder / filename).write_bytes(raw)
            monkeypatch.setitem(lab.models.MODELS[name][2], filename, lab.sha(raw))
    state.summary = root / lab.OUT / lab.REPORT
    return state


def test_cli_replays_only_aggregates_in_signal_layer_order(bank, monkeypatch, capsys):
    ticks = iter(v for i in [10_000, *range(1, 102)] for v in (0, i, 0, 2 * i))
    monkeypatch.setattr(lab, "time", NS(perf_counter_ns=lambda: next(ticks)))
    assert lab.main([str(bank.root)]) == 0
    raw = bank.summary.read_bytes()
    seal = lab.sha(raw)
    assert capsys.readouterr().out == seal + "\n"
    data = json.loads(raw)
    assert (
        data["requests"] == data["all_layers_equal"] == 102
        and bank.calls == bank.expected
    )
    assert data["synthetic_only"] and not data["language_equivalence_measured"]
    assert (
        not data["production_authorized_by_report"]
        and not data["independent_validation"]
    )
    assert data["cost"]["warm_runs"] == 101 and data["cost"]["peak_rss_kib"] > 0
    assert data["cost"]["ctces"] == dict(p50_ns=51, p95_ns=96, p99_ns=100)
    assert data["cost"]["rnnte"] == dict(p50_ns=102, p95_ns=192, p99_ns=200)
    assert data["layers"] == {
        str(i): dict(equal=102, max_abs_delta=0.0) for i in (7, 12, 16)
    }
    expected = sha256()
    for i in bank.expected:
        for layer in (7, 12, 16):
            expected.update(bytes(4) + np.float32(i + layer).tobytes() * (20 * 512 - 1))
    assert data["activation_sha256"] == dict.fromkeys(
        ("ctces", "rnnte"), expected.hexdigest()
    )
    assert (
        b"tune-0-" not in raw
        and str(bank.root).encode() not in raw
        and b"Nexa," not in raw
    )
    monkeypatch.setattr(lab, "time", NS())
    monkeypatch.setattr(lab, "resource", NS())
    assert lab.main([str(bank.root), "--verify", seal]) == 0
    assert capsys.readouterr().out == seal + "\n"
    assert bank.calls == bank.expected * 2 and bank.summary.read_bytes() == raw
    with pytest.raises(Invalid, match="^wk232_exists$"):
        lab.run(bank.root)


def test_preserve_disagreement_by_layer_and_reject_replay_drift(bank):
    def change(values, code):
        if code == bank.expected[0]:
            values[0][0, 0, 0] = -0.0
            values[1][0, 0, 1] += 0.5
        if code == bank.expected[-1]:
            values[2][0, 1, 2] -= 2

    bank.alter = change
    seal = lab.run(bank.root)
    obj = json.loads(bank.summary.read_bytes())
    assert obj["all_layers_equal"] == 100
    assert obj["layers"] == {
        "7": dict(equal=101, max_abs_delta=0.0),
        "12": dict(equal=101, max_abs_delta=0.5),
        "16": dict(equal=101, max_abs_delta=2.0),
    }
    assert len(set(obj["activation_sha256"].values())) == 2
    assert lab.run(bank.root, seal) == seal
    bank.alter = lambda *_: None
    with pytest.raises(Invalid, match="^wk232_replay$"):
        lab.run(bank.root, seal)
    assert lab.sha(bank.summary.read_bytes()) == seal


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda g: g.node.pop(), "layer"),
        (lambda g: g.node.append(g.node[-1]), "layer"),
        (lambda g: setattr(g.node[1], "op_type", "Add"), "layer"),
        (lambda g: g.output.reverse(), "outputs"),
        (lambda g: g.output.pop(), "outputs"),
        (lambda g: setattr(g.input[0], "name", "x"), "outputs"),
        (lambda g: g.output[1].type.tensor_type.shape.dim.append(1), "port"),
        (lambda g: setattr(g.input[1].type.tensor_type, "elem_type", 1), "port"),
    ],
)
def test_preserve_graph_contract(change, reason):
    graph = _graph(True)
    change(graph)
    with pytest.raises(Invalid, match=f"^wk232_{reason}$"):
        lab._expose(graph, NAMES, _onnx())


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda v: v.pop(), "activations"),
        (lambda v: v[3].fill(np.nan), "activations"),
        (lambda v: v.__setitem__(2, v[2].astype(np.float64)), "activations"),
        (lambda v: v.__setitem__(2, v[2][:, :19]), "activations"),
        (lambda v: v.__setitem__(0, v[0].transpose(0, 2, 1)), "final"),
        (lambda v: v[0].fill(5), "final"),
        (lambda v: v.__setitem__(1, np.array([20], np.int32)), "final"),
        (lambda v: v.__setitem__(1, np.array([[20]], np.int64)), "final"),
        (lambda v: v[1].fill(19), "final"),
    ],
)
def test_native_outputs_must_agree_with_final_tap(change, reason):
    taps = _values(1)
    values = [taps[-1].transpose(0, 2, 1).copy(), np.array([20], np.int64), *taps]
    change(values)
    with pytest.raises(Invalid, match=f"^wk232_{reason}$"):
        lab._layers(NS(run=lambda *_: values), {}, lab.OUTPUTS + NAMES, None)


def test_changed_sources_cannot_publish(bank):
    def change(_, code):
        if code == bank.expected[-1]:
            bank.ref = "2" * 40

    bank.alter = change
    with pytest.raises(Invalid, match="^wk232_changed$"):
        lab.run(bank.root)
    assert not bank.summary.parent.exists()


def test_reject_missing_window_and_mutated_assets_before_use(bank, monkeypatch):
    for path, reason in [
        ("tune/manifest.jsonl", "wk232_bank"),
        ("tune/tune-0-057-1.wav", "wav_hash_mismatch"),
        ("assets/models/vad/silero_vad.onnx", "wk232_vad"),
        ("assets/asr37/ctces/model.int8.onnx", "sm1_model_digest"),
        ("assets/asr37/rnnte/encoder.int8.onnx", "sm1_model_digest"),
        ("assets/asr37/rnnte/decoder.int8.onnx", "sm1_model_digest"),
    ]:
        asset = bank.root / path
        raw = asset.read_bytes()
        asset.write_bytes(b"changed")
        with pytest.raises(Invalid, match=f"^{reason}$"):
            lab.run(bank.root)
        asset.write_bytes(raw)
    with monkeypatch.context() as m:
        m.setenv("CUDA_VISIBLE_DEVICES", "0")
        with pytest.raises(Invalid, match="^wk232_cpu$"):
            lab.run(bank.root)
    monkeypatch.setattr(lab.w, "first", lambda *_: lab.w.Window(1, None))
    with pytest.raises(Invalid, match="^wk232_incomplete$"):
        lab.run(bank.root)
    assert not bank.calls and not bank.summary.parent.exists()


def test_verify_requires_exact_pin_closed_cost_and_unchanged_summary(bank):
    pin = lab.run(bank.root)
    raw = bank.summary.read_bytes()
    obj = json.loads(raw)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        lab.run(bank.root, "0" * 64)
    for change in [
        lambda c: c.update(warm_runs=102),
        lambda c: c.update(peak_rss_kib=True),
        lambda c: c.update(extra=1),
        lambda c: c["rnnte"].update(p50_ns=-1),
        lambda c: c["ctces"].update(p50_ns=11, p95_ns=10),
        lambda c: c["ctces"].update(p99_ns=1.5),
    ]:
        bad = json.loads(raw)
        change(bad["cost"])
        altered = lab.encode(bad)
        bank.summary.write_bytes(altered)
        with pytest.raises(Invalid, match="^wk232_cost$"):
            lab.run(bank.root, lab.sha(altered))
    assert bank.calls == bank.expected
    obj["all_layers_equal"] = 0
    forged = lab.encode(obj)
    bank.summary.write_bytes(forged)
    with pytest.raises(Invalid, match="^wk232_replay$"):
        lab.run(bank.root, lab.sha(forged))
    bank.summary.write_bytes(raw)
    (bank.summary.parent / "extra").touch()
    with pytest.raises(Invalid, match="^wk232_inventory$"):
        lab.run(bank.root, pin)


def test_cli_rejects_repeated_pins_and_scrubs_model_errors(
    tmp_path, monkeypatch, capsys
):
    def fail(*_):
        raise RuntimeError("synthetic-canary")

    monkeypatch.setattr(lab, "run", fail)
    assert lab.main([str(tmp_path)]) == 2
    out = capsys.readouterr()
    assert not out.out and out.err == "wk232_invalid\n"
    assert lab.main([str(tmp_path), "--verify", "a" * 64, "--verify", "a" * 64]) == 2
    assert capsys.readouterr().err == "wk232_cli\n"


def test_replacement_with_identical_bytes_still_changes_input_tree(bank):
    def replace(_, code):
        if code == bank.expected[0]:
            original = bank.root / "tune/tune-0-057-0.wav"
            copy = original.with_suffix(".tmp")
            copy.write_bytes(original.read_bytes())
            copy.replace(original)

    bank.alter = replace
    with pytest.raises(Invalid, match="^wk232_changed$"):
        lab.run(bank.root)
    assert not bank.summary.parent.exists()


def test_private_output_cannot_be_substituted_or_replaced(tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o755)
    with pytest.raises(Invalid, match="^ac7_private$"):
        lab.run(root)
    root.chmod(0o700)
    out = root / lab.OUT
    out.symlink_to(root / "missing")
    with pytest.raises(Invalid, match="^wk232_exists$"):
        lab.run(root)
    out.unlink()
    out.mkdir(mode=0o700)
    summary = out / lab.REPORT
    summary.write_bytes(b"{}")
    summary.chmod(0o644)
    with pytest.raises(Invalid, match="^ac7_private$"):
        lab.run(root, lab.sha(b"{}"))


def test_register_digest_before_parsing_graph(monkeypatch, tmp_path):
    path = tmp_path.resolve() / lab.ENCODER
    path.write_bytes(b"unregistered")
    ort = NS(__version__="1.32.0")
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "onnx", NS(__version__="1.23.2"))
    with pytest.raises(Invalid, match="^wk232_model$"):
        lab._rnnt(path, NAMES)
