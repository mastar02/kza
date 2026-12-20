"""VD54-H. Numerical signals, tiny invented model files and local doubles."""

from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace as Bag
from unittest.mock import Mock

import numpy as np
import pytest

from experiment import Invalid
import q17_cpu as cpu
import sherpa_models as models
import voice_design_readers as h


def test_import_api_without_either_optional_stack(monkeypatch):
    for name in (
        "torch",
        "transformers",
        "q17_cpu",
        "sherpa_models",
        "sherpa_build",
        "sherpa_onnx",
    ):
        monkeypatch.setitem(sys.modules, name, None)
    api = runpy.run_path(h.__file__)
    assert api["NAMES"] == (
        "nano",
        "cohere",
        "ctces",
        "rnnte",
        "canary",
        "moon",
        "omni",
        "q17",
    )
    assert callable(api["context"]) and callable(api["open_reader"])


def _pcm(size=187 * 1280):
    pcm = np.linspace(-0.625, 0.125, size, dtype="<f4")
    pcm.flags.writeable = False
    return pcm


@pytest.fixture
def root(tmp_path, monkeypatch):
    os_cpu = Bag(machine=lambda: "x86_64", python_version=lambda: "3.13.18")
    for module in (h, cpu):
        monkeypatch.setattr(module, "sys", Bag(platform="linux"))
        monkeypatch.setattr(module, "platform", os_cpu)
    monkeypatch.setattr(np, "__version__", "2.5.5")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    return tmp_path.resolve()


def _inputs(folder, names):
    folder.mkdir(parents=True)
    pins = {}
    for key in names:
        data = ("fixture/" + key).encode()
        (folder / key).write_bytes(data)
        pins[key] = sha256(data).hexdigest()
    return pins


@pytest.fixture
def sherpa(root, monkeypatch):
    # Exercise the real SM1 binary identification and resource inventory.
    location = root / "sherpa_onnx"
    mod = location / "lib" / "_sherpa_onnx.synthetic.so"
    mod.parent.mkdir(parents=True)
    mod.write_bytes(b"synthetic module")
    wrapper = location / "offline_recognizer.py"
    wrapper.write_bytes(b"synthetic wrapper")
    package = Bag(
        __file__=location / "__init__.py",
        __version__="2.0.4",
        version="2.0.4",
        git_sha1="a6201488",
        onnxruntime_version="1.28.2",
        offline_recognizer=Bag(__file__=wrapper),
        OfflineRecognizer=Mock(),
    )
    monkeypatch.setitem(sys.modules, "sherpa_onnx", package)
    monkeypatch.setitem(
        sys.modules, "sherpa_onnx.lib", Bag(_sherpa_onnx=Bag(__file__=mod))
    )
    for name, (asset, archive, names) in models.MODELS.items():
        pins = _inputs(root / "assets/asr37" / name, names)
        monkeypatch.setitem(models.MODELS, name, [asset, archive, pins])
    return package


@pytest.mark.parametrize(
    "name,method",
    [
        ("nano", "from_cohere_transcribe"),
        ("cohere", "from_cohere_transcribe"),
        ("ctces", "from_nemo_ctc"),
        ("rnnte", "from_transducer"),
        ("canary", "from_nemo_canary"),
        ("moon", "from_moonshine_v2"),
        ("omni", "from_omnilingual_asr_ctc"),
    ],
)
def test_sherpa_settings_match_actual_call_and_pass_all_samples(
    root, sherpa, monkeypatch, name, method
):
    for k in ("q17_cpu", "torch", "transformers"):
        monkeypatch.setitem(sys.modules, k, None)
    context = h.context(root, name)
    assert context == json.loads(json.dumps(context, allow_nan=False))
    assert str(root) not in json.dumps(context)
    assert context["runtime"]["embedded_tag"] == "a6201488"
    assert context["model"]["files"] == models.MODELS[name][2]
    assert context["name"] == name and context["max_samples"] == 239360
    assert context["settings"]["factory"] == method
    assert context["version"] == "2.0.4" and context["audio_hz"] == 16000
    assert not sherpa.OfflineRecognizer.mock_calls
    load = getattr(sherpa.OfflineRecognizer, method)
    engine = load.return_value
    flows = [Bag(accept_waveform=Mock(), result=Bag(text=t)) for t in ("", " x ", "  ")]
    engine.create_stream.side_effect = flows
    read = h.open_reader(root, name)
    opts = context["settings"]["options"].copy()
    assert opts["num_threads"] == 2 and opts["provider"] == "cpu"
    assert opts["decoding_method"] == "greedy_search"
    for k in ("tokens", "model", "encoder", "decoder", "joiner"):
        if k in opts:
            opts[k] = str(root / "assets/asr37" / opts[k])
    load.assert_called_once_with(**opts)
    pcm = _pcm()
    for flow, status in zip(flows, ("empty", "ok", "empty"), strict=True):
        assert read(pcm) == dict(text=flow.result.text, status=status, tokens=None)
        flow.accept_waveform.assert_called_once_with(16000, pcm)
        assert flow.accept_waveform.call_args.args[1] is pcm
    assert engine.create_stream.call_count == engine.decode_stream.call_count == 3
    assert [c.args[0] for c in engine.decode_stream.call_args_list] == flows
    assert h.context(root, name) == context
    context["model"]["files"].clear()
    assert h.context(root, name)["model"]["files"]


@pytest.fixture
def q17(root, monkeypatch):
    folder = root / "q17-archives-hf/qwen3-asr-1.7b-hf"
    files = _inputs(folder, cpu.FILES)
    manifest = "".join(sorted(f"{v}  {k}\n" for k, v in files.items()))
    monkeypatch.setattr(cpu, "WEIGHTS", sha256(manifest.encode()).hexdigest())
    monkeypatch.setattr(
        cpu, "importlib", Mock(metadata=Mock(version=cpu.PACKAGES.copy().get))
    )
    for k, v in cpu.ENV.items():
        monkeypatch.setenv(k, v)
    transformers, torch = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "torch", torch)
    torch.cuda.is_available.return_value = False
    torch.get_num_threads.return_value = 4
    torch.get_num_interop_threads.return_value = 1
    torch.inference_mode.side_effect = nullcontext
    torch.equal = np.array_equal
    torch.bfloat16 = "bf16"
    load = transformers.Qwen3ASRForConditionalGeneration.from_pretrained
    model = Mock(training=False, dtype="bf16")
    model.device.type = "cpu"
    model.config._attn_implementation = "sdpa"
    model.num_parameters.return_value = 2038052480
    model.generation_config.eos_token_id = cpu.EOS
    load.return_value = (
        model,
        dict(error_msgs=[], missing_keys=[], mismatched_keys=[], unexpected_keys=[]),
    )
    proc = transformers.Qwen3ASRProcessor.from_pretrained.return_value
    proc.tokenizer = range(151646)
    proc.decode.side_effect = lambda ids, skip_special_tokens: "".join(
        "x" for t in ids if t not in cpu.EOS
    )
    features = proc.apply_transcription_request.return_value
    features.to.return_value = {"input_ids": np.array([[8, 9]])}
    return Bag(load=load, model=model, proc=proc, folder=folder, torch=torch)


def test_q17_keeps_eos_and_truncated_results_without_retries(root, q17, monkeypatch):
    for k in ("sherpa_onnx", "sherpa_models", "sherpa_build"):
        monkeypatch.setitem(sys.modules, k, None)
    context = h.context(root, "q17")
    assert context == json.loads(json.dumps(context, allow_nan=False))
    assert str(root) not in json.dumps(context)
    assert context["settings"] == cpu.contract(q17.folder)
    assert context["env"] == cpu.ENV
    q17.load.assert_not_called()
    read = h.open_reader(root, "q17")
    q17.load.assert_called_once()
    assert q17.load.call_args.args == (q17.folder,)
    assert q17.load.call_args.kwargs["local_files_only"]
    assert not q17.load.call_args.kwargs["trust_remote_code"]
    pcm = _pcm()
    for ids, status, text in [
        ([151643], "empty", ""),
        ([5, 151645], "ok", "x"),
        ([6] * 64, "truncated", "x" * 64),
        ([6] * 63 + [151643], "ok", "x" * 63),
    ]:
        q17.model.generate.return_value = np.array([[8, 9, *ids]])
        assert read(pcm) == dict(status=status, text=text, tokens=len(ids))
        request = q17.proc.apply_transcription_request.call_args
        audio = request.kwargs["audio"]
        assert np.array_equal(audio, pcm) and not np.shares_memory(audio, pcm)
        assert request.kwargs == dict(
            audio=audio, language="Spanish", prompt=None, return_tensors="pt"
        )
    assert q17.model.generate.call_count == 4
    assert h.context(root, "q17") == context
    context["settings"]["packages"].clear()
    assert h.context(root, "q17")["settings"]["packages"]


def test_bad_pcm_fails_before_any_stream_or_inference(root, sherpa, q17):
    readers = [h.open_reader(root, name) for name in ("moon", "q17")]
    pcm = _pcm(10)
    bad = [
        None,
        [],
        pcm.copy(),
        _pcm(0),
        _pcm(239361),
        pcm.reshape(1, 10),
        pcm[::2],
        pcm.view("<i2"),
        pcm.view("<f8"),
        pcm.view(">f4"),
        np.frombuffer(np.array([np.nan], dtype="<f4").tobytes(), dtype="<f4"),
        np.frombuffer(np.array([np.inf], dtype="<f4").tobytes(), dtype="<f4"),
        np.frombuffer(np.array([-1.01], dtype="<f4").tobytes(), dtype="<f4"),
    ]
    for read in readers:
        for value in bad:
            with pytest.raises(Invalid, match="^vd54h_pcm$"):
                read(value)
    sherpa.OfflineRecognizer.from_moonshine_v2.return_value.create_stream.assert_not_called()
    q17.model.generate.assert_not_called()


@pytest.mark.parametrize(
    "fault", ["bytes", "writable", "failure", "failure_after_change"]
)
def test_pcm_guard_runs_on_failure_and_never_retries(root, sherpa, fault):
    read = h.open_reader(root, "ctces")
    pcm = _pcm(1280)

    def fail(flow):
        if fault != "failure":
            pcm.flags.writeable = True
            if fault != "writable":
                pcm[0] = 0
                pcm.flags.writeable = False
        if fault.startswith("failure"):
            raise RuntimeError

    engine = sherpa.OfflineRecognizer.from_nemo_ctc.return_value
    engine.create_stream.return_value.result.text = "ok"
    engine.decode_stream.side_effect = fail
    with pytest.raises(RuntimeError if fault == "failure" else Invalid):
        read(pcm)
    engine.decode_stream.assert_called_once()


@pytest.mark.parametrize(
    "ids",
    [
        [],
        [1],
        [1, 151643, 151645],
        [1] * 65,
        [-1, 151643],
        [151646, 151643],
    ],
)
def test_q17_reject_incomplete_or_impossible_generation(root, q17, ids):
    read = h.open_reader(root, "q17")
    q17.model.generate.return_value = np.array([[8, 9, *ids]])
    with pytest.raises(Invalid, match="^vd54h_tokens$"):
        read(_pcm(1))
    q17.model.generate.assert_called_once()


def test_q17_verify_decoding_and_never_retry_failed_model(root, q17):
    read = h.open_reader(root, "q17")
    q17.model.generate.return_value = np.array([[8, 9, 9, 151643]])
    q17.proc.decode.side_effect = ["x", "y"]
    with pytest.raises(Invalid, match="^vd54h_tokens$"):
        read(_pcm())
    q17.model.generate.side_effect = RuntimeError
    with pytest.raises(RuntimeError):
        read(_pcm())
    assert q17.model.generate.call_count == 2


@pytest.mark.parametrize("text", [42, "x\0", "ñ" * 2049])
def test_reject_bad_text_without_selecting_another_stream(root, sherpa, text):
    read = h.open_reader(root, "omni")
    engine = sherpa.OfflineRecognizer.from_omnilingual_asr_ctc.return_value
    engine.create_stream.return_value.result.text = text
    with pytest.raises(Invalid):
        read(_pcm())
    engine.create_stream.assert_called_once()


def test_closed_names_roots_and_cpu_gate_before_loading(root, sherpa, q17, monkeypatch):
    for name in ("", "Q17", "other", "../ctces", {}, None):
        with pytest.raises(Invalid, match="^vd54h_name$"):
            h.open_reader(root, name)
    alias = root / "alias"
    alias.symlink_to(root, target_is_directory=True)
    for path in (Path("."), str(root), root / "missing", alias):
        with pytest.raises(Invalid, match="^vd54h_root$"):
            h.open_reader(path, "ctces")
    for name in h.NAMES:
        with monkeypatch.context() as m:
            m.setenv("CUDA_VISIBLE_DEVICES", "0")
            with pytest.raises(Invalid, match="^vd54h_cpu$"):
                h.open_reader(root, name)
        with monkeypatch.context() as m:
            m.setattr(np, "__version__", "0.0.0")
            with pytest.raises(Invalid, match="^vd54h_cpu$"):
                h.open_reader(root, name)
    assert not sherpa.OfflineRecognizer.mock_calls
    q17.load.assert_not_called()


def test_sherpa_bad_build_or_weight_rejected_before_open(root, sherpa):
    sherpa.git_sha1 = "b8291d8e"
    with pytest.raises(Invalid, match="^sm1_unsupported_cache$"):
        h.open_reader(root, "nano")
    sherpa.git_sha1 = "a6201488"
    sherpa.__version__ = "2.0.3"
    with pytest.raises(Invalid, match="^vd54h_sherpa$"):
        h.open_reader(root, "nano")
    sherpa.__version__ = "2.0.4"
    (root / "assets/asr37/nano/tokens.txt").write_bytes(b"changed")
    with pytest.raises(Invalid, match="^sm1_model_digest$"):
        h.open_reader(root, "nano")
    assert not sherpa.OfflineRecognizer.mock_calls


def test_q17_offline_device_and_weight_gates(root, q17, monkeypatch):
    with monkeypatch.context() as m:
        m.setenv("HF_HUB_OFFLINE", "0")
        with pytest.raises(Invalid, match="^q17_environment$"):
            h.open_reader(root, "q17")
    q17.torch.cuda.is_available.return_value = True
    with pytest.raises(Invalid, match="^q17_device$"):
        h.open_reader(root, "q17")
    (q17.folder / "tokenizer.json").write_bytes(b"changed")
    with pytest.raises(Invalid, match="^q17_weights$"):
        h.open_reader(root, "q17")
    q17.load.assert_not_called()


@pytest.mark.parametrize("name", ["ctces", "q17"])
def test_detect_same_byte_replacement_during_load(root, sherpa, q17, name):
    if name == "q17":
        load = q17.load
        resource = q17.folder / "tokenizer.json"
    else:
        load = sherpa.OfflineRecognizer.from_nemo_ctc
        resource = root / "assets/asr37/ctces/tokens.txt"

    def replace(*args, **options):
        replacement = root / "replacement"
        replacement.write_bytes(resource.read_bytes())
        replacement.replace(resource)
        return load.return_value

    load.side_effect = replace
    with pytest.raises(Invalid, match="^vd54h_changed$"):
        h.open_reader(root, name)
    load.assert_called_once()
