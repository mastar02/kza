"""CR195-C. Real KZA slot and fake engines. No weights, hardware or network."""

from copy import deepcopy
from dataclasses import replace
import os
from pathlib import Path
import sys
from types import MethodType, SimpleNamespace as Obj

import numpy as np
import pytest

from experiment import Invalid
import resume_cpu as lab
from test_ct2_reads import Model, OPTIONS, _pcm, _segment

TYPES = ("int8_float32", "float32")


def _cpu(compute=TYPES[0]):
    model = Model()
    model.model.device = "cpu"
    model.model.compute_type = compute
    return model


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    for k, v in (
        ("CUDA_VISIBLE_DEVICES", ""),
        ("HF_HUB_OFFLINE", "1"),
        ("TRANSFORMERS_OFFLINE", "1"),
    ):
        monkeypatch.setenv(k, v)
    monkeypatch.setitem(
        sys.modules, "huggingface_hub.constants", Obj(HF_HUB_OFFLINE=True)
    )
    # Never import or initialize a real engine, including on invalid input.
    monkeypatch.setitem(sys.modules, "faster_whisper", None)


@pytest.fixture
def package(monkeypatch, tmp_path):
    path = tmp_path.resolve() / "dummy"
    path.mkdir()
    events = []

    def load(directory, **kwargs):
        events.append((directory, kwargs))
        assert all(
            os.environ[k] == "1" for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
        )
        return _cpu(kwargs["compute_type"])

    module = Obj(__file__=__file__, WhisperModel=load)
    monkeypatch.setitem(sys.modules, "faster_whisper", module)

    def digest(file):
        assert file == Path(__file__).parent / "assets/silero_vad_v6.onnx"
        return lab.factor.VAD

    monkeypatch.setattr(lab.exp, "digest", digest)
    return path, events, module


@pytest.mark.parametrize("compute", TYPES)
def test_exact_offline_open(package, monkeypatch, compute):
    path, events, _ = package
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.delenv("TRANSFORMERS_OFFLINE")
    model = lab.open_model(path, compute)
    assert events == [
        (
            str(path),
            dict(
                device="cpu",
                device_index=0,
                compute_type=compute,
                cpu_threads=1,
                num_workers=1,
                local_files_only=True,
            ),
        )
    ]
    assert model.model.device_index == [0] and model.model.compute_type == compute


def test_offline_source_guard_can_veto_a_valid_directory(package, monkeypatch):
    path, events, _ = package
    offline, _ = lab._context(loading=False)
    directory = lab._directory
    checks = []

    def checked(p):
        identity = directory(p)
        checks.append(("directory", p))
        return identity

    def deny(source):
        checks.append(("offline", source))
        raise Invalid("synthetic canary")

    monkeypatch.setattr(lab, "_directory", checked)
    monkeypatch.setattr(offline, "reject_remote_source", deny)
    with pytest.raises(Invalid, match="^cr195_open$"):
        lab.open_model(path, TYPES[0])
    assert checks == [("directory", path), ("offline", str(path))]
    assert not events


@pytest.mark.parametrize(
    "kind", ["string", "relative", "missing", "file", "alias", "parent", "dots"]
)
def test_reject_noncanonical_or_nonlocal_directory(package, kind):
    root, events, _ = package
    link = root.parent / "alias"
    link.symlink_to(root, target_is_directory=True)
    (root / "sub").mkdir()
    directory = {
        "string": str(root),
        "relative": Path("dummy"),
        "missing": root / "missing",
        "file": Path(__file__),
        "alias": link,
        "parent": link / "sub",
        "dots": root / "sub" / "..",
    }[kind]
    with pytest.raises(Invalid, match="^cr195_open$"):
        lab.open_model(directory, TYPES[0])
    assert events == []


@pytest.mark.parametrize(
    "kind",
    ["imported_online", "asset", "during_load", "device", "fallback", "path", "raised"],
)
def test_fail_closed_throughout_open(package, monkeypatch, kind, capsys):
    path, events, module = package
    if kind == "imported_online":
        sys.modules["huggingface_hub.constants"].HF_HUB_OFFLINE = False
    if kind == "asset":
        monkeypatch.setattr(lab.exp, "digest", lambda _: "0" * 64)
    original = module.WhisperModel

    def bad(*args, **kwargs):
        model = original(*args, **kwargs)
        if kind == "during_load":
            monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
        if kind == "device":
            model.model.device = "cuda"
        if kind == "fallback":
            model.model.compute_type = "float32"
        if kind == "path":
            path.rename(path.with_name("old"))
            path.mkdir()
        if kind == "raised":
            raise Invalid("synthetic canary")
        return model

    module.WhisperModel = bad
    with pytest.raises(Invalid, match="^cr195_open$") as failed:
        lab.open_model(path, TYPES[0])
    assert failed.value.__context__ is None and failed.value.__cause__ is None
    assert failed.value.__suppress_context__ and len(events) == int(
        kind not in {"imported_online", "asset"}
    )
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("order", ["forward", "reverse"])
@pytest.mark.parametrize("compute", TYPES)
def test_worker_and_timing_agree_exactly_with_dt1_a_under_inert_engines(
    order, compute, monkeypatch, capsys
):
    pcm = _pcm(np.zeros(1280, dtype="<f4"), np.ones(112000, dtype="<f4"))
    model, reference = _cpu(compute), Model()

    def stream(x):
        if x.size == 1280:
            yield _segment(" uno ", 1.25, -0.125, 0.1)
            yield _segment(" dos ", 1.5, -0.375, 0.3)

    model.segments = reference.segments = stream
    # Keep the original CUDA-only path intact. Match its A rows even for
    # empty text using the same synthetic clocks and a distinct fake engine.
    with pytest.raises(Invalid, match="^unexpected_runtime$"):
        lab.reads._decoder(model)
    slot = lab.factor._worker()
    clock = Obj(
        perf_counter_ns=iter([100, 10_000_100] * 4).__next__,
        process_time_ns=iter([100, 200] * 4).__next__,
    )
    monkeypatch.setattr(lab, "time", clock)
    monkeypatch.setattr(lab.reads, "time", clock)
    monkeypatch.setattr(slot, "time", Obj(perf_counter=iter([0.0, 0.005] * 4).__next__))
    result = lab.read(model, pcm, order, compute)
    assert result == lab.reads.read(reference, pcm, order)
    assert lab.reads.validate(result, pcm, order) is result
    keys = list(pcm) if order == "forward" else list(reversed(pcm))
    assert [r["key"] for r in result] == keys
    assert {r["text"] for r in result} == {"uno dos", ""}
    for (audio, without, options), row, k in zip(
        model.calls, result, keys, strict=True
    ):
        assert audio is pcm[k] and not audio.flags.writeable
        assert without is False and options == OPTIONS
        assert (row["worker_ms"], row["cpu_ns"], row["wall_ns"]) == (5, 100, 10_000_000)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("text", ["  ", np.str_("  uno  ")])
def test_worker_acceptance_and_aggregation_remain_identical_to_a(text):
    pcm = _pcm(np.ones(100, dtype="<f4"))
    model, reference = _cpu(), Model()
    # Only the aggregate is subject to the wire bounds on logprob and silence.
    model.segments = reference.segments = lambda _: [
        _segment(text, prob=0.25, silence=1.25),
        _segment("  ", prob=-0.5, silence=0.25),
    ]
    (row,) = lab.read(model, pcm, "forward", TYPES[0])
    (expected,) = lab.reads.read(reference, pcm, "forward")
    for field in ("text", "compression_ratio", "avg_logprob", "no_speech_prob"):
        assert row[field] == expected[field]


@pytest.mark.parametrize("compute", [None, True, "float16", "int8", "INT8_FLOAT32"])
def test_compute_is_closed_before_open_or_read(package, compute):
    path, events, _ = package
    model = _cpu()
    with pytest.raises(Invalid, match="^cr195_compute$"):
        lab.open_model(path, compute)
    with pytest.raises(Invalid, match="^cr195_compute$"):
        lab.read(model, {}, "forward", compute)
    assert not events and not model.calls


@pytest.mark.parametrize("value", [None, "0", "-1", " "])
def test_explicitly_hidden_cuda_required(package, monkeypatch, value):
    path, events, _ = package
    if value is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
    model = _cpu()
    with pytest.raises(Invalid, match="^cr195_device$"):
        lab.open_model(path, TYPES[0])
    with pytest.raises(Invalid, match="^cr195_device$"):
        lab.read(model, {}, "forward", TYPES[0])
    assert not events and not model.calls


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("device", "cuda"),
        ("device_index", [False]),
        ("device_index", [1]),
        ("device_index", [0, 1]),
        ("device_index", (0,)),
        ("is_multilingual", 1),
        ("is_multilingual", False),
        ("compute_type", "float32"),
    ],
)
def test_invalid_engine_never_runs(field, value):
    model = _cpu()
    setattr(model.model, field, value)
    with pytest.raises(Invalid, match="^cr195_read$"):
        lab.read(model, _pcm(np.zeros(1, dtype="<f4")), "forward", TYPES[0])
    assert not model.calls


@pytest.mark.parametrize(
    "what",
    [
        "options",
        "twice",
        "skip",
        "copy",
        "recipe",
        "wrong_id",
        "language",
        "timestamps",
        "defaults",
        "offline",
    ],
)
def test_missing_or_changed_worker_contract_aborts(monkeypatch, what):
    slot = lab.factor._worker()
    invoke = slot.transcribe_blocking

    def changed(proxy, x, opts, model_id):
        if what == "options":
            opts = replace(opts, beam_size=1)
        if what == "twice":
            invoke(proxy, x, opts, model_id)
        if what == "skip":
            return slot.Transcription("", 0.0, 0.0, 1.0, 0, model_id)
        if what == "copy":
            x = x.copy()
        return invoke(proxy, x, opts, "other" if what == "wrong_id" else model_id)

    monkeypatch.setattr(slot, "transcribe_blocking", changed)
    model = _cpu()
    if what == "recipe":
        monkeypatch.setitem(lab.reads.dt.WORKER, "beam_size", 1)
    elif what == "language":
        model.info.language = "en"
    elif what == "timestamps":
        model.info.transcription_options.without_timestamps = True
    elif what == "defaults":

        def default_on(self, audio, *, without_timestamps=True, **kwargs):
            return Model.transcribe(
                self, audio, without_timestamps=without_timestamps, **kwargs
            )

        model.transcribe = MethodType(default_on, model)
    elif what == "offline":
        monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    with pytest.raises(Invalid, match="^cr195_read$"):
        lab.read(model, _pcm(np.zeros(3, dtype="<f4")), "forward", TYPES[0])
    assert len(model.calls) == int(
        what in {"twice", "wrong_id", "language", "timestamps"}
    )


@pytest.mark.parametrize(
    "kind", ["foreign", "unbound", "replaced_during_call", "rebound"]
)
def test_transcribe_must_belong_to_the_validated_cpu_model(monkeypatch, kind):
    model, other = _cpu(), _cpu()
    slot = lab.factor._worker()
    invoke = slot.transcribe_blocking

    def unbound(audio, *, without_timestamps=False, **kwargs):
        return other.transcribe(audio, without_timestamps=without_timestamps, **kwargs)

    def swap(*args):
        with monkeypatch.context() as patch:
            patch.setattr(
                model,
                "transcribe",
                MethodType(unbound, model) if kind == "rebound" else other.transcribe,
            )
            return invoke(*args)

    if kind in ("replaced_during_call", "rebound"):
        monkeypatch.setattr(slot, "transcribe_blocking", swap)
    else:
        model.transcribe = other.transcribe if kind == "foreign" else unbound
    with pytest.raises(Invalid, match="^cr195_read$"):
        lab.read(model, _pcm(np.zeros(3, dtype="<f4")), "forward", TYPES[0])
    assert not model.calls and not other.calls


@pytest.mark.parametrize(
    "fault",
    [
        "copy_retry",
        "options_retry",
        "arity_retry",
        "duplicate",
        "raise",
        "language",
        "timestamps",
        "lazy",
        "score",
        "text",
        "unconsumed",
        "replaced_by_empty",
    ],
)
def test_worker_cannot_hide_failed_or_repeated_calls(monkeypatch, fault, capsys):
    slot = lab.factor._worker()
    invoke = slot.transcribe_blocking
    model = _cpu()

    def fail(_):
        raise Invalid("synthetic canary")

    def lazy(x):
        yield _segment()
        fail(x)

    if fault == "raise":
        model.segments = fail
    elif fault == "lazy":
        model.segments = lazy
    elif fault == "score":
        model.segments = lambda _: [_segment(prob=float("nan"))]
    elif fault == "text":
        model.segments = lambda _: [_segment(text=None)]
    elif fault == "language":
        model.info.language = "en"
    elif fault == "timestamps":
        model.info.transcription_options.without_timestamps = True

    def swallow(proxy, x, opts, model_id):
        fallback = slot.Transcription("", 0.0, 0.0, 1.0, 0, model_id)
        if fault == "unconsumed":
            proxy.transcribe(x, **OPTIONS)
            return fallback
        if fault == "replaced_by_empty":
            model.segments = lambda _: [_segment()]
            invoke(proxy, x, opts, model_id)
            return fallback
        if fault == "duplicate":
            fallback = invoke(proxy, x, opts, model_id)
        try:
            if fault == "arity_retry":
                proxy.transcribe()
            else:
                audio = x.copy() if fault == "copy_retry" else x
                attempt = (
                    replace(opts, beam_size=1) if fault == "options_retry" else opts
                )
                invoke(proxy, audio, attempt, model_id)
        except (Invalid, TypeError, ValueError, AttributeError):
            if fault.endswith("_retry"):
                return invoke(proxy, x, opts, model_id)
            return fallback
        pytest.fail("expected the worker to intercept a rejected call")

    monkeypatch.setattr(slot, "transcribe_blocking", swallow)
    with pytest.raises(Invalid, match="^cr195_read$"):
        lab.read(model, _pcm(np.zeros(3, dtype="<f4")), "forward", TYPES[0])
    assert len(model.calls) == int(not fault.endswith("_retry"))
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "what",
    [
        "engine",
        "compute",
        "method",
        "identity",
        "earlier",
        "writeable",
        "reorder",
        "cuda",
        "offline",
        "failure",
        "bad_score",
    ],
)
def test_lazy_last_signal_cannot_change_the_run(what, monkeypatch, capsys):
    pcm = _pcm(np.zeros(1, dtype="<f4"), np.ones(2, dtype="<f4"))
    first = next(iter(pcm))
    model = _cpu()

    def stream(x):
        yield _segment("synthetic canary")
        if x.size == 2:
            if what == "engine":
                model.model = deepcopy(model.model)
            elif what == "compute":
                model.model.compute_type = TYPES[1]
            elif what == "method":
                model.transcribe = Model().transcribe
            elif what == "identity":
                replacement = pcm[first].copy()
                replacement.setflags(write=False)
                pcm[first] = replacement
            elif what == "earlier":
                pcm[first].setflags(write=True)
                pcm[first][0] = 1
                pcm[first].setflags(write=False)
            elif what == "writeable":
                x.setflags(write=True)
            elif what == "reorder":
                pcm[first] = pcm.pop(first)
            elif what == "cuda":
                monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
            elif what == "offline":
                monkeypatch.setenv("TRANSFORMERS_OFFLINE", "0")
            elif what == "failure":
                raise Invalid("synthetic canary")
            elif what == "bad_score":
                yield _segment(silence=2.0)

    model.segments = stream
    with pytest.raises(Invalid, match="^cr195_read$") as err:
        lab.read(model, pcm, "forward", TYPES[0])
    assert err.value.__context__ is None and err.value.__cause__ is None
    assert err.value.__suppress_context__ and len(model.calls) == 2
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    ("kind", "code"),
    [
        ("wrong_order", "wt102_order"),
        ("empty", "wt102_inventory"),
        ("mutable", "wt102_pcm"),
        ("rebound", "wt102_pcm"),
        ("too_long", "wt102_pcm"),
    ],
)
def test_preflight_rejects_invalid_plan_before_any_model_call(kind, code):
    model = _cpu()
    pcm = _pcm(
        np.zeros(1, dtype="<f4"),
        np.ones(112001 if kind == "too_long" else 4, dtype="<f4"),
    )
    if kind == "mutable":
        pcm[next(reversed(pcm))].setflags(write=True)
    elif kind == "empty":
        pcm = {}
    elif kind == "rebound":
        pcm["a" * 64] = pcm.pop(next(reversed(pcm)))
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.read(
            model, pcm, "shuffle" if kind == "wrong_order" else "forward", TYPES[0]
        )
    assert not model.calls
