"""CP289-S. Exercise the real slot on inert CPU engines and invented arrays."""

from asyncio import CancelledError
from contextlib import suppress
import gc
import sys
from types import SimpleNamespace as NS
import weakref

import numpy as np
import pytest

from experiment import Invalid
import silent_encoder as lab
from test_ct2_reads import _pcm, _segment, OPTIONS
import test_resume_cpu as cpu_tests

offline = cpu_tests.offline


def _mel():
    # A sliced (non-contiguous) feature matrix. Preserve differences between
    # bands and a signed zero at the left boundary.
    x = np.full((128, 3005), -1.5, "<f4")[:, :3000]
    x[0] = 0.0
    x[:, :320] = np.arange(320, dtype="<f4")
    x[0, 0] = -0.0
    return x


class View:
    def __init__(self, width):
        self.device = "cpu"
        self.device_index = 0
        self.dtype = "float32"
        self.shape = [1, width // 2, 1280]
        self.x = np.broadcast_to(np.float32(0.5), self.shape)

    def __array__(self, dtype=None, copy=None):
        return self.x


def _ordinary(model, audio):
    model.encode(_mel())
    if audio[0]:
        yield _segment()


class Decoder:
    def __init__(self):
        self.model = cpu_tests._cpu().model
        self.model.num_workers = 1
        self.model.n_mels = 128
        self.model.model_is_loaded = True
        self.feature_extractor = NS(
            hop_length=160,
            n_fft=400,
            sampling_rate=16000,
            n_samples=480000,
            nb_max_frames=3000,
        )
        self.calls = []
        self.shapes = []
        self.stream = _ordinary
        self.output = lambda _, x: View(x.shape[1])

    def transcribe(self, audio, *, without_timestamps=False, **kwargs):
        self.calls.append((audio.size, without_timestamps, kwargs))
        return self.stream(self, audio), NS(
            language="es", transcription_options=NS(without_timestamps=False)
        )

    def encode(self, features):
        self.shapes.append(features.shape)
        return self.output(self, features)


@pytest.fixture
def case(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "ctranslate2", NS(StorageView=View, DataType=NS(float32="float32"))
    )
    return Decoder(), _pcm(np.zeros(5120, "<f4"), np.full(64000, 0.25, "<f4"))


def _failed(model, pcm, order="forward", width=500):
    before = model.encode
    with pytest.raises(Invalid, match="^cp289_read$") as exc:
        lab.read(model, pcm, order, width)
    assert model.encode == before
    assert exc.value.__context__ is exc.value.__cause__ is None
    trace = exc.value.__traceback__
    while trace:
        frame = trace.tb_frame
        if frame.f_globals is vars(lab):
            assert frame.f_code is lab.read.__code__ and not frame.f_locals
        trace = trace.tb_next


@pytest.mark.parametrize("width", [500, 800, 1500])
@pytest.mark.parametrize("order", ["forward", "reverse"])
def test_exact_pcm_options_rows_and_clocks_with_single_shorter_encode(
    case, monkeypatch, width, order
):
    model, pcm = case
    original = model.encode
    reference = Decoder()
    slot = lab.cpu.factor._worker()
    monkeypatch.setattr(
        lab.cpu,
        "time",
        NS(
            perf_counter_ns=iter([10, 10_000_010] * 4).__next__,
            process_time_ns=iter([0, 1234] * 4).__next__,
        ),
    )
    monkeypatch.setattr(slot, "time", NS(perf_counter=iter([0.0, 0.005] * 4).__next__))
    seen = []

    def verify(wrapper, features):
        assert wrapper is not model and wrapper.model is model.model
        assert model.encode == original and "encode" not in vars(model)
        assert features.flags.c_contiguous
        assert features.tobytes() == _mel()[:, :width].tobytes()
        seen.append(wrapper.encode)
        return View(width)

    model.output = verify
    rows = lab.read(model, pcm, order, width)
    assert rows == lab.cpu.read(reference, pcm, order, "int8_float32")
    assert lab.cpu.reads.validate(rows, pcm, order) is rows
    assert {row["text"] for row in rows} == {"", "palabra"}
    assert model.shapes == [(128, width)] * 2 and reference.shapes == [(128, 3000)] * 2
    assert (
        model.calls
        == reference.calls
        == [(row["samples"], False, OPTIONS) for row in rows]
    )
    assert len(set(seen)) == 2 and all(
        g.attempts == 1 and g.operation is None for g in seen
    )
    assert (rows[0]["wall_ns"], rows[0]["worker_ms"], rows[0]["cpu_ns"]) == (
        10_000_000,
        5,
        1234,
    )
    assert model.encode == original and "encode" not in vars(model)


@pytest.mark.parametrize("width", [True, 500.0, 499, 501, 600, 3000, None])
def test_width_is_closed_before_first_call(case, width):
    model, pcm = case
    _failed(model, pcm, width=width)
    assert not model.calls


@pytest.mark.parametrize(
    "bad",
    [
        "short",
        "long",
        "key",
        "write",
        "order",
        "device",
        "worker",
        "hop",
        "fft",
        "mode",
        "alias",
        "signature",
    ],
)
def test_validate_whole_plan_and_engine_first(case, bad, monkeypatch):
    model, pcm = case
    if bad in ("short", "long"):
        pcm = _pcm(
            np.zeros(5120, dtype="<f4"),
            np.zeros(5119 if bad == "short" else 64001, dtype="<f4"),
        )
    elif bad == "key":
        pcm["0" * 64] = pcm.pop(next(reversed(pcm)))
    elif bad == "write":
        pcm[next(reversed(pcm))].flags.writeable = True
    elif bad == "device":
        model.model.device = "cuda"
    elif bad == "worker":
        model.model.num_workers = 2
    elif bad == "hop":
        model.feature_extractor.hop_length = 80
    elif bad == "fft":
        model.feature_extractor.n_fft = 800
    elif bad == "mode":
        model.model.compute_type = "float32"
    elif bad == "alias":
        monkeypatch.setattr(lab, "copy", lambda original: original)
    elif bad == "signature":

        class Wrong(Decoder):
            def encode(self, features, extra=None):
                return View(500)

        model = Wrong()
    _failed(model, pcm, order="unknown" if bad == "order" else "forward")
    assert not model.calls and not model.shapes


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "extra",
        "dtype",
        "metadata",
        "prefix_nan",
        "tail_inf",
        "first_removed",
        "penultimate",
        "last",
        "sign",
    ],
)
def test_reject_before_native_encode_even_if_a_single_coefficient_differs(case, bad):
    model, pcm = case

    def stream(wrapper, audio):
        x = _mel()
        if bad == "missing":
            x = x[:, :-1]
        elif bad == "extra":
            x = x[None]
        elif bad == "dtype":
            x = x.astype(">f4")
        elif bad == "metadata":
            x = x.view(np.dtype("<f4", metadata={"fake": True}))
        elif bad == "prefix_nan":
            x[0, 40] = np.nan
        elif bad == "tail_inf":
            x[0, 900:] = np.inf
        elif bad == "sign":
            x[0, 500] = -0.0
        else:
            x[-1, {"first_removed": 500, "penultimate": 2998, "last": 2999}[bad]] += 0.5
        wrapper.encode(x)
        return iter(())

    model.stream = stream
    _failed(model, pcm)
    assert not model.shapes


@pytest.mark.parametrize(
    "bad",
    ["type", "shape", "bool", "device", "index", "dtype", "array", "number", "nan"],
)
def test_native_storage_and_actual_values_must_agree(case, bad):
    model, pcm = case

    def output(wrapper, features):
        value = View(500)
        if bad == "type":
            return value.x
        if bad == "shape":
            value.shape[1] += 1
        if bad == "bool":
            value.shape[0] = True
        if bad == "device":
            value.device = "cuda"
        if bad == "index":
            value.device_index = False
        if bad == "dtype":
            value.dtype = "float16"
        if bad == "array":
            value.x = value.x[0]
        if bad == "number":
            value.x = value.x.astype(np.float16)
        if bad == "nan":
            value.x = np.broadcast_to(np.float32(np.nan), value.shape)
        return value

    model.output = output
    _failed(model, pcm)
    assert model.shapes == [(128, 500)]


@pytest.mark.parametrize(
    "bad",
    [
        "skip",
        "repeat",
        "recursive",
        "swallow",
        "escaped",
        "reuse",
        "replacement",
        "partial",
    ],
)
def test_one_valid_encode_only_even_if_decoder_catches_failures(case, bad):
    model, pcm = case
    previous = []

    def output(wrapper, features):
        if bad == "recursive":
            with suppress(Invalid):
                wrapper.encode(_mel())
        return View(500)

    def stream(wrapper, audio):
        if bad == "skip":
            return
        if bad == "swallow":
            with suppress(Invalid):
                wrapper.encode(_mel(), extra=True)
            return
        if bad == "escaped":
            with suppress(Invalid):
                wrapper.encode.operation(_mel())
        wrapper.encode(_mel())
        if bad == "repeat":
            with suppress(Invalid):
                wrapper.encode()
        if bad == "replacement":
            wrapper.encode = None
        if bad == "reuse" and previous:
            with suppress(Invalid):
                previous[0](_mel())
        previous.append(wrapper.encode)
        yield _segment()
        if bad == "partial":
            raise ValueError("synthetic sentinel")

    model.stream = stream
    model.output = output
    _failed(model, pcm)
    assert len(model.shapes) == {"skip": 0, "swallow": 0, "escaped": 0, "reuse": 2}.get(
        bad, 1
    )


@pytest.mark.parametrize(
    "bad", ["full", "trimmed", "pcm", "alias", "backend", "engine", "extractor"]
)
def test_mutation_invalidates_the_read(case, bad):
    model, pcm = case

    def output(wrapper, features):
        if bad == "trimmed":
            features[3, 0] += 1
        return View(500)

    def stream(wrapper, audio):
        full = _mel()
        wrapper.encode(full)
        if bad == "full":
            full[3, 2999] += 1
        if bad == "pcm":
            audio.flags.writeable = True
            audio[-1] += 0.125
            audio.flags.writeable = False
        if bad == "alias":
            key = next(iter(pcm))
            value = pcm[key].copy()
            value.flags.writeable = False
            pcm[key] = value
        if bad == "backend":
            wrapper.model = NS(**vars(wrapper.model))
        if bad == "engine":
            wrapper.model.model_is_loaded = False
        if bad == "extractor":
            wrapper.feature_extractor = NS(**vars(wrapper.feature_extractor))
        return iter(())

    model.stream = stream
    model.output = output
    _failed(model, pcm)


@pytest.mark.parametrize("mode", ["success", "before", "during", "after"])
def test_escaped_hooks_cannot_reuse_or_retain_any_signal(case, mode, capsys):
    wrappers, callbacks, refs = [], [], []
    model, _ = case

    def track(obj):
        refs.append(weakref.ref(obj))
        return obj

    def output(wrapper, features):
        track(features)
        if mode == "during":
            raise Invalid("synthetic sentinel")
        return track(View(500))

    def stream(wrapper, audio):
        wrappers.append(wrapper)
        callbacks.append(wrapper.encode.operation)
        wrapper.cached_pcm = track(audio)
        wrapper.cached_mel = track(_mel())
        if mode == "before":
            raise RuntimeError("synthetic sentinel")
        wrapper.cached_result = wrapper.encode(wrapper.cached_mel)
        if mode == "after":
            raise Invalid("synthetic sentinel")
        return iter(())

    model.stream = stream
    model.output = output
    before = model.encode
    pcm = _pcm(np.ones(5120, "<f4"))
    if mode == "success":
        lab.read(model, pcm, "forward", 500)
    else:
        _failed(model, pcm)
    del pcm
    gc.collect()
    assert refs and all(ref() is None for ref in refs)
    assert model.encode == before and "encode" not in vars(model)
    (wrapper,) = wrappers
    assert wrapper.encode.operation is None
    with pytest.raises(Invalid):
        wrapper.encode(_mel())
    with pytest.raises(Invalid):
        callbacks[0](_mel())
    assert len(model.shapes) == int(mode != "before")
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "stop", [CancelledError, KeyboardInterrupt, SystemExit, GeneratorExit]
)
def test_interruptions_restore_without_leaking_backend_details(case, stop):
    model, pcm = case
    before = model.encode

    def fail(wrapper, features):
        raise stop("synthetic sentinel")

    model.output = fail
    try:
        raise ValueError("extra context")
    except ValueError:
        with pytest.raises(stop) as error:
            lab.read(model, pcm, "forward", 500)
    assert model.encode == before and "encode" not in vars(model)
    assert error.value.__context__ is error.value.__cause__ is None
    assert error.value.args == ((1,) if stop is SystemExit else ())


@pytest.mark.parametrize("width", [500, 800, 1500])
def test_last_retained_column_need_not_equal_padding(case, width):
    model, pcm = case

    def stream(wrapper, audio):
        features = _mel()
        features[-1, width - 1] = 1.0
        wrapper.encode(features=features)
        return iter(())

    def output(wrapper, features):
        assert features[-1, -1] == 1.0
        return View(width)

    model.stream = stream
    model.output = output
    assert len(lab.read(model, pcm, "forward", width)) == 2


def test_recursive_acquisition_rejected_without_losing_the_next_run(case):
    model, pcm = case

    def stream(wrapper, audio):
        lab.read(model, pcm, "forward", 800)
        return iter(())

    model.stream = stream
    _failed(model, pcm)
    assert len(model.calls) == 1 and not model.shapes
    model.stream = _ordinary
    assert len(lab.read(model, pcm, "reverse", 500)) == 2
