"""CP289-S. One-use right padding reduction on synthetic RW286 CPU reads.

The launcher authenticates the 22 cuts and opens one four-thread CPU model.
Only the disposable wrapper has a hook. All validation inside encode is part
of the ordinary worker clocks. No change to the PCM or decoding options.
"""

from asyncio import CancelledError
from copy import copy
import inspect
from threading import Lock

import numpy as np

from experiment import Invalid, require
import feature_pass as shared
import resume_cpu as cpu

WIDTHS = (500, 800, 1500)
_ERROR = "cp289_read"
_COMPUTE = "int8_float32"
# Reject concurrent or recursive acquisitions instead of adding queue time.
_BUSY = Lock()


def _engine(model, offline):
    engine = cpu._engine(model, _COMPUTE, offline)
    f = model.feature_extractor
    geometry = (
        engine.n_mels,
        engine.num_workers,
        f.sampling_rate,
        f.hop_length,
        f.n_fft,
        f.n_samples,
        f.nb_max_frames,
    )
    require(
        engine.model_is_loaded is True
        and all(type(v) is int for v in geometry)
        and geometry == (128, 1, 16000, 160, 400, 480000, 3000),
        _ERROR,
    )
    return engine


def _output(value, width):
    import ctranslate2 as ct

    shape = [1, width // 2, 1280]
    require(
        type(value) is ct.StorageView
        and value.device == "cpu"
        and type(value.device_index) is int
        and value.device_index == 0
        and value.dtype == ct.DataType.float32
        and type(value.shape) is list
        and value.shape == shape
        and all(type(n) is int for n in value.shape),
        _ERROR,
    )
    x = np.asarray(value)
    require(
        x.shape == tuple(shape)
        and x.dtype.str == "<f4"
        and x.dtype.metadata is None
        and np.isfinite(x).all(),
        _ERROR,
    )


def _method(model):
    method = model.encode
    require(inspect.ismethod(method) and method.__self__ is model, _ERROR)
    [arg] = inspect.signature(method).parameters.values()
    require(
        arg.name == "features"
        and arg.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
        and arg.default is inspect.Parameter.empty,
        _ERROR,
    )
    return method


def _one(model, x, width, slot, offline):
    wrapper = copy(model)
    require(
        wrapper is not model
        and type(wrapper) is type(model)
        and vars(wrapper) is not vars(model)
        and wrapper.model is model.model
        and wrapper.feature_extractor is model.feature_extractor
        and wrapper.transcribe.__func__ is model.transcribe.__func__,
        _ERROR,
    )
    method = _method(wrapper)
    require(method.__func__ is model.encode.__func__, _ERROR)
    gate = shared._Once()
    saved = dict(vars(wrapper), encode=gate)
    reference = full = prefix = None
    calls = 0

    def trim(features):
        nonlocal calls, reference, full, prefix
        calls += 1
        if method is None:
            del features
            raise Invalid(_ERROR) from None
        require(
            calls == gate.attempts == 1
            and gate.operation is None
            and wrapper.encode is gate
            and _engine(wrapper, offline) is model.model,
            _ERROR,
        )
        # The first discarded centered FFT must start after the input. Check
        # every dropped coefficient, including signed zero, on the full mel.
        full = features
        reference = shared._mel(full)
        frozen = np.frombuffer(reference, dtype="<f4").reshape(128, 3000)
        bits = frozen.view("<u4")
        require(
            width * 160 - 400 // 2 >= x.size
            and np.all(bits[:, width:] == bits[:, -1:]),
            _ERROR,
        )
        prefix = np.ascontiguousarray(frozen[:, :width])
        output = method(prefix)
        _output(output, width)
        return output

    gate.operation = trim
    try:
        wrapper.encode = gate
        row = cpu._decoder(wrapper, slot)(x)
        require(
            wrapper.encode is gate
            and calls == gate.attempts == 1
            and gate.complete
            and _engine(wrapper, offline) is model.model
            and wrapper.feature_extractor is model.feature_extractor
            and shared._mel(full) == reference
            and prefix.shape == (128, width)
            and prefix.dtype.str == "<f4"
            and prefix.tobytes() == full[:, :width].tobytes(),
            _ERROR,
        )
        return row, gate
    finally:
        # Neither a saved gate nor a saved callback can replay a call or
        # retain the wrapper, its lazy decoder, the model or the signal.
        gate.operation = None
        vars(wrapper).clear()
        vars(wrapper).update(saved)
        method = wrapper = model = x = offline = reference = full = prefix = None


def _read(model, pcm, order, width):
    require(type(width) is int and width in WIDTHS, _ERROR)
    plan = cpu.reads._plan(pcm, order)
    require(all(5120 <= x.size <= 64000 for _, x in plan), _ERROR)
    cpu._cpu(_COMPUTE)
    offline, slot = cpu._context(loading=False)
    engine = _engine(model, offline)
    extractor = model.feature_extractor
    encode = _method(model).__func__
    transcribe = model.transcribe.__func__

    def unchanged(key, x):
        require(
            pcm.get(key) is x
            and _engine(model, offline) is engine
            and model.feature_extractor is extractor
            and _method(model).__func__ is encode
            and model.transcribe.__self__ is model
            and model.transcribe.__func__ is transcribe,
            _ERROR,
        )
        cpu.reads._signal(key, x)

    rows, gates = [], []
    for key, x in plan:
        unchanged(key, x)
        answer, gate = _one(model, x, width, slot, offline)
        unchanged(key, x)
        gates.append(gate)
        row = dict(key=key, samples=x.size, **answer)
        cpu.reads._check(row, key, x)
        rows.append(row)
    require(
        all(g.attempts == 1 and g.complete and g.operation is None for g in gates)
        and all(pcm.get(k) is x for k, x in plan),
        _ERROR,
    )
    return cpu.reads.validate(rows, pcm, order)


def read(model, pcm, order, width):
    """Return only complete WT102 rows, preserving control-flow exceptions."""
    try:
        require(_BUSY.acquire(blocking=False), _ERROR)
        try:
            return _read(model, pcm, order, width)
        finally:
            _BUSY.release()
    except Exception:
        failure = Invalid(_ERROR)
    except CancelledError:
        failure = CancelledError()
    except KeyboardInterrupt:
        failure = KeyboardInterrupt()
    except GeneratorExit:
        failure = GeneratorExit()
    except SystemExit as stop:
        failure = SystemExit(
            stop.code if stop.code is None or type(stop.code) is int else 1
        )
    except BaseException:
        failure = BaseException(_ERROR)
    finally:
        del model, pcm, order, width
    try:
        raise failure from None
    finally:
        failure.__context__ = None
        del failure
