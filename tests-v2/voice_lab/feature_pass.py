"""CP223. One synthetic, sequential pair with a shared Whisper encoder output.

The caller authenticates the two engines, exhausts the ordinary decoder in
read(), and verifies storage and devices in transfer(). The copied wrappers
share their engines but receive one-use encode hooks. There is no global cache.
"""

from asyncio import CancelledError
import copy
from functools import partial
import hashlib
from itertools import pairwise
import math
import time

import numpy as np

from ct2_reads import _signal
from experiment import Invalid, require

_ERROR = "cp223_pass"


def _mel(features):
    require(
        type(features) is np.ndarray
        and features.shape == (128, 3000)
        and features.dtype.str == "<f4"
        and features.dtype.metadata is None
        and np.isfinite(features).all(),
        _ERROR,
    )
    # Whisper may slice a longer matrix. Compare all logical bytes in C
    # order, including the sign of a zero, even for a non-contiguous view.
    return features.tobytes(order="C")


class _Once:
    """An escaped wrapper keeps only counters after its reader returns."""

    __slots__ = ("operation", "attempts", "complete")

    def __init__(self):
        self.operation = None
        self.attempts = 0
        self.complete = False

    def __call__(self, /, *args, **kwargs):
        # Charge an attempt before binding arguments or entering the backend.
        # Even a recovered exception must invalidate the entire pair.
        self.attempts += 1
        invoke, self.operation = self.operation, None
        try:
            require(invoke is not None and self.attempts == 1, _ERROR)
            value = invoke(*args, **kwargs)
            self.complete = True
            return value
        except Exception:
            pass
        finally:
            del invoke, args, kwargs
        raise Invalid(_ERROR) from None


def _row(row):
    # Full row and wire validation belongs to the caller. Only independent
    # scalar records may escape the pass, never a lazy result or a buffer.
    require(
        type(row) is dict
        and all(
            type(k) is str
            and (type(v) in (str, int, bool) or type(v) is float and math.isfinite(v))
            for k, v in row.items()
        ),
        _ERROR,
    )
    return row.copy()


def _pair(primary, candidate, read, pcm, transfer):
    key = hashlib.sha256(pcm).hexdigest()
    _signal(key, pcm)
    times = [time.perf_counter_ns()]
    models = (copy.copy(primary), copy.copy(candidate))
    for i, wrapper in enumerate(models):
        for other in (primary, candidate, *models[:i]):
            require(
                wrapper is not other
                and (
                    not hasattr(wrapper, "__dict__") or vars(wrapper) is not vars(other)
                ),
                _ERROR,
            )

    gates = (_Once(), _Once())
    original = models[0].encode
    for model, gate in zip(models, gates, strict=True):
        model.encode = gate

    mels = []
    reference = output = None

    def unchanged():
        _signal(key, pcm)
        require(all(_mel(mel) == reference for mel in mels), _ERROR)

    def encode(side, features):
        nonlocal reference, output
        if pcm is None:
            del features
            raise Invalid(_ERROR) from None
        if side == 0:
            reference = _mel(features)
        mels.append(features)
        unchanged()
        times.append(time.perf_counter_ns())
        if side == 0:
            value = output = original(features)
        else:
            value = transfer(output)
        times.append(time.perf_counter_ns())
        require(value is not None, _ERROR)
        unchanged()
        return value

    # Restore only the isolated copies, including their spent hooks, if
    # either reader cached local data or replaced encode on a wrapper.
    saved = [(vars(m), vars(m).copy()) for m in models if hasattr(m, "__dict__")]
    rows = []
    try:
        for i, model in enumerate(models):
            gates[i].operation = partial(encode, i)
            row = read(model, pcm)
            for j, gate in enumerate(gates):
                expected = int(j <= i)
                require(
                    models[j].encode is gate
                    and gate.attempts == expected
                    and gate.complete == bool(expected),
                    _ERROR,
                )
            unchanged()
            rows.append(_row(row))
    finally:
        # A saved callback may outlive even the hook that invoked it.
        mels.clear()
        pcm = key = original = transfer = reference = output = None
        for gate in gates:
            gate.operation = None
        for attrs, clean in saved:
            attrs.clear()
            attrs.update(clean)

    times.append(time.perf_counter_ns())
    require(
        len(times) == 6
        and all(type(t) is int and t >= 0 for t in times)
        and all(a <= b for a, b in pairwise(times)),
        _ERROR,
    )
    return (
        rows[0],
        rows[1],
        dict(
            encode_ns=times[2] - times[1],
            transfer_ns=times[4] - times[3],
            pair_ns=times[5] - times[0],
        ),
    )


def run(primary, candidate, read, pcm, *, transfer):
    """Read the same immutable WT102 PCM twice, with one encode and one transfer.

    The pair wall clock spans copying, both complete reads and consistency
    checks. Inner clocks cover only the original encode and transfer calls.
    """
    try:
        return _pair(primary, candidate, read, pcm, transfer)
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
        del primary, candidate, read, pcm, transfer
    # Do not retain the failed backend, buffers or a caller's active handler.
    try:
        raise failure from None
    finally:
        failure.__context__ = None
        del failure
