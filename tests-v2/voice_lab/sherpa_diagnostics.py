"""SM1 CLI only. Drain native fd 2 once per process, outside the timed decoder."""

from __future__ import annotations

import ctypes
import os
import struct
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

# Sherpa 2.0.4 catches exceptions and still returns a string. Each marker
# independently invalidates the run, even if the last line is incomplete.
_FAILURES = (
    b"caught exception:",
    b"got invalid dimensions for input:",
    b"got: 0 expected:",
    b"please fix either the inputs/outputs or the model",
    b"return an empty result",
    b"onnxruntimeerror",
    b"[e:onnxruntime:",
    b"[f:onnxruntime:",
)
_FALLBACK = (
    b"using the best non-eos token instead, otherwise the transcript would be empty"
)
_OVERLAP = max(map(len, (*_FAILURES, _FALLBACK))) - 1
_STATUS = struct.Struct("!4sBQ")
_HEADER = b"SM1\0"
_EOF_SECONDS = 10


class BackendError(RuntimeError):
    """A native diagnostic was found, regardless of the returned text."""


def _scan(chunks):
    tail = b""
    failed = False
    warnings = 0
    for chunk in chunks:
        block = tail + chunk.lower()
        failed = failed or any(marker in block for marker in _FAILURES)
        warnings += block.count(_FALLBACK) - tail.count(_FALLBACK)
        # Bound memory even for a stream with no newlines. Continue draining
        # after a failure so the native writer cannot get stuck in write().
        tail = block[-_OVERLAP:]
    return _STATUS.pack(_HEADER, failed, warnings)


def _validate(packet):
    if len(packet) != _STATUS.size:
        raise RuntimeError("sm1_diagnostics")
    header, failed, warnings = _STATUS.unpack(packet)
    if header != _HEADER or failed > 1:
        raise RuntimeError("sm1_diagnostics")
    if failed:
        raise BackendError
    return {"errors": 0, "non_eos_fallbacks": warnings}


@contextmanager
def _redirect(writer):
    """Process-wide by nature. Use only around the isolated CLI run."""
    sys.stderr.flush()
    inheritable = os.get_inheritable(2)
    original = os.dup(2)
    try:
        os.dup2(writer.fileno(), 2, inheritable=False)
        try:
            yield
        finally:
            if not os.path.samestat(os.fstat(2), os.fstat(writer.fileno())):
                raise RuntimeError("sm1_diagnostics")
            sys.stderr.flush()
            if ctypes.CDLL(None).fflush(None) != 0:
                raise OSError("sm1_flush")
    finally:
        try:
            os.dup2(original, 2, inheritable=inheritable)
        finally:
            os.close(original)


def monitored(operation, *args):
    # A Python thread in the decoder process could deadlock on a full pipe
    # while a C++ extension holds the GIL. The helper runs only the stdlib.
    command = [sys.executable, "-I", "-S", "-B", str(Path(__file__).resolve())]
    with subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as reader:
        try:
            with reader.stdin as writer, _redirect(writer):
                result = operation(*args)
                if reader.poll() is not None:
                    raise RuntimeError("sm1_diagnostics")
            # One short packet only, emitted after EOF. Require a normal exit
            # and a complete packet before the caller may publish anything.
            if reader.wait(timeout=_EOF_SECONDS) != 0:
                raise RuntimeError("sm1_diagnostics")
            status = _validate(reader.stdout.read(_STATUS.size + 1))
        finally:
            if reader.poll() is None:
                reader.kill()
    return result, status


if __name__ == "__main__":
    sys.stdout.buffer.write(_scan(iter(lambda: os.read(0, 65536), b"")))
