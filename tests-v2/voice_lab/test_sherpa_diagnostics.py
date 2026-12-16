"""Synthetic native diagnostics. No Sherpa, audio, network or stored transcript."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import sherpa_diagnostics as diag

WARNING = (
    b"Using the best non-eos token instead, otherwise the transcript "
    b"would be empty (see issue #3919)"
)


@pytest.mark.parametrize(
    "message",
    [
        b"Caught exception:",
        b"Got invalid dimensions for input: in_n_layer_self_k_cache",
        b" index: 4 Got: 0 Expected: 128",
        b" Please fix either the inputs/outputs or the model.",
        b"Return an empty result. Number of input frames: 177.",
        b"[ONNXRuntimeError] : 2 : INVALID_ARGUMENT",
        b"[E:onnxruntime:session]",
        b"[F:onnxruntime:session]",
    ],
)
def test_every_marker_alone_survives_all_splits_and_no_final_newline(message):
    for i in range(len(message) + 1):
        packet = diag._scan([b"\xff", WARNING, message[:i], message[i:]])
        with pytest.raises(diag.BackendError):
            diag._validate(packet)


def test_only_non_eos_is_counted_across_byte_splits():
    raw = b"\x00\xff" + WARNING * 2 + b"\r\n" + WARNING.lower()
    packet = diag._scan(bytes([byte]) for byte in raw)
    assert diag._validate(packet) == {"errors": 0, "non_eos_fallbacks": 3}
    assert diag._validate(diag._scan([])) == {"errors": 0, "non_eos_fallbacks": 0}


def test_reject_invalid_or_partial_reader_status():
    valid = diag._scan([])
    for packet in (
        b"",
        valid[:-1],
        valid + b"!",
        b"!!!!" + valid[4:],
        diag._STATUS.pack(diag._HEADER, 2, 0),
    ):
        with pytest.raises(RuntimeError, match="sm1_diagnostics"):
            diag._validate(packet)


@pytest.mark.parametrize("inherit", [True, False])
def test_restore_fd_on_exception_and_never_forward_input(capfd, inherit):
    previous = os.get_inheritable(2)
    original = os.fstat(2)

    def crash():
        os.write(2, b"sentinel")
        raise ValueError

    try:
        os.set_inheritable(2, inherit)
        with pytest.raises(ValueError):
            diag.monitored(crash)
        assert os.get_inheritable(2) is inherit
        assert os.path.samestat(os.fstat(2), original)
        os.write(2, b"restored")
        assert capfd.readouterr() == ("", "restored")
    finally:
        os.set_inheritable(2, previous)


def test_reader_drains_a_full_pipe_even_when_native_code_holds_the_gil():
    # Keep a deadline in the supervising test. PyDLL deliberately retains the
    # GIL over a >pipe-sized native write, before and after failure detection.
    script = r"""
import ctypes, os, sherpa_diagnostics as diag

write = ctypes.PyDLL(None).write
write.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
write.restype = ctypes.c_ssize_t

def flood(fail):
    if fail:
        os.write(2, b"Caught ex")
        os.write(2, b"ception:")
    buf = b"x" * (2**21)
    while buf:
        n = write(2, buf, len(buf))
        assert n > 0
        buf = buf[n:]
    os.write(2, b"Using the best non-eos token instead, otherwise the transcript ")
    os.write(2, b"would be empty (see issue #3919)")
    return 1

try:
    diag.monitored(flood, True)
except diag.BackendError:
    pass
else:
    raise AssertionError
assert diag.monitored(flood, False) == (1, {"errors": 0, "non_eos_fallbacks": 1})
os.write(2, b"restored")
"""
    child = subprocess.run(
        [sys.executable, "-S", "-B", "-c", script],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        timeout=15,
    )
    assert child.returncode == 0 and child.stdout == b"" and child.stderr == b"restored"
