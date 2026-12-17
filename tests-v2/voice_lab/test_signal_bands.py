"""SB1 shape, accounting, independent reference and fail-closed examples."""

import hashlib
import json

import numpy as np
import pytest

import signal_bands_reference as sb
import signal_bands_verify as verify
from experiment import Invalid


def test_fixed_bank_and_edges():
    specimens = list(sb.fixtures())
    assert len(specimens) == sb.FIXED
    for x in specimens:
        result = sb.spectrum(x)
        if x.any():
            assert all(type(n) is int and 0 <= n <= 100 for n in result)
            assert sum(result) == 100
        else:
            assert result is None
        assert sb.HEADER.unpack(sb.record(x)) == (x.size, hashlib.sha256(x).digest())
    a = np.ones(112000, dtype="<i2")
    assert sb.spectrum(a) == [100, 0, 0, 0]
    a[::2] = -1
    assert sb.spectrum(a) == [0, 0, 0, 100]
    for i in (0, 512, 112000 - 1):
        a.fill(0)
        a[i] = 1
        assert sb.spectrum(a) == [1, 11, 38, 50]


@pytest.mark.parametrize(
    "x",
    [
        np.zeros(0, dtype="<i2"),
        np.zeros(112001, dtype="<i2"),
        np.zeros((1, 1), dtype="<i2"),
        np.zeros(16, dtype=">i2"),
        np.zeros(16, dtype="<f4"),
        np.zeros(16, dtype="<i2")[::2],
    ],
)
def test_signal_shape(x):
    with pytest.raises(Invalid, match="sb1_signal"):
        sb.spectrum(x)


def test_manifest_and_substitution(monkeypatch):
    x = np.ones(2, dtype="<i2")
    bank = (x,) * (sb.ARCHIVE + sb.FIXED)
    with pytest.raises(Invalid, match="sb1_size"):
        verify.inputs(bank[:-1])
    with pytest.raises(Invalid, match="sb1_table"):
        verify.inputs(bank)
    monkeypatch.setattr(sb, "SEAL", sb.digest(sb.manifest(bank)))
    assert verify.inputs(bank) == sb.manifest(bank) + x.tobytes() * len(bank)
    x[1] = 2
    with pytest.raises(Invalid, match="sb1_table"):
        verify.inputs(bank)


def test_schema_does_not_coerce_values_or_missing_measurements():
    x = np.ones(16_000, dtype="<f4") / 2
    ok = sb.digest(x)
    verify.validate([ok, [100, 0, 0, 0]], x)
    for wrong in [
        None,
        [100, False, 0, 0],
        [100.0, 0, 0, 0],
        [100, 0, 0],
        [100, 12, 0, 0],
        [101, -1, 0, 0],
        [99, 1, 0, 0],
        True,
    ]:
        with pytest.raises(Invalid):
            verify.validate([ok, wrong], x)
    with pytest.raises(Invalid, match="sb1_pcm"):
        verify.validate([ok, [100, 0, 0, 0]], -x)
    x.fill(0)
    verify.validate([sb.digest(x), None], x)
    with pytest.raises(Invalid):
        verify.validate([sb.digest(x), [100, 0, 0, 0]], x)


def test_native_receipt_count_and_uniqueness():
    line = (
        verify.MARK + json.dumps([[]] * (3 * (sb.ARCHIVE + sb.FIXED))).encode() + b"\n"
    )
    assert len(verify.extract(line)) == 6306
    for invalid in (b"", line + line, verify.MARK + b"[]", verify.MARK + b"null"):
        with pytest.raises(Invalid):
            verify.extract(invalid)
