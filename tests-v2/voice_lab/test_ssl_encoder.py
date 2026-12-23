"""KS817. No model files, inference or network are required for unit tests."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from experiment import Invalid
import ssl_encoder as ks


def test_temporal_oracle_keeps_all_three_uneven_bins_and_channel_order():
    x = np.arange(63 * 768, dtype=np.float32).reshape(1, 63, 768)
    x[0, 2, 719] = -(2**30)
    x[0, 8, 719] = 2**30
    out = ks._pool(x, 768)
    offsets = [0, 11, 22, 33, 43, 53, 63]
    expected = [
        [sum(float(x[0, i, j]) for i in range(a, b)) / (b - a) for j in range(768)]
        for a, b in zip(offsets[:-1], offsets[1:], strict=True)
    ]
    x[:] = 0
    assert out.dtype == np.float32 and out.shape == (6, 768)
    assert np.array_equal(out, np.array(expected, dtype=np.float32))
    with pytest.raises(ValueError):
        out.setflags(write=True)


@pytest.mark.parametrize("where", [np.nan, np.inf, -np.inf])
def test_bad_state_is_not_a_low_score(where):
    z = np.zeros((1, 63, 1024), dtype=np.float32)
    z[0, -1, 0] = where
    with pytest.raises(Invalid):
        ks._pool(z, 1024)


@pytest.mark.parametrize(
    ("shape", "dtype"),
    [
        ((63, 768), "f4"),
        ((2, 63, 768), "f4"),
        ((1, 62, 768), "f4"),
        ((1, 63, 1024), "f4"),
        ((1, 63, 768), "f8"),
    ],
)
def test_mixed_or_incomplete_model(shape, dtype):
    with pytest.raises(Invalid):
        ks._pool(np.zeros(shape, dtype=dtype), 768)


@pytest.mark.parametrize("code", [None, "DH", "mh/../wb", ".", 3, [], "ws"])
def test_no_dynamic_model_name(code):
    with pytest.raises(Invalid):
        ks.inventory(Path("/missing"), code)


def fake(tmp_path, monkeypatch):
    path = tmp_path / "assets" / "ks817" / "dh"
    path.mkdir(parents=True)
    pins = []
    for i, name in enumerate(ks.FILES):
        data = f"synthetic {i}".encode()
        (path / name).write_bytes(data)
        pins.append(ks.sha(data))
    spec = replace(ks.MODELS["dh"], pins=tuple(pins))
    monkeypatch.setitem(ks.MODELS, "dh", spec)
    assert ks.inventory(tmp_path, "dh")[0] == path
    return path


@pytest.mark.parametrize(
    "fault", ["missing", "extra", "wrong", "hard", "soft", "folder"]
)
def test_reject_changes_before_importing_any_model(tmp_path, monkeypatch, fault):
    path = fake(tmp_path, monkeypatch)
    f = path / ks.FILES[0]
    if fault == "missing":
        f.unlink()
    elif fault == "extra":
        (path / "model.py").touch()
    elif fault == "wrong":
        f.write_bytes(b"synthetic 7")
    elif fault == "hard":
        (tmp_path / "elsewhere").hardlink_to(f)
    elif fault == "soft":
        elsewhere = f.rename(tmp_path / "elsewhere")
        f.symlink_to(elsewhere)
    else:
        elsewhere = path.rename(tmp_path / "elsewhere")
        path.symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(Invalid):
        ks.inventory(tmp_path, "dh")


def test_input_copy_isolated_from_later_samples():
    for x in ks._tones():
        y = ks._audio(x)
        assert y.base is None and len(y) == 20480 and np.array_equal(y, x)
        y[:] = 0
        assert x.any()
    a = np.tile([-1.0, 32767 / 32768], 10240).astype(np.float32)
    a.setflags(write=False)
    assert np.array_equal(ks._audio(a), a)


@pytest.mark.parametrize(
    "fault",
    [
        "nan",
        "inf",
        "below",
        "above",
        "continuous",
        "length",
        "dtype",
        "layout",
        "write",
    ],
)
def test_no_suffix_or_non_pcm_input(fault):
    x = np.zeros(20480, np.float32)
    if fault == "layout":
        x = np.zeros(40960, np.float32)[::2]
    elif fault == "length":
        x = x[1:]
    elif fault == "dtype":
        x = x.astype(np.float64)
    elif fault != "write":
        x[3] = {
            "nan": np.nan,
            "inf": np.inf,
            "below": -1.1,
            "above": 1.0,
            "continuous": 0.123,
        }[fault]
    x.setflags(write=fault == "write")
    with pytest.raises(Invalid):
        ks._audio(x)
