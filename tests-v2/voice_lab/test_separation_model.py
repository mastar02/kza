"""SS98-M. Synthetic files and tensors only."""

import hashlib
import io
import math
import os
import pickle
import sys
from collections import OrderedDict
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import separation_model as model
from experiment import Invalid


def _checkpoint(arm, zeros):
    n = 1 if arm == "enhance" else 2
    shapes = model._shapes(n)
    assert len(shapes) == 345
    assert sum(map(math.prod, shapes.values())) == (5000881 if n == 1 else 5066929)
    return dict(
        dataset="Libri1Mix" if n == 1 else "Libri2Mix",
        task="enh_single" if n == 1 else "sep_clean",
        model_name="ConvTasNet",
        infos={},
        licenses=[],
        model_args=dict(
            encoder_activation=None,
            fb_name="FreeFB",
            n_filters=512,
            kernel_size=32,
            stride=16,
            sample_rate=16000.0 if n == 1 else 8000,
            in_chan=512,
            out_chan=512,
            bn_chan=128,
            hid_chan=512,
            skip_chan=128,
            conv_kernel_size=3,
            n_blocks=8,
            n_repeats=3,
            n_src=n,
            norm_type="gLN",
            mask_act="relu",
        ),
        state_dict=OrderedDict((k, zeros(shape)) for k, shape in shapes.items()),
    )


def _file(tmp_path, monkeypatch, arm, raw):
    root = tmp_path.resolve()
    path = root / "assets" / "ss98" / f"{arm}.bin"
    path.parent.mkdir(parents=True)
    for d in root, path.parent.parent, path.parent:
        d.chmod(0o700)
    path.write_bytes(raw)
    path.chmod(0o400)
    monkeypatch.setitem(model.WEIGHTS, arm, (len(raw), hashlib.sha256(raw).hexdigest()))
    return root, path


class Tensor(np.ndarray):
    device = SimpleNamespace(type="cpu")
    layout = "strided"

    def mean(self, *, dim, keepdim):
        assert dim == (1, 2) and keepdim
        return np.asarray(self).mean(axis=dim, keepdims=True)

    def var(self, *, dim, unbiased, keepdim):
        assert dim == (1, 2) and keepdim and not unbiased
        return np.asarray(self).var(axis=dim, keepdims=True)

    def numpy(self):
        return np.asarray(self)


def _fake(tmp_path, monkeypatch, arm="noisy"):
    raw = b"test-checkpoint"
    root, path = _file(tmp_path, monkeypatch, arm, raw)
    checkpoint = _checkpoint(
        arm, lambda shape: np.broadcast_to(np.float32(0), shape).view(Tensor)
    )
    torch = SimpleNamespace(
        load=Mock(return_value=checkpoint),
        Tensor=Tensor,
        isfinite=np.isfinite,
        float32=np.float32,
        strided="strided",
        from_numpy=lambda x: x.view(Tensor),
        sqrt=np.sqrt,
        inference_mode=nullcontext,
        autocast=Mock(return_value=nullcontext()),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    return root, path, checkpoint, torch


@pytest.mark.parametrize("arm,n", [("clean", 2), ("noisy", 2), ("enhance", 1)])
def test_cpu_filterbank_and_all_dilations(tmp_path, monkeypatch, arm, n):
    root, path, ckpt, torch = _fake(tmp_path, monkeypatch, arm)
    state = ckpt["state_dict"]
    state["masker.bottleneck.0.gamma"] = np.full(512, 2, np.float32).view(Tensor)
    state["masker.bottleneck.0.beta"] = np.full(512, 0.5, np.float32).view(Tensor)
    dilations = []

    def conv(x, w, b=None, **opts):
        if b is None:
            assert (
                opts == {"stride": 16}
                and x.shape == (1, 1, 1280)
                and w.shape == (512, 1, 32)
            )
            # Equal populations at +/-1e-4 make the variance equal to epsilon.
            mix = np.full((1, 512, 79), 1e-4, np.float32).view(Tensor)
            mix[:, :256] *= -1
            return mix
        if w is state["masker.bottleneck.1.weight"]:
            np.testing.assert_allclose(x[:, :256], 0.5 - math.sqrt(2), atol=1e-6)
            np.testing.assert_allclose(x[:, 256:], 0.5 + math.sqrt(2), atol=1e-6)
        elif w.shape == (512, 128, 1) and w is not state["masker.mask_net.1.weight"]:
            assert np.all(x == 1 + len(dilations))  # Each residual adds one.
        if opts:
            d = opts["dilation"]
            assert opts == dict(groups=512, padding=d, dilation=d)
            assert w.shape == (512, 1, 3)
            dilations.append(d)
        assert b.shape == (w.shape[0],)
        y = np.ones((1, w.shape[0], 79), np.float32).view(Tensor)
        if w is state["masker.mask_net.1.weight"]:
            assert np.all(x == 24)  # All skip branches contribute.
            y[:, 512:] = -1
        return y

    def decode(x, w, *, stride):
        assert stride == 16 and w.shape == (512, 1, 32) and x.shape == (n, 512, 79)
        assert np.all(x[0, :256] == np.float32(-1e-4))
        assert np.all(x[0, 256:] == np.float32(1e-4))
        assert not x[1:].any()
        return np.full((n, 1, 1280), -1.25, np.float32).view(Tensor)

    activation = Mock(side_effect=lambda x, w: x)
    torch.nn = SimpleNamespace(
        functional=SimpleNamespace(
            conv1d=conv,
            prelu=activation,
            relu=lambda x: np.maximum(x, 0),
            conv_transpose1d=decode,
        )
    )
    run = model.load(root, arm)
    x = np.zeros(1280, np.float32)
    x.flags.writeable = False
    out = run(x)
    assert out.shape == (n, 1280) and np.all(out == -1.25) and not x.any()
    assert dilations == [1, 2, 4, 8, 16, 32, 64, 128] * 3
    assert activation.call_count == 49 and torch.load.call_count == 1
    (stream,) = torch.load.call_args.args
    assert type(stream) is io.BytesIO and stream.getvalue() == path.read_bytes()
    assert torch.load.call_args.kwargs == dict(weights_only=True, map_location="cpu")
    torch.autocast.assert_called_once_with("cpu", enabled=False)


@pytest.mark.parametrize(
    "fault",
    [
        "root",
        "assets",
        "ss98",
        "file",
        "alias",
        "link",
        "size",
        "digest",
        "missing",
        "swap",
        "arm",
    ],
)
def test_closed_source_before_deserialization(tmp_path, monkeypatch, fault):
    root, path, _, torch = _fake(tmp_path, monkeypatch)
    other = path.with_suffix(".other")
    arm = "noisy"
    if fault in ("root", "assets", "ss98", "file"):
        {"root": root, "assets": path.parent.parent, "ss98": path.parent, "file": path}[
            fault
        ].chmod(0o600 if fault == "file" else 0o750)
    elif fault == "alias":
        path.rename(other)
        path.symlink_to(other)
    elif fault == "link":
        os.link(path, other)
    elif fault in ("size", "digest"):
        size, pin = model.WEIGHTS[arm]
        monkeypatch.setitem(
            model.WEIGHTS, arm, (size - 1, pin) if fault == "size" else (size, "0" * 64)
        )
    elif fault == "missing":
        path.unlink()
    elif fault == "swap":
        path.rename(path.with_name("clean.bin"))
        arm = "clean"
    else:
        arm = "../ss98/noisy"
    with pytest.raises(Invalid):
        model.load(root, arm)
    torch.load.assert_not_called()


def test_no_fallback_or_raw_diagnostics(tmp_path, monkeypatch):
    root, _, _, torch = _fake(tmp_path, monkeypatch)
    torch.load.side_effect = pickle.UnpicklingError("synthetic detail")
    with pytest.raises(Invalid, match="^ss98_load$"):
        model.load(root, "noisy")
    torch.load.assert_called_once()
    assert torch.load.call_args.kwargs == dict(weights_only=True, map_location="cpu")


@pytest.mark.parametrize("when", ["load", "after_load", "inference"])
def test_same_bytes_replaced(tmp_path, monkeypatch, when):
    root, path, checkpoint, torch = _fake(tmp_path, monkeypatch)

    def replace():
        new = path.with_suffix(".other")
        new.write_bytes(path.read_bytes())
        new.chmod(0o400)
        new.replace(path)

    if when == "load":
        torch.load.side_effect = lambda *a, **kw: replace() or checkpoint
        with pytest.raises(Invalid):
            model.load(root, "noisy")
        return
    run = model.load(root, "noisy")
    if when == "after_load":
        replace()

    def forward(*args):
        assert when == "inference"
        replace()
        return np.zeros((2, 1280), np.float32)

    monkeypatch.setattr(model, "_forward", forward)
    with pytest.raises(Invalid):
        run(np.zeros(1280, np.float32))


@pytest.mark.parametrize(
    "fault",
    [
        "task",
        "dataset",
        "model_name",
        "schema",
        "sample_rate",
        "n_src",
        "mask_act",
        "arg",
        "extra",
        "missing",
        "shape",
        "device",
        "dtype",
        "nan",
    ],
)
def test_invalid_recipe_or_tensor(tmp_path, monkeypatch, fault):
    root, _, c, _ = _fake(tmp_path, monkeypatch, "enhance")
    w = c["state_dict"]
    key = "masker.TCN.23.shared_block.3.weight"
    if fault in ("task", "dataset", "model_name", "schema"):
        c[fault] = "other"
    elif fault in ("sample_rate", "n_src", "mask_act", "arg"):
        c["model_args"][fault] = {"sample_rate": 8000, "n_src": True}.get(
            fault, "sigmoid"
        )
    elif fault == "extra":
        w["masker.TCN.24"] = w[key]
    elif fault == "missing":
        del w[key]
    elif fault == "shape":
        w[key] = w[key].reshape(512, 3, 1)
    elif fault == "device":
        w[key].device = SimpleNamespace(type="cuda")
    elif fault == "dtype":
        w[key] = w[key].astype("f8")
    else:
        w[key] = np.full_like(w[key], np.nan)
    with pytest.raises(Invalid, match="^ss98_(checkpoint|recipe|layers|weight)$"):
        model.load(root, "enhance")


def test_exact_s16_and_frame_limits(tmp_path, monkeypatch):
    root, *_ = _fake(tmp_path, monkeypatch)
    forward = Mock(side_effect=lambda t, w, x, n: np.stack([x, x]))
    monkeypatch.setattr(model, "_forward", forward)
    run = model.load(root, "noisy")
    for length in (1280, 1280 * 250):
        x = np.resize(np.array([-1.0, 32767 / 32768], np.float32), length)
        np.testing.assert_array_equal(run(x)[1], x)
    for v in (np.nan, np.inf, -0.0, 1.0, -1.1, 0.5 / 32768):
        with pytest.raises(Invalid):
            run(np.full(1280, v, np.float32))
    x = np.zeros(2560, np.float32)
    for bad in (
        [],
        x[::2],
        x[None, :],
        x.astype("f8"),
        x.astype(">f4"),
        x[:0],
        x[1:],
        np.zeros(251 * 1280, np.float32),
    ):
        with pytest.raises(Invalid):
            run(bad)
    assert forward.call_count == 2


@pytest.mark.parametrize(
    "bad",
    [
        None,
        np.zeros((1, 1280), np.float32),
        np.zeros((2, 1279), np.float32),
        np.zeros((2, 1280)),
        np.full((2, 1280), np.nan, np.float32),
        np.full((2, 1280), np.inf, np.float32),
    ],
)
def test_invalid_output_is_never_repaired(tmp_path, monkeypatch, bad):
    root, *_ = _fake(tmp_path, monkeypatch)
    monkeypatch.setattr(model, "_forward", lambda *args: bad)
    with pytest.raises(Invalid, match="^ss98_output$"):
        model.load(root, "noisy")(np.zeros(1280, np.float32))


@pytest.mark.parametrize("arm", ["enhance", "clean"])
def test_torch_impulses_keep_both_edges_and_unbounded_channel_gain(
    tmp_path, monkeypatch, arm
):
    torch = pytest.importorskip("torch")
    obj = _checkpoint(
        arm, lambda shape: torch.zeros(shape, dtype=torch.float32, device="cpu")
    )
    w = obj["state_dict"]
    for layer in ("encoder", "decoder"):
        bank = w[f"{layer}.filterbank._filters"]
        bank[0, 0, 0] = bank[1, 0, -1] = 1
    bias = w["masker.mask_net.1.bias"]
    bias[:512] = 2
    bias[512:] = 0.5
    stream = io.BytesIO()
    torch.save(obj, stream)
    root, _ = _file(tmp_path, monkeypatch, arm, stream.getvalue())
    x = np.zeros(1280, np.float32)
    x[0], x[-1] = 0.75, -1
    result = model.load(root, arm)(x)
    expected = np.stack([2 * x, 0.5 * x])[: obj["model_args"]["n_src"]]
    np.testing.assert_array_equal(result, expected)
