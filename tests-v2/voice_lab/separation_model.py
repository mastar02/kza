"""SS98-M. CPU-only ConvTasNet reader for synthetic PCM16 / 32768 at 16 kHz.

The two separation checkpoints declare 8000 and sep_clean, even though the
model cards describe 16 kHz and one describes sep_noisy. Identify the arms by
file digest. Feed identical 16 kHz samples to each arm without resampling.
These labels establish neither the training history nor acoustic performance.
"""

from __future__ import annotations

import io
import os
import pickle
import stat
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

import numpy as np

import profile_stage as stage
from experiment import Invalid, require
from sherpa_inputs import _Files
from signal_views import pcm_units

WEIGHTS = {
    "noisy": (
        20394640,
        "40b685858ba025ecd25a14ca1117f9bd5f4ed806b03158da962b7ffabdc933c0",
    ),
    "clean": (
        20394640,
        "8d97f012f7b2f22bb79cb0d0983a7ba27a52c1796ee3f63cbf25b4d28630adce",
    ),
    "enhance": (
        20130704,
        "dd8ddefe95a35761f8a48643a618eba908572d04d33208a8ed5451fb5a4378d0",
    ),
}


def _shapes(sources):
    shapes = {
        "encoder.filterbank._filters": (512, 1, 32),
        "decoder.filterbank._filters": (512, 1, 32),
        "masker.mask_net.0.weight": (1,),
    }

    def conv(name, outputs, inputs, kernel=1):
        shapes[name + ".weight"] = (outputs, inputs, kernel)
        shapes[name + ".bias"] = (outputs,)

    def norm(name):
        shapes[name + ".gamma"] = shapes[name + ".beta"] = (512,)

    norm("masker.bottleneck.0")
    conv("masker.bottleneck.1", 128, 512)
    for i in range(24):
        block = f"masker.TCN.{i}."
        shared = block + "shared_block."
        conv(shared + "0", 512, 128)
        shapes[shared + "1.weight"] = shapes[shared + "4.weight"] = (1,)
        norm(shared + "2")
        conv(shared + "3", 512, 1, 3)
        norm(shared + "5")
        for branch in ("res_conv", "skip_conv"):
            conv(block + branch, 128, 512)
    conv("masker.mask_net.1", sources * 512, 128)
    return shapes


def _weights(torch, checkpoint, sources):
    require(
        type(checkpoint) is dict
        and checkpoint.keys()
        == {
            "dataset",
            "infos",
            "licenses",
            "model_args",
            "model_name",
            "state_dict",
            "task",
        }
        and checkpoint["model_name"] == "ConvTasNet"
        and checkpoint["dataset"] == ("Libri2Mix" if sources == 2 else "Libri1Mix")
        and checkpoint["task"] == ("sep_clean" if sources == 2 else "enh_single"),
        "ss98_checkpoint",
    )
    expected = dict(
        fb_name="FreeFB",
        n_filters=512,
        kernel_size=32,
        stride=16,
        sample_rate=8000 if sources == 2 else 16000.0,
        in_chan=512,
        out_chan=512,
        bn_chan=128,
        hid_chan=512,
        skip_chan=128,
        conv_kernel_size=3,
        n_blocks=8,
        n_repeats=3,
        n_src=sources,
        norm_type="gLN",
        mask_act="relu",
        encoder_activation=None,
    )
    args = checkpoint["model_args"]
    require(
        type(args) is dict
        and args.keys() == expected.keys()
        and all(type(args[k]) is type(v) and args[k] == v for k, v in expected.items()),
        "ss98_recipe",
    )
    w = checkpoint["state_dict"]
    shapes = _shapes(sources)
    require(type(w) is OrderedDict and w.keys() == shapes.keys(), "ss98_layers")
    for name, shape in shapes.items():
        t = w[name]
        require(
            type(t) is torch.Tensor
            and t.device.type == "cpu"
            and t.layout == torch.strided
            and t.dtype == torch.float32
            and tuple(t.shape) == shape
            and torch.isfinite(t).all(),
            "ss98_weight",
        )
    return w


def _forward(torch, w, pcm, sources):
    f = torch.nn.functional

    def norm(x, name):
        axes = (1, 2)
        centered = x - x.mean(dim=axes, keepdim=True)
        variance = x.var(dim=axes, unbiased=False, keepdim=True)
        unit = centered / torch.sqrt(variance + 1e-8)
        return (
            unit * w[name + ".gamma"][None, :, None] + w[name + ".beta"][None, :, None]
        )

    def conv(x, name, **options):
        return f.conv1d(x, w[name + ".weight"], w[name + ".bias"], **options)

    # A multiple of 1280 fits the 32-sample analysis / 16-sample hop exactly.
    x = torch.from_numpy(pcm.copy()).reshape(1, 1, -1)
    mix = f.conv1d(x, w["encoder.filterbank._filters"], stride=16)
    y = conv(norm(mix, "masker.bottleneck.0"), "masker.bottleneck.1")
    skips = 0.0
    for i in range(24):
        block = f"masker.TCN.{i}."
        shared = block + "shared_block."
        d = 1 << (i % 8)
        z = f.prelu(conv(y, shared + "0"), w[shared + "1.weight"])
        z = conv(norm(z, shared + "2"), shared + "3", groups=512, dilation=d, padding=d)
        z = norm(f.prelu(z, w[shared + "4.weight"]), shared + "5")
        y = y + conv(z, block + "res_conv")
        skips = skips + conv(z, block + "skip_conv")
    masks = conv(f.prelu(skips, w["masker.mask_net.0.weight"]), "masker.mask_net.1")
    masked = f.relu(masks.reshape(sources, 512, -1)) * mix
    y = f.conv_transpose1d(masked, w["decoder.filterbank._filters"], stride=16)
    return y.squeeze(1).numpy()


def load(root: Path, arm: str) -> Callable[[np.ndarray], np.ndarray]:
    """Bind one private checkpoint and return all output channels in model order."""
    require(isinstance(root, Path) and type(arm) is str and arm in WEIGHTS, "ss98_arm")
    size, pin = WEIGHTS[arm]
    sources = 1 if arm == "enhance" else 2
    path = root / "assets" / "ss98" / f"{arm}.bin"
    files = _Files()

    def check():
        dirs = [
            stage.private(d, folder=True)
            for d in (root, path.parent.parent, path.parent)
        ]
        s = files.bind(path, pin)
        require(
            s.st_uid == os.getuid()
            and stat.S_IMODE(s.st_mode) == 0o400
            and s.st_size == size,
            "ss98_private",
        )
        return tuple((d.st_dev, d.st_ino) for d in dirs)

    try:
        bound = check()
        raw = files.read(path, pin)
        import torch

        with torch.inference_mode():
            state = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
            w = _weights(torch, state, sources)
        files.verify()
        require(check() == bound, "ss98_replaced")
    except (
        OSError,
        ImportError,
        EOFError,
        pickle.UnpicklingError,
        RuntimeError,
        ValueError,
    ):
        raise Invalid("ss98_load") from None

    def separate(pcm):
        require(
            type(pcm) is np.ndarray
            and pcm.ndim == 1
            and pcm.flags.c_contiguous
            and 1280 <= pcm.size <= 250 * 1280
            and pcm.size % 1280 == 0,
            "ss98_shape",
        )
        pcm_units(pcm)
        require(not np.any(pcm.view(np.uint32) == 0x80000000), "ss98_negative_zero")
        try:
            require(check() == bound, "ss98_replaced")
            with torch.inference_mode(), torch.autocast("cpu", enabled=False):
                out = _forward(torch, w, pcm, sources)
            require(check() == bound, "ss98_replaced")
        except (OSError, RuntimeError):
            raise Invalid("ss98_forward") from None
        require(
            type(out) is np.ndarray
            and out.shape == (sources, pcm.size)
            and out.dtype == np.float32
            and np.isfinite(out).all(),
            "ss98_output",
        )
        return out

    return separate
