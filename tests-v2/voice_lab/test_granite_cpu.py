"""GR5 Reader contract with synthetic arrays and a model double. No Torch."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

import granite_cpu as cpu
from experiment import Invalid


def test_assets_accept_access_only_updates(tmp_path, monkeypatch):
    import os

    root = tmp_path.resolve()
    root.chmod(0o700)
    asset = root / "weights"
    asset.write_bytes(b"fixture")
    asset.chmod(0o600)
    # Make this an explicit relatime update, also on a noatime runner.
    original = cpu.private
    prior = set()

    def private(path, **kwargs):
        info = original(path, **kwargs)
        if path not in prior:
            prior.add(path)
            attrs = list(info)
            attrs[7] -= 60
            return os.stat_result(
                attrs, dict(st_mtime_ns=info.st_mtime_ns, st_ctime_ns=info.st_ctime_ns)
            )
        return info

    monkeypatch.setattr(cpu, "private", private)
    pins = {asset.name: cpu.exp.digest(asset)}
    assert cpu.files(root, pins) == cpu.sha(cpu.encode(pins))
    assert prior == {root, asset}


@pytest.mark.parametrize("mutation", ["content", "timestamp", "other_asset", "replace"])
def test_assets_cannot_change_while_hashing(tmp_path, monkeypatch, mutation):
    import os

    root = tmp_path.resolve()
    root.chmod(0o700)
    asset = root / "weights"
    asset.write_bytes(b"fixture")
    asset.chmod(0o600)
    original = cpu.exp.digest

    def change(path):
        result = original(path)
        if mutation == "content":
            path.write_bytes(b"changed length")
        elif mutation == "timestamp":
            old = path.stat()
            os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns - 1000000000))
        elif mutation == "other_asset":
            (root / "unexpected").touch()
        else:
            other = root / "new"
            other.write_bytes(path.read_bytes())
            other.chmod(0o600)
            other.replace(path)
        return result

    monkeypatch.setattr(cpu.exp, "digest", change)
    with pytest.raises(Invalid, match="gr5_(asset|folder)_changed"):
        cpu.files(root, {asset.name: original(asset)})


class Logits(np.ndarray):
    """Accept the PyTorch dimension argument, with an independent NumPy oracle."""

    def argmax(self, dim):
        return np.asarray(self).argmax(axis=dim)


@pytest.fixture
def sample():
    reader = cpu.Reader.__new__(cpu.Reader)
    reader.torch = SimpleNamespace(
        inference_mode=nullcontext,
        isfinite=np.isfinite,
        argmax=lambda array, dim: array.argmax(dim=dim),
        equal=np.array_equal,
    )
    logits = np.full((1, 3, cpu.VOCAB), -5, dtype=np.float32).view(Logits)
    logits[0, 0, 2], logits[0, 1, 0], logits[0, 2, 2] = 1, 2, 3
    result = SimpleNamespace(
        logits=logits, sequences=np.array([[2, 0, 2]], dtype=np.int64)
    )
    reader.model = SimpleNamespace(
        device="cpu", dtype="bfloat16", generate=Mock(return_value=result)
    )

    class Features(dict):
        def to(self, device, *, dtype):
            assert (device, dtype) == ("cpu", "bfloat16")
            self["ready"] = True

    reader.processor = Mock(return_value=Features())
    reader.processor.batch_decode.return_value = ["BB"]
    reader.processor.tokenizer.decode.return_value = "BB"
    return reader, np.zeros(cpu.STEP * 3, dtype="<f4"), result


def test_reader_accepts_the_per_frame_winners_and_retains_the_blank(sample):
    reader, signal, result = sample
    assert result.logits.argmax(-1).tolist() == [[2, 0, 2]]
    assert reader(signal) == ([2, 0, 2], "BB")
    reader.processor.assert_called_once_with(
        [signal], sampling_rate=16000, device="cpu"
    )
    reader.model.generate.assert_called_once_with(
        ready=True, return_dict_in_generate=True
    )
    reader.processor.tokenizer.decode.assert_called_once_with(
        [2, 2], skip_special_tokens=True, group_tokens=False
    )


def test_reader_rejects_sequence_disagreeing_only_with_middle_frame_maximum(sample):
    reader, signal, result = sample
    # Only this logit differs from the positive control. The returned ID is
    # still in range and both decoders agree on that same incorrect path.
    result.logits[0, 1, 3] = 4
    assert result.logits.argmax(-1).tolist() == [[2, 3, 2]]
    assert result.sequences.tolist() == [[2, 0, 2]]
    with pytest.raises(Invalid, match="^gr5_output$"):
        reader(signal)
    reader.processor.batch_decode.assert_not_called()


@pytest.mark.parametrize("change", ["vocab", "steps", "batch", "nan", "infinity"])
def test_bad_output_is_rejected_before_decoding(sample, change):
    reader, signal, result = sample
    if change == "vocab":
        result.logits = result.logits[:, :, :-1]
    elif change == "steps":
        result.logits = result.logits[:, :2, :]
    elif change == "batch":
        result.sequences = np.repeat(result.sequences, 2, axis=0)
    else:
        result.logits[0, 0, 1] = np.nan if change == "nan" else -np.inf
    with pytest.raises(Invalid, match="^gr5_output$"):
        reader(signal)
    reader.processor.batch_decode.assert_not_called()


@pytest.mark.parametrize(
    "change", ["empty", "partial", "dtype", "rank", "amplitude", "nan"]
)
def test_input_anomalies_never_reach_frontend(sample, change):
    reader, signal, _ = sample
    if change == "empty":
        signal = signal[:0]
    elif change == "partial":
        signal = signal[:-1]
    elif change == "dtype":
        signal = signal.astype(np.float64)
    elif change == "rank":
        signal = signal[None, :]
    else:
        signal[0] = -1.1 if change == "amplitude" else np.nan
    with pytest.raises(Invalid, match="^gr5_pcm$"):
        reader(signal)
    reader.processor.assert_not_called()
    reader.model.generate.assert_not_called()
