"""WLA1-F. Fixed-order gradient and parameter checks without model access."""

from copy import deepcopy
import numpy as np
import pytest
from experiment import Invalid
from hybrid_run import encode, sha
import whisper_training as fit


@pytest.fixture
def receipt(monkeypatch):
    monkeypatch.setattr(fit, "COUNT", 6)
    raw = np.arange(6, dtype="<f4").tobytes()
    epochs = [
        dict(
            epoch=i + 1,
            order=sha(encode(sequence)),
            end=sha(raw),
            elapsed_ns=500,
            losses=[0.5] * len(sequence),
            norms=[1.25] * len(sequence),
        )
        for i, sequence in enumerate(fit.model.permutation())
    ]
    first = dict(epochs=epochs, origin="0" * 64, targets="f" * 64)
    second = deepcopy(first)
    second["epochs"][0]["elapsed_ns"] = 1100
    return dict(
        context=dict(train=fit.cache.TRAIN),
        sha256=sha(raw),
        passes=[first, second],
        cpu_ns=5,
        wall_ns=3,
        peak_rss_kib=4,
    ), raw


@pytest.mark.parametrize("value", [None, [], bytearray(24), "0" * 24])
def test_no_digest_of_untyped_or_mutable_data(value, receipt):
    obj, _ = receipt
    with pytest.raises(Invalid, match="wla1_fit_record"):
        fit._check(obj, obj["context"], value)


def test_checks_both_fits_without_assuming_identical_timings(tmp_path, receipt):
    obj, raw = receipt
    ctx = obj["context"]
    body = encode(obj)
    root = tmp_path.resolve()
    root.chmod(0o700)
    out = root / "wla-fit1"
    fit.stage.store_new(root, out, {fit.TENSOR: raw, fit.INDEX: body})
    assert fit.read(root, out, sha(body), ctx) == receipt
    with pytest.raises(Invalid, match="ac7_seal"):
        fit.read(root, out, "1" * 64, ctx)
    (out / fit.TENSOR).write_bytes(raw[::-1])
    with pytest.raises(Invalid, match="ac7_seal"):
        fit.read(root, out, sha(body), ctx)


@pytest.mark.parametrize(
    "issue,cause",
    [
        ("loss", "repeat"),
        ("loss-count", "metric"),
        ("target", "repeat"),
        ("norm", "repeat"),
        ("schedule", "epoch_log"),
        ("epoch", "epoch_log"),
        ("nan", "metric"),
        ("empty", "metric"),
        ("origin", "repeat"),
        ("end", "repeat"),
        ("wrong_clock", "epoch_log"),
        ("no_repeat", "repeat"),
        ("extra", "record"),
        ("bytes", "record"),
        ("cpu", "record"),
        ("float", "record"),
        ("same", "repeat"),
    ],
)
def test_tape_is_complete_and_finite(receipt, issue, cause):
    obj, raw = receipt
    second = obj["passes"][1]
    item = second["epochs"][1]
    if issue == "loss":
        item["losses"][5] = 0.3
    if issue == "loss-count":
        item["losses"].pop()
    if issue == "target":
        second["targets"] = "b" * 64
    if issue == "norm":
        item["norms"][3] = 0.25
    if issue == "schedule":
        item["order"] = second["epochs"][0]["order"]
    if issue == "epoch":
        item["epoch"] = 2.0
    if issue == "nan":
        item["losses"][1] = float("nan")
    if issue == "empty":
        item["norms"] = [0.0] * len(item["norms"])
    if issue == "origin":
        second["origin"] = "e" * 64
    if issue == "end":
        item["end"] = "2" * 64
    if issue == "wrong_clock":
        item["elapsed_ns"] = True
    if issue == "no_repeat":
        obj["passes"].pop()
    if issue == "extra":
        obj["trial"] = 1
    if issue == "bytes":
        raw = raw[:-1]
    if issue == "cpu":
        obj["cpu_ns"] = True
    if issue == "float":
        raw = np.full(6, np.inf, dtype="<f4").tobytes()
        obj["sha256"] = sha(raw)
    if issue == "same":
        for a in obj["passes"]:
            a["origin"] = obj["sha256"]
    with pytest.raises(Invalid, match=cause):
        fit._check(obj, obj["context"], raw)
