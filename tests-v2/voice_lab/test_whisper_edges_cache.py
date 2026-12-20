"""WLA6. Test the unpadded ordered input contract and every feature digest."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha, encode
import whisper_edges_cache as w


def _signal(n):
    return np.frombuffer(np.arange(n, dtype="<f4").tobytes(), dtype="<f4")


@pytest.fixture
def inventory(monkeypatch):
    a, b = _signal(3), _signal(4)
    pcm = {sha(a): a, sha(b): b}
    first = dict(key=sha(a), start=0, end=3, closed=None)
    second = dict(key=sha(b), start=1, end=5, closed=True)
    layout = dict(
        ba1=[dict(native=first, short=second, pause=second)],
        vd54=[dict(native=None, short=None, pause=dict(second, closed=False))],
    )
    overlap = {"ba1": {"model": {"count": 1}}, "vd54": {"model": {"count": 0}}}
    for k, v in (("LAYOUT", layout), ("ORDER", list(pcm)), ("OVERLAP", overlap)):
        monkeypatch.setattr(w, k, sha(encode(v)))
    monkeypatch.setattr(w, "N", len(pcm))
    return pcm, layout, overlap


@pytest.mark.parametrize(
    "issue",
    ["order", "one", "extra", "key", "view", "counter", "type", "write", "bytes"],
)
def test_catalog_rejects_unaligned_schedule(inventory, issue):
    pcm, layout, overlap = inventory
    assert w._catalog(*inventory) == list(pcm)
    k = next(iter(pcm))
    if issue == "order":
        pcm[k] = pcm.pop(k)
    elif issue == "one":
        del pcm[k]
    elif issue == "extra":
        pcm[sha(_signal(6))] = _signal(6)
    elif issue == "key":
        layout["ba1"][0]["native"]["key"] = "c" * 64
    elif issue == "view":
        layout["vd54"][0]["pause"]["closed"] = 0
    elif issue == "counter":
        overlap["ba1"]["model"]["count"] = 0
    elif issue == "type":
        overlap["ba1"]["model"]["count"] = True
    elif issue == "write":
        pcm[k] = pcm[k].copy()
    else:
        pcm[k] = _signal(2)
    with pytest.raises(Invalid):
        w._catalog(*inventory)


@pytest.fixture
def receipt(tmp_path, monkeypatch, inventory):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(w.cache, "SHAPE", (2, 2))
    monkeypatch.setattr(w.cache, "SIZE", 8)
    m = np.zeros((2, 2), dtype="<f2").tobytes()
    status = [3200, 65, 72]
    meta = dict(schema="wla6-encoder-v1", synthetic_only=True, order=w.ORDER)
    telemetry = dict(
        load=dict(before=[5120, 60, 0], ready=status, load_ms=2),
        samples=[[0, status], [2, status]],
        pins=[sha(m), sha(m)],
        latency_ns=[7, 16],
        resources=dict(wall_ns=24, cpu_ns=20, peak_rss_kib=1),
    )
    return root, meta, m, telemetry


def _install(root, meta, features, raw):
    header = encode(meta)
    w.publish(root / w.cache.HEADER, header)
    for i, x in enumerate(features):
        w.publish(root / w.cache._key(i), x)
    return sha(header) if raw else "a" * 64


def test_distinct_pcm_may_share_features_but_must_both_be_checked(receipt):
    root, meta, m, telemetry = receipt
    seal = _install(root, meta | telemetry, [m, m], True)
    assert w._inspect(root, seal, meta) == telemetry["pins"]
    (root / w.cache._key(1)).write_bytes(b"b" * 8)
    with pytest.raises(Invalid):
        w._inspect(root, seal, meta)


@pytest.mark.parametrize(
    "fault",
    [
        "extra",
        "brief",
        "long",
        "cold",
        "hot",
        "busy",
        "clock",
        "wall",
        "index",
        "pins",
        "pin",
        "type",
        "nan",
        "renamed",
        "seal",
        "canonical",
        "mode",
        "link",
    ],
)
def test_reject_even_after_resigning_invalid_data(receipt, fault):
    root, meta, m, t = receipt
    data = deepcopy(meta | t)
    rows = [m, m]
    if fault == "extra":
        data["test"] = True
    elif fault == "brief":
        rows = rows[:-1]
    elif fault == "long":
        rows.append(m)
    elif fault == "cold":
        data["load"]["before"][0] = 4000
    elif fault == "hot":
        data["samples"][-1][1][1] = 79
    elif fault == "busy":
        data["load"]["before"][2] = 31
    elif fault == "clock":
        data["latency_ns"][0] = True
    elif fault == "wall":
        data["resources"]["wall_ns"] = 22
    elif fault == "index":
        data["samples"][0][0] = False
    elif fault == "pins":
        data["pins"].pop()
    elif fault == "pin":
        data["pins"][1] = "X" * 64
    elif fault == "type":
        data["synthetic_only"] = 1
    elif fault == "nan":
        rows[-1] = np.full((2, 2), np.nan, dtype="<f2").tobytes()
        data["pins"][-1] = sha(rows[-1])
    seal = _install(root, data, rows, fault != "seal")
    path = root / w.cache._key(1)
    if fault == "renamed":
        path.rename(root / "unclaimed.bin")
    elif fault == "canonical":
        body = encode(data) + b" "
        (root / w.cache.HEADER).write_bytes(body)
        seal = sha(body)
    elif fault == "mode":
        path.chmod(0o644)
    elif fault == "link":
        path.unlink()
        path.symlink_to(root / w.cache._key(0))
    with pytest.raises(Invalid):
        w._inspect(root, seal, meta)


def test_replacement_after_verification_detected(receipt, monkeypatch):
    root, meta, m, t = receipt
    seal = _install(root, meta | t, [m, m], True)
    fetch = w.cache.fetch

    def change(folder, pins, index):
        hidden = fetch(folder, pins, index)
        if index == 1:
            path = folder / w.cache._key(0)
            w.publish(folder / "swap.bin", m)
            (folder / "swap.bin").replace(path)
        return hidden

    monkeypatch.setattr(w.cache, "fetch", change)
    with pytest.raises(Invalid, match="wla6_changed"):
        w._inspect(root, seal, meta)


def test_no_gpu_request_if_space_is_not_reserved(receipt, monkeypatch):
    root = receipt[0]
    free = (60 << 30) + w.N * w.cache.SIZE
    monkeypatch.setattr(w.shutil, "disk_usage", lambda r: SimpleNamespace(free=free))
    monkeypatch.setattr(w.gpu, "_model", Mock(side_effect=AssertionError))
    with pytest.raises(Invalid, match="wla6_capacity"):
        w.run(root)
    w.gpu._model.assert_not_called()
    assert not list(root.iterdir())


@pytest.mark.parametrize("fault", ["matrix", "changed", "none"])
def test_encoder_commit_requires_exact_replay(receipt, inventory, monkeypatch, fault):
    root, meta, m, t = receipt
    keys = list(inventory[0])
    values = list(inventory[0].values())
    changes = keys[::-1] if fault == "changed" else keys
    monkeypatch.setattr(
        w, "_restore", Mock(side_effect=[(values, keys, meta), (values, changes, meta)])
    )
    monkeypatch.setattr(
        w.shutil, "disk_usage", lambda r: SimpleNamespace(free=80 << 30)
    )
    monkeypatch.setattr(w.gpu.si, "weights", lambda r: {})
    monkeypatch.setattr(w.gpu, "_environment", lambda: None)
    fake = SimpleNamespace(
        model=SimpleNamespace(n_mels=128),
        feature_extractor=SimpleNamespace(hop_length=160),
    )
    monkeypatch.setattr(w.gpu, "_model", lambda r: (fake, t["load"]))

    def build(path, signals, model):
        assert [sha(x) for x in signals] == keys and model is fake
        for i in range(2):
            w.publish(path / w.cache._key(i), m)
            if fault == "matrix":
                raise Invalid("simulated")
        return {k: t[k] for k in ("pins", "samples", "latency_ns")}

    monkeypatch.setattr(w.cache, "_rows", build)
    if fault == "none":
        seal = w.run(root)
        assert w._inspect(root / w.ASSETS, seal, meta) == t["pins"]
        with pytest.raises(Invalid):
            w.run(root)
    else:
        with pytest.raises(Invalid):
            w.run(root)
        assert not list(root.iterdir())


@pytest.mark.parametrize(
    "args",
    [
        ["verify"],
        ["verify", "--seal", "bad"],
        ["encode", "--seal", "c" * 64],
        ["inventory", "--seal", "b" * 64],
    ],
)
def test_bad_cli_is_quiet_without_storage(tmp_path, capsys, args):
    assert w.main([str(tmp_path), *args]) == 1
    assert capsys.readouterr() == ("", "")
    assert not list(tmp_path.iterdir())
