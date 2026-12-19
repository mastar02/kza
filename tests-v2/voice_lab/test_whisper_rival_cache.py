"""Tiny synthetic WLA5 runs with the real catalog, inference adapter and installer."""

from itertools import count
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import whisper_rival_cache as cache


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    f = cache.gr.cpu.STEP
    lengths = [2 * f, f, 3 * f]
    signal = np.linspace(-0.5, 0.5, sum(lengths), dtype="<f4")
    case = dict(id="wave", samples=len(signal), sha256=sha(signal))
    runs, slots, pcm, rows = {}, {}, [], []
    # The frozen slot order differs from chronological order within this wave.
    for i, (arm, a, n) in enumerate(
        zip(cache.gr.reads.ARMS, [f, 0, 3 * f], lengths, strict=True)
    ):
        runs[arm] = {"wave": dict(case, clips=[dict(start=a, end=a + n)])}
        slots[arm] = {"wave": i}
        pcm.append(signal[a : a + n].copy())
        rows.append(["wave", a, a + n, sha(pcm[-1])])
    bank = cache.gr.Bank(
        ({"wave": case}, runs, {}), pcm, list(map(sha, pcm)), slots, []
    )
    monkeypatch.setattr(cache.gr, "COUNT", len(pcm))
    monkeypatch.setattr(cache.gr.inputs, "CASES", 1)
    monkeypatch.setattr(cache, "SAMPLES", len(signal))
    monkeypatch.setattr(cache.gr, "INTERVALS", sha(encode(rows)))
    monkeypatch.setattr(cache.gr, "inventory", lambda _: bank)
    monkeypatch.setattr(cache, "_source", lambda: {"fixture": True})
    cache.publish(root / cache.CATALOG, encode(rows))
    model = root / "assets" / "char"
    model.mkdir(parents=True)
    assets = {"model_int8.onnx": b"fixture", "vocab.json": encode(cache.paths.VOCAB)}
    for key, raw in assets.items():
        cache.publish(model / key, raw)
    monkeypatch.setitem(cache.ctc.PINS, "char", {k: sha(v) for k, v in assets.items()})
    sessions = []

    def engine(kind, files, threads, meta):
        assert kind == "char" and threads == 2
        assert files == {k: model / k for k in assets}
        meta["runtime"] = dict(
            numpy=np.__version__,
            onnxruntime="fake",
            arch="fixture",
            threads=threads,
            provider="CPUExecutionProvider",
            python="test",
        )
        calls = []
        sessions.append(calls)

        def run(names, feed):
            assert names == ["logits"] and list(feed) == ["input_values"]
            x = feed["input_values"]
            n = x.shape[1]
            assert x.shape == (1, n) and x.dtype == np.float32
            assert abs(x.mean()) < 1e-5 and abs(x.std() - 1) < 1e-3
            calls.append(n)
            return (np.full((1, cache.ctc.steps(n), 41), n, dtype="<f4"),)

        return SimpleNamespace(session=SimpleNamespace(run=run))

    monkeypatch.setattr(cache.ctc, "Engine", engine)
    return SimpleNamespace(
        root=root, bank=bank, calls=sessions, lengths=lengths, model=model
    )


def test_two_sessions_one_blob_and_no_model_at_verification(lab, monkeypatch):
    tick = count(0, 100)
    monkeypatch.setattr(cache, "_clock", lambda: (next(tick), next(tick)))
    root = lab.root
    pin = cache.collect(root)
    assert lab.calls == [lab.lengths, lab.lengths[::-1]]
    folder = root / cache.FOLDER
    assert {p.name for p in folder.iterdir()} == {cache.INDEX, cache.DATA}
    assert pin == sha((folder / cache.INDEX).read_bytes())
    lab.model.rename(root / "not-loaded")
    monkeypatch.setattr(cache.ctc, "Engine", None)
    monkeypatch.setattr(cache.gr, "inventory", None)
    keys, logits, metrics = cache.verified(root, pin)
    assert keys == lab.bank.keys and metrics["keys_sha256"] == sha(encode(keys))
    assert metrics["samples"] == sum(lab.lengths)
    assert metrics["frames"] == sum(map(cache.ctc.steps, lab.lengths))
    assert metrics["runtime"]["threads"] == 2
    for order in cache.ORDERS:
        cost = metrics[order]
        assert cost["peak_rss_kib"] > 0
        assert (
            cost["infer_wall"]
            == cost["infer_cpu"]
            == dict(n=3, total_ns=600, p50_ns=200, p95_ns=200, p99_ns=200, max_ns=200)
        )
    for n, y in zip(lab.lengths, logits, strict=True):
        assert y.shape == (cache.ctc.steps(n), 41) and y.dtype == np.dtype("<f4")
        assert np.all(y == n) and not y.flags.writeable
    blob = b"".join(y.tobytes() for y in logits)
    assert blob == (folder / cache.DATA).read_bytes()
    assert metrics["logits_sha256"] == sha(blob)
    with pytest.raises(Invalid):
        cache.collect(root)
    assert sha((folder / cache.INDEX).read_bytes()) == pin


@pytest.mark.parametrize(
    "defect", ["signed_zero", "nan", "shape", "dtype", "changed_pcm", "asset"]
)
def test_reject_a_bad_pass_without_publication(lab, monkeypatch, defect):
    infer = cache.paths.infer

    def altered(engine, signal):
        y = infer(engine, signal)
        y[0, 0] = 0
        if len(lab.calls) == 2:
            if defect == "signed_zero":
                y[0, 0] = -0.0
            elif defect == "nan":
                y[0, 0] = np.nan
            elif defect == "shape":
                return y.T
            elif defect == "dtype":
                return y.astype(np.float64)
            elif defect == "changed_pcm":
                signal.flags.writeable = True
                signal[0] += 0.1
            elif defect == "asset":
                (lab.model / "model_int8.onnx").write_bytes(b"drift")
        return y

    monkeypatch.setattr(cache.paths, "infer", altered)
    with pytest.raises(
        Invalid, match="wla5_parity" if defect == "signed_zero" else "wla5_"
    ):
        cache.collect(lab.root)
    assert not (lab.root / cache.FOLDER).exists()
    assert not list(lab.root.glob(".ac7-*"))


@pytest.mark.parametrize(
    "defect", ["catalog", "slot", "model", "vocabulary", "empty_directory"]
)
def test_reject_foreign_or_existing_input_before_startup(lab, defect):
    if defect == "catalog":
        (lab.root / cache.CATALOG).write_bytes(b"[]")
    elif defect == "slot":
        lab.bank.keys.reverse()
    elif defect == "model":
        (lab.model / "model_int8.onnx").write_bytes(b"other")
    elif defect == "vocabulary":
        raw = encode(dict(cache.paths.VOCAB, a=1))
        (lab.model / "vocab.json").write_bytes(raw)
        cache.ctc.PINS["char"]["vocab.json"] = sha(raw)
    else:
        (lab.root / cache.FOLDER).mkdir()
    with pytest.raises(Invalid):
        cache.collect(lab.root)
    assert not lab.calls


@pytest.mark.parametrize(
    "defect",
    [
        "bad_pin",
        "missing",
        "extra",
        "permission",
        "hardlink",
        "symlink",
        "blob",
        "truncated",
        "nonfinite",
        "null_digest",
        "shape",
        "schema",
        "order",
        "key",
        "matrix",
        "incomplete",
        "slot_type",
        "resource",
        "bad_time",
        "provider",
        "version",
        "canonical",
        "catalog",
    ],
)
def test_even_resealed_corruption_is_rejected(lab, defect):
    root = lab.root
    pin = cache.collect(root)
    folder = root / cache.FOLDER
    doc, data = folder / cache.INDEX, folder / cache.DATA
    record = json.loads(doc.read_bytes())
    reverse = record["reverse"]
    if defect == "bad_pin":
        pin = "0" * 64
    elif defect == "missing":
        data.unlink()
    elif defect == "extra":
        (folder / "another").touch()
    elif defect == "permission":
        data.chmod(0o640)
    elif defect == "hardlink":
        (root / "another").hardlink_to(data)
    elif defect == "symlink":
        data.symlink_to(data.rename(root / "another"))
    elif defect == "blob":
        data.write_bytes(data.read_bytes()[::-1])
    elif defect == "catalog":
        (root / cache.CATALOG).write_bytes(b"[]")
    else:
        if defect == "truncated":
            data.write_bytes(data.read_bytes()[:-4])
            record["logits_sha256"] = sha(data.read_bytes())
        elif defect == "nonfinite":
            data.write_bytes(
                np.array([np.inf], "<f4").tobytes() + data.read_bytes()[4:]
            )
            record["logits_sha256"] = sha(data.read_bytes())
            n = cache.ctc.steps(lab.lengths[0]) * 41 * 4
            digest = sha(data.read_bytes()[:n])
            record["forward"]["calls"][0][2] = digest
            reverse["calls"][-1][2] = digest
        elif defect == "null_digest":
            record["logits_sha256"] = None
        elif defect == "shape":
            record["identity"]["shapes"][0].reverse()
        elif defect == "schema":
            record["identity"]["synthetic_only"] = 1
        elif defect == "order":
            reverse["calls"].reverse()
        elif defect == "key":
            reverse["calls"][0][1] = lab.bank.keys[0]
        elif defect == "matrix":
            reverse["calls"][0][2] = reverse["calls"][1][2]
        elif defect == "incomplete":
            reverse["calls"].pop()
        elif defect == "slot_type":
            reverse["calls"][-1][0] = False
        elif defect == "resource":
            reverse["resources"]["wall_ns"] = 1
        elif defect == "bad_time":
            reverse["calls"][0][-1] = True
        elif defect == "provider":
            for order in cache.ORDERS:
                record[order]["runtime"]["provider"] = "other"
        elif defect == "version":
            reverse["runtime"]["onnxruntime"] = "different"
        raw = encode(record) + (b" " if defect == "canonical" else b"")
        doc.write_bytes(raw)
        pin = sha(raw)
    with pytest.raises(Invalid):
        cache.verified(root, pin)


def test_concurrent_replacement_with_identical_bytes_fails(lab, monkeypatch):
    pin = cache.collect(lab.root)
    path = lab.root / cache.FOLDER / cache.DATA
    original = cache.stage.locked

    def exchange(p, seal):
        body = original(p, seal)
        if p == path:
            new = p.with_suffix(".new")
            cache.publish(new, body)
            new.replace(p)
        return body

    monkeypatch.setattr(cache.stage, "locked", exchange)
    with pytest.raises(Invalid, match="wla5_changed"):
        cache.verified(lab.root, pin)
