"""WT453-Q. Fabricated S16 grids, tiny VD54 fixtures and no native models."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import sherpa_diagnostics
import test_switch_contrast_sherpa as doubles
import verifier_pass as vp

root, sherpa = doubles.root, doubles.sherpa


def _pcm(n=3):
    source = np.arange(87 * 1280 + n, dtype="<i2").astype("<f4") / np.float32(32768)
    source.flags.writeable = False
    signals = [source[i : i + (1, 2, 87)[i % 3] * 1280] for i in range(n)]
    pcm = {sha(x): x for x in signals}
    assert len(pcm) == n
    return pcm


@pytest.fixture
def data(root, sherpa, monkeypatch):
    root.chmod(0o700)
    for name in ("cohere", "nano"):
        context = vp.vd._runtime(root, name)
        monkeypatch.setitem(vp.CONTEXT, name, sha(encode(context)))
    return SimpleNamespace(
        root=root,
        pcm=_pcm(),
        factory=sherpa.OfflineRecognizer.from_cohere_transcribe,
    )


@pytest.mark.parametrize("name,count", [("nano", 1), ("cohere", 222)])
def test_cpu_orders_are_restored_with_their_own_text_and_latency(
    data, name, count, monkeypatch
):
    pcm = _pcm(count)
    engine = doubles._Reader(count, sherpa_diagnostics._FALLBACK)
    data.factory.return_value = engine
    payload = vp.acquire(data.root, name, pcm)
    data.factory.assert_called_once()
    options = data.factory.call_args.kwargs
    assert options["provider"] == "cpu" and options["language"] == "es"
    assert options["num_threads"] == 2 and options["decoding_method"] == "greedy_search"
    assert engine.calls == [*pcm, *reversed(pcm)]
    assert payload["rows_sha256"] == sha(encode([[k, x.size] for k, x in pcm.items()]))
    assert payload["run_sha256"] == sha(encode(payload["run"]))
    raw = encode(payload)
    saved = json.loads(raw)
    assert saved == payload
    data.factory.side_effect = doubles._forbidden
    monkeypatch.setattr(vp.vd, "_infer", doubles._forbidden)
    orders, metrics = vp.verify(data.root, name, pcm, saved)
    assert list(orders) == ["forward", "reverse"]
    for order, rows in zip(orders, saved["run"]["passes"], strict=True):
        assert list(orders[order]) == list(pcm)
        for row in rows:
            item = orders[order][row["key"]]
            assert item == dict(
                text=row["read"]["text"], latency_ms=row["wall_ns"] / 1_000_000
            )
            assert type(item["latency_ms"]) is float
        assert metrics[order]["cpu_ns"] == sum(row["cpu_ns"] for row in rows)
        assert metrics[order]["wall_ns"] == sum(row["wall_ns"] for row in rows)
    assert orders["forward"][next(iter(pcm))]["text"] == "  "
    assert orders["reverse"][next(reversed(pcm))]["text"] == ""
    assert metrics["differences"] == dict(text=1, status=int(count > 1), tokens=0)
    assert metrics["diagnostics"] == dict(errors=0, non_eos_fallbacks=1)
    assert metrics["divergent"] == 1 and metrics["load_ns"] > 0
    assert metrics["rss_kib"] > 0 and doubles.SENTINEL not in str(metrics)
    assert all(k not in str(metrics) for k in pcm)
    metrics["diagnostics"]["errors"] = 1
    orders["forward"].clear()
    assert encode(saved) == raw


@pytest.fixture
def saved(data, monkeypatch):
    def infer(root, name, pcm):
        run = doubles._run(pcm)
        for i, rows in enumerate(run["passes"]):
            for j, row in enumerate(rows):
                row["read"]["text"] = name
                row["cpu_ns"] = 100 * i + j
                row["wall_ns"] = 1_800_000_000 + j - 1 - 10 * i
        return run

    monkeypatch.setattr(vp.vd, "_infer", infer)
    data.payload = vp.acquire(data.root, "cohere", data.pcm)
    data.other = vp.acquire(data.root, "nano", data.pcm)
    monkeypatch.setattr(vp.vd, "_infer", doubles._forbidden)
    data.factory.side_effect = doubles._forbidden
    return data


def test_deadline_is_exclusive_at_one_nanosecond_and_never_discards_a_read(saved):
    orders, stats = vp.verify(saved.root, "cohere", saved.pcm, saved.payload)
    assert [x["latency_ms"] for x in orders["forward"].values()] == [
        1799.999999,
        1800.0,
        1800.000001,
    ]
    assert [x["latency_ms"] for x in orders["reverse"].values()] == [
        1799.999991,
        1799.999990,
        1799.999989,
    ]
    assert stats["forward"]["late"] == 2 and stats["reverse"]["late"] == 0
    assert stats["forward"]["max_ns"] == 1_800_000_001
    assert stats["forward"]["latency_ns"] == {
        "50": 1_800_000_000,
        "95": 1_800_000_001,
        "99": 1_800_000_001,
    }
    assert stats["forward"]["cpu_ns"] == 3 and stats["reverse"]["cpu_ns"] == 303
    assert stats["divergent"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        "empty",
        "many",
        "digest",
        "shape",
        "short",
        "half",
        "large",
        "writeable",
        "stride",
        "dtype",
        "metadata",
        "endian",
        "nan",
        "inf",
        "high",
        "low",
        "half_s16",
        "negative_zero",
    ],
)
def test_ineligible_last_signal_never_reaches_inference(data, bad, monkeypatch):
    monkeypatch.setattr(vp.vd, "_infer", doubles._forbidden)
    pcm = data.pcm
    _, signal = pcm.popitem()
    x = signal.copy()
    if bad == "empty":
        pcm = {}
    elif bad == "many":
        pcm = _pcm(223)
    elif bad == "digest":
        pcm["0" * 64] = signal
    else:
        if bad == "shape":
            x = x.reshape(87, 1280)
        elif bad in ("short", "half", "large"):
            x = np.zeros({"short": 0, "half": 640, "large": 88 * 1280}[bad], "<f4")
        elif bad == "stride":
            x = np.repeat(x, 2)[::2]
        elif bad == "dtype":
            x = x.astype("<f8")
        elif bad == "metadata":
            x = x.view(np.dtype("<f4", metadata={"fixture": 1}))
        elif bad == "endian":
            x = x.astype(">f4")
        elif bad != "writeable":
            x[-1] = {
                "nan": np.nan,
                "inf": np.inf,
                "high": 1.0,
                "low": -1.01,
                "half_s16": 0.5 / 32768,
                "negative_zero": -0.0,
            }[bad]
        x.flags.writeable = bad == "writeable"
        pcm[sha(x.tobytes())] = x
    with pytest.raises(Invalid):
        vp.acquire(data.root, "nano", pcm)


@pytest.mark.parametrize(
    "bad",
    [
        "schema",
        "extra",
        "context",
        "rows_sha256",
        "run_sha256",
        "binding_sha256",
        "foreign",
        "mixed",
        "text",
        "order",
        "missing",
        "gpu",
        "private",
        "asset",
        "reader",
    ],
)
def test_inventory_reader_and_run_must_belong_together(saved, monkeypatch, bad):
    payload = saved.payload
    name = "cohere"
    pcm = saved.pcm
    if bad in ("schema", "extra", "rows_sha256", "run_sha256", "binding_sha256"):
        payload[bad] = "0" * 64
    elif bad == "context":
        payload["context"]["offline"] = 1
    elif bad == "foreign":
        name = "nano"
    elif bad == "mixed":
        for key in ("run", "run_sha256"):
            payload[key] = saved.other[key]
    elif bad == "text":
        payload["run"]["passes"][0][-1]["read"]["text"] += "!"
    elif bad == "order":
        pcm = dict(reversed(pcm.items()))
    elif bad == "missing":
        del payload["run"]
    elif bad == "gpu":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    elif bad == "private":
        saved.root.chmod(0o755)
    elif bad == "asset":
        (saved.root / "assets/asr37/cohere/tokens.txt").write_bytes(b"changed")
    elif bad == "reader":
        name = "rnnte"
    with pytest.raises(Invalid):
        vp.verify(saved.root, name, pcm, payload)


@pytest.mark.parametrize(
    "bad",
    [
        "errors",
        "fallbacks",
        "pass",
        "reverse",
        "duplicate",
        "length",
        "samples",
        "wall",
        "cpu",
        "states",
        "tokens",
        "bad_text",
        "extra",
        "not_native",
    ],
)
def test_invalid_reverse_or_diagnostics_fail_even_after_resealing(saved, bad):
    payload = saved.payload
    run = payload["run"]
    rows = run["passes"][1]
    row = rows[-1]
    if bad == "errors":
        run["diagnostics"]["errors"] = 1
    elif bad == "fallbacks":
        run["diagnostics"]["non_eos_fallbacks"] = True
    elif bad == "pass":
        run["passes"].pop()
    elif bad == "reverse":
        rows.reverse()
    elif bad == "duplicate":
        rows[-1] = rows[0]
    elif bad == "length":
        rows.pop()
    elif bad == "samples":
        row["samples"] -= 1
    elif bad == "wall":
        row["wall_ns"] = 0
    elif bad == "cpu":
        row["cpu_ns"] = False
    elif bad == "states":
        row["read"]["status"] = "empty"
    elif bad == "tokens":
        row["read"]["tokens"] = 1
    elif bad == "bad_text":
        row["read"]["text"] = "\0"
    elif bad == "extra":
        row["read"]["extra"] = False
    elif bad == "not_native":
        row["read"]["status"] = np.str_("ok")
    payload["run_sha256"] = sha(encode(run))
    del payload["binding_sha256"]
    payload["binding_sha256"] = sha(encode(payload))
    with pytest.raises(Invalid):
        vp.verify(saved.root, "cohere", saved.pcm, payload)


@pytest.mark.parametrize("bad", ["order", "assets", "exception"])
def test_postflight_and_failures_never_return_partial_results(data, bad, monkeypatch):
    def drift(root, name, pcm):
        if bad == "assets":
            (root / "assets/asr37/nano/tokens.txt").write_bytes(b"changed")
        elif bad == "order":
            key = next(iter(pcm))
            pcm[key] = pcm.pop(key)
        else:
            raise RuntimeError(doubles.SENTINEL)
        return doubles._run(pcm)

    monkeypatch.setattr(vp.vd, "_infer", drift)
    with pytest.raises(Invalid) as exc:
        vp.acquire(data.root, "nano", data.pcm)
    assert doubles.SENTINEL not in str(exc.value) and exc.value.__context__ is None


def test_swallowed_sherpa_diagnostic_is_not_an_empty_read(data):
    error = b"Caught exception: " + doubles.SENTINEL.encode()
    engine = doubles._Reader(len(data.pcm), error)
    data.factory.return_value = engine
    with pytest.raises(Invalid, match="^wt453q_acquire$") as exc:
        vp.acquire(data.root, "cohere", data.pcm)
    assert exc.value.__context__ is None
    assert engine.calls == [*data.pcm, *reversed(data.pcm)]
