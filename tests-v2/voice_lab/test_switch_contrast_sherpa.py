"""WK356-W. Fabricated PCM, Sherpa files and recognizer in a temporary root."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import sherpa_diagnostics as diagnostics
import switch_contrast_sherpa as reader
import test_voice_design_readers as doubles

root = doubles.root
sherpa = doubles.sherpa
SENTINEL = "synthetic-canary"


def _inventory(monkeypatch):
    # Use overlapping views of one invented signal with a unique digest per cut.
    n = reader.inputs.gr.COUNT
    frames, extra = divmod(reader.inputs.FRAMES, n)
    units = np.arange((frames + 1) * 1280 + n, dtype="<i2")
    signal = units.astype("<f4") / np.float32(32768)
    signal.flags.writeable = False
    cuts = [signal[i : i + (frames + (i < extra)) * 1280] for i in range(n)]
    pcm = {sha(x): x for x in cuts}
    assert len(pcm) == n
    rows = [[k, x.size] for k, x in pcm.items()]
    monkeypatch.setattr(reader, "_ROWS", sha(encode(rows)))
    return pcm


@pytest.fixture
def lab(root, sherpa, monkeypatch):
    root.chmod(0o700)
    # Real VD54-H context and SM1 checks against tiny stand-ins.
    for name in ("cohere", "nano"):
        monkeypatch.setitem(
            reader.CONTEXT, name, sha(encode(reader.vd._runtime(root, name)))
        )
    return SimpleNamespace(
        root=root, factory=sherpa.OfflineRecognizer.from_cohere_transcribe
    )


class _Stream:
    def accept_waveform(self, rate, samples):
        assert rate == 16000 and not samples.flags.writeable
        self.key = sha(samples)


class _Reader:
    def __init__(self, count, diagnostic):
        self.count = count
        self.calls = []
        self.diagnostic = diagnostic

    def create_stream(self):
        return _Stream()

    def decode_stream(self, stream):
        i = len(self.calls)
        self.calls.append(stream.key)
        slot = i if i < self.count else 2 * self.count - 1 - i
        if i == self.count:
            os.write(2, self.diagnostic + b"\n")
            text = ""
        else:
            text = "  " if slot == 0 else f"{SENTINEL}-{slot}"
        stream.result = SimpleNamespace(text=text)


def _forbidden(*args, **kwargs):
    pytest.fail("unexpected model access")


@pytest.mark.parametrize("name", ("cohere", "nano"))
def test_both_physical_orders_are_rebuilt_without_loading_or_selecting(
    lab, monkeypatch, name
):
    pcm = _inventory(monkeypatch)
    assert len(pcm) == 521 and sum(x.size for x in pcm.values()) == 22158 * 1280
    engine = _Reader(521, diagnostics._FALLBACK)
    lab.factory.return_value = engine
    payload = reader.acquire(lab.root, name, pcm)
    assert engine.calls == list(pcm) + list(reversed(pcm))
    lab.factory.assert_called_once()
    options = lab.factory.call_args.kwargs
    assert options["provider"] == "cpu" and options["language"] == "es"
    assert options["num_threads"] == 2
    assert options["decoding_method"] == "greedy_search"
    assert payload["name"] == name and payload["rows_sha256"] == reader._ROWS
    assert payload["run_sha256"] == sha(encode(payload["run"]))
    before = encode(payload)
    restored = json.loads(before)
    assert payload == restored
    monkeypatch.setattr(reader.vd, "_infer", _forbidden)
    lab.factory.side_effect = _forbidden
    texts, metrics = reader.verify(lab.root, name, pcm, restored)
    expected = ["  "] + [f"{SENTINEL}-{i}" for i in range(1, 521)]
    assert texts == {"forward": expected, "reverse": expected[:-1] + [""]}
    assert metrics["differences"] == dict(text=1, tokens=0, status=1)
    assert metrics["divergent"] == 1
    assert metrics["diagnostics"] == dict(errors=0, non_eos_fallbacks=1)
    assert SENTINEL not in str(metrics) and str(lab.root) not in str(metrics)
    assert metrics["load_ns"] > 0 and metrics["rss_kib"] > 0
    for i, order in enumerate(("forward", "reverse")):
        report = metrics[order]
        rows = payload["run"]["passes"][i]
        assert type(report["states"]) is dict
        assert report["states"] == dict(ok=520 - i, empty=1 + i)
        wall = sorted(row["wall_ns"] for row in rows)
        assert report["wall_ns"] == sum(wall)
        assert report["cpu_ns"] == sum(row["cpu_ns"] for row in rows)
        assert report["latency_ns"] == {
            "50": wall[260],
            "95": wall[494],
            "99": wall[515],
        }
    metrics["diagnostics"]["errors"] += 1
    assert encode(restored) == before


@pytest.fixture
def small(lab, monkeypatch):
    monkeypatch.setattr(reader.inputs.gr, "COUNT", 3)
    monkeypatch.setattr(reader.inputs, "FRAMES", 6)
    lab.pcm = _inventory(monkeypatch)
    lab.factory.side_effect = _forbidden
    return lab


def test_native_error_invalidates_run_even_with_an_empty_read(small):
    engine = _Reader(3, b"Caught exception: " + SENTINEL.encode())
    small.factory.side_effect = None
    small.factory.return_value = engine
    with pytest.raises(Invalid, match="^wk356w_acquire$") as exc:
        reader.acquire(small.root, "nano", small.pcm)
    assert exc.value.__context__ is None
    assert engine.calls == list(small.pcm) + list(reversed(small.pcm))


def _run(pcm):
    def row(key):
        return dict(
            key=key,
            samples=pcm[key].size,
            wall_ns=5,
            cpu_ns=0,
            read=dict(status="ok", text=SENTINEL, tokens=None),
        )

    return dict(
        load_ns=2,
        rss_kib=3,
        passes=[[row(k) for k in order] for order in (pcm, reversed(pcm))],
        diagnostics=dict(errors=0, non_eos_fallbacks=0),
    )


@pytest.fixture
def saved(small, monkeypatch):
    monkeypatch.setattr(reader.vd, "_infer", lambda root, name, pcm: _run(pcm))
    small.payload = reader.acquire(small.root, "cohere", small.pcm)
    monkeypatch.setattr(reader.vd, "_infer", _forbidden)
    return small


@pytest.mark.parametrize(
    "fault",
    [
        "schema",
        "name",
        "rows_sha256",
        "run_sha256",
        "extra",
        "missing",
        "backend",
        "wrapper",
        "other_reader",
        "changed_text",
        "unsupported_reader",
        "gpu",
        "weights",
    ],
)
def test_unbound_readers_cannot_be_combined(saved, fault, monkeypatch):
    data, name = saved.payload, "cohere"
    if fault in ("schema", "name", "rows_sha256", "run_sha256"):
        data[fault] = "nano"
    elif fault == "extra":
        data["extra"] = SENTINEL
    elif fault == "missing":
        del data["run"]
    elif fault == "backend":
        data["context"]["offline"] = 1
    elif fault == "wrapper":
        (saved.root / "sherpa_onnx/offline_recognizer.py").write_bytes(b"changed")
    elif fault == "other_reader":
        name = "nano"
    elif fault == "changed_text":
        data["run"]["passes"][0][0]["read"]["text"] += "!"
    elif fault == "unsupported_reader":
        name = "turbo"
    elif fault == "gpu":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    elif fault == "weights":
        (saved.root / "assets/asr37/cohere/tokens.txt").write_bytes(b"different")
    with pytest.raises(Invalid):
        reader.verify(saved.root, name, saved.pcm, data)


@pytest.mark.parametrize(
    "fault",
    [
        "missing_diagnostics",
        "null_diagnostics",
        "boolean_fallback",
        "errors",
        "boolean",
        "no_fallbacks",
        "negative",
        "diagnostic_extra",
        "reverse_order",
        "length",
        "pass",
        "key",
        "samples",
        "cpu",
        "wall",
        "load_ns",
        "rss_kib",
        "truncated",
        "tokens",
        "empty",
        "surrogate",
        "read_extra",
        "run_extra",
    ],
)
def test_bad_observations_rejected_even_if_rehashed(saved, fault):
    payload = saved.payload
    run = payload["run"]
    second = run["passes"][1]
    row = second[-1]
    diag = run["diagnostics"]
    if fault == "missing_diagnostics":
        del run["diagnostics"]
    elif fault == "null_diagnostics":
        run["diagnostics"] = None
    elif fault == "boolean_fallback":
        diag["non_eos_fallbacks"] = False
    elif fault == "errors":
        diag["errors"] = 1
    elif fault == "boolean":
        diag["errors"] = False
    elif fault == "no_fallbacks":
        del diag["non_eos_fallbacks"]
    elif fault == "negative":
        diag["non_eos_fallbacks"] = -1
    elif fault == "diagnostic_extra":
        diag["unexpected"] = SENTINEL
    elif fault == "reverse_order":
        second.reverse()
    elif fault == "length":
        second.pop()
    elif fault == "pass":
        run["passes"].pop()
    elif fault == "key":
        row["key"] = second[0]["key"]
    elif fault == "samples":
        row["samples"] -= 1
    elif fault == "cpu":
        row["cpu_ns"] = False
    elif fault == "wall":
        row["wall_ns"] = 0
    elif fault in ("load_ns", "rss_kib"):
        run[fault] = True
    elif fault in ("truncated", "empty"):
        row["read"]["status"] = fault
    elif fault == "tokens":
        row["read"]["tokens"] = 1
    elif fault == "surrogate":
        row["read"]["text"] = "\ud800"
    elif fault == "read_extra":
        row["read"]["unexpected"] = SENTINEL
    elif fault == "run_extra":
        run["unexpected"] = SENTINEL
    payload["run_sha256"] = sha(encode(run))
    with pytest.raises(Invalid) as exc:
        reader.verify(saved.root, "cohere", saved.pcm, payload)
    assert SENTINEL not in str(exc.value)


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "missing",
        "hash",
        "shape",
        "metadata",
        "writeable",
        "wrong_type",
        "non_s16",
        "negative_zero",
        "code",
    ],
)
def test_inputs_are_checked_before_decoding(small, monkeypatch, fault):
    monkeypatch.setattr(reader.vd, "_infer", _forbidden)
    pcm = small.pcm
    key = next(reversed(pcm))
    x = pcm.pop(key)
    if fault == "order":
        pcm = dict(reversed({**pcm, key: x}.items()))
    elif fault == "hash":
        pcm["0" * 64] = x
    elif fault == "shape":
        pcm[key] = x.reshape(2, -1)
    elif fault == "metadata":
        pcm[key] = x.view(np.dtype("<f4", metadata={"fixture": 1}))
    elif fault == "writeable":
        pcm[key] = x.copy()
    elif fault == "wrong_type":
        pcm[key] = x.tobytes()
    elif fault in ("negative_zero", "non_s16"):
        y = x.copy()
        y[0] = -0.0 if fault == "negative_zero" else 0.5 / 32768
        y.flags.writeable = False
        pcm[sha(y)] = y
        monkeypatch.setattr(
            reader, "_ROWS", sha(encode([[k, v.size] for k, v in pcm.items()]))
        )
    elif fault == "code":
        pcm[key] = x
        monkeypatch.setitem(reader.CONTEXT, "cohere", "0" * 64)
    with pytest.raises(Invalid):
        reader.acquire(small.root, "cohere", pcm)


@pytest.mark.parametrize("fault", ["weights", "pcm", "diagnostics"])
def test_no_receipt_after_drift_or_reader_failure(small, monkeypatch, fault):
    def decode(root, name, pcm):
        run = _run(pcm)
        if fault == "weights":
            (root / "assets/asr37" / name / "tokens.txt").write_bytes(b"changed")
        elif fault == "pcm":
            pcm[next(iter(pcm))] = next(iter(pcm.values())).copy()
        else:
            run["diagnostics"] = None
        return run

    monkeypatch.setattr(reader.vd, "_infer", decode)
    with pytest.raises(Invalid):
        reader.acquire(small.root, "nano", small.pcm)
