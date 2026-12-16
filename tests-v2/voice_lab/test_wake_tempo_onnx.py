"""RW2-ONNX toy sources, clocks, model doubles and synthetic receipts only."""

import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from struct import pack, unpack
from types import SimpleNamespace

import numpy as np
import pytest

import wake_tempo_onnx as w
from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha

PRIMARY = SimpleNamespace(
    recipe=w.ws.RECIPE,
    primary_peak=0.5,
    primary_frame=1,
    probe_peak=0.75,
    probe_frame=2,
)
RATES = SimpleNamespace(peak_11=0.25, frame_11=3, peak_12=0.125, frame_12=4)


class Fake:
    warm = True

    def __init__(self):
        self.calls = []

    def evaluate(self, x, *, stop):
        assert not stop()
        self.calls.append((len(x), "base"))
        return PRIMARY

    def evaluate_with_rates(self, x, *, stop):
        assert not stop()
        self.calls.append((len(x), "three"))
        return PRIMARY, RATES


def _record(seal, clips):
    values = [(0.5, 1), (0.75, 2), (0.25, 3), (0.125, 4)]
    return dict(
        schema="nexa-rw2-onnx-native-v1",
        protocol=w.PROTOCOL,
        manifest=w.ep.EA3,
        seal=seal,
        ort=w.ep.ORT,
        models=w.PINS.copy(),
        rows=[
            dict(
                slot=i,
                n=len(pcm),
                pcm=pin,
                us=2000,
                scores=[[unpack("<I", pack("<f", v))[0], idx] for v, idx in values],
            )
            for i, (pcm, pin) in enumerate(clips)
        ],
    )


def _line(obj):
    return w.MARK + encode(obj).decode()


@pytest.fixture
def bank(monkeypatch):
    with tempfile.TemporaryDirectory(prefix="rw2-toy-") as directory:
        root = Path(directory).resolve()
        folder = root / "ea3-bank-a"
        folder.mkdir()
        raw = []
        for i, (key, _) in enumerate(w.plan()):
            samples = (np.arange(20000, dtype=np.int32) * 13 + i).astype("<i2")
            wav = to_wave(samples.tobytes())
            (folder / (key + ".wav")).write_bytes(wav)
            raw.append(
                encode(dict(id=key, sha256=sha(wav), samples=len(samples), onset=8000))
            )
        body = b"".join(raw)
        (folder / "manifest.jsonl").write_bytes(body)
        monkeypatch.setattr(w.ep, "EA3", sha(body))
        monkeypatch.setitem(w.ep.SPLITS, "ea3", len(raw))
        yield root


def test_prescribed_clips_and_cross_language_seal(bank, capsys):
    plan = list(w.plan())
    assert len(plan) == len(dict(plan)) == 64
    assert Counter(v for _, v in plan) == {0: 12, 1: 12, 2: 12, 3: 12, 4: 4, 5: 4, 6: 8}
    keys = [k.split("-") for k, _ in plan]
    assert set(Counter(k[1] for k in keys).values()) == {16}
    assert set(Counter(k[3] for k in keys).values()) == {8}
    for a, b in zip(keys[::2], keys[1::2], strict=True):
        assert int(a[2]) + 12 == int(b[2]) and a[1::2] == b[1::2]
    pin, clips = w.selection(bank)
    expected = [w.PROTOCOL, w.ep.EA3]
    for i, ((k, shape), (x, digest)) in enumerate(zip(plan, clips, strict=True)):
        start = (0, 1600, 12800, 5440, 8000, 8000, 0)[shape]
        n = (111360, 63999, 48017, 63999, 1279, 1281, 192000)[shape]
        div = 4 if shape == 3 else 1
        data = (bank / "ea3-bank-a" / (k + ".wav")).read_bytes()
        signal = np.frombuffer(data[44:], "<i2")[start : start + n].astype("<f4") / (
            32768 * div
        )
        assert len(x) == n and not x[len(signal) :].any()
        np.testing.assert_array_equal(x[: len(signal)], signal)
        assert digest == sha(x.astype("<f4").tobytes())
        expected.append(f"{i} {k} {start} {n} {div} {sha(data)} {digest}")
    assert sha(("\n".join(expected) + "\n").encode()) == pin
    assert w.main([str(bank), "--seal"]) == 0
    assert capsys.readouterr() == (pin + "\n", "")


def test_closed_full_report_and_alternating_costs(bank, monkeypatch):
    fake = Fake()
    lib = bank / "capi" / "libonnxruntime.so.1.24.3"
    lib.parent.mkdir()
    lib.write_bytes(b"toy native library")
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(__version__="1.24.3", __file__=str(bank / "module.py")),
    )
    monkeypatch.setitem(w.ORT, "1.24.3", sha(lib.read_bytes()))
    paths = {k: bank / k for k in w.PINS}
    for p in paths.values():
        p.write_bytes(p.name.encode())
    monkeypatch.setattr(w, "PINS", {k: sha(p.read_bytes()) for k, p in paths.items()})
    meta = dict(sha256=w.PINS, onnxruntime="1.24.3")
    monkeypatch.setattr(w.ws, "runtime", lambda _: (fake, paths, meta))
    monkeypatch.setattr(w, "_source", lambda: dict(git="a" * 40))
    seal, clips = w.selection(bank)
    lines = ["test runner", _line(_record(seal, clips))]
    report = w.run(bank, seal, lines)
    assert not report["production_authorized_by_report"]
    assert len(fake.calls) == 129
    assert [k for _, k in fake.calls[:9]] == [
        "base",
        "base",
        "three",
        "base",
        "three",
        "three",
        "base",
        "three",
        "base",
    ]
    assert report["base"]["completed"] == report["three"]["in_budget"] == 64
    assert report["three_12s"]["ms"]["n"] == 8 and report["cold"]["ms"]["n"] == 1
    for key in ("base_vs_native", "three_vs_native", "three_vs_base"):
        for metric in report[key].values():
            assert (
                metric["paired"] == 64
                and metric["frame_differences"] == metric["bit_differences"] == 0
            )
    assert "holdout-" not in json.dumps(report, allow_nan=False)
    lib.write_bytes(b"changed")
    with pytest.raises(Invalid, match="rw2_pins"):
        w.run(bank, seal, lines)


@pytest.mark.parametrize("fault", ["file", "link", "manifest", "seal"])
def test_changed_source_rejected_before_loading(bank, fault, monkeypatch):
    first = bank / "ea3-bank-a" / "holdout-80-000-0.wav"
    if fault == "seal":
        monkeypatch.setattr(w, "_source", lambda: dict(git="a" * 40))
        with pytest.raises(Invalid, match="rw2_seal"):
            w.run(bank, "a" * 64, [])
        return
    if fault == "file":
        first.write_bytes(b"changed")
    elif fault == "link":
        first.symlink_to(first.rename(bank / "elsewhere"))
    else:
        first.with_name("manifest.jsonl").write_bytes(b"changed")
    with pytest.raises(Invalid):
        w.selection(bank)


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "pcm",
        "models",
        "count",
        "sample",
        "extra",
        "bool",
        "nan",
        "time",
        "frame",
        "first",
        "repeat",
        "pin",
    ],
)
def test_native_mixing_and_non_finite_data(fault):
    clips = [(np.ones(1279, np.float32), "d" * 64)] * 64
    obj = _record("s", clips)
    row = obj["rows"][0]
    if fault == "order":
        obj["rows"].reverse()
    elif fault == "pcm":
        row["pcm"] = "b" * 64
    elif fault == "models":
        obj["models"]["nexa.onnx"] = "e" * 64
    elif fault == "count":
        obj["rows"].pop()
    elif fault == "sample":
        row["n"] = 1279.0
    elif fault == "extra":
        row["transcript"] = "canary"
    elif fault == "bool":
        row["slot"] = False
    elif fault == "nan":
        row["scores"][0][0] = 0x7FC00000
    elif fault == "time":
        row["us"] = -1
    elif fault == "frame":
        row["scores"][2][1] = 13  # 45 complete frames less 33 ignored
    elif fault == "first":
        row["scores"][0][1] = 0
    elif fault == "pin":
        obj["seal"] = "other"
    with pytest.raises(Invalid):
        w.native([_line(obj)] * (2 if fault == "repeat" else 1), "s", clips)


def test_rounding_crossings_one_frame_and_missing_heads():
    def score(x, i):
        return dict(probe=(w.ws.f32(x), i))

    down = float(np.nextafter(np.float32(0.4), np.float32(0)))
    stats = w._parity(
        [score(down, 1), score(0.9, 4), score(1, 8)],
        [score(0.4, 2), score(0.55, 3), {}],
        "probe",
    )
    assert stats["paired"] == 2 and stats["missing"] == 1
    assert stats["one_early"] == stats["one_late"] == stats["max_abs_frames"] == 1
    assert stats["bit_differences"] == 2 and stats["above_1e_minus_6"] == 1
    assert stats["at_40"]["gained"] == 1 and stats["at_55"]["both"] == 1
    assert stats["at_90"]["lost"] == 1


@pytest.mark.parametrize("recovers", [True, False])
def test_deadline_preserves_partial_base_without_inflating_completion(
    monkeypatch, recovers
):
    ticks = iter((0, 1, w.BUDGET, w.BUDGET + 300))
    monkeypatch.setattr(w, "time", SimpleNamespace(perf_counter_ns=lambda: next(ticks)))

    def call(x, stop=None):
        if stop is not None:
            assert not stop() and stop()
            return PRIMARY, None
        if recovers:
            return SimpleNamespace(**(vars(PRIMARY) | dict(primary_frame=2))), RATES
        return None, None

    x = np.zeros(1280, np.float32)
    trial = w._call(SimpleNamespace(evaluate_with_rates=call), (x, w._pin(x)), True)
    assert trial.scores["primary"] == (0.5, 1)
    stats = w._cost([trial], 4)
    assert stats["deadline_reached"] == stats["timed_base"] == stats["retries"] == 1
    assert stats["completed"] == stats["in_budget"] == 0
    assert stats["retry_drift"] == stats["recovered"] == int(recovers)
    assert stats["still_incomplete"] == int(not recovers)
