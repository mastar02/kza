"""HX858. Synthetic sealed manifests and an in-memory Silero double."""

from copy import deepcopy
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from fresh_bank import to_wave
from hybrid_run import encode, sha
import temporal_endpoint_masks as masks

SIZES = dict(tune=348, guard=576, holdout=280)
CUT = 1.0
LOW, HIGH = math.nextafter(CUT, 0), math.nextafter(CUT, 2)
PIN = sha(b"synthetic")
FLAGS = dict(
    synthetic_only=True,
    independent_validation=False,
    physical_actions_measured=False,
    production_authorized_by_report=False,
)


class _Vad:
    def __init__(self):
        self.starts = []

    def run(self, names, inputs):
        block = inputs["input"][0, -512:]
        if not inputs["state"].any():
            self.starts.append(int(block[0] * 32768))
        return np.array([[np.any(block == -1)]], np.float32), inputs["state"] + 1


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("hx858").resolve()
    cases, waves, refs, ba, pins = {}, {}, {}, {}, {}
    for split in ("tune", "holdout", "guard"):
        manifest = []
        for i in range(SIZES[split]):
            key = f"{split}-0-{i:03}-0"
            # Last possible close, ties, either side of the cut, a short
            # suffix, then tiny waves without any crossing.
            f, frames, score = (
                ((25, 38, HIGH), (34, 49, CUT), (28, 42, LOW), (25, 37, None))[i]
                if i < 4
                else (None, 1, None)
            )
            signal = np.zeros(frames * 1280, dtype="<i2")
            signal[0] = len(cases) + 1
            if f is not None:
                signal[f * 1280] = -32768
            raw = waves[key] = signal.tobytes()
            case = dict(
                id=key, split=split, sha256=sha(to_wave(raw)), samples=signal.size
            )
            manifest.append(encode(case))
            cases[key] = dict(case, goal="private-marker", request=i != 0)
            pcm = sha(raw)
            p12 = 12 if i == 1 else None
            refs[key] = (pcm, p12)
            ba[key] = dict(
                pcm=pcm,
                p12=p12,
                vad=f,
                tick=f + 13 if score is not None else None,
                score=score,
                features=PIN if score is not None else None,
            )
        body = b"".join(manifest)
        (root / split).mkdir()
        (root / split / "manifest.jsonl").write_bytes(body)
        pins[split] = sha(body)
    trace = json.loads(
        encode(
            dict(
                ba1=ba,
                hf2={str(k): {} for k in range(512)},
                wn4={str(k): {} for k in range(384)},
            )
        )
    )
    fit = dict(
        schema="nexa-synthetic-ks840-v1",
        **FLAGS,
        source=dict(arm="mh", p12=masks.banks._BASE),
        tones=[PIN, sha(b"two")],
        exposures=PIN,
        feature_order=PIN,
        steps=PIN,
        labels=dict(classes=PIN, parts=PIN),
        fitted=dict(width=768, cut=CUT, loose=0.0),
    )
    report = dict(
        schema="nexa-synthetic-ks849-v1",
        campaign="rc840mh1",
        arm="mh",
        **FLAGS,
        trace_sha256=sha(encode(trace)),
        fit=fit,
        strict=dict(threshold=CUT),
        diagnostic=dict(threshold=0.0),
        veto=["internal_coverage"],
        pins={
            d: dict(fit=sha(encode(fit)), json=sha(d.encode()))
            for d in ("forward", "inverse")
        },
        order=dict(
            forward=dict(ba1=sha(encode(list(cases)))),
            inverse=dict(ba1=sha(encode(list(reversed(cases))))),
        ),
    )
    return SimpleNamespace(
        root=root,
        cases=cases,
        waves=waves,
        refs=refs,
        pins=pins,
        report=report,
        trace=trace,
    )


@pytest.fixture
def b(data, monkeypatch):
    b = deepcopy(data)
    b.vad = _Vad()

    def waves(root, name, reverse):
        assert root == b.root and name == "ba1" and reverse is False
        return b.cases, b.waves

    monkeypatch.setattr(masks.banks, "_waves", waves)
    monkeypatch.setattr(masks.banks, "_sealed", lambda root: {"ba1": b.refs})
    monkeypatch.setattr(masks.fj, "BANKS", b.pins)
    monkeypatch.setattr(masks.ssl_window.front, "engine", lambda root: b.vad)
    return b


def test_all_rows_manifest_order_and_strict_cut_even_when_vetoed(b):
    assert list(b.trace["ba1"]) != list(b.cases)
    before = encode([b.report, b.trace, b.cases])
    tables = masks.make(b.root, b.report, b.trace)
    assert before == encode([b.report, b.trace, b.cases])
    assert list(tables) == list(SIZES)
    assert len(b.vad.starts) == 1204 and set(b.vad.starts) == set(range(1, 1205))
    for split, n in SIZES.items():
        expected = []
        for i in range(n):
            key = f"{split}-0-{i:03}-0"
            pin = b.cases[key]["sha256"]
            assert pin != b.refs[key][0]
            frames, close = (
                [(38, 38), (49, 47), (42, 41), (37, None)][i] if i < 4 else (1, None)
            )
            expected.append([key, pin, frames, close, i == 0])
        assert encode(tables[split]) == encode(
            dict(schema="nexa-synthetic-hx856-v1", split=split, rows=expected)
        )
    assert b"private-marker" not in encode(tables)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda r: r.update(schema="nexa-synthetic-ks840-v1"), "hx858_report"),
        (lambda r: r.update(arm="dh"), "hx858_report"),
        (lambda r: r.update(campaign="rc824mh1"), "hx858_report"),
        (lambda r: r.update(synthetic_only=1), "hx858_report"),
        (lambda r: r.update(physical_actions_measured=0), "hx858_report"),
        (lambda r: r.update(independent_validation=True), "hx858_report"),
        (lambda r: r.update(production_authorized_by_report=True), "hx858_report"),
        (lambda r: r["fit"].update(schema="nexa-synthetic-ks824-v1"), "ks844_header"),
        (lambda r: r["fit"].update(synthetic_only=1), "ks844_header"),
        (lambda r: r["pins"]["inverse"].update(fit=PIN), "hx858_fit"),
        (lambda r: r["fit"].update(steps=sha(b"replacement")), "hx858_fit"),
        (lambda r: r["strict"].update(threshold=LOW), "hx858_cut"),
        (lambda r: r["strict"].update(threshold=True), "hx858_cut"),
        (lambda r: r["strict"].update(threshold=1), "hx858_cut"),
        (
            lambda r: r["order"]["inverse"].update(ba1=r["order"]["forward"]["ba1"]),
            "hx858_order",
        ),
        (lambda r: r["order"]["forward"].update(ba1=PIN), "hx858_order"),
    ],
)
def test_mixed_receipts_and_weak_thresholds_fail_before_vad(b, change, reason):
    change(b.report)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        masks.make(b.root, b.report, b.trace)
    assert not b.vad.starts


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda fit: fit["source"].update(arm="dh"), "hx858_fit"),
        (lambda fit: fit["source"].update(p12=PIN), "hx858_fit"),
        (lambda fit: fit["fitted"].update(width=768.0), "hx858_fit"),
        (lambda fit: fit["fitted"].update(cut=HIGH), "hx858_cut"),
        (lambda fit: fit["fitted"].update(cut=1), "hx858_cut"),
    ],
)
def test_resealed_fit_requires_mh_and_exact_primary_cut(b, change, reason):
    fit = b.report["fit"]
    change(fit)
    for pins in b.report["pins"].values():
        pins["fit"] = sha(encode(fit))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        masks.make(b.root, b.report, b.trace)


def test_annotations_and_diagnostic_do_not_select_pulses(b):
    before = masks.make(b.root, b.report, b.trace)
    for case in b.cases.values():
        case["goal"] = "f02"
        case["request"] = not case["request"]
    b.report.update(diagnostic=dict(threshold=HIGH), veto=[])
    assert encode(masks.make(b.root, b.report, b.trace)) == encode(before)


@pytest.mark.parametrize("bank", ["ba1", "hf2", "wn4"])
def test_hash_covers_the_entire_trace(b, bank):
    next(iter(b.trace[bank].values()))["score"] = CUT
    with pytest.raises(Invalid, match="^hx858_trace$"):
        masks.make(b.root, b.report, b.trace)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda row: row.update(extra=True), "fields"),
        (lambda row: row.pop("p12"), "fields"),
        (lambda row: row.update(pcm=PIN), "pcm"),
        (lambda row: row.update(p12=12), "p12"),
        (lambda row: row.update(vad=24, tick=37), "clock"),
        (lambda row: row.update(tick=38.0), "clock"),
        (lambda row: row.update(tick=None, features=None, score=None), "clock"),
        (lambda row: row.update(features="B" * 64), "features"),
        (lambda row: row.update(score=True), "score"),
        (lambda row: row.update(score=1), "score"),
    ],
)
def test_resealed_clock_and_fields_must_replay_on_original_pcm(b, change, reason):
    change(b.trace["ba1"]["tune-0-000-0"])
    b.report["trace_sha256"] = sha(encode(b.trace))
    with pytest.raises(Invalid, match=f"^ks828_{reason}$"):
        masks.make(b.root, b.report, b.trace)


@pytest.mark.parametrize("i", [3, 4])
def test_no_score_for_short_or_absent_window(b, i):
    b.trace["ba1"][f"tune-0-{i:03}-0"].update(score=HIGH)
    b.report["trace_sha256"] = sha(encode(b.trace))
    with pytest.raises(Invalid, match="^ks828_absent$"):
        masks.make(b.root, b.report, b.trace)


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("swap", "hx858_manifest"),
        ("pin", "hx858_wave"),
        ("samples", "hx858_wave"),
        ("same_count", "hx858_order"),
        ("lost", "hx858_trace"),
        ("pcm", "ks828_pcm"),
    ],
)
def test_independent_inventory_and_first_use_order(b, fault, reason):
    key, other = list(b.cases)[:2]
    if fault == "swap":
        keys = [other, key, *list(b.cases)[2:]]
        b.cases = {k: b.cases[k] for k in keys}
        b.waves = {k: b.waves[k] for k in keys}
        b.report["order"]["forward"]["ba1"] = sha(encode(keys))
        b.report["order"]["inverse"]["ba1"] = sha(encode(keys[::-1]))
    elif fault == "pin":
        b.cases[key]["sha256"] = b.refs[key][0]
    elif fault == "samples":
        b.cases[key]["samples"] += 1280
    elif fault == "pcm":
        b.waves[key] = b.waves[key][:-2] + b"\x01\x00"
    else:
        row = b.trace["ba1"].pop(key)
        if fault == "same_count":
            b.trace["ba1"]["unknown"] = row
        b.report["trace_sha256"] = sha(encode(b.trace))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        masks.make(b.root, b.report, b.trace)
