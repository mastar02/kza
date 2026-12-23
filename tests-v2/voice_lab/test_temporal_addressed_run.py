"""Verify the paired addressed experiment without releasing waveforms."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import temporal_addressed_run as r


@pytest.fixture
def lab(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    raw = {"z": bytes(2560 * 22), "a": bytes([4]) * (2560 * 18)}
    cases = {k: dict(samples=len(v) // 2) for k, v in raw.items()}
    facts = {
        k: dict(pcm=sha(v), p12=14 if k == "a" else None, published=False)
        for k, v in raw.items()
    }
    exposures = {"f" * 64}
    source = {"model": ("tuple",)}
    marker = sha(b"fit")
    learned = dict(fitted=dict(model_sha256=marker, cut=1.5, loose=0.1))
    ref = dict(
        tones=["a", "b"], exposures=sha(encode(sorted(exposures))), feature_order="f"
    )
    frozen = dict(schema=r.ks.SCHEMA, **r.ks.acq.FLAGS, source=source, **ref, **learned)
    monkeypatch.setattr(r, "FIT", sha(encode(frozen)))
    monkeypatch.setattr(r, "N", 2)
    prior = dict(fit=frozen, veto=["old"])
    monkeypatch.setattr(r, "PRIOR", r.ks.acq._write(root / "rc849mh1.json", prior))
    for d in ("forward", "inverse"):
        r.ks.acq._write(root / f"rc840mh1-{d}.fit", frozen)
    log = []
    monkeypatch.setattr(r.ks, "_source", lambda: source)
    monkeypatch.setattr(r.ks, "_reference", lambda *_: ref)
    monkeypatch.setattr(r.ks.transfer, "_corpus", lambda *_: (exposures,))
    monkeypatch.setattr(r.ks.banks, "_learn", lambda *_: ([], exposures))
    monkeypatch.setattr(r.ks.acq.net, "inventory", lambda *_: "fixed")
    encoder = SimpleNamespace(
        tones=ref["tones"], load_ns=10, prepare_ns=100, check=lambda: None
    )
    probe = SimpleNamespace(digest=lambda: marker)
    monkeypatch.setattr(r.ks.acq.net, "Encoder", lambda *_: encoder)
    monkeypatch.setattr(r.ks.acq.ssl_window.front, "engine", lambda *_: object())

    def first(_, wave):
        return 2 if bytes(wave) == raw["z"] else None

    monkeypatch.setattr(r.ks.acq.ssl_window.front, "_first", first)

    def train(*_):
        log.append("fit")
        return probe, learned, []

    monkeypatch.setattr(r.ks, "_training", train)

    def inputs(loc, banned):
        assert banned == exposures and loc == root
        log.append("load")
        return cases, raw, facts

    monkeypatch.setattr(r.inputs, "load", inputs)

    def measure(vad, enc, wave, *, probe):
        log.append(sha(wave))
        if first(vad, wave) is None:
            return None, None, None, None, (7, 6), None
        return 2, 15, np.ones((1, 63, 768), np.float32), 1.25, (80000000, 11), None

    monkeypatch.setattr(r.ks, "_measure", measure)

    def report(c, f, t, cut):
        assert (c, f, cut) == (cases, facts, 1.5)
        assert len(t) == 2 and t["a"]["vad"] is None and t["z"]["score"] == 1.25
        return dict(veto={"union": ["advanced_control"]})

    monkeypatch.setattr(r.score, "report", report)
    return SimpleNamespace(
        root=root, raw=raw, log=log, learned=learned, cases=cases, facts=facts
    )


def _pair(lab, change=lambda _: None):
    pins = {}
    for rev, d in enumerate(("forward", "inverse")):
        out = r.acquire(lab.root, bool(rev))
        if rev:
            change(out)
        pins[d] = r.ks.acq._write(lab.root / f"hx1-{d}.json", out)
    return pins


def test_frozen_fit_and_order_in_both_processes(lab):
    pins = _pair(lab)
    a, b = map(sha, lab.raw.values())
    assert lab.log == ["fit", "load", a, b, "fit", "load", b, a]
    ans = r.compare(lab.root, "hx1", pins)
    assert lab.log[-2:] == ["load", "load"]
    assert ans["order"]["forward"] != ans["order"]["inverse"]
    assert ans["timings"]["forward"]["evaluation"]["complete"]["n"] == 1
    assert ans["timings"]["inverse"]["evaluation"]["no_vad"] == 1
    assert ans["timing_veto"] == []
    assert ans["external_veto"]["ks840"] == ["old"] and ans["external_veto"]["hx856"]
    assert ans["veto"]["union"] and ans["production_authorized_by_report"] is False
    assert ans["independent_validation"] is False
    assert json.loads(encode(ans))["pins"] == pins


def test_late_measurements_cannot_be_dropped(lab):
    pins = _pair(lab, lambda t: t["resources"]["evaluation"].update(z=(80000001, 500)))
    ans = r.compare(lab.root, "hx1", pins)
    assert ans["timing_veto"] == ["inverse_all_p95", "inverse_complete_p95"]


def test_rebuilt_different_cut_rejected_before_opening_ba15(lab):
    lab.learned["fitted"]["cut"] = 1.4
    with pytest.raises(Invalid, match="hx875_rebuilt"):
        r.acquire(lab.root, False)
    assert lab.log == ["fit"]


@pytest.mark.parametrize(
    "change",
    [
        lambda t: t.update(unknown=False),
        lambda t: t.pop("basis"),
        lambda t: t.update(reverse=1),
        lambda t: t.update(production_authorized_by_report=0),
        lambda t: t.update(order=sha(encode(["z", "a"]))),
        lambda t: t["source"].clear(),
        lambda t: t["trace"].pop("a"),
        lambda t: t["trace"]["z"].update(features="4" * 64),
        lambda t: t["trace"]["z"].update(score=1.2500000000000002),
        lambda t: t["trace"]["a"].update(vad=False),
        lambda t: t["resources"]["evaluation"].update(a=(0, 4)),
        lambda t: t["resources"].update(fitting=(10, False)),
        lambda t: t["resources"].update(rss_kib=0),
    ],
)
def test_resigned_disagreement(lab, change):
    with pytest.raises(Invalid):
        r.compare(lab.root, "hx1", _pair(lab, change))


@pytest.mark.parametrize("d", ["forward", "inverse"])
def test_trusted_fit_is_immutable(lab, d):
    (lab.root / f"rc840mh1-{d}.fit").write_bytes(b"{}\n")
    with pytest.raises(Invalid):
        r.acquire(lab.root, False)
    assert lab.log == []


def test_validate_silero_even_if_both_runs_agree(lab, monkeypatch):
    pins = _pair(lab)
    monkeypatch.setattr(r.ks.acq.ssl_window.front, "_first", lambda *_: 3)
    with pytest.raises(Invalid, match="ks828_clock"):
        r.compare(lab.root, "hx1", pins)


@pytest.mark.parametrize("campaign", ["../bad", "x", True, "a/b", "hx-1"])
def test_pins_must_stay_in_campaign(lab, campaign):
    with pytest.raises(Invalid):
        r.compare(lab.root, campaign, dict(forward="1" * 64, inverse="2" * 64))


def test_both_receipts_must_be_bound(lab):
    pins = _pair(lab)
    pins["inverse"] = "0" * 64
    with pytest.raises(Invalid, match="sc2_pin"):
        r.compare(lab.root, "hx1", pins)
