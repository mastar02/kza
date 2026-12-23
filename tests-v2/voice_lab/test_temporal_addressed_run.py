"""Verify the paired addressed experiment without releasing waveforms."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import temporal_addressed_run as r


@pytest.fixture
def lab(monkeypatch, tmp_path, pilot):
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

    def pilot_steps(arm):
        return [f"verify_{arm}", f"read_{arm}", f"score_{arm}"]

    def report(c, f, t, cut):
        assert pilot.calls == [
            "bytes",
            "prepare",
            *pilot_steps("silent"),
            *pilot_steps("budget"),
            "bytes",
        ]
        assert (c, f, cut) == (cases, facts, 1.5)
        assert len(t) == 2 and t["a"]["vad"] is None and t["z"]["score"] == 1.25
        return dict(veto={"union": ["advanced_control"], "temporal": []})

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


def test_frozen_fit_and_order_in_both_processes(lab, monkeypatch):
    rss = iter((2001, 3002))
    monkeypatch.setattr(r, "_rss_kib", lambda: next(rss))
    pins = _pair(lab)
    a, b = map(sha, lab.raw.values())
    assert lab.log == ["fit", "load", a, b, "fit", "load", b, a]
    ans = r.compare(lab.root, "hx1", pins)
    assert lab.log[-2:] == ["load", "load"]
    assert ans["order"]["forward"] != ans["order"]["inverse"]
    assert ans["timings"]["forward"]["evaluation"]["complete"]["n"] == 1
    assert ans["timings"]["inverse"]["evaluation"]["no_vad"] == 1
    assert ans["timings"]["forward"]["rss_kib"] == 2001
    assert ans["timings"]["inverse"]["rss_kib"] == 3002
    assert ans["timing_veto"] == []
    assert ans["pilot"] == dict(
        done=r.PILOT,
        split="tune",
        mode="normal",
        n=348,
        requests=37,
        prohibitions=3,
        veto={"control_publication": 3},
    )
    assert ans["external_veto"] == dict(
        ks840=["old"], hx856=["pilot_control_publication"]
    )
    inherited = ["ks840_old", "hx856_pilot_control_publication"]
    assert ans["veto"] == dict(
        temporal=inherited, union=["advanced_control", *inherited]
    )
    assert ans["synthetic_only"] is True
    assert ans["independent_validation"] is False
    assert ans["production_authorized_by_report"] is False
    assert ans["physical_actions_measured"] is False
    assert json.loads(encode(ans))["pins"] == pins


def test_late_measurements_cannot_be_dropped(lab):
    pins = _pair(lab, lambda t: t["resources"]["evaluation"].update(z=(80000001, 500)))
    ans = r.compare(lab.root, "hx1", pins)
    assert ans["timing_veto"] == ["inverse_all_p95", "inverse_complete_p95"]
    for arm, veto in ans["veto"].items():
        assert all(
            k in veto
            for k in (
                *ans["timing_veto"],
                "ks840_old",
                "hx856_pilot_control_publication",
            )
        )
        assert ans["alert_veto"][arm] == (
            ["advanced_control"] if arm == "union" else []
        )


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


@pytest.mark.parametrize(
    "platform,value,expected",
    [
        ("darwin", 1025, 2),
        ("linux", 1025, 1025),
        ("darwin", 1024, 1),
        ("other", 1, None),
        ("linux", True, None),
        ("linux", 1.0, None),
        ("darwin", 0, None),
        ("darwin", -1, None),
    ],
)
def test_rss_is_always_kib(monkeypatch, platform, value, expected):
    monkeypatch.setattr(r, "sys", SimpleNamespace(platform=platform))

    def usage(who):
        assert who == r.resource.RUSAGE_SELF
        return SimpleNamespace(ru_maxrss=value)

    monkeypatch.setattr(r.resource, "getrusage", usage)
    if expected is None:
        with pytest.raises(Invalid, match="^hx888_rss$"):
            r._rss_kib()
    else:
        assert r._rss_kib() == expected


@pytest.mark.parametrize(
    "change",
    [
        {"synthetic_only": 1},
        {"physical_actions_measured": True},
        {"production_authorized_by_report": True},
        {"independent_validation": True},
    ],
)
def test_disabled_flags_remain_explicit(lab, monkeypatch, change):
    monkeypatch.setattr(r.ks.acq, "FLAGS", r.ks.acq.FLAGS | change)
    with pytest.raises(Invalid, match="^hx888_flags$"):
        r.acquire(lab.root, False)
    assert lab.log == ["fit"]


def test_pilot_header_and_bytes_bound_before_scoring(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    d = root / "rc869pilot1"
    d.mkdir()
    lines = []
    for arm in ("budget", "silent"):
        for ext in ("jsonl", "jsonl.cache.json"):
            f = d / f"{arm}-tune-g0.{ext}"
            raw = encode(dict(arm=arm, ext=ext))
            f.write_bytes(raw)
            lines.append(f"{sha(raw)}  {f}\n".encode())
    plan = root / "rc861mask1-tune.json"
    plan.write_bytes(b"mask")
    monkeypatch.setitem(r.receipts._PLANS, "tune", sha(b"mask"))
    done = root / "rc869pilot1.done"
    seal = b"".join(lines)
    done.write_bytes(seal)
    with pytest.raises(Invalid, match="hx888_pilot"):
        r._pilot_bytes(root)
    for bad in (seal + lines[0], seal.replace(bytes(root), b"/other-root", 1)):
        done.write_bytes(bad)
        monkeypatch.setattr(r, "PILOT", sha(bad))
        with pytest.raises(Invalid, match="^hx888_binding$"):
            r._pilot_bytes(root)
    done.write_bytes(seal)
    monkeypatch.setattr(r, "PILOT", sha(seal))
    assert r._pilot_bytes(root)[1] == b"mask"
    plan.write_bytes(b"new")
    with pytest.raises(Invalid, match="hx888_plan"):
        r._pilot_bytes(root)
    plan.write_bytes(b"mask")
    (d / "silent-tune-g0.jsonl").write_bytes(b"drift")
    with pytest.raises(Invalid, match="hx888_binding"):
        r._pilot_bytes(root)


@pytest.fixture
def pilot(monkeypatch, tmp_path):
    """Keep the real pilot and veto chain, doubling the sealed BA1 dependencies."""
    root = tmp_path.resolve()
    calls = []
    panels = dict(
        silent=dict(all=dict(changed=0, pulsed=0, n=348, veto={})),
        budget=dict(
            all=dict(n=348, veto={"control_publication": 3}),
            requests=dict(gained_full=37),
            prohibition=dict(gained=3),
        ),
    )
    cases = {"wave": 1}
    runs = {"normal": {"wave": "prior"}}
    raw = {
        (arm, ext): f"{arm}.{ext}".encode()
        for arm in panels
        for ext in ("jsonl", "jsonl.cache.json")
    }

    def bound(path):
        assert root == path
        calls.append("bytes")
        return raw.copy(), b"plan"

    def prepare(path):
        assert root == path
        calls.append("prepare")
        return SimpleNamespace(splits=[("tune", encode([cases, runs, {}]))])

    def verify(data, receipt, plan, split, arm, count, reverse):
        assert data == raw[arm, "jsonl"] and receipt == raw[arm, "jsonl.cache.json"]
        assert (plan, split) == (b"plan", "tune")
        assert type(count) is int and count == 0 and reverse is False
        calls.append("verify_" + arm)
        return {"wave": None if arm == "silent" else 40}

    def read(data, bank, base, ticks, count, reverse):
        arm = "silent" if ticks == {"wave": None} else "budget"
        assert data == raw[arm, "jsonl"]
        assert bank == cases and base == runs["normal"]
        assert type(count) is int and count == 0 and reverse is False
        calls.append("read_" + arm)
        return {"wave": arm}

    def report(bank, base, trial, ticks):
        arm = trial["wave"]
        assert bank == cases and base == runs["normal"]
        assert ticks == {"wave": None if arm == "silent" else 40}
        calls.append("score_" + arm)
        return panels[arm]

    monkeypatch.setattr(r, "_pilot_bytes", bound)
    monkeypatch.setattr(r.ks.transfer.ssl_guard, "prepare", prepare)
    monkeypatch.setattr(r.receipts, "verify", verify)
    monkeypatch.setattr(r.events, "read", read)
    monkeypatch.setattr(r.scoring, "report", report)
    return SimpleNamespace(root=root, panels=panels, calls=calls)


@pytest.mark.parametrize(
    "arm,section,change",
    [
        ("silent", "all", {"changed": 1}),
        ("silent", "all", {"n": 347}),
        ("silent", "all", {"pulsed": 1}),
        ("silent", "all", {"veto": {"lost_clip": 1}}),
        ("silent", "all", {"changed": False}),
        ("budget", "all", {"n": 347}),
        ("budget", "requests", {"gained_full": 36}),
        ("budget", "prohibition", {"gained": 2}),
        ("budget", "all", {"veto": {"control_publication": 2}}),
        ("budget", "all", {"veto": {}}),
        ("budget", "all", {"veto": {"control_publication": 3.0}}),
        ("budget", "all", {"veto": {"control_publication": 3, "lost_clip": 0}}),
    ],
)
def test_pilot_confirms_the_observed_prohibitions(pilot, arm, section, change):
    pilot.panels[arm][section].update(change)
    with pytest.raises(Invalid, match="^hx888_result$"):
        r._pilot(pilot.root)


@pytest.mark.parametrize("part", ["plan", "receipt"])
def test_pilot_must_recheck_both_inputs_after_scoring(pilot, monkeypatch, part):
    read = r._pilot_bytes

    def changed(root):
        raw, plan = read(root)
        if pilot.calls.count("bytes") == 2:
            if part == "plan":
                plan = b"changed"
            else:
                raw["silent", "jsonl.cache.json"] = b"changed"
        return raw, plan

    monkeypatch.setattr(r, "_pilot_bytes", changed)
    with pytest.raises(Invalid, match="^hx888_result$"):
        r._pilot(pilot.root)
    assert pilot.calls[-2:] == ["score_budget", "bytes"]
