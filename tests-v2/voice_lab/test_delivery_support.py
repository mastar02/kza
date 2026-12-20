"""FT66-H. Deterministic nonverbal doubles for the BA1 generation path."""

from collections import Counter
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import corpus
import delivery_support as d
from experiment import Invalid
from fresh_bank import to_wave
import function_journey as fj
from hybrid_run import encode, sha
from test_boundary_trace import _manifest
from test_late_prefix_residual import _filter

ROOT = Path("/synthetic")
F = corpus.FRAME


def _tone(n, frequency=1000):
    return np.sin(2 * np.pi * frequency * np.arange(n) / corpus.HZ)


@pytest.fixture
def fixture(monkeypatch):
    # Independent LP6 recurrence substitutes for scipy only in these tests.
    monkeypatch.setitem(sys.modules, "scipy.signal", SimpleNamespace(lfilter=_filter))
    waves = {}

    def read(_, path, pin):
        data = waves[path.stem]
        if sha(data) != pin:
            raise Invalid("inconsistent_wave")
        return data

    monkeypatch.setattr(d.journey_crops._Files, "read", read)

    def build(pause=0, broken=None):
        cases, ledger = {}, {}
        x = (_tone(9600) * 0.2).astype("<f4")
        x[:480] = x[-480:] = 0
        for i, profile in enumerate(d._PROFILES):
            seed = 10000 + i
            key = f"holdout-0-000-{i}"
            gap = pause if profile == "pause" else 0
            speech = x if not gap else np.r_[-x[:4800], np.zeros(16 * gap), x[4800:]]
            if broken == "polarity" and i == 1:
                speech = -speech
            if broken == "phase" and i == 1:
                speech = np.roll(speech, 1)
            mixed, marks = corpus.mix(speech, _tone(23000), seed, profile, gap)
            c = dict(
                marks,
                id=key,
                room="escritorio",
                seed=seed,
                profile=profile,
                split="holdout",
                voice_sha256="e" * 64,
                speaker=0,
                length_scale=0.95,
                request=bool(pause),
            )
            q = np.right_shift(
                np.rint(mixed.astype(np.float64) * (1 << 31)).astype(np.int64), 16
            )
            if i == 1:
                if broken == "room_tail":
                    q[c["end"] + 1759] += 500
                elif broken == "before":
                    q[c["onset"] - 1] += 1
                elif broken == "after":
                    q[c["end"] + 1760] += 1
                elif broken == "rail":
                    q[c["onset"]] = 32767
                elif broken == "rail_claim":
                    c["clipped"] = 1
            if i == 3 and broken == "overlap_floor":
                q[c["onset"] - 8001] += 1
            raw = np.clip(q, -32768, 32767).astype("<i2")
            waves[key] = to_wave(raw.tobytes())
            c["sha256"] = sha(waves[key])
            cases[key] = c
            start, end = (
                (31 * F, 37 * F)
                if i == 1
                else ((31 * F, 50 * F) if i == 3 else (28 * F, 50 * F))
            )
            ledger[key] = (
                None
                if i == 0
                else dict(
                    begin=start,
                    end=end,
                    kind=5 if i == 1 else 1,
                    leading_cut=False,
                    key=sha(raw[start:end].astype("<f4") / 32768),
                    complete=start <= c["onset"] and end >= c["end"],
                )
            )
        return cases, ledger

    return build


def test_both_ends_distinguish_the_margin_from_direct_band_activity(fixture):
    cases, ledger = fixture()
    before = encode([cases, ledger])
    result = d._panel(ROOT, cases, ledger)
    assert encode([cases, ledger]) == before
    all_rows = result["all"]
    assert all_rows["n"] == 4 and all_rows["delivered"] == 3
    assert all_rows["incomplete"] == 2 and all_rows["absent"] == 1
    assert all_rows["measured"] == all_rows["paired"] == 3
    assert all_rows["shared48"] == all_rows["core_shared48"] == 1
    assert all_rows["paired_loss"] == all_rows["measured_loss"] == 1
    first, overlap = result["incomplete"]
    assert first["position"] == 1 and first["delivery"] == 0 and first["profile"] == 1
    for where in ("head", "tail"):
        edge = first[where]
        assert edge["samples"] == 960 and edge["interior"] == 480
        assert edge["direct_lower"] == edge["interior_lower"] > edge["floor_energy"] > 0
        assert 0 < edge["direct_lower_ppm"] < 1_000_000
        assert edge["blocks"] == 3
        assert edge["core"]["blocks"] == edge["core"]["shared48"] == 1
        assert edge["core"]["shared_over_floor60"] == 1
    assert (
        overlap["position"] == 3
        and overlap["delivery"] == 2
        and overlap["overlap"] == 1
    )
    assert overlap["measured"] == overlap["paired"] == 0
    assert overlap["head"] == dict(samples=320, interior=0)
    assert all(key.encode() not in encode(result) for key in cases)


def test_reflections_are_not_dry_activity_and_a_partial_window_is_not_padded(fixture):
    cases, ledger = fixture()
    a, b, *_ = (d._track(ROOT, c, ledger[k]) for k, c in cases.items())
    assert d._pair(a, b, "far")
    head = d._lost(b, a, 320, True)
    tail = d._lost(b, a, 320, False)
    assert head["floor_energy"] > 0 and head["room_lower"] == 0
    assert tail["room_lower"] > 0
    for end in (head, tail):
        assert end["direct_lower"] == end["interior"] == 0
        assert end["blocks"] == 1 and end["core"]["blocks"] == 0
        assert end["active60"] == end["band60"] == end["shared60"] == 0
    partial = d._lost(b, a, 799, True)
    assert partial["interior"] == 319 and partial["interior_lower"] > 0
    assert partial["core"]["blocks"] == 0


def test_pause_is_a_new_synthesis_and_a_rail_removes_only_its_measurement(fixture):
    cases, ledger = fixture(pause=160, broken="rail")
    result = d._panel(ROOT, cases, ledger)
    stats = result["by_profile"]
    assert result["all"]["measured"] == 2 and result["all"]["paired"] == 0
    assert stats["pause"]["rerendered"] == stats["pause"]["measured"] == 1
    assert stats["near"]["measured"] == stats["far"]["rails"] == 1
    row = result["incomplete"][0]
    assert row["measured"] == 0 and row["rails"] == 1
    assert row["head"] == dict(samples=960, interior=480)


@pytest.mark.parametrize(
    "broken",
    [
        "before",
        "after",
        "room_tail",
        "overlap_floor",
        "polarity",
        "phase",
        "rail_claim",
        "entry",
        "complete",
        "wave",
        "seed",
        "scale",
        "length",
        "order",
    ],
)
def test_reject_acoustic_drift_including_the_unpublished_partner(fixture, broken):
    cases, ledger = fixture(broken=broken)
    a, b, *_ = cases.values()
    e = ledger[b["id"]]
    if broken == "entry":
        e["key"] = "c" * 64
    elif broken == "complete":
        e["complete"] = True
    elif broken == "wave":
        a["sha256"] = "c" * 64
    elif broken == "seed":
        b["seed"] += 4
    elif broken == "scale":
        a["length_scale"] = 1.1
    elif broken == "length":
        b["end"] += 1
    elif broken == "order":
        cases = dict(reversed(cases.items()))
    with pytest.raises(Invalid):
        d._panel(ROOT, cases, ledger)


def test_measurement_requires_band_energy_and_common_phase():
    high = 1000 * _tone(640, 5000)
    low = 1000 * _tone(640)
    out = d._activity(high, 2, (high, 6), False)
    assert out["active48"] == 2 and out["band60"] == out["shared60"] == 0
    out = d._activity(low, 2, (-low, 6), False)
    assert out["band48"] == 2 and out["shared60"] == 0
    out = d._activity(low, 2, (low / 10, 6), False)
    assert out["shared60"] == 2 and out["shared48"] == 0
    masked = d._activity(low, 2, (low / 4, 6), False, (high, low))
    assert masked["shared48"] == 2 and masked["shared_over_floor60"] == 0
    bounded = d._activity(35 * _tone(640), 6, None, False)
    assert bounded["active60"] == bounded["band60"] == 0


def test_sparse_inverse_on_non_frame_aligned_lengths():
    rng = np.random.default_rng(812)
    for n in (1, 431, 432, 433, 929, 1759, 1760, 1761, 4327, 12958):
        x = rng.normal(size=n)
        y = x.copy()
        for delay, level in ((432, 0.31), (928, -0.18), (1760, 0.10)):
            y[delay:] += level * x[:-delay]
        np.testing.assert_allclose(d._inverse(y), x, atol=1e-12, rtol=0)


@pytest.fixture
def inventory(monkeypatch):
    cases, ledger, pcm, baseline = {}, {}, {}, {}
    target = {arm: n for arm, _, _, n in d.bank._GROUPS}
    counts = Counter()
    for split in fj.SPLITS:
        for c in _manifest(split):
            key = c["id"]
            arm = fj._annotation(c)["cohort"]
            # Only geometry enters the support calculation. Omit text.
            c.pop("text")
            c["end"] = c["onset"] + 9600 + c["pause_ms"] * 16
            cases[key] = c
            baseline[key] = {}
            entry = None
            if counts[arm] < target[arm]:
                counts[arm] += 1
                lost = len(pcm) in (0, 29, 311)
                entry = dict(
                    begin=c["onset"] + 960 * lost,
                    end=c["end"],
                    complete=not lost,
                    key=c["sha256"],
                    kind=1,
                    leading_cut=False,
                )
                pcm[c["sha256"]] = None
            ledger[key] = entry

    # Isolate enumeration and grouping from the actual signal checks above.
    def track(root, c, e):
        x = np.tile([100.0, -100.0], (c["end"] - c["onset"]) // 2)
        x *= d._LEVEL.get(c["profile"], 0.055) / 0.055
        direct = None if c["profile"] == "overlap" else x
        return d._Track(x, np.zeros_like(x), direct, 6, 0)

    def load(root, specs):
        assert root == ROOT and specs == d.delivery_reads.SPECS
        return cases, pcm, ledger, baseline

    monkeypatch.setattr(d.bank, "load", load)
    monkeypatch.setattr(d.bank.inputs, "bank", lambda root: cases)
    monkeypatch.setattr(d, "_track", track)
    monkeypatch.setattr(d, "CASES", sha(encode(cases)))
    monkeypatch.setattr(d, "LEDGER", sha(encode(ledger)))
    monkeypatch.setattr(d.bank, "BASELINE", sha(encode(baseline)))
    return cases, pcm, ledger, baseline


def test_full_population_separates_delivery_indices_and_missing_observations(inventory):
    cases, _, ledger, _ = inventory
    report = d.load(ROOT)
    assert report == d.load(ROOT)
    total = report["all"]
    assert (total["n"], total["absent"], total["delivered"]) == (1204, 892, 312)
    assert (
        total["measured"],
        total["paired"],
        total["rerendered"],
        total["overlap"],
    ) == (990, 868, 122, 214)
    assert report["request"]["n"] == 222 and report["request"]["delivered"] == 132
    assert report["control"]["n"] == 982 and report["control"]["delivered"] == 180
    for counter, n in total.items():
        assert n == report["request"][counter] + report["control"][counter]
        assert n == sum(row[counter] for row in report["by_profile"].values())
    delivered = [i for i, e in enumerate(ledger.values()) if e]
    assert total["incomplete"] == len(report["incomplete"]) == 3
    assert [r["delivery"] for r in report["incomplete"]] == [0, 29, 311]
    for row in report["incomplete"]:
        assert row["position"] == delivered[row["delivery"]]
        assert row["head"]["samples"] == 960 and not row["tail"]["samples"]
    data = encode(report)
    assert next(iter(cases)).encode() not in data
    assert next(iter(cases.values()))["sha256"].encode() not in data


@pytest.mark.parametrize(
    "problem", ["cases", "ledger", "pcm", "baseline", "close", "order"]
)
def test_require_every_ledger_and_bank_seal(inventory, problem, monkeypatch):
    cases, pcm, ledger, baseline = inventory
    key = next(iter(cases))
    if problem == "cases":
        cases[key]["seed"] += 1
    elif problem == "pcm":
        pcm.popitem()
    elif problem == "ledger":
        ledger[key]["begin"] += 1
    elif problem == "baseline":
        baseline[key]["scheduled"] = False
    elif problem == "close":
        monkeypatch.setattr(d.bank.inputs, "bank", lambda root: {})
    else:
        monkeypatch.setattr(
            d.bank.inputs, "bank", lambda root: dict(reversed(cases.items()))
        )
    with pytest.raises(Invalid):
        d.load(ROOT)


def test_pair_gain_requires_the_recipe_or_a_real_peak_cap():
    def track(peak):
        x = np.array([float(peak), 0.0, -peak])
        return d._Track(x, np.zeros_like(x), x, 2, 0)

    assert d._pair(track(550), track(160), "far")
    with pytest.raises(Invalid):
        d._pair(track(550), track(550), "far")
    assert d._pair(track(26870), track(26870), "far")


@pytest.mark.parametrize(
    "a,b",
    [
        ([], []),
        ([0, 0], [0, 0]),
        ([0, 1], [0, 1]),
        ([220], [64, 0]),
        ([220, 0], [0, 64]),
    ],
)
def test_gain_pair_needs_aligned_support_above_both_error_bounds(a, b):
    def track(data):
        x = np.array(data, dtype=float)
        return d._Track(x, np.zeros_like(x), x, 2, 0)

    with pytest.raises(Invalid, match="^ft66h_pair_support$"):
        d._pair(track(a), track(b), "far")


def test_fractional_tail_window_retains_only_the_first_full_block():
    signal = np.r_[np.zeros(320), np.full(223, 12000.0)]
    assert d._activity(signal, 0, None, False)["active48"] == 0
    assert d._activity(signal, 0, None, True)["active48"] == 1
