"""AG350-V. Manufactured FJ1 geometry, gain statistics and native events."""

from copy import deepcopy
from typing import get_args

import pytest

from experiment import Invalid
import gain_pairs as lab
from hybrid_run import encode, sha
import journey_inputs
from measure import capture_keys
from test_dual_phase_events import cross, idle, publish
import test_transfer_score as bank

matrix = bank.matrix
F = 1280
TUNE = "tune-0-001-0"
HOLD = "holdout-0-001-0"
GUARD = "guard-0-000-0"
NO_GAIN = {"weak_tune_no_gain": 1, "weak_holdout_no_gain": 1}


def _seal(event, signal):
    stable = capture_keys({event["id"]: event})["capture_content_sha256"]
    return dict(stable=stable, signal=signal, event=event)


def _row(c, level, profile):
    event = idle(c)
    event["sha256"] = sha(encode([c["id"], level, profile]))
    peak = 8196 if level == "native" else 1024  # 1024.5 ties to even
    frames = event["frames"]
    n = frames if profile != "plain" else 0
    return _seal(
        event,
        dict(
            samples=c["samples"],
            frames=frames,
            boosted_frames=n,
            changed_frames=n,
            changed_samples=n * 3,
            peak_before=peak,
            peak_after=min(4 * peak, 24576) if n else peak,
            rails_before=0,
            rails_after=0,
            saturated_before=0,
            saturated_after=0,
        ),
    )


@pytest.fixture(scope="module")
def baseline(matrix):
    return {
        level: {
            profile: {k: _row(c, level, profile) for k, c in matrix.items()}
            for profile in lab.PROFILES
        }
        for level in lab.LEVELS
    }


@pytest.fixture()
def runs(baseline, monkeypatch):
    # Only the invented matrix uses this test seal. Replace whole records.
    monkeypatch.setattr(journey_inputs, "MATRIX", bank.FAKE)
    return {
        order: {
            level: {p: dict(t) for p, t in profiles.items()}
            for level, profiles in baseline.items()
        }
        for order in lab.ORDERS
    }


def _send(
    runs,
    k,
    profile="local",
    *,
    level="weak",
    orders=lab.ORDERS,
    kind=1,
    cut=False,
    tail="quiet",
    duplicate=False,
    **kw,
):
    for o in orders:
        table = runs[o][level][profile]
        old = table[k]
        event = deepcopy(old["event"])
        first = publish(event, kind, **kw)
        first.update(leading_speech_cut=cut, command_tail=tail)
        if duplicate:
            publish(event, 5, first=24, last=80, tick=50)
        table[k] = _seal(event, old["signal"])


def _numbers(r):
    if type(r) is dict:
        for k, v in r.items():
            assert type(k) is str
            _numbers(v)
    else:
        assert type(r) is int and r >= 0


def test_visibility_per_position_and_no_future_arm_credit(matrix, runs):
    _send(runs, TUNE)
    _send(runs, HOLD, kind=5)
    _send(runs, TUNE, "global")
    record = runs["forward"]["weak"]["local"][HOLD]
    before = encode(record)
    out = lab.report(matrix, runs)
    assert encode(record) == before
    _numbers(out)
    raw = encode(out)
    assert all(
        token.encode() not in raw
        for token in (HOLD, record["stable"], "synthetic-sentinel")
    )
    g = out["groups"]
    assert {
        k: g[k]["n"]
        for k in (
            "all",
            "requests",
            "references",
            "variants",
            "controls",
            "tune",
            "holdout",
            "guard",
            "guard_requests",
            "f02",
            "f02_literal",
            "f02_variants",
        )
    } == dict(
        all=1204,
        requests=222,
        references=80,
        variants=142,
        controls=982,
        tune=348,
        holdout=280,
        guard=576,
        guard_requests=0,
        f02=28,
        f02_literal=6,
        f02_variants=22,
    )
    for group in g.values():
        for level in group["levels"].values():
            for order in lab.ORDERS:
                panel = level[order]
                totals = panel["totals"]
                for profile, pairs in panel["pairs"].items():
                    for flag, delta in pairs.items():
                        assert sum(delta.values()) == group["n"]
                        assert delta["both"] + delta["lost"] == totals["plain"][flag]
                        assert delta["both"] + delta["gained"] == totals[profile][flag]
    assert sum(g[k]["n"] for k in ("near", "far", "pause", "overlap")) == 1204
    assert sum(g["control_" + k]["n"] for k in get_args(lab.fj.Control)) == 982
    for order in lab.ORDERS:
        panel = g["f02"]["levels"]["weak"][order]
        s = panel["totals"]["local"]
        assert s["primary_crossing"] == s["secondary_crossing"] == 1
        assert (
            s["detected"]
            == s["selected"]
            == s["published"]
            == s["first_complete_quiet"]
            == 2
        )
        assert s["boosted"] == s["changed"] == 28
        assert (
            s["frames"] * F == s["samples"]
            and s["frames"] == s["boosted_frames"] == s["changed_frames"]
        )
        assert s["changed_samples"] == s["frames"] * 3
        assert (s["peak_before"], s["peak_after"]) == (1024, 4096)
        assert panel["pairs"]["local"]["first_complete_quiet"] == dict(
            neither=26, gained=2, lost=0, both=0
        )
        assert (
            g["f02_literal"]["levels"]["weak"][order]["totals"]["local"]["published"]
            == 1
        )
        assert not g["all"]["levels"]["native"][order]["totals"]["local"]["published"]
    assert out["veto"] == {"local": {}, "global": {"weak_holdout_no_gain": 1}}


def test_opposite_movements_never_cancel_or_pool_the_passes(matrix, runs):
    _send(runs, TUNE, "plain")
    _send(runs, "tune-0-001-1")
    _send(runs, HOLD, orders=("forward",))
    _send(runs, "holdout-0-001-1", orders=("reverse",))
    out = lab.report(matrix, runs)
    g = out["groups"]["f02"]["levels"]["weak"]
    assert g["drift"] == {"plain": 0, "local": 2, "global": 0}
    for order in lab.ORDERS:
        assert g[order]["pairs"]["local"]["first_complete_quiet"] == dict(
            neither=25, gained=2, lost=1, both=0
        )
    assert out["veto"]["local"] == dict(
        NO_GAIN,
        weak_drift=2,
        weak_lost_published=1,
        weak_lost_first_complete=1,
        weak_lost_first_complete_quiet=1,
    )


def test_coverage_includes_both_exact_boundaries_but_never_excuses_a_cut(matrix):
    c = matrix[TUNE]
    row = _row(c, "native", "local")
    first = publish(row["event"], 1, first=30, last=56)
    assert first["start"] == c["onset"] and first["end"] == c["end"]
    assert lab._observe(c, row, "local")["first_complete_quiet"]
    first["leading_speech_cut"] = True
    result = lab._observe(c, row, "local")
    assert result["first_full"] and result["first_quiet"]
    assert not result["first_complete"] and not result["first_complete_quiet"]


def test_silent_boost_is_not_a_changed_sample(matrix):
    c = matrix[TUNE]
    row = _row(c, "weak", "global")
    row["signal"].update(
        peak_before=0, peak_after=0, changed_frames=0, changed_samples=0
    )
    result = lab._observe(c, row, "global")
    assert result["boosted"] and not result["changed"]


def test_first_clip_always_wins_and_boundaries_stay_distinct(matrix, runs):
    targets = [k for k, c in matrix.items() if c["request"]][:6]
    for key in targets:
        _send(runs, key, "plain", level="native")
    for k, opt in zip(
        targets,
        (
            dict(first=0, last=24, tick=12, duplicate=True),
            dict(first=31),
            dict(cut=True),
            dict(tail="continued"),
            dict(tail="unknown"),
            dict(first=30, last=56),
        ),
        strict=True,
    ):
        _send(runs, k, level="native", **opt)
    out = lab.report(matrix, runs)
    p = out["groups"]["requests"]["levels"]["native"]["reverse"]["totals"]["local"]
    assert (p["published"], p["publications"], p["multiple"], p["repeats"]) == (
        6,
        7,
        1,
        1,
    )
    assert p["first_late_start"] == p["first_early"] == p["first_cut"] == 1
    assert p["first_unknown"] == p["first_continued"] == 1
    assert (p["first_full"], p["first_complete"], p["first_complete_quiet"]) == (
        4,
        3,
        1,
    )
    assert out["veto"]["local"] == dict(
        NO_GAIN,
        native_added_multiple=1,
        native_lost_first_complete=3,
        native_lost_first_complete_quiet=5,
    )


def test_controls_include_an_extra_publication_on_an_already_published_wave(
    matrix, runs
):
    _send(runs, GUARD, "plain", level="native", first=0, last=24, tick=12)
    _send(runs, GUARD, level="native", first=0, last=24, tick=12, duplicate=True)
    _send(runs, "guard-0-000-1", level="native", orders=("reverse",))
    out = lab.report(matrix, runs)
    group = out["groups"]["guard_controls"]["levels"]["native"]
    assert group["drift"]["local"] == 1
    assert group["forward"]["pairs"]["local"]["published"]["both"] == 1
    assert group["reverse"]["pairs"]["local"]["published"]["gained"] == 1
    assert out["veto"]["local"] == dict(
        NO_GAIN, native_added_control=2, native_added_multiple=1, native_drift=1
    )


def test_changed_stable_is_drift_even_if_no_flag_changed_but_timing_is_not(
    matrix, runs
):
    _send(runs, TUNE, kind=5)
    for k, profile in ((TUNE, "local"), (HOLD, "plain")):
        t = runs["reverse"]["weak"][profile]
        row = t[k]
        e = deepcopy(row["event"])
        point = e["trace"][0].copy()
        if k == TUNE:
            e["max_wake_ms"] = point[2] = 12.0
            e["clips"][0]["shadow_ms"] += 1
        else:
            e["peak"] = point[0] = 0.125
        e["trace"][0] = point
        t[k] = _seal(e, row["signal"])
    out = lab.report(matrix, runs)
    weak = out["groups"]["all"]["levels"]["weak"]
    assert weak["forward"] == weak["reverse"]
    assert weak["drift"] == {"plain": 1, "local": 0, "global": 0}
    assert all(out["veto"][p]["weak_drift"] == 1 for p in ("local", "global"))


def test_crossings_are_neither_detection_nor_publication(matrix, runs):
    for order in lab.ORDERS:
        table = runs[order]["native"]["global"]
        for i, k in enumerate(list(table)[:4]):
            e = idle(matrix[k])
            cross(e, 1)
            if i:
                cross(e, 5)
                e["detected"] = 1
            if i == 1:
                e["incomplete"] = 1
            elif i == 2:
                e["no_speech"] = 1
            elif i == 3:
                e["selected"] = e["dropped"] = 1
            table[k] = _seal(e, table[k]["signal"])
    p = lab.report(matrix, runs)["groups"]["requests"]["levels"]["native"]["forward"]
    v = p["totals"]["global"]
    assert (v["primary_crossing"], v["secondary_crossing"], v["crossing"]) == (4, 3, 4)
    assert (v["crossing_without_detection"], v["detected_without_publication"]) == (
        1,
        3,
    )
    assert v["selected"] == v["dropped"] == v["incomplete"] == v["no_speech"] == 1
    assert not v["published"]


def test_additional_rails_and_saturation_are_not_compensated(matrix, runs):
    # Counterfactual reports exercise both vetoes, not the registered transform.
    for order in lab.ORDERS:
        table = runs[order]["native"]["local"]
        for k, peak, sat in ((TUNE, 32441, 0), (HOLD, 32767, 0), (GUARD, 32768, 1)):
            s = dict(
                table[k]["signal"], peak_after=peak, rails_after=1, saturated_after=sat
            )
            table[k] = dict(table[k], signal=s)
    out = lab.report(matrix, runs)
    v = out["groups"]["all"]["levels"]["native"]["forward"]["totals"]["local"]
    assert (v["rails_after"], v["saturated_after"], v["peak_after"]) == (3, 1, 32768)
    assert out["veto"]["local"] == dict(
        NO_GAIN, native_added_rails=3, native_added_saturated=1
    )


@pytest.mark.parametrize(
    ("path", "code"),
    [
        ((), "orders"),
        (("forward",), "levels"),
        (("reverse", "weak"), "profiles"),
        (("reverse", "weak", "global"), "order"),
    ],
)
def test_all_axes_are_canonical_even_for_reverse(matrix, runs, path, code):
    t = runs
    for k in path:
        t = t[k]
    first = next(iter(t))
    t[first] = t.pop(first)
    with pytest.raises(Invalid, match=f"^ag350v_{code}$"):
        lab.report(matrix, runs)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("id", "event"),
        ("missing", "order"),
        ("summary", "stable"),
        ("signal", "wave"),
        ("sha", "wave"),
        ("source", "wave"),
        ("weak", "weak"),
    ],
)
def test_final_position_and_order_binding(matrix, runs, fault, code):
    profiles = runs["reverse"]["weak"]
    table = profiles["global"]
    k = next(reversed(table))
    r = table[k] = deepcopy(table[k])
    if fault == "id":
        r["event"]["id"] = TUNE
    elif fault == "missing":
        del table[k]
    elif fault == "summary":
        cross(r["event"])
    elif fault == "signal":
        r["signal"]["changed_samples"] -= 1
    elif fault == "sha":
        r["event"]["sha256"] = "f" * 64
    else:
        for o in lab.ORDERS:
            for p in ("global",) if fault == "source" else lab.PROFILES:
                t = runs[o]["weak"][p]
                point = t[k] = deepcopy(t[k])
                point["signal"]["peak_before"] = 1025
                point["signal"]["peak_after"] = 1025 if p == "plain" else 4100
    with pytest.raises(Invalid, match=f"^ag350v_{code}$"):
        lab.report(matrix, runs)


@pytest.mark.parametrize(
    ("change", "code"),
    [
        (dict(samples=True), "signal"),
        (dict(frames=1), "signal"),
        (dict(changed_frames=-1), "signal"),
        (dict(boosted_frames=1), "signal"),
        (dict(changed_samples=1), "signal"),
        (dict(rails_after=True), "signal"),
        (dict(unknown=0), "signal"),
        (dict(peak_after=32769), "range"),
        (dict(peak_after=32441), "range"),
        (dict(peak_after=32768, rails_after=1), "range"),
        (dict(saturated_after=1), "range"),
        (dict(peak_after=1), "balance"),
        (dict(peak_before=0), "balance"),
    ],
)
def test_signal_shape_and_limits(matrix, change, code):
    row = _row(matrix[TUNE], "native", "local")
    row["signal"].update(change)
    with pytest.raises(Invalid, match=f"^ag350v_{code}$"):
        lab._observe(matrix[TUNE], row, "local")


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("stable", "row"),
        ("extra", "row"),
        ("frames", "event"),
        ("underflow", "event"),
        ("more", "event"),
        ("peak", "event"),
        ("threshold", "event"),
        ("cut", "clip"),
        ("tail", "clip"),
    ],
)
def test_malformed_observations_do_not_enter_panel(matrix, fault, code):
    c = matrix[HOLD]
    row = _row(c, "weak", "local")
    e = row["event"]
    clip = publish(e)
    if fault == "stable":
        row["stable"] = "F" * 64
    elif fault == "extra":
        row["ignored"] = 1
    elif fault == "frames":
        e["trace"].pop()
    elif fault == "underflow":
        e["incomplete"] = 1
    elif fault == "more":
        e["selected"] = 0
    elif fault == "peak":
        e["peak"] = float("nan")
    elif fault == "threshold":
        e["threshold"] = 0.39
    elif fault == "cut":
        clip["leading_speech_cut"] = 1
    elif fault == "tail":
        clip["command_tail"] = "missing"
    with pytest.raises(Invalid, match=f"^ag350v_{code}$"):
        lab._observe(c, row, "local")
