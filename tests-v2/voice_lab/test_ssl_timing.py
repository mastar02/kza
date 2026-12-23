"""KS827. Invented clocks for the KS824 JSON boundary. No model or bank I/O."""

import json

import pytest

from experiment import Invalid
import ssl_timing as run

_FRAME = 80_000_000


def _row(first=0, tick=13):
    return dict(
        pcm="a" * 64,
        p12=12,
        vad=first,
        tick=tick,
        score=None if tick is None else -0.1,
        features=None if tick is None else "b" * 64,
    )


@pytest.fixture
def inputs():
    trace, evaluation = {}, {}
    for name, n in (("wn4", 384), ("hf2", 512), ("ba1", 1204)):
        # Opposite JSON key orders must preserve each wave's own clocks.
        trace[name] = {str(i): _row() for i in reversed(range(n))}
        evaluation[name] = {str(i): [i + 1, 4 * i] for i in range(n)}
    return dict(
        load_ns=23,
        prepare_ns=53,
        rss_kib=149,
        training=[[313, 0]] + [[2, 3] for _ in range(2915)],
        fitting=[6143, 8745],
        evaluation=evaluation,
    ), trace


def test_nested_clocks_inclusive_and_complete_windows_joined_by_key(inputs):
    resources, trace = inputs
    trace["ba1"].update(
        {"0": _row(None, None), "1": _row(1023, None), "2": _row(1011, 1024)}
    )
    before = json.dumps(inputs)
    result = run.report(resources, trace)
    assert before == json.dumps(inputs)
    assert result["veto"] == []
    assert list(result["banks"]) == ["ba1", "hf2", "wn4"]
    assert (result["load_ns"], result["prepare_ns"], result["rss_kib"]) == (23, 53, 149)
    assert result["fitting"] == {"wall_ns": 6143, "cpu_ns": 8745}
    assert result["cold"] == {"wall_ns": 313, "cpu_ns": 0}
    assert result["training"] == dict(
        n=2916,
        wall_ns=dict(total=6143, max=313, p50=2, p95=2, p99=2),
        cpu_ns=dict(total=8745, max=3, p50=3, p95=3, p99=3),
    )
    bank = result["banks"]["ba1"]
    assert bank["no_vad"] == bank["incomplete"] == 1
    assert bank["all"]["n"] == 1204 and bank["complete"]["n"] == 1202
    assert bank["all"]["wall_ns"] == dict(
        total=sum(range(1, 1205)), max=1204, p50=602, p95=1144, p99=1192
    )
    assert bank["complete"]["wall_ns"] == dict(
        total=sum(range(3, 1205)), max=1204, p50=603, p95=1144, p99=1192
    )
    assert bank["complete"]["cpu_ns"] == dict(
        total=4 * sum(range(2, 1204)), max=4812, p50=2408, p95=4572, p99=4764
    )
    assert bank["signal_frames"] == dict(
        n=1202, total=1201 * 13 + 1024, max=1024, p50=13, p95=13, p99=13
    )
    output = json.dumps(result, allow_nan=False)
    assert "a" * 64 not in output and "b" * 64 not in output


@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_strict_nanosecond_cut_and_nearest_rank(inputs, delta):
    resources, trace = inputs
    # WN4 rank 365 of 384. The 19 observations above that rank never set p95.
    for i in range(384):
        wall = _FRAME + (delta if i < 365 else 5)
        resources["evaluation"]["wn4"][str(i)] = [wall, 4 * _FRAME]
    result = run.report(resources, trace)
    for scope in ("all", "complete"):
        stats = result["banks"]["wn4"][scope]
        assert stats["wall_ns"]["p95"] == _FRAME + delta
        assert stats["cpu_ns"]["p95"] == 4 * _FRAME
    assert result["veto"] == (["wn4_all_p95", "wn4_complete_p95"] if delta > 0 else [])


def test_neither_denominator_can_hide_slow_reads_or_missing_observations(inputs):
    resources, trace = inputs
    # BA1 has just 20 complete windows. Its second slowest one determines p95.
    for i in range(20, 1204):
        trace["ba1"][str(i)] = _row(None, None)
    for i in range(2):
        resources["evaluation"]["ba1"][str(i)] = [_FRAME + 1, 0]
    # HF2 has expensive observations without a complete window.
    for i in range(26):
        trace["hf2"][str(i)] = _row(1012, None)
        resources["evaluation"]["hf2"][str(i)] = [_FRAME + 1, 1]
    for key in trace["wn4"]:
        trace["wn4"][key] = _row(None, None)
    result = run.report(resources, trace)
    assert result["veto"] == ["ba1_complete_p95", "hf2_all_p95", "wn4_no_complete"]
    wn4 = result["banks"]["wn4"]
    assert wn4["no_vad"] == wn4["all"]["n"] == 384
    empty = dict(p50=None, p95=None, p99=None, max=None, total=0)
    assert wn4["signal_frames"] == dict(n=0, **empty)
    assert wn4["complete"] == dict(n=0, wall_ns=empty, cpu_ns=empty)


@pytest.mark.parametrize(
    "fault",
    ["missing", "extra", "bank", "bank_rows", "wrong_key", "shared_hole", "training"],
)
def test_exact_resource_inventory(inputs, fault):
    resources, trace = inputs
    costs = resources["evaluation"]
    code = "inventory"
    if fault == "missing":
        del resources["fitting"]
    elif fault == "extra":
        resources["cold"] = [1, 2]
    elif fault == "bank":
        del costs["wn4"]
        del trace["wn4"]
    elif fault == "training":
        resources["training"].pop()
        code = "training"
    else:
        code = "cases"
        if fault == "wrong_key":
            costs["hf2"]["canary"] = costs["hf2"].pop("0")
        elif fault == "shared_hole":
            del costs["hf2"]["0"]
            del trace["hf2"]["0"]
        else:
            costs["ba1"] = list(costs["ba1"].values())
    with pytest.raises(Invalid, match=f"^ks827_{code}$"):
        run.report(resources, trace)


@pytest.mark.parametrize(
    "field, value, code",
    [
        ("load_ns", True, "resource"),
        ("prepare_ns", 0, "resource"),
        ("rss_kib", 1.0, "resource"),
        ("rss_kib", -1, "resource"),
        ("fitting", [6142, 8745], "fitting"),
        ("fitting", [6143, 8744], "fitting"),
        ("fitting", [6143, True], "elapsed"),
        ("training", [1, -1], "elapsed"),
        ("training", [True, 0], "elapsed"),
        ("evaluation", [0, 20], "elapsed"),
        ("evaluation", (1, 2), "elapsed"),
        ("evaluation", [10, 3.0], "elapsed"),
        ("evaluation", [1], "elapsed"),
        ("evaluation", [1, 0, 0], "elapsed"),
    ],
)
def test_invalid_or_inconsistent_cost(inputs, field, value, code):
    resources, trace = inputs
    if field == "training":
        resources[field][-1] = value
    elif field == "evaluation":
        trace["wn4"]["383"] = _row(None, None)
        resources[field]["wn4"]["383"] = value
    else:
        resources[field] = value
    with pytest.raises(Invalid, match=f"^ks827_{code}$"):
        run.report(resources, trace)


@pytest.mark.parametrize(
    "change, code",
    [
        (dict(vad=False), "frame"),
        (dict(vad=-1), "frame"),
        (dict(p12=True), "frame"),
        (dict(vad=1024), "frame"),
        (dict(tick=13.0), "window"),
        (dict(tick=12), "window"),
        (dict(tick=14), "window"),
        (dict(vad=None), "window"),
        (dict(vad=1012, tick=1025), "window"),
        (dict(score=float("nan")), "window"),
        (dict(features=None), "window"),
        (dict(tick=None), "absent"),
        (dict(tick=None, score=None, features=None, p12=13), "absent"),
        (dict(unknown="canary"), "trace"),
    ],
)
def test_clock_cannot_invent_or_drop_a_complete_window(inputs, change, code):
    resources, trace = inputs
    trace["wn4"]["383"].update(change)
    with pytest.raises(Invalid, match=f"^ks827_{code}$"):
        run.report(resources, trace)
