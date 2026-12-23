"""KS845. Paired synthetic clocks, full inventories, no models or audio."""

from copy import deepcopy
from itertools import product
import math

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import segmental_grid as grid
import ssl_temporal_deltas as study
import template_prefix_run as banks
import test_segmental_ba1

ba1 = test_segmental_ba1.grid
F = 1280
OLD, NEW = 0.5, 1.0
PLUS = math.nextafter(NEW, math.inf)
OFF = "tune-0-001-0"
HELD = "holdout-0-001-0"


@pytest.fixture(scope="module")
def cases(ba1):
    hf2 = {
        e.key: dict(
            role=e.group,
            family=e.intent,
            onset=32 * F,
            end=41 * F,
            pcm_sha256=sha(e.key.encode()),
        )
        for e in grid.hf2.fw.grid()
    }
    wn4 = {}
    for v, f, r, p in product(
        range(4), grid.wn4.FAMILIES, grid.wn4.ROLES, grid.wn4.PROFILES
    ):
        k = f"wn-{v}-{f}-{r}-{p}"
        wn4[k] = dict(
            key=k,
            role=r,
            family=f,
            onset=26 * F,
            end=35 * F,
            pcm_sha256=sha(k.encode()),
        )
    return dict(ba1=ba1, hf2=hf2, wn4=wn4)


@pytest.fixture
def traces(cases):
    original = {
        name: {
            k: dict(
                pcm=sha(k.encode()) if name != "ba1" else sha(("raw-" + k).encode()),
                p12=None,
                vad=None,
                tick=None,
                features=None,
                score=None,
            )
            for k in rows
        }
        for name, rows in cases.items()
    }
    return original, {
        name: {k: r.copy() for k, r in rows.items()} for name, rows in original.items()
    }


def _read(traces, name, key, tick, a, b, p12=None):
    for trace, score, tag in zip(traces, (a, b), ("means", "full"), strict=True):
        trace[name][key].update(
            p12=p12, vad=tick - 13, tick=tick, score=score, features=sha(tag.encode())
        )


def _check(cases, traces):
    return study.compare(cases, *traces, OLD, NEW)


def test_full_pair_and_reversed_keys_match_the_ks825_marginals(cases, traces):
    _read(traces, "ba1", HELD, 31, OLD, PLUS)
    _read(traces, "ba1", "holdout-0-003-0", 66, 0.51, NEW)
    # A P12 first at onset preempts both in-window predictions.
    _read(traces, "ba1", OFF, 31, 0.51, PLUS, 30)
    # A new premature alert can also preempt an existing timely P12.
    _read(traces, "ba1", "tune-1-001-0", 30, OLD, PLUS, 31)
    for trace in traces:
        trace["ba1"]["tune-2-001-0"]["p12"] = 31
    _read(traces, "hf2", "hf2-0-00-0", 51, OLD, PLUS, 52)
    _read(traces, "wn4", "wn-0-room_off-direct-near", 30, 0.6, NEW)
    saved = deepcopy((cases, traces))
    result = _check(cases, traces)
    assert saved == (cases, traces)
    reversed_candidate = {
        n: dict(reversed(d.items())) for n, d in reversed(traces[1].items())
    }
    raw = encode(result)
    assert raw == encode(_check(cases, (traces[0], reversed_candidate)))
    assert b"tune-" not in raw and traces[0]["ba1"][OFF]["pcm"].encode() not in raw
    assert result["ba1"]["f02_holdout"]["n"] == 16
    assert (
        result["ba1"]["f02_holdout"]["lost"]
        == result["ba1"]["f02_holdout"]["gained"]
        == 1
    )
    focus = result["ba1"]["f02"]
    assert (
        focus["n"],
        focus["both"],
        focus["lost"],
        focus["gained"],
        focus["neither"],
    ) == (28, 1, 2, 1, 24)
    assert result["hf2"]["off"]["gained"] == 1
    assert result["wn4"]["requests"]["lost"] == 1 and result["wn4"]["off"]["lost"] == 0
    for name, n in (("ba1", 1204), ("hf2", 512), ("wn4", 384)):
        assert result[name]["all"]["n"] == n
        for trace, cut, direction in zip(
            traces, (OLD, NEW), ("lost", "gained"), strict=True
        ):
            rows = trace[name]
            first = {
                k: grid._first(
                    r["p12"],
                    r["tick"] if r["score"] is not None and r["score"] > cut else None,
                )
                for k, r in rows.items()
            }
            expected = banks._boundaries(name, cases[name], first, rows)
            assert result[name].keys() == expected.keys() | (
                {"f02"} if name == "ba1" else set()
            )
            for group, counts in expected.items():
                pair = result[name][group]
                assert pair["n"] == counts["n"]
                assert pair["both"] + pair[direction] == counts["union"]
        for pair in result[name].values():
            assert all(type(v) is int and v >= 0 for v in pair.values())
            for prefix in ("", "control_"):
                assert pair[prefix + "n"] == sum(
                    pair[prefix + x] for x in ("both", "lost", "gained", "neither")
                )


def test_controls_include_premature_late_and_shifts_of_existing_exposure(cases, traces):
    for v, (t, a, b, p12) in enumerate(
        [
            (26, OLD, PLUS, None),
            (45, 0.51, NEW, 55),
            (34, OLD, PLUS, 36),
            (46, 0.51, NEW, None),
        ]
    ):
        _read(traces, "wn4", f"wn-{v}-off-negated-near", t, a, b, p12)
    _read(traces, "wn4", "wn-0-off-cancel-near", 30, OLD, PLUS)
    _read(traces, "wn4", "wn-1-off-cancel-near", 36, OLD, PLUS, 40)
    _read(traces, "wn4", "wn-2-off-cancel-near", 36, OLD, PLUS, 36)
    _read(traces, "ba1", "guard-0-000-0", 30, OLD, PLUS)
    result = _check(cases, traces)
    assert result["wn4"]["negated"] == dict(
        n=64,
        both=1,
        gained=0,
        lost=1,
        neither=62,
        control_n=64,
        control_both=2,
        control_gained=1,
        control_lost=1,
        control_neither=60,
        control_advanced=1,
        control_delayed=1,
    )
    cancel = result["wn4"]["cancel"]
    assert cancel["control_gained"] == cancel["control_advanced"] == 1
    assert cancel["control_delayed"] == 0 and cancel["control_both"] == 2
    reverse = study.compare(cases, traces[1], traces[0], NEW, OLD)["wn4"]["cancel"]
    assert reverse["control_lost"] == reverse["control_delayed"] == 1
    assert reverse["control_gained"] == reverse["control_advanced"] == 0
    assert (
        result["wn4"]["requests"]["gained"]
        == result["wn4"]["requests"]["control_n"]
        == 0
    )
    assert result["ba1"]["prohibition"]["control_gained"] == 1
    assert result["ba1"]["prohibition"]["gained"] == 0
    assert result["ba1"]["all"]["control_gained"] == 1


def test_short_tail_and_equality_at_both_cuts_are_abstentions(cases, traces):
    for trace in traces:
        trace["ba1"][OFF].update(vad=cases["ba1"][OFF]["samples"] // F - 12)
    _read(traces, "ba1", HELD, 31, OLD, NEW)
    result = _check(cases, traces)
    assert result["ba1"]["all"]["neither"] == 1204
    assert result["ba1"]["controls"]["control_neither"] == 982


def test_reject_missing_or_extra_bank_and_even_jointly_lost_rows(cases, traces):
    a, b = traces
    for value in ({"ba1": {}}, b | dict(other={}), None):
        with pytest.raises(Invalid, match="^ks845_banks$"):
            _check(cases, (a, value))
    b["ba1"].pop(OFF)
    with pytest.raises(Invalid, match="^ks845_inventory$"):
        _check(cases, traces)
    a["ba1"].pop(OFF)
    partial = cases["ba1"].copy()
    partial.pop(OFF)
    with pytest.raises(Invalid, match="^ks845_inventory$"):
        _check(cases | dict(ba1=partial), traces)


def test_thresholds_are_finite_nonnegative_floats(cases, traces):
    for bad in (True, 1, -0.1, float("nan"), float("inf")):
        for pair in ((OLD, bad), (bad, NEW)):
            with pytest.raises(Invalid, match="^ks845_cut$"):
                study.compare(cases, *traces, *pair)


@pytest.mark.parametrize(
    "change",
    [
        dict(pcm="b" * 64),
        dict(p12=31.0),
        dict(p12=None),
        dict(vad=False),
        dict(tick=13.0),
        dict(tick=14, vad=1),
    ],
)
def test_same_wave_and_clock_necessary_even_without_an_alert(cases, traces, change):
    _read(traces, "ba1", HELD, 13, OLD, NEW, 31)
    traces[1]["ba1"][HELD].update(change)
    with pytest.raises(Invalid, match="^ks845_identity$"):
        _check(cases, traces)


@pytest.mark.parametrize(
    "change,reason",
    [
        (dict(pcm="A" * 64), "identity"),
        (dict(p12=11), "clock"),
        (dict(vad=-1), "clock"),
        (dict(vad=None), "clock"),
        (dict(vad=110, tick=123), "clock"),
        (dict(tick=39), "clock"),
        (dict(tick=None, score=None, features=None), "short"),
        (dict(features=None), "mask"),
        (dict(score=None), "mask"),
        (dict(score=False), "mask"),
        (dict(score=math.inf), "mask"),
        (dict(features="bad"), "mask"),
        (dict(extra="x"), "fields"),
    ],
)
def test_shared_malformed_signals_fail_closed(cases, traces, change, reason):
    _read(traces, "ba1", OFF, 40, OLD, NEW)
    for trace in traces:
        trace["ba1"][OFF].update(change)
    with pytest.raises(Invalid, match=f"^ks845_{reason}$"):
        _check(cases, traces)


def test_no_unclocked_score_and_no_reused_pcm(cases, traces):
    a, b = traces
    b["ba1"][OFF]["score"] = 0.0
    with pytest.raises(Invalid, match="^ks845_mask$"):
        _check(cases, traces)
    b["ba1"][OFF]["score"] = None
    for trace in traces:
        trace["ba1"][HELD]["pcm"] = trace["ba1"][OFF]["pcm"]
    with pytest.raises(Invalid, match="^ks845_identity$"):
        _check(cases, traces)


@pytest.mark.parametrize("name", ["wn4", "hf2"])
def test_matching_readers_cannot_replace_a_case_digest(cases, traces, name):
    last = next(reversed(cases[name]))
    for trace in traces:
        trace[name][last]["pcm"] = "e" * 64
    with pytest.raises(Invalid, match="^ks845_identity$"):
        _check(cases, traces)


def test_hf2_tail_and_p12_are_independent_lower_bounds_on_wave_duration(cases, traces):
    key = "hf2-0-00-0"
    for trace in traces:
        trace["hf2"][key]["vad"] = 68  # closes at the guaranteed 41+40
    with pytest.raises(Invalid, match="^ks845_short$"):
        _check(cases, traces)
    for trace in traces:
        trace["hf2"][key].update(vad=80, p12=93)
    with pytest.raises(Invalid, match="^ks845_short$"):
        _check(cases, traces)
