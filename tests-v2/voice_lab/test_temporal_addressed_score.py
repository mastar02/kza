"""HX876. Invented clocks on the full synthetic BA15 grid, without models."""

from copy import deepcopy
import math

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import temporal_addressed_score as study
from test_addressed_effects import _manifest

FRAME, N = 1280, 120
CUT = 1.25
PLUS = math.nextafter(CUT, math.inf)
FEATURES = sha(b"synthetic temporal features")


def _id(item=0, voice=0, profile=0):
    return f"blind-{40 + voice}-{item:03}-{profile}"


@pytest.fixture(scope="module")
def catalog():
    return {
        k: c | dict(onset=30 * FRAME, end=54 * FRAME, samples=N * FRAME)
        for k, c in _manifest()
    }


@pytest.fixture
def data(catalog):
    cases = {k: c.copy() for k, c in catalog.items()}
    facts = {
        k: dict(pcm=sha(("raw " + k).encode()), p12=None, published=False)
        for k in cases
    }
    trace = {
        k: dict(pcm=f["pcm"], vad=None, tick=None, score=None, features=None)
        for k, f in facts.items()
    }
    return cases, facts, trace


def _alerts(data, key, p12=None, temporal=None, *, score=PLUS, published=False):
    """The fixture accepts the final alert time, one frame after model close."""
    _, facts, trace = data
    facts[key].update(p12=p12, published=published)
    if temporal is not None:
        trace[key].update(
            vad=temporal - 14, tick=temporal - 1, features=FEATURES, score=score
        )


def _balance(panel):
    n = panel["n"]
    assert panel["no_vad"] + panel["short_window"] + panel["window"] == n
    for arm in ("p12", "temporal", "union"):
        old, now = panel["p12"], panel[arm]
        assert now["any"] == now["premature"] + now["timely"] + now["late"] <= n
        assert now["any"] == old["any"] + now["any_added"] - now["any_lost"]
        assert (
            now["timely"] == old["timely"] + now["timely_gained"] - now["timely_lost"]
        )
        assert (
            now["earlier"] + now["later"] + now["tied"] == now["any"] - now["any_added"]
        )
        assert all(type(v) is int and 0 <= v <= n for v in now.values())
    assert panel["union"]["any_lost"] == panel["union"]["later"] == 0


def test_inventory_voice_profile_slices_and_unpublished_have_fixed_denominators(data):
    cases, facts, trace = data
    for k, c in cases.items():
        facts[k]["published"] = c["profile"] == "pause"
    _alerts(data, _id(0, 2, 2), temporal=31, published=True)
    _alerts(data, _id(3, 3, 1), temporal=31)
    _alerts(data, _id(6), temporal=31)
    saved = deepcopy(data)
    out = study.report(*data, CUT)
    assert data == saved
    raw = encode(out)
    assert raw == encode(study.report(cases, facts, dict(reversed(trace.items())), CUT))
    assert not any(
        x.encode() in raw
        for x in (_id(), cases[_id()]["voice"], FEATURES, facts[_id()]["pcm"])
    )
    assert out["veto"] == dict(temporal=[], union=[])
    sizes = dict(
        all=1152,
        request=192,
        off=64,
        f02=16,
        controls=960,
        negated=192,
        cancelled=192,
        quoted=192,
        confusable=192,
        omitted=192,
    )
    assert set(out["by_profile"]) == {"near", "far", "pause", "overlap"}
    assert set(out["by_voice"]) == {"0", "1", "2", "3"}
    for table in (
        out["groups"],
        *out["by_profile"].values(),
        *out["by_voice"].values(),
    ):
        assert table.keys() == sizes.keys()
        for key, panel in table.items():
            assert panel["n"] == sizes[key] // (1 if table is out["groups"] else 4)
            assert panel["published"] + panel["unpublished"]["n"] == panel["n"]
            assert panel["unpublished"]["published"] == 0
            _balance(panel)
            _balance(panel["unpublished"])
    assert out["groups"]["request"]["temporal"]["timely"] == 3
    assert out["groups"]["off"]["temporal"]["timely"] == 2
    assert out["groups"]["off"]["unpublished"]["union"]["timely"] == 1
    assert out["by_voice"]["2"]["f02"]["union"]["timely"] == 1
    assert out["by_profile"]["pause"]["f02"]["union"]["timely"] == 1
    assert out["by_profile"]["pause"]["all"]["unpublished"]["n"] == 0
    assert out["groups"]["f02"]["unpublished"]["temporal"]["timely"] == 0


def test_union_credits_first_only_and_lost_timely_requests_survive_net_gains(data):
    times = ((31, 30), (30, 31), (55, 54), (54, None), (None, 31), (31, 31), (31, 54))
    for i, (p12, temporal) in enumerate(times):
        _alerts(data, _id(0, *divmod(i, 4)), p12, temporal)
    out = study.report(*data, CUT)
    panel = out["groups"]["f02"]
    _balance(panel)
    assert panel["p12"]["timely"] == 4
    assert panel["p12"]["late"] == panel["p12"]["premature"] == 1
    assert panel["temporal"] == dict(
        any=6,
        premature=1,
        timely=5,
        late=0,
        any_added=1,
        any_lost=1,
        timely_gained=3,
        timely_lost=2,
        earlier=2,
        later=2,
        tied=1,
    )
    assert panel["union"] == dict(
        any=7,
        premature=2,
        timely=5,
        late=0,
        any_added=1,
        any_lost=0,
        timely_gained=2,
        timely_lost=1,
        earlier=2,
        later=0,
        tied=4,
    )
    assert out["veto"] == dict(
        temporal=["lost_timely_request"], union=["lost_timely_request"]
    )


def test_strict_margin_short_windows_and_final_frame(data):
    cases, _, trace = data
    trace[_id(0)]["vad"] = N - 12
    _alerts(data, _id(1), temporal=N + 1)
    _alerts(data, _id(2), p12=N, temporal=N)
    _alerts(data, _id(3), p12=12, temporal=14)
    _alerts(data, _id(4), temporal=31, score=CUT)
    _alerts(data, _id(5), temporal=31, score=math.nextafter(CUT, -math.inf))
    _alerts(data, _id(6), temporal=31, score=-2.0)
    _alerts(data, _id(7), temporal=54)
    cases[_id(7)]["end"] -= 1
    out = study.report(*data, CUT)
    panel = out["groups"]["request"]
    _balance(panel)
    assert panel["window"] == 7 and panel["no_vad"] == 184
    assert panel["short_window"] == panel["tied_cut"] == panel["too_late"] == 1
    assert panel["temporal"]["premature"] == 1
    assert panel["temporal"]["late"] == 2
    assert panel["temporal"]["timely"] == 0
    assert panel["temporal"]["tied"] == panel["temporal"]["later"] == 1
    assert panel["union"]["any"] == 3
    assert all(
        reasons == ["no_request_gain", "no_f02_gain"]
        for reasons in out["veto"].values()
    )


def test_lack_of_gain_is_independent_for_requests_and_literal(data):
    _alerts(data, _id(1), temporal=31)
    out = study.report(*data, CUT)
    assert all(reasons == ["no_f02_gain"] for reasons in out["veto"].values())
    _alerts(data, _id(), temporal=31)
    _alerts(data, _id(2), p12=31)
    _alerts(data, _id(3), p12=31)
    out = study.report(*data, CUT)
    assert out["veto"] == dict(
        temporal=["no_request_gain", "lost_timely_request"], union=[]
    )


def test_negated_cancelled_and_unaddressed_control_vetoes_use_all_times(data):
    _alerts(data, _id(), temporal=31)
    _alerts(data, _id(12), p12=31, temporal=31)
    _alerts(data, _id(24), p12=31, temporal=32)
    assert study.report(*data, CUT)["veto"] == dict(temporal=[], union=[])
    _alerts(data, _id(36), p12=60, temporal=60)
    _alerts(data, _id(48), p12=31, temporal=31)
    _alerts(data, _id(60), p12=15, temporal=16)
    blocked = ["temporal_quoted", "temporal_confusable", "temporal_omitted"]
    out = study.report(*data, CUT)
    assert out["veto"] == dict(temporal=blocked, union=[])
    _alerts(data, _id(13), temporal=55, published=True)
    _alerts(data, _id(25), p12=21, temporal=20)
    out = study.report(*data, CUT)
    reasons = ["added_control", "advanced_control"]
    assert out["veto"] == dict(temporal=reasons + blocked, union=reasons)
    controls = out["groups"]["controls"]
    assert controls["union"]["any_added"] == controls["union"]["earlier"] == 1
    assert controls["unpublished"]["union"]["any_added"] == 0
    assert out["groups"]["negated"]["temporal"]["late"] == 1
    assert out["groups"]["cancelled"]["temporal"]["premature"] == 1


@pytest.mark.parametrize("cut", [0, True, None, -0.1, math.inf, math.nan])
def test_cut_must_be_a_calibrated_nonnegative_float(data, cut):
    with pytest.raises(Invalid, match="^hx876_cut$"):
        study.report(*data, cut)


@pytest.mark.parametrize(
    "column,patch,reason",
    [
        (0, {"voice_index": True}, "addressed_label"),
        (0, {"item": 1}, "addressed_label"),
        (0, {"profile": "near"}, "addressed_label"),
        (0, {"category": "request"}, "addressed_label"),
        (0, {"onset": 54 * FRAME}, "hx876_cases"),
        (0, {"samples": N * FRAME + 1}, "hx876_frames"),
        (1, {"published": 1}, "hx876_fields"),
        (1, {"unexpected": True}, "hx876_fields"),
        (1, {"p12": 11}, "hx876_clock"),
        (1, {"p12": 12.0}, "hx876_clock"),
        (1, {"p12": N + 1}, "hx876_clock"),
        (1, {"p12": True}, "hx876_clock"),
        (1, {"pcm": "b" * 64}, "hx876_pcm"),
        (2, {"p12": None}, "hx876_fields"),
        (2, {"pcm": "c" * 64}, "hx876_pcm"),
        (2, {"vad": False}, "hx876_clock"),
        (2, {"vad": -1}, "hx876_clock"),
        (2, {"vad": N}, "hx876_clock"),
        (2, {"tick": 30.0}, "hx876_clock"),
        (2, {"tick": None}, "hx876_clock"),
        (2, {"tick": 31}, "hx876_clock"),
        (2, {"features": "f" * 63}, "hx876_margin"),
        (2, {"features": None}, "hx876_margin"),
        (2, {"score": 1}, "hx876_margin"),
        (2, {"score": math.nan}, "hx876_margin"),
        (2, {"score": math.inf}, "hx876_margin"),
    ],
)
def test_last_wave_must_match_both_facts_and_trace(data, column, patch, reason):
    key = next(reversed(data[0]))
    _alerts(data, key, temporal=31)
    data[column][key].update(patch)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        study.report(*data, CUT)


@pytest.mark.parametrize(
    "bad",
    ["order", "missing", "extra", "false_window", "duplicate", "digest", "partial"],
)
def test_inventory_and_abstention_masks_fail_closed(data, bad):
    cases, facts, trace = data
    key = next(reversed(cases))
    expected = "hx876_inventory"
    if bad == "order":
        cases[_id()] = cases.pop(_id())
        expected = "addressed_label"
    elif bad == "missing":
        facts.pop(key)
    elif bad == "extra":
        trace["synthetic extra"] = trace[key]
    elif bad == "false_window":
        trace[key].update(vad=0)
        expected = "hx876_clock"
    elif bad in ("duplicate", "digest"):
        facts[key]["pcm"] = trace[key]["pcm"] = (
            facts[_id()]["pcm"] if bad == "duplicate" else "z" * 64
        )
        expected = "hx876_pcm"
    else:
        trace[key].update(vad=N - 1, features=FEATURES, score=PLUS)
        expected = "hx876_absent"
    with pytest.raises(Invalid, match=f"^{expected}$"):
        study.report(*data, CUT)


@pytest.mark.parametrize("key", [12, 24, 36, 48, 60])
def test_control_margin_at_last_tick_is_separately_vetoed(data, key):
    _alerts(data, _id(), temporal=31)
    _alerts(data, _id(key), temporal=N + 1)
    report = study.report(*data, CUT)
    controls = report["groups"]["controls"]
    assert controls["too_late"] == 1
    assert controls["temporal"]["any"] == 0
    for arm in ("union", "temporal"):
        assert report["veto"][arm] == ["unobserved_control_close"]


def test_last_emission_and_unobservable_close_preserve_p12_independently(data):
    cases, _, trace = data
    # f+13 = N-1 can still emit at exactly N, including an exact speech end.
    cases[_id()]["end"] = N * FRAME
    _alerts(data, _id(), temporal=N)
    _alerts(data, _id(12), p12=N, temporal=N + 1)
    _alerts(data, _id(24), temporal=N + 1, score=CUT)
    trace[_id(36)]["vad"] = N - 12  # Incomplete. Tick, features and score stay absent.
    out = study.report(*data, CUT)
    groups = out["groups"]
    assert groups["f02"]["temporal"]["timely_gained"] == 1
    assert groups["controls"]["temporal"]["any"] == 0
    assert groups["negated"]["too_late"] == groups["negated"]["union"]["tied"] == 1
    assert groups["cancelled"]["tied_cut"] == 1 and not groups["cancelled"]["too_late"]
    assert groups["quoted"]["short_window"] == 1 and not groups["quoted"]["window"]
    for reasons in out["veto"].values():
        assert reasons == ["unobserved_control_close"]


def test_complete_window_at_n_cannot_be_reported_as_no_score(data):
    key = _id(71, 3, 3)
    _alerts(data, key, temporal=N + 1, score=None)
    with pytest.raises(Invalid, match="^hx876_margin$"):
        study.report(*data, CUT)
