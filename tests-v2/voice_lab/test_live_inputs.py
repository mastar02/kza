"""BA14. Commitments, timings, provenance and failure cases on invented data."""

from copy import deepcopy

import pytest

import live_inputs as data
from experiment import Invalid
from test_rearm_proof import bits


def test_order_is_reversed_by_whole_arm_and_bank_without_a_blind_split():
    names = list(data.paths())
    assert len(names) == len(set(names)) == 54
    assert names[:3] == ["forward-tune-current" + x for x in data.cache.RUN]
    assert names[-3:] == ["reverse-tune-current" + x for x in data.cache.RUN]
    assert names[27:30] == ["reverse-holdout-veto" + x for x in data.cache.RUN]
    assert all("blind" not in name for name in names)
    assert [name.removeprefix("forward-") for name in names[:27:3]] == [
        name.removeprefix("reverse-") for name in reversed(names[27::3])
    ]


@pytest.mark.parametrize(
    "bad",
    [
        b"0.00 2.00 0.00 4500",
        b"1800.01 2.00 0.00 4500",
        b"1.00 0.00 0.00 4500",
        b"1.00 2.00 -0.00 4500",
        b"NaN 2.00 0.00 1",
        b"60.21 1.00 0.90 0",
        b"60.21 1.00 0.90 12.12",
        b"0.11 0.25 0.22 11 0",
        b"0.11 0.25 0.22",
        b"0.11 0.25 0.22 0101",
    ],
)
def test_only_the_four_gnu_time_outputs_are_accepted(bad):
    assert data.costs(b"133.47 243.22 0.00 4500\n") == dict(
        wall_s=133.47, user_s=243.22, system_s=0.0, max_rss_kib=4500
    )
    with pytest.raises(Invalid):
        data.costs(bad)


def _side(arm="observe", native=False):
    side = dict.fromkeys(data.guard.SIDECAR)
    policy = dict(settle_ms=0)
    side.update(
        policy=policy,
        mode="read",
        trace_wake_timing="recorded_native_ms",
        replay_lookup_sum_ms=0.6,
    )
    if arm != "current":
        policy.update(probe_subordinate=True)
        if not native:
            policy.update(probe_screen=arm)
            side[data.REPORT] = dict(
                schema="nexa-ba14-synthetic-v1",
                cases=[{}],
                production_authorized_by_report=False,
            )
    if native:
        side.update(
            mode="write", trace_wake_timing="native_ms", replay_lookup_sum_ms=None
        )
    return side


@pytest.mark.parametrize(
    "arm,native",
    [("current", False), ("observe", False), ("veto", False), ("observe", True)],
)
def test_no_input_mutation_and_no_accidental_fallback_to_the_ordinary_path(arm, native):
    side = _side(arm, native)
    before = deepcopy(side)
    projected, meter = data._sidecar(side, arm, native)
    assert side == before
    assert set(projected) == data.guard.SIDECAR and projected["policy"] == dict(
        settle_ms=0
    )
    assert projected["mode"] == "read"
    assert projected["trace_wake_timing"] == "recorded_native_ms"
    if native:
        assert projected["replay_lookup_sum_ms"] == 0
    assert meter == (None if native or arm == "current" else [{}])
    for other in data.home.ARMS:
        if other != arm:
            with pytest.raises(Invalid):
                data._sidecar(side, other, native)


@pytest.mark.parametrize(
    "path,bad",
    [
        ("policy.probe_subordinate", 1),
        ("policy.probe_subordinate", False),
        ("policy.probe_screen", "veto"),
        ("policy", []),
        ("unknown", 0),
        (data.REPORT + ".schema", "v1"),
        (data.REPORT + ".other", 0),
        (data.REPORT + ".production_authorized_by_report", 0),
        (data.REPORT + ".production_authorized_by_report", True),
        (data.REPORT, []),
    ],
)
def test_policy_identity_including_strict_boolean_and_closed_report(path, bad):
    side = _side()
    parts = path.split(".")
    target = side
    for part in parts[:-1]:
        target = target[part]
    target[parts[-1]] = bad
    with pytest.raises(Invalid):
        data._sidecar(side, "observe", False)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("mode", "read"),
        ("replay_lookup_sum_ms", 0),
        ("trace_wake_timing", "recorded_native_ms"),
    ],
)
def test_cannot_rescore_a_replay_as_native(field, bad):
    side = _side(native=True)
    side[field] = bad
    with pytest.raises(Invalid, match="native_timing"):
        data._sidecar(side, "observe", True)


def _inputs():
    def _clock(first, last):
        scores = [
            dict(
                primary=bits(0.5),
                bank=bits(0.25),
                probe=bits(1.0),
                native_wake_ms=bits(ms),
            )
            for ms in (first, last)
        ]
        return data._clock(dict(waves=[dict(signal=dict(id="id"), scores=scores)]))

    now = _clock(1.5, 2.0)
    old = _clock(4.0, 0.125)
    events = dict(
        id=dict(
            trace=deepcopy(now["id"]),
            frames=2,
            max_wake_ms=2.0,
            clips=[dict(shadow_ms=5)],
            dropped=1,
        )
    )
    return events, now, old


def test_only_trace_time_and_peak_cost_are_mapped_on_a_copy():
    events, now, old = _inputs()
    before = deepcopy((events, now, old))
    adjusted = data.align(events, now, old)
    assert before == (events, now, old)
    assert adjusted == dict(
        id=dict(
            trace=[[0.5, 0.25, 4.0], [0.5, 0.25, 0.125]],
            max_wake_ms=4.0,
            frames=2,
            clips=[dict(shadow_ms=5)],
            dropped=1,
        )
    )
    adjusted["id"]["trace"][0][0] = 0.0
    assert before == (events, now, old)


@pytest.mark.parametrize(
    "which,what",
    [
        ("events", "missing"),
        ("events", "frames"),
        ("events", "max"),
        ("events", "empty"),
        ("trace", 0),
        ("trace", 1),
        ("trace", 2),
        ("now", 1),
        ("now", 2),
        ("old", 0),
        ("old", 1),
        ("old", "negative"),
        ("old", "nan"),
        ("old", "count"),
    ],
)
def test_clock_replacement_cannot_hide_other_drift(which, what):
    events, now, old = _inputs()
    if which == "events":
        if what == "missing":
            del now["id"]
        elif what == "frames":
            events["id"]["frames"] = 2.0
        elif what == "max":
            events["id"]["max_wake_ms"] = 2
        elif what == "empty":
            now["id"] = old["id"] = events["id"]["trace"] = []
            events["id"]["frames"] = 0
    else:
        dest = {"trace": events["id"]["trace"], "now": now["id"], "old": old["id"]}[
            which
        ]
        if what == "count":
            dest.pop()
        elif what == "negative":
            dest[0][2] = -0.01
        elif what == "nan":
            dest[0][2] = float("nan")
        else:
            dest[0][what] = 1.0
    with pytest.raises(Invalid, match="trace_"):
        data.align(events, now, old)


def test_duplicate_clock_key_is_a_hard_failure():
    wave = dict(signal=dict(id="fixture"), scores=[])
    with pytest.raises(Invalid, match="duplicate_trace"):
        data._clock(dict(waves=[wave, wave]))
