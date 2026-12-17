"""HF14-S. Adjacent synthetic v1 records only, with no files or services."""

from itertools import pairwise
import json

import pytest

from test_voice_boot import poll
from test_voice_health import encoded, error
import voice_boot as boot
import voice_boot_reasons as reasons
import voice_health as health


def check(*rows):
    series = encoded(rows)
    expected = boot.assess(series)
    actual = reasons.assess(series)
    n = len(rows) - 1
    passed = sum(
        boot.assess(encoded(pair))["last_pair_confirmed"] for pair in pairwise(rows)
    )
    assert actual["confirmed"] == passed
    assert actual["pairs"] == n and actual["polls"] == expected["polls"]
    assert actual["affected"] == actual["excluded"] == n - passed
    assert actual["interrupted_intervals"] == expected["interrupted_intervals"]
    assert actual["errors"] == expected["errors"] == sum(actual["error_polls"].values())
    assert actual["near_zero_only"] == actual["only"]["near_zero"]
    assert actual["near_zero_only"] == (
        actual["near_zero_only_shared"] + actual["near_zero_only_one_room"]
    )
    for bucket in (actual, actual["system"], *actual["rooms"].values()):
        assert bucket["multiple"] + sum(bucket["only"].values()) == bucket["affected"]
    return actual


def fault(row, room="hall", **counters):
    row["rooms"][room]["signal_faults"].update(counters)
    return row


def test_only_one_room_increases_on_every_pair_despite_healthy_transport():
    rows = [fault(poll(i * 1000), "escritorio", near_zero=25 + 3 * i) for i in range(9)]
    result = check(*rows)
    assert (
        result["clock_covered"] == result["excluded"] == result["near_zero_only"] == 8
    )
    assert result["near_zero_only_one_room"] == 8
    assert result["system"]["affected"] == result["multiple"] == 0
    for name, room in result["rooms"].items():
        assert room["fault_pairs"] == 8
        n = 8 if name == "escritorio" else 0
        assert room["affected"] == room["exclusive_near_zero"] == n
        assert room["reasons"]["near_zero"] == room["only"]["near_zero"] == n


def test_shared_exclusion_and_independent_local_causes_are_not_added_as_new_pairs():
    a, b, c, d, e = (poll(1000 * i) for i in range(5))
    for row in b, c, d, e:
        fault(row, "living", near_zero=2)
        fault(row, "hall", near_zero=1)
    for row in c, d, e:
        fault(row, "hall", near_zero=3)
        fault(row, "cocina", clipping=1)
    for row in d, e:
        fault(row, "living", near_zero=4, frozen=1, clipping=1)
        row["rooms"]["living"]["recoveries"] = 1
    result = check(a, b, c, d, e)
    assert (result["confirmed"], result["near_zero_only_shared"]) == (1, 1)
    assert result["near_zero_only_one_room"] == 0
    assert result["reasons"]["near_zero"] == 3 and result["multiple"] == 2
    assert result["overlap"]["clipping"]["near_zero"] == 2
    assert result["overlap"]["frozen"]["near_zero"] == 1
    assert result["overlap"]["near_zero"]["recoveries"] == 1
    hall, living = (result["rooms"][name] for name in ("hall", "living"))
    assert hall["only"]["near_zero"] == 2 and hall["overlap"] == {}
    assert hall["exclusive_near_zero"] == 0
    assert hall["shared_near_zero_only"] == living["shared_near_zero_only"] == 1
    assert living["overlap"]["clipping"]["near_zero"] == 1
    assert living["overlap"]["frozen"]["recoveries"] == 1


@pytest.mark.parametrize("name", health.SIGNAL_FAULTS)
def test_history_and_increments_are_different(name):
    rows = [fault(poll(1000 * i), **{name: n}) for i, n in enumerate((3, 3, 4, 4))]
    result = check(*rows)
    assert result["confirmed"] == 2 and result["only"][name] == 1


@pytest.mark.parametrize(
    "gap,reason", [(499, "short_gap"), (500, None), (1500, None), (1501, "long_gap")]
)
def test_clock_limits_do_not_attribute_fault_deltas_through_a_gap(gap, reason):
    result = check(poll(0), fault(poll(gap), near_zero=1))
    assert result["near_zero_only"] == int(reason is None)
    assert (
        result["clock_covered"]
        == result["rooms"]["hall"]["fault_pairs"]
        == int(reason is None)
    )
    if reason is not None:
        assert result["system"]["only"][reason] == 1


def test_error_discards_both_neighbors_and_never_bridges_the_gap():
    rows = [
        poll(0),
        error(1000) | {"cause": "audio_rpc"},
        error(2000) | {"cause": "restart"},
        fault(poll(3000), near_zero=15),
        fault(poll(4000), near_zero=15),
        fault(poll(5000), near_zero=16),
    ]
    result = check(*rows)
    assert result["only"]["poll_error"] == result["interrupted_intervals"] == 3
    assert result["error_polls"] == {"audio_rpc": 1, "restart": 1}
    assert result["near_zero_only"] == result["confirmed"] == 1
    assert result["rooms"]["hall"]["fault_pairs"] == 2
    assert result["rooms"]["cocina"]["affected"] == 0
    assert check(error(0))["pairs"] == 0


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("audio_ms", 12000, "audio_clock_stalled"),
        ("audio_ms", 11999, "audio_uptime_regression"),
        ("brain_ms", 600, "brain_short_uptime"),
    ],
)
def test_broken_clocks_hide_new_events_without_becoming_signal_faults(
    field, value, reason
):
    b = fault(poll(1000, **{field: value}), near_zero=3)
    b["audio"]["utterances_lagged"] = 1
    b["rooms"]["hall"]["recoveries"] = 1
    r = check(poll(0), b)
    assert r["system"]["only"][reason] == 1
    assert r["clock_covered"] == r["rooms"]["hall"]["affected"] == 0
    assert r["interrupted_intervals"] == int(reason != "audio_clock_stalled")


def test_long_gap_restart_and_counter_regression_are_all_visible():
    a = poll(0)
    a["brain"]["voice_failed"] = 1
    b = fault(poll(2000, audio_ms=900), near_zero=6)
    r = check(a, b)
    for key in ("long_gap", "audio_uptime_regression", "brain_counter_regression"):
        assert r["reasons"][key] == 1
    assert r["reasons"]["near_zero"] == 0
    assert r["multiple"] == 1


@pytest.mark.parametrize(
    "service,key",
    [
        ("audio", "utterances_dropped"),
        ("audio", "utterances_lagged"),
        ("brain", "stream_losses"),
        ("brain", "subscribe_failures"),
    ],
)
def test_transport_losses_overlap_signal_but_do_not_disable_future_confirmation(
    service, key
):
    a = poll(0)
    b, c = (fault(poll(1000 * i), near_zero=3) for i in (1, 2))
    b[service][key] = c[service][key] = 2
    b["rooms"]["hall"]["dropped"] = c["rooms"]["hall"]["dropped"] = 1
    r = check(a, b, c)
    assert r["confirmed"] == 1 and r["near_zero_only"] == 0
    assert r["reasons"][key] == r["reasons"]["dropped"] == 1
    assert r["rooms"]["hall"]["overlap"]["dropped"]["near_zero"] == 1
    b[service][key] = c[service][key] = health.MAX_UINT
    r = check(a, b, c)
    assert r["reasons"][key + "_saturated"] == 2 and r["confirmed"] == 0
    assert key not in r["reasons"]


def test_telemetry_outside_the_boot_contract_is_not_a_new_gate():
    a, b, c = (poll(i * 1000) for i in range(3))
    for i, row in enumerate((a, b, c)):
        row["audio"].update(capture_xruns=i, ring_overruns=i, watchdog_reboots=i)
        row["rooms"]["hall"].update(dropped=health.MAX_UINT, recoveries=health.MAX_UINT)
    fault(c, near_zero=1)
    r = check(a, b, c)
    assert r["confirmed"] == r["near_zero_only"] == 1
    assert r["transport_context"] == dict(
        capture_xruns=2, ring_overruns=2, watchdog_reboots=2
    )


@pytest.mark.parametrize(
    "field,value,key",
    [
        ("listeners", 0, "no_listener"),
        ("listeners", 2, "multiple_listeners"),
        ("connected", False, "disconnected"),
        ("audio_state", 2, "audio_not_ok"),
        ("brain_state", 3, "brain_not_ok"),
    ],
)
def test_global_eligibility_is_not_copied_to_four_rooms(field, value, key):
    a = poll(0, **{field: value})
    b = fault(poll(1000), near_zero=1)
    r = check(a, b)
    assert r["near_zero_only"] == 0
    assert r["system"]["only"][key] == 1
    assert r["rooms"]["hall"]["only"]["near_zero"] == 1
    assert r["rooms"]["hall"]["exclusive_near_zero"] == 0
    assert r["rooms"]["living"]["affected"] == 0


@pytest.mark.parametrize(
    "field,value,key",
    [
        ("age_ms", 2000, "expired"),
        ("age_ms", None, "unknown_age"),
        ("signal", False, "no_signal"),
        ("stale", True, "stale"),
        ("bad", True, "playback_degraded"),
        ("state", 3, "state_recovering"),
    ],
)
def test_each_snapshot_endpoint_counts_once_despite_two_bad_observations(
    field, value, key
):
    a, b = poll(0), fault(poll(1000), near_zero=2)
    for row in a, b:
        row["rooms"]["hall"][field] = value
    r = check(a, b)
    assert r["reasons"][key] == 1 and r["near_zero_only"] == 0
    assert r["rooms"]["hall"]["multiple"] == 1


@pytest.mark.parametrize(
    "reason",
    [
        "missing",
        "missing_faults",
        "muted",
        "mute_boundary",
        "frames_stalled",
        "frames_saturated",
        "room_counter_reset",
        "fault_reset",
        "inconsistent_fault_delta",
    ],
)
def test_unusable_room_excludes_its_deltas_but_not_observations_in_another_room(reason):
    a, b = poll(0), fault(poll(1000), near_zero=1)
    old, new = a["rooms"]["hall"], b["rooms"]["hall"]
    fault(b, "living", frozen=1)
    if reason == "missing":
        del a["rooms"]["hall"]
    elif reason == "missing_faults":
        del old["signal_faults"]
    elif reason == "muted":
        old["state"] = new["state"] = 4
    elif reason == "mute_boundary":
        new["state"] = 4
    elif reason == "frames_stalled":
        new["frames"] = old["frames"]
        fault(b, near_zero=0)
    elif reason == "frames_saturated":
        new["frames"] = health.MAX_UINT
        fault(b, near_zero=health.MAX_UINT)
    elif reason == "room_counter_reset":
        old["detected"] = 1
    elif reason == "fault_reset":
        fault(a, frozen=1)
    else:
        fault(b, clipping=12, near_zero=1)
    r = check(a, b)
    assert r["rooms"]["hall"]["only"][reason] == 1
    assert r["rooms"]["hall"]["fault_pairs"] == r["reasons"]["near_zero"] == 0
    assert r["rooms"]["living"]["only"]["frozen"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        b"",
        b'{"v":1,"ms":1,"ms":1,"error":true}\n',
        encoded([poll(0), poll(0)]),
        encoded([poll(0), poll(1000, listeners=True)]),
        encoded([poll(0), poll(1000, secret="private-marker")]),
        b"\xff",
    ],
)
def test_invalid_series_fail_closed_with_opaque_error(bad):
    with pytest.raises(ValueError, match="^invalid voice boot evidence$"):
        reasons.assess(bad)


def test_summary_contains_only_counters_and_fixed_labels():
    a, b = poll(93000001001), poll(93000002001)
    a["audio"]["utterances_lagged"] = b["audio"]["utterances_lagged"] = 88888888
    result = check(a, b)

    def numeric(tree):
        if isinstance(tree, dict):
            return all(numeric(v) for v in tree.values())
        return type(tree) is int and 0 <= tree <= 1

    assert result["polls"] == 2
    assert numeric({k: v for k, v in result.items() if k != "polls"})
    assert set(result["rooms"]) == set(health.ROOMS)
    assert len(json.dumps(result)) < 8192


def test_signal_is_only_attributed_to_a_fresh_poll_and_is_separate_from_advancing_frames():
    a, b, c, d, e = (poll(i * 1000) for i in range(5))
    a["rooms"]["hall"].update(stale=True, signal=False)
    c["rooms"]["hall"].update(signal=False)
    for row in (d, e):
        fault(row, frozen=1)
    del e["rooms"]["hall"]["signal_faults"]
    result = check(a, b, c, d, e)
    hall = result["rooms"]["hall"]
    assert hall["only"]["stale"] == 1
    assert hall["reasons"]["no_signal"] == 2
    assert hall["fresh_advancing_pairs"] == 3
    assert hall["fresh_advancing_with_fault"] == 1
    assert hall["overlap"]["frozen"]["no_signal"] == 1
    assert hall["only"]["missing_faults"] == 1


def test_a_rearmed_counter_requires_a_new_baseline():
    a, b, c, d = (poll(i * 1000) for i in range(4))
    fault(a, near_zero=100)
    fault(c, near_zero=1)
    fault(d, near_zero=1)
    r = check(a, b, c, d)
    assert r["only"]["fault_reset"] == r["near_zero_only"] == r["confirmed"] == 1
    assert r["rooms"]["hall"]["fault_pairs"] == 2


def test_one_poll_limit_and_stable_size_on_long_error_series():
    short = reasons.assess(encoded([error(0), error(1000)]))
    series = encoded(error(1000 * i) for i in range(health.MAX_ROWS))
    r = reasons.assess(series)
    assert r["only"]["poll_error"] == r["pairs"] == health.MAX_ROWS - 1
    assert r["clock_covered"] == r["confirmed"] == 0
    assert len(json.dumps(r)) <= len(json.dumps(short)) + 64
    with pytest.raises(ValueError, match="^invalid voice boot evidence$"):
        reasons.assess(series + encoded([error(1000 * health.MAX_ROWS)]))


def test_if_boot_changes_its_policy_the_diagnosis_does_not_invent_a_reason(monkeypatch):
    monkeypatch.setattr(boot, "_stable", lambda before, after: False)
    with pytest.raises(ValueError, match="^invalid voice boot evidence$"):
        reasons.assess(encoded([poll(0), poll(1000)]))
