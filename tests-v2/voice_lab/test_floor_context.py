"""HF8. Only synthetic, cumulative watch_audio v1 counters."""

from io import BytesIO
import json

import pytest

import floor_context as hf8
from test_wake_context import add, encoded, error, series, without_faults
import voice_health as health
import wake_context as hf7


def mark(rows, index, room="escritorio", n=1):
    add(rows, index, room, scope="signal_faults", near_zero=n)


def assess(rows):
    raw = encoded(rows)
    result = hf8.summarize(BytesIO(raw))
    baseline = hf7.summarize(BytesIO(raw))["strict"]["windows"]
    assert result["polls"] == len(rows)
    assert result["signal_faults"] == "present"
    assert result["elapsed_ms"] == rows[-1]["ms"] - rows[0]["ms"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    comparable, windows = result["comparable"], result["windows"]
    for key, expected in (
        ("intervals", len(rows) - 1),
        ("observed_ms", result["elapsed_ms"]),
    ):
        assert (
            comparable[key] + sum(c[key] for c in result["excluded"].values())
            == expected
        )
        assert (
            windows[key] + sum(c[key] for c in result["lost"].values())
            == comparable[key]
        )
    assert tuple(result["rooms"]) == health.ROOMS
    for room, buckets in result["rooms"].items():
        assert tuple(buckets) == ("center", "before", "after", "both", "remote", "none")
        for key in ("intervals", "observed_ms"):
            assert sum(b[key] for b in buckets.values()) == windows[key]
            assert buckets["none"][key] == baseline[key]
        for key, n in windows["rooms"][room].items():
            if not key.endswith("_per_hour"):
                assert sum(b[key] for b in buckets.values()) == n
        for key, value in baseline["rooms"][room].items():
            assert buckets["none"][key] == value
        for label, b in buckets.items():
            assert b["no_vad_any"] <= b["no_vad_local"] <= b["detected"]
            assert b["near_zero_frames"] <= b["captured_frames"]
            assert b["near_zero_ms"] == 80 * b["near_zero_frames"]
            if label != "center":
                assert b["near_zero_frames"] == 0
            ms = b["observed_ms"]
            for metric in (
                "detected",
                "published",
                "silent",
                "no_vad_any",
                "no_vad_local",
            ):
                assert b[metric + "_per_hour"] == (
                    round(b[metric] * 3600000 / ms, 6) if ms else None
                )
    return result


def label(local, remote):
    # Low bit denotes the earlier delta, high bit the later one.
    return (
        "remote" if remote else "none",
        "before",
        "center",
        "center",
        "after",
        "both",
        "center",
        "center",
    )[local]


@pytest.mark.parametrize("local", range(8))
@pytest.mark.parametrize("remote", range(8))
def test_all_before_center_after_collisions_have_one_bin_per_room(local, remote):
    rows = series()
    for name, mask in (("escritorio", local), ("cocina", remote)):
        for index in (1, 2, 3):
            if mask & (1 << (index - 1)):
                mark(rows, index, name, index)
    add(rows, 1, detected=10)
    add(rows, 2, detected=3, silent=4, published=1)
    add(rows, 3, detected=20)
    report = assess(rows)
    assert report["windows"]["intervals"] == 1
    assert report["excluded"] == {}
    desk = report["rooms"]["escritorio"][label(local, remote)]
    assert desk["detected"] == desk["no_vad_any"] == 3
    assert desk["silent"] == 4 and desk["published"] == 1
    assert desk["frames"] == desk["captured_frames"] == 125
    assert desk["near_zero_frames"] == (2 if local & 2 else 0)
    assert desk["observed_ms"] == 10000
    assert report["rooms"]["cocina"][label(remote, local)]["intervals"] == 1
    assert report["rooms"]["living"][label(0, local | remote)]["intervals"] == 1


def test_irregular_cadence_remote_vad_and_edge_marks_reconcile_with_hf7():
    rows = series(
        ticks=[0, 10000, 19000, 30000, 40000, 50000, 60000, 70000, 80000, 90000]
    )
    # First and last deltas condition windows but are never themselves centers.
    for i in (1, 3, 9):
        mark(rows, i)
    mark(rows, 6, "hall")
    add(rows, 1, scope="guard", normal_voice=1)
    add(rows, 4, "living", scope="guard", normal_voice=1)
    add(rows, 2, "cocina", playback_frames=1)
    for i in range(1, 10):
        add(rows, i, detected=i, silent=i + 1, published=1)
    report = assess(rows)
    bins = report["rooms"]["escritorio"]
    assert bins["both"]["detected"] == 2
    assert bins["both"]["observed_ms"] == 9000
    assert bins["both"]["detected_per_hour"] == 800
    assert bins["both"]["no_vad_local"] == 0
    assert bins["center"]["observed_ms"] == 11000
    assert bins["center"]["near_zero_ms"] == 80
    assert bins["center"]["no_vad_local"] == 3
    assert bins["center"]["no_vad_any"] == 0
    assert bins["before"]["detected"] == 4
    assert bins["remote"]["detected"] == 5 + 6 + 7
    assert bins["after"]["detected"] == 8
    assert bins["none"]["intervals"] == 0
    assert report["no_playback_block"]["intervals"] == 5
    assert report["comparable"]["rooms"]["escritorio"]["near_zero_frames"] == 3
    assert report["windows"]["rooms"]["escritorio"]["near_zero_frames"] == 1
    assert report["lost"]["edge"]["detected"]["escritorio"] == 10


def test_full_event_counts_do_not_assume_coincidence_or_retroactive_exposure():
    rows = series(9)
    mark(rows, 0, n=5)
    mark(rows, 4, n=125)
    add(rows, 4, scope="guard", normal=-1)
    add(rows, 4, detected=2)
    add(rows, 5, silent=1)
    add(rows, 6, published=1)
    report = assess(rows)
    desk = report["rooms"]["escritorio"]
    assert (
        desk["center"]["near_zero_frames"] == desk["center"]["captured_frames"] == 125
    )
    assert desk["center"]["frames"] == 124
    assert desk["center"]["silent"] == desk["center"]["published"] == 0
    assert desk["before"]["silent"] == 1
    assert desk["none"]["published"] == 1
    assert report["comparable"]["rooms"]["escritorio"]["near_zero_frames"] == 125


@pytest.mark.parametrize("fault", ["clipping", "frozen"])
@pytest.mark.parametrize("room", ["escritorio", "hall"])
@pytest.mark.parametrize("index", [1, 2, 3])
def test_other_signal_fault_anywhere_keeps_the_veto(fault, room, index):
    rows = series()
    mark(rows, 2)
    add(rows, index, room, scope="signal_faults", **{fault: 1})
    result = assess(rows)
    assert result["windows"]["intervals"] == 0
    assert result["excluded"]["device_fault"]["intervals"] == 1


@pytest.mark.parametrize(
    "issue",
    [
        "missing_guard",
        "missing_room",
        "missing_faults",
        "unknown_age",
        "stale",
        "bad",
        "zero",
        "muted",
        "recoveries",
        "failed",
        "guard_drift",
        "guard_regression",
        "listeners",
        "audio_ms",
        "brain_ms",
        "signal_regression",
        "global",
        "restart",
        "saturated",
        "error",
    ],
)
def test_low_intervals_do_not_cover_a_gap_or_a_different_counter_failure(issue):
    rows = series()
    mark(rows, 2)
    add(rows, 2, detected=6)
    row = rows[2]
    room = row["rooms"]["hall"]
    if issue == "missing_room":
        del row["rooms"]["hall"]
    elif issue == "missing_guard":
        del room["guard"]
    elif issue == "missing_faults":
        del room["signal_faults"]
    elif issue == "unknown_age":
        room["age_ms"] = None
    elif issue in ("stale", "bad"):
        room[issue] = True
    elif issue == "zero":
        room["signal"] = False
    elif issue == "muted":
        room["state"] = 4
    elif issue in ("recoveries", "failed"):
        add(rows, 2, "hall", **{issue: 1})
    elif issue == "guard_drift":
        add(rows, 2, "hall", scope="guard", normal=-2)
    elif issue == "guard_regression":
        rows[1]["rooms"]["hall"]["guard"]["normal_voice"] = 2
    elif issue == "listeners":
        row["listeners"] = 2
    elif issue in ("audio_ms", "brain_ms"):
        row[issue] = 4
    elif issue == "signal_regression":
        rows[1]["rooms"]["hall"]["signal_faults"]["near_zero"] = 1
    elif issue == "global":
        for r in rows[2:]:
            r["audio"]["capture_zero_runs"] = 1
    elif issue == "restart":
        row["audio"]["capture_xruns"] = 1
    elif issue == "saturated":
        add(rows, 2, "hall", published=health.MAX_UINT)
    elif issue == "error":
        rows[2] = error(20000)
    else:
        raise AssertionError
    result = assess(rows)
    assert result["windows"]["intervals"] == 0
    assert result["excluded"]
    assert result["comparable"]["rooms"]["escritorio"]["detected"] == 0


@pytest.mark.parametrize(
    "changes", [dict(near_zero=126), dict(near_zero=125, clipping=1), dict(frozen=126)]
)
def test_contradictory_raw_differences_fail_before_projection(changes):
    rows = series()
    mark(rows, 2)
    add(rows, 2, "hall", scope="signal_faults", **changes)
    with pytest.raises(ValueError, match="^invalid_floor_context$"):
        assess(rows)


def test_no_legacy_and_no_pooling_either_side_of_poll_error():
    rows = series(10)
    without_faults(rows[:4])
    mark(rows, 6, n=1)
    rows[7] = error(70000) | {"cause": "restart"}
    result = assess(rows)
    assert result["excluded"]["missing_signal_faults"]["intervals"] == 3
    assert result["excluded"]["mixed_signal_faults"]["intervals"] == 1
    assert result["excluded"]["poll_error"]["intervals"] == 2
    assert result["windows"]["intervals"] == 0


@pytest.mark.parametrize("clock", ["audio_ms", "brain_ms"])
def test_positive_deltas_on_both_sides_of_uptime_reset_stay_separate(clock):
    rows = series(9)
    for j, row in enumerate(rows[4:]):
        row[clock] = 12000 + j * 10000
    for i in (2, 3, 4, 5, 6):
        mark(rows, i)
        add(rows, i, detected=i)
    result = assess(rows)
    assert result["excluded"] == {"restart": {"intervals": 1, "observed_ms": 10000}}
    assert result["windows"]["intervals"] == 3
    center = result["rooms"]["escritorio"]["center"]
    assert center["near_zero_frames"] == 2
    assert center["detected"] == 2 + 6


def test_marked_audio_duration_is_not_capped_by_the_poll_duration():
    rows = series(ticks=[0, 10001, 20000, 30000])
    mark(rows, 2, n=125)
    center = assess(rows)["rooms"]["escritorio"]["center"]
    assert center["near_zero_ms"] == 10000
    assert center["observed_ms"] == 9999


@pytest.mark.parametrize("which", [1, 2])
def test_other_endpoint_must_preserve_a_complete_signal_inventory(which):
    rows = series()
    mark(rows, 2)
    del rows[which]["rooms"]["living"]["signal_faults"]["clipping"]
    with pytest.raises(ValueError, match="^invalid_floor_context$") as error_info:
        hf8.summarize(BytesIO(encoded(rows)))
    assert error_info.value.__context__ is None


def test_earlier_cut_cannot_be_reclassified_as_a_clean_guard_interval():
    rows = series()
    mark(rows, 2)
    add(rows, 2, "hall", scope="guard", normal=-6)
    snapshot = encoded(rows)
    report = assess(rows)
    # Preserve the first observed exclusion, even if retrying just the
    # near-zero delta would now expose a different room's loss of cadence.
    assert report["excluded"] == {
        "device_fault": {"intervals": 1, "observed_ms": 10000}
    }
    assert report["windows"]["intervals"] == 0
    assert encoded(rows) == snapshot


def test_single_poll_no_marks_and_malformed_data_do_not_escape():
    for n in (1, 2, 3):
        report = assess(series(n))
        assert report["windows"]["intervals"] == 0
        assert report["lost"]["edge"]["intervals"] == n - 1
    fields = json.dumps(assess(series(10)))
    for forbidden in (
        "ms",
        "age_ms",
        "v",
        "stale",
        "guard",
        "audio_ms",
        "brain_ms",
        "listeners",
    ):
        assert f'"{forbidden}"' not in fields
    raw = encoded(series())
    for data in (
        b"",
        raw + raw,
        b"\xff",
        raw.replace(b'"v":1', b'"v":1,"v":1'),
        raw + b"{",
    ):
        with pytest.raises(ValueError, match="^invalid_floor_context$") as error_info:
            hf8.summarize(BytesIO(data))
        assert error_info.value.__context__ is None
