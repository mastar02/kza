"""HF7. Invented passive counter snapshots only."""

import json
from io import BytesIO

import pytest

import voice_health as health
from test_voice_health import encoded, error, snap
from wake_context import summarize


def series(n=4, *, ticks=None):
    rows = [
        snap(ms) for ms in (ticks if ticks is not None else range(0, n * 10000, 10000))
    ]
    for row in rows:
        for mic in row["rooms"].values():
            mic["guard"] = dict.fromkeys(health.GUARD, 0) | {"normal": mic["frames"]}
            mic["signal_faults"] = dict.fromkeys(health.SIGNAL_FAULTS, 0)
    return rows


def add(rows, index, room="escritorio", *, scope=None, **increments):
    for row in rows[index:]:
        target = row["rooms"][room]
        if scope:
            target = target[scope]
        for key, change in increments.items():
            target[key] += change


def check(rows, **options):
    result = summarize(BytesIO(encoded(rows)), **options)
    assert result["polls"] == len(rows)
    assert result["elapsed_ms"] == rows[-1]["ms"] - rows[0]["ms"]
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    totals = list(result["excluded"].values())
    for name in ("strict", "legacy"):
        if name not in result:
            continue
        group = result[name]
        comparable, window = group["comparable"], group["windows"]
        totals.append(comparable)
        for k in ("intervals", "observed_ms"):
            assert comparable[k] == window[k] + sum(
                loss[k] for loss in group["lost"].values()
            )
            assert group["no_playback_block"][k] <= window[k]
        for room, data in comparable["rooms"].items():
            lost = sum(loss["detected"][room] for loss in group["lost"].values())
            assert data["detected"] == window["rooms"][room]["detected"] + lost
            for arm in (comparable, window, group["no_playback_block"]):
                assert tuple(arm["rooms"]) == health.ROOMS
                counts = arm["rooms"][room]
                assert (
                    counts["no_vad_any"] <= counts["no_vad_local"] <= counts["detected"]
                )
                assert (
                    counts["no_vad_any_ms"]
                    <= counts["no_vad_local_ms"]
                    <= arm["observed_ms"]
                )
    assert sum(b["intervals"] for b in totals) == len(rows) - 1
    assert sum(b["observed_ms"] for b in totals) == result["elapsed_ms"]
    return result


def test_many_detections_one_center_per_delta_shared_time_and_separate_outcomes():
    rows = series(6)
    add(rows, 0, detected=200, published=35)
    for i in range(1, 6):
        add(rows, i, detected=i)
    add(rows, 2, silent=8)
    add(rows, 3, published=1)
    add(rows, 4, "cocina", detected=1)
    group = check(rows)["strict"]
    all_rows, centers = group["comparable"], group["windows"]
    assert all_rows["observed_ms"] == 50000
    assert all_rows["rooms"]["escritorio"]["detected"] == 15
    assert group["lost"]["edge"]["detected"]["escritorio"] == 6
    assert centers["intervals"] == 3
    assert centers["observed_ms"] == 30000
    assert centers == group["no_playback_block"]
    desk = centers["rooms"]["escritorio"]
    assert desk["frames"] == 375 and desk["voice_frames"] == 0
    assert desk["detected"] == desk["no_vad_local"] == desk["no_vad_any"] == 9
    assert desk["detected_per_hour"] == desk["no_vad_any_per_hour"] == 1080
    assert desk["silent"] == 8 and desk["published"] == 1
    assert desk["no_vad_any_ms"] == 30000
    assert centers["rooms"]["cocina"]["detected_per_hour"] == 120
    assert centers["rooms"]["hall"]["detected_per_hour"] == 0


@pytest.mark.parametrize("neighbor", [1, 2, 3])
@pytest.mark.parametrize("state", health.GUARD_STATES)
@pytest.mark.parametrize("location", ["escritorio", "living"])
def test_only_one_positive_in_any_neighbor_room_or_state(neighbor, state, location):
    rows = series()
    add(rows, 2, detected=3)
    change = {state + "_voice": 1}
    if state != "normal":
        change.update(
            normal=-1, **{state: 1, state + "_blocked_voice": 1, state + "_blocked": 1}
        )
        add(rows, neighbor, location, guard_frames=1)
    add(rows, neighbor, location, scope="guard", **change)
    report = check(rows)["strict"]
    assert report["comparable"]["rooms"]["escritorio"]["no_vad_any"] == (
        0 if neighbor == 2 else 3
    )
    rooms = report["windows"]["rooms"]
    assert rooms[location]["voice_frames"] == int(neighbor == 2)
    assert rooms["escritorio"]["no_vad_local"] == (0 if location == "escritorio" else 3)
    assert all(r["no_vad_any"] == r["no_vad_any_ms"] == 0 for r in rooms.values())


def test_remote_playback_block_filters_only_neighboring_windows():
    rows = series(6)
    add(rows, 1, "hall", playback_frames=1)
    add(rows, 2, detected=5)
    add(rows, 3, detected=1)
    add(rows, 4, "hall", scope="guard", normal_voice=1)
    group = check(rows)["strict"]
    assert group["windows"]["rooms"]["escritorio"]["no_vad_any"] == 5
    subset = group["no_playback_block"]
    assert subset["observed_ms"] == 20000
    assert subset["rooms"]["escritorio"]["detected"] == 1
    assert subset["rooms"]["escritorio"]["no_vad_any"] == 0


@pytest.mark.parametrize("n", [1, 2, 3])
def test_no_double_count_at_short_boundaries_and_no_rate_when_unknown(n):
    group = check(series(n))["strict"]
    assert group["lost"]["edge"]["intervals"] == n - 1
    assert group["windows"]["observed_ms"] == 0
    assert group["windows"]["rooms"]["living"]["detected_per_hour"] is None


def test_bad_poll_censors_both_sides_and_interiors_cannot_bridge_it():
    rows = series(7)
    add(rows, 2, detected=1)
    add(rows, 3, detected=7)
    add(rows, 5, detected=3)
    rows[3] = error(30000)
    result = check(rows)
    assert result["excluded"] == {"poll_error": {"intervals": 2, "observed_ms": 20000}}
    group = result["strict"]
    assert group["windows"]["observed_ms"] == 0
    assert group["lost"]["gap"]["detected"]["escritorio"] == 4
    assert group["lost"]["edge"]["intervals"] == 2


@pytest.mark.parametrize("duration", [8999, 9000, 11000, 11001, 16000])
def test_cadence_and_rates_use_the_center_duration(duration):
    rows = series(ticks=[9, 10009, 10009 + duration, 20009 + duration])
    add(rows, 2, detected=1)
    w = check(rows)["strict"]["windows"]
    if 9000 <= duration <= 11000:
        assert w["observed_ms"] == duration
        assert w["rooms"]["escritorio"]["detected_per_hour"] == pytest.approx(
            3600000 / duration
        )
    else:
        assert w["intervals"] == 0


@pytest.mark.parametrize(
    "guard,captured,ok",
    [
        (4, 4, True),
        (-4, -3, True),
        (5, 5, False),
        (-5, -5, False),
        (2, 0, False),
        (-125, -125, False),
    ],
)
def test_frame_cadence_uses_processed_frames_and_limits_differential(
    guard, captured, ok
):
    rows = series()
    add(rows, 2, "living", frames=captured)
    add(rows, 2, "living", scope="guard", normal=guard)
    result = check(rows)
    assert result["strict"]["windows"]["intervals"] == int(ok)
    assert ("frame_cadence" in result["excluded"]) == (not ok)


@pytest.mark.parametrize(
    "change",
    [
        dict(connected=False),
        dict(listeners=0),
        dict(listeners=2),
        dict(audio_state=0),
        dict(brain_state=2),
        dict(audio_ms=40),
        dict(brain_ms=999),
        dict(brain_ms=2021001),
        dict(audio_ms=1000000),
    ],
)
def test_path_and_uptime_breaks_apply_to_every_room(change):
    rows = series()
    rows[2].update(change)
    report = check(rows)
    assert report["strict"]["windows"]["observed_ms"] == 0
    assert report["excluded"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("stale", True),
        ("bad", True),
        ("signal", False),
        ("age_ms", None),
        ("age_ms", 2000),
        ("state", 4),
        ("state", 3),
        ("recoveries", 1),
        ("failed", 1),
        ("published", health.MAX_UINT),
    ],
)
@pytest.mark.parametrize("legacy", [True, False])
def test_old_and_new_require_healthy_devices_in_all_four_rooms(key, value, legacy):
    rows = series()
    if legacy:
        without_faults(rows)
    rows[2]["rooms"]["hall"][key] = value
    result = check(rows, include_legacy=True)
    assert (
        result["strict"]["windows"]["intervals"]
        == result["legacy"]["windows"]["intervals"]
        == 0
    )
    assert result["excluded"]


def without_faults(rows):
    for row in rows:
        for mic in row["rooms"].values():
            del mic["signal_faults"]


def test_no_join_of_strata_even_when_legacy_is_enabled():
    rows = series(8)
    without_faults(rows[:4])
    add(rows, 2, detected=1)
    add(rows, 4, detected=8)
    add(rows, 6, detected=3)
    strict = check(rows)
    assert "legacy" not in strict
    assert strict["excluded"]["missing_signal_faults"]["intervals"] == 3
    result = check(rows, include_legacy=True)
    assert result["strict"] == strict["strict"]
    assert result["legacy"]["signal_faults"] == "absent"
    assert result["strict"]["signal_faults"] == "present"
    assert result["excluded"]["mixed_signal_faults"]["intervals"] == 1
    for name, expected in (("legacy", 1), ("strict", 3)):
        group = result[name]
        assert group["windows"]["observed_ms"] == 10000
        assert group["windows"]["rooms"]["escritorio"]["detected"] == expected
        assert (
            group["lost"]["gap"]["intervals"] == group["lost"]["edge"]["intervals"] == 1
        )


@pytest.mark.parametrize("missing", ["room", "guard", "faults"])
def test_absent_observations_are_not_vad_zero(missing):
    rows = series()
    for row in rows:
        if missing == "room":
            del row["rooms"]["cocina"]
        else:
            del row["rooms"]["cocina"][
                "guard" if missing == "guard" else "signal_faults"
            ]
    result = check(rows, include_legacy=True)
    for name in ("strict", "legacy"):
        assert result[name]["comparable"]["intervals"] == 0


@pytest.mark.parametrize(
    "scope,key",
    [
        ("audio", "capture_xruns"),
        ("audio", "ring_overruns"),
        ("audio", "watchdog_reboots"),
        ("audio", "utterances_lagged"),
        ("brain", "subscribe_failures"),
        ("brain", "stream_losses"),
    ],
)
def test_known_incidents_inside_an_otherwise_normal_interval(scope, key):
    rows = series()
    for row in rows[2:]:
        row[scope][key] += 1
    assert check(rows)["excluded"]["interrupted"]["intervals"] == 1


def test_outcomes_are_not_path_failures_but_signal_faults_and_counter_resets_are():
    rows = series()
    for row in rows[2:]:
        row["audio"]["utterances_dropped"] += 1
    add(rows, 2, dropped=1)
    assert check(rows)["strict"]["windows"]["intervals"] == 1
    add(rows, 2, "living", scope="signal_faults", near_zero=1)
    assert check(rows)["excluded"]["device_fault"]["intervals"] == 1
    rows[2]["rooms"]["living"]["signal_faults"]["near_zero"] = 0
    rows[3]["rooms"]["living"]["signal_faults"]["near_zero"] = 0
    rows[1]["rooms"]["hall"]["guard"]["normal_voice"] = 1
    assert check(rows)["excluded"]["counter_break"]["intervals"] == 1


@pytest.mark.parametrize(
    "scope,key", [("guard", "normal_voice"), ("signal_faults", "near_zero")]
)
def test_impossible_deltas_rejected_even_if_path_already_bad(scope, key):
    rows = series()
    add(rows, 2, "hall", scope=scope, **{key: 126})
    rows[2]["listeners"] = 0
    del rows[1]["rooms"]["living"]
    with pytest.raises(ValueError):
        check(rows)


def test_strict_input_and_no_poll_detail_in_output():
    rows = series()
    raw = encoded(rows)
    with pytest.raises(ValueError):
        summarize(BytesIO(raw), include_legacy=1)
    for bad in (b"", raw + raw, raw.replace(b'"v":1', b'"v":1,"v":1'), raw + b"{"):
        with pytest.raises(ValueError):
            summarize(BytesIO(bad))
    result = check(rows)
    payload = json.dumps(result)
    assert all(
        f'"{key}"' not in payload
        for key in ("ms", "age_ms", "audio_ms", "brain_ms", "v", "listeners")
    )


@pytest.mark.parametrize("raw", [b'{"fixture"', b'{"v":1}', b"\xff", b"[" * 3000])
def test_invalid_input_does_not_escape_with_payload_or_trace_of_parsing(raw):
    with pytest.raises(ValueError, match="^invalid_watch_audio_v1$") as caught:
        summarize(BytesIO(raw))
    assert caught.value.__context__ is None


def test_guards_of_a_neighbor_with_throughput_but_missing_evidence_are_unknown():
    rows = series(5)
    add(rows, 2, detected=2, published=1)
    add(rows, 3, detected=1)
    # An uninterrupted heartbeat can coexist with unmeasured guard frames.
    add(rows, 1, "hall", scope="guard", normal=-125)
    result = check(rows)
    assert result["excluded"]["frame_cadence"]["observed_ms"] == 10000
    group = result["strict"]
    assert group["comparable"]["rooms"]["escritorio"]["detected"] == 3
    assert group["lost"]["gap"]["detected"]["escritorio"] == 2
    assert group["windows"]["rooms"]["escritorio"]["no_vad_any"] == 1
    assert group["windows"]["rooms"]["escritorio"]["published"] == 0


def test_uptime_clock_exclusions_and_outcome_resets_cannot_hide_cuts():
    rows = series()
    add(rows, 0, published=7)
    add(rows, 2, published=-1)
    assert check(rows)["excluded"]["counter_reset"]["intervals"] == 1
    rows = series()
    rows[1]["brain"]["voice_rejected"] = 1
    assert check(rows)["excluded"]["counter_reset"]["intervals"] == 1
    rows = series()
    rows[2]["brain_ms"] = 1
    assert check(rows)["excluded"]["restart"]["intervals"] == 1
    rows[2]["brain_ms"] = rows[1]["brain_ms"] + 8999
    assert check(rows)["excluded"]["uptime"]["intervals"] == 2
    rows[2]["brain_ms"] += 1
    assert check(rows)["strict"]["windows"]["intervals"] == 1
