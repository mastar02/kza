"""Deterministic probe counters only. No microphone, model, network or private log."""

import io
import json
from types import SimpleNamespace

import pytest

import voice_health as health


def snap(ms, **updates):
    mic = dict.fromkeys(health.MIC, 0) | dict(
        state=2, frames=100 + ms // 80, age_ms=12, stale=False, signal=True, bad=False
    )
    return (
        dict(
            v=1,
            ms=ms,
            audio_ms=1000000 + ms,
            brain_ms=2000000 + ms,
            audio_state=1,
            brain_state=1,
            connected=True,
            listeners=1,
            rooms={name: mic.copy() for name in health.ROOMS},
            audio=dict.fromkeys(health.AUDIO, 0),
            brain=dict.fromkeys(health.BRAIN, 0),
        )
        | updates
    )


def error(ms):
    return dict(v=1, ms=ms, error=True)


def encoded(rows):
    return b"".join(json.dumps(r, separators=(",", ":")).encode() + b"\n" for r in rows)


def summary(rows, limit=15000):
    return health.summarize(io.BytesIO(encoded(rows)), limit)


def test_stall_stale_return_and_independent_stream_faults():
    rows = [snap(i * 10000) for i in range(7)]
    for i, row in enumerate(rows):
        mic = row["rooms"]["hall"]
        mic.update(
            frames=[100, 225, 225, 225, 480, 605, 730][i],
            age_ms=[3, 13, 10000, 20000, 52, 43, 47][i],
        )
        if i in (2, 3):
            mic.update(state=1 if i == 2 else 3, stale=True, signal=False)
        mic["recoveries"] = int(i >= 3)
        mic["failed"] = int(i >= 2)
        mic["bad"] = i == 2
        row["audio"]["capture_xruns"] = 500 + int(i >= 2)
        row["brain"]["stream_losses"] = 20 + int(i >= 2)
        row["connected"] = i not in (2, 3)
        row["listeners"] = 0 if i in (3, 4) else 1
    report = summary(rows)
    assert report["polls"]["elapsed_ms"] == 60000
    assert report["audio"]["deltas"]["capture_xruns"] == 1
    assert report["brain"]["deltas"]["stream_losses"] == 1
    path = report["path"]
    assert path["polls"] == dict(
        eligible=7, no_listener=2, multiple_listeners=0, not_connected=2, both_missing=1
    )
    for name in ("no_listener", "not_connected"):
        assert path[name]["restored"] == 1
        assert path[name]["last_bad_to_good_ms"]["max"] == 10000
    hall = report["rooms"]["hall"]
    assert hall["deltas"]["frames"] == 630
    assert hall["deltas"]["failed"] == hall["deltas"]["recoveries"] == 1
    assert hall["polls"]["playback_degraded"] == 1
    assert hall["polls"]["fresh_null_signal"] == 0
    assert hall["fresh_pct"] == 71.4286 and hall["fresh_signal_path_pct"] == 57.1429
    assert hall["age_ms"] == dict(
        n=7, median=47, p50=47, p95=20000, p99=20000, max=20000
    )
    assert hall["fresh_age_ms"]["max"] == 52
    assert hall["no_advance_ms"] == 20000 and hall["advancing_ms"] == 40000
    assert hall["advancing_pct_of_covered_ms"] == 66.6667
    assert hall["fresh_advancing_ms"] == hall["fresh_signal_advancing_ms"] == 30000
    assert hall["fresh_advancing_pct_of_covered_ms"] == 50
    for name, minimum in (("not_fresh", 10000), ("no_advance", 20000)):
        outage = hall[name]
        assert outage["episodes"] == outage["restored"] == 1
        assert outage["left_censored"] == outage["right_censored"] == 0
        assert outage["first_bad_to_last_bad_ms"]["max"] == 10000
        assert outage["first_bad_to_good_ms"]["max"] == 20000
        assert outage["bounded_duration_lower_ms"]["max"] == minimum
        assert outage["bounded_duration_upper_ms"]["max"] == 30000
    assert report["rooms"]["living"]["no_advance_ms"] == 0


def test_fresh_zero_and_missing_signal_evidence_do_not_imply_frame_loss():
    rows = [snap(i * 1000) for i in range(6)]
    for i in (1, 2, 4, 5):
        rows[i]["rooms"]["living"]["signal"] = False
    rows[5]["rooms"]["living"]["age_ms"] = None
    result = summary(rows)["rooms"]["living"]
    assert result["polls"]["unknown_age"] == 1
    assert result["polls"]["fresh"] == 5
    assert result["polls"]["fresh_null_signal"] == 3
    assert result["advanced_fresh_null_signal_intervals"] == 3
    assert result["fresh_advancing_ms"] == 4000
    assert result["fresh_signal_advancing_ms"] == 0
    assert result["fresh_null_signal"]["restored"] == 1
    assert result["fresh_null_signal"]["cuts"] == {"not_fresh": 1}
    assert result["not_fresh"]["cuts"] == {"end": 1}
    assert result["no_advance"]["episodes"] == 0


def test_intentional_mute_and_missing_room_are_excluded_only_where_applicable():
    rows = [snap(i * 10000) for i in range(6)]
    for i in (1, 2):
        for mic in rows[i]["rooms"].values():
            mic.update(state=4, signal=False, age_ms=50000)
        rows[i].update(connected=False, listeners=0)
    del rows[4]["rooms"]["escritorio"]
    result = summary(rows)
    assert result["path"]["polls"]["eligible"] == 4
    assert result["path"]["no_listener"]["episodes"] == 0
    desk = result["rooms"]["escritorio"]
    assert desk["polls"]["missing"] == 1 and desk["polls"]["muted"] == 2
    assert desk["intervals"]["mute_excluded_ms"] == 30000
    assert desk["intervals"]["unobserved_ms"] == 20000
    assert desk["intervals"]["covered_ms"] == 0
    assert desk["fresh_pct"] == 100 and desk["age_ms"]["max"] == 12
    assert desk["verified_path_pct_excluding_mute"] == 75
    assert desk["advancing_pct_of_covered_ms"] is None
    assert desk["deltas"]["frames"] == desk["not_fresh"]["episodes"] == 0
    assert result["rooms"]["hall"]["deltas"]["frames"] == 250


def test_error_and_oversized_gap_break_continuity_and_never_credit_restoration():
    rows = [
        snap(1000),
        snap(11000),
        error(21000),
        snap(31000),
        snap(61000),
        snap(76000),
    ]
    rows[1]["rooms"]["cocina"].update(state=5, frames=112, stale=True)
    rows[3]["rooms"]["cocina"].update(state=3, stale=True)
    result = summary(rows)
    assert result["polls"]["failed"] == 1
    assert result["polls"]["errors"]["restored"] == 1
    assert result["polls"]["gaps_ms"]["max"] == 30000
    assert result["polls"]["long_gaps_ms"]["n"] == 1
    assert result["intervals"]["segments"] == 3
    assert result["intervals"]["unobserved_gaps_ms"] == dict(
        n=2, median=25000, p50=20000, p95=30000, p99=30000, max=30000
    )
    room = result["rooms"]["cocina"]
    assert room["polls"]["poll_error"] == 1
    assert room["intervals"]["ms"] == dict(
        covered=25000, poll_error=20000, long_gap=30000
    )
    assert room["not_fresh"]["cuts"] == dict(poll_error=1, long_gap=1)
    assert room["not_fresh"]["restored"] == 0
    assert room["no_advance_ms"] == 10000
    assert room["no_advance"]["restored"] == 0
    assert room["deltas"]["frames"] == 76000 // 80 - 61000 // 80 == 188
    assert summary(rows, 30000)["polls"]["long_gaps_ms"]["n"] == 0


@pytest.mark.parametrize("service", ["audio", "brain"])
@pytest.mark.parametrize("kind", ["restart", "possible_restart", "counter_reset"])
def test_either_process_breaks_all_rooms(service, kind):
    rows = [snap(0, listeners=0), snap(10000), snap(20000)]
    name = service + "_ms"
    if kind == "restart":
        rows[1][name] = 15
    elif kind == "possible_restart":
        rows[0][name] = 10
        rows[1][name] = 5000
    else:
        field = next(iter(rows[0][service]))
        rows[0][service][field] = 3
    rows[1]["audio"]["capture_clipping_runs"] = 1
    rows[2]["audio"]["capture_clipping_runs"] = 4
    report = summary(rows)
    assert report["intervals"]["n"] == {kind: 1, "covered": 1}
    assert report["audio"]["deltas"]["capture_clipping_runs"] == 3
    assert report["path"]["no_listener"]["cuts"] == {kind: 1}
    assert report["path"]["no_listener"]["restored"] == 0
    for mic in report["rooms"].values():
        assert mic["intervals"]["segments"] == 2
        assert mic["deltas"]["frames"] == 125


def test_room_counter_regression_only_breaks_that_room_and_last_fault_is_censored():
    rows = [snap(i * 10000) for i in range(5)]
    for i in (0, 1):
        rows[i]["rooms"]["hall"]["detected"] = 1
    for i in (3, 4):
        rows[i]["rooms"]["hall"].update(state=1, frames=350, stale=True)
    report = summary(rows)
    hall = report["rooms"]["hall"]
    assert hall["intervals"]["n"] == dict(covered=3, counter_reset=1)
    assert report["rooms"]["living"]["intervals"]["n"] == dict(covered=4)
    assert hall["no_advance"]["right_censored"] == 1
    assert hall["no_advance"]["censored_observed_span_ms"]["max"] == 20000
    assert hall["not_fresh"]["censored_observed_span_ms"]["max"] == 10000
    assert hall["not_fresh"]["bounded_duration_upper_ms"]["n"] == 0


def test_room_specific_observation_gaps_do_not_merge_across_successes():
    rows = [snap(i * 10000) for i in range(7)]
    for i in (1, 2, 4, 6):
        rows[i]["rooms"].pop("living")
    report = summary(rows)
    assert report["intervals"]["unobserved_gaps_ms"]["n"] == 0
    assert report["rooms"]["hall"]["intervals"]["covered_pct_excluding_mute"] == 100
    missing = report["rooms"]["living"]["intervals"]
    assert missing["unobserved_gaps_ms"]["n"] == 3
    assert missing["unobserved_gaps_ms"]["max"] == 30000
    assert missing["unobserved_ms"] == 60000 and missing["covered_ms"] == 0


def test_unbounded_start_and_empty_denominators():
    a = snap(5000)
    a["rooms"]["living"].update(state=1, frames=0)
    outage = summary([a, snap(15000)])["rooms"]["living"]["not_fresh"]
    assert outage["left_censored"] == outage["restored"] == 1
    assert outage["bounded_duration_upper_ms"]["max"] is None
    assert outage["first_bad_to_good_ms"]["max"] == 10000
    for only in (error(5000), snap(5000, rooms={})):
        result = summary([only])
        assert result["polls"]["elapsed_ms"] == 0
        assert result["path"]["polls"]["eligible"] == 0
        for room in result["rooms"].values():
            assert room["fresh_pct"] is room["fresh_signal_path_pct"] is None
            assert room["verified_path_pct_excluding_mute"] == 0
            assert room["age_ms"]["median"] is None


def test_only_verified_path_counts_across_unknown_polls():
    rows = [snap(0), error(1000), snap(2000), snap(3000, rooms={})]
    rows[0]["rooms"]["living"]["state"] = 4
    result = summary(rows)
    desk = result["rooms"]["escritorio"]
    assert desk["fresh_signal_path_pct"] == 100
    assert desk["verified_path_pct_excluding_mute"] == 50
    assert result["rooms"]["living"]["verified_path_pct_excluding_mute"] == 33.3333
    muted = summary(rows[:1])["rooms"]["living"]
    assert muted["verified_path_pct_excluding_mute"] is None


def test_nearest_rank_tails_and_true_median():
    assert health._stats([3, 1, 8, 4]) == dict(
        n=4, median=3.5, p50=3, p95=8, p99=8, max=8
    )
    assert health._stats(range(1, 101)) == dict(
        n=100, median=50.5, p50=50, p95=95, p99=99, max=100
    )


@pytest.mark.parametrize(
    ("target", "value"),
    [
        ("v", True),
        ("v", 2),
        ("ms", 1.0),
        ("audio_ms", -1),
        ("brain_state", 4),
        ("audio_state", True),
        ("listeners", 2**32),
        ("connected", 0),
        ("rooms.unknown", {}),
        ("rooms.hall.state", 6),
        ("rooms.hall.signal", 1),
        ("rooms.hall.bad", 0),
        ("rooms.hall.stale", None),
        ("rooms.hall.frames", 2**64),
        ("rooms.hall.age_ms", False),
        ("rooms.hall.age_ms", -1),
        ("rooms.hall.silent", True),
        ("rooms.hall.usb", "private-input"),
        ("audio.capture_xruns", 1.0),
        ("brain.queue_full", float("nan")),
        ("brain.unknown", 1),
        ("detail", "private-input"),
        ("error", False),
    ],
)
def test_invalid_fields(target, value):
    item = snap(0)
    obj = item
    *parts, field = target.split(".")
    for part in parts:
        obj = obj[part]
    obj[field] = value
    with pytest.raises(ValueError):
        summary([item])


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"\n",
        b"[]\n",
        b"\xff",
        b"private-input",
        b'{"v":1,"ms":0,"error":1}',
        b'{"v":1,"ms":0,"error":true,"error":true}',
        b'{"v":1,"ms":0,"error":false}',
        b'{"v":1,"ms":0,"error":true,"extra":"private-input"}',
        b" " * health.MAX_BYTES + encoded([error(0)]),
        encoded([snap(0), snap(0)]),
        encoded([snap(1), error(0)]),
        encoded([snap(0, brain={})]),
        encoded([snap(0)]).replace(b'"frames":100', b'"frames":1,"frames":100', 1),
        encoded([snap(0)]) + b'{"private-input":',
    ],
)
def test_cli_rejects_whole_file_without_echo_or_partial_results(raw, tmp_path, capsys):
    file = tmp_path / "private-input"
    file.write_bytes(raw)
    assert health.main([str(file)]) == 2
    output = capsys.readouterr()
    assert not output.out and "private-input" not in output.err


def test_cli_stdin_safe_output_and_custom_gap(monkeypatch, capsys):
    data = encoded([snap(0, audio_ms=7193328292), error(800)])
    monkeypatch.setattr(health.sys, "stdin", SimpleNamespace(buffer=io.BytesIO(data)))
    assert health.main(["-", "--max-gap-ms", "799"]) == 0
    output = capsys.readouterr()
    assert not output.err
    result = json.loads(output.out)
    assert result["polls"]["long_gaps_ms"]["n"] == 1
    assert not any(
        field in output.out
        for field in ("7193328292", '"wer"', "false_positives", "accuracy")
    )
    assert health.main(["-", "--max-gap-ms", "0"]) == 2


def test_day_limit_and_no_counter_overflow():
    last = snap(2**64 - 1, listeners=2**32 - 1, audio_ms=2**64 - 1, brain_ms=2**64 - 1)
    last["rooms"]["living"]["age_ms"] = 2**64 - 1
    last["audio"]["capture_xruns"] = 2**64 - 1
    assert summary([last])["rooms"]["living"]["age_ms"]["max"] == 2**64 - 1
    result = summary([error(i) for i in range(8641)])
    assert result["polls"]["failed"] == 8641
    assert result["polls"]["errors"]["right_censored"] == 1
    with pytest.raises(ValueError):
        summary([error(i) for i in range(8642)])


def test_legacy_and_categorized_probe_errors_are_unknown_not_audio_failures():
    kinds = (
        "audio_rpc",
        "microphones_rpc",
        "brain_rpc",
        "payload",
        "restart",
        "transport",
    )
    bad = [error(1)] + [error(i) | dict(cause=k) for i, k in enumerate(kinds, 2)]
    for complete in (False, True):
        rows = [snap(0), *bad, snap(8)] if complete else bad
        report = summary(rows)
        assert report["polls"]["failed"] == 7
        assert report["polls"]["ok"] == (2 if complete else 0)
        assert report["polls"]["error_causes"] == dict.fromkeys(
            (*kinds, "unspecified"), 1
        )
        assert report["intervals"]["covered_ms"] == 0
        assert report["intervals"]["unobserved_ms"] == rows[-1]["ms"] - rows[0]["ms"]
        assert report["rooms"]["hall"]["not_fresh"]["episodes"] == 0


@pytest.mark.parametrize(
    "cause", [None, 1, False, [], "unspecified", "audio_rpc ", "private-input"]
)
def test_unknown_or_misplaced_cause_never_reaches_output(cause, tmp_path, capsys):
    path = tmp_path / "sample"
    for row in (error(0) | dict(cause=cause), snap(0, cause="transport")):
        path.write_bytes(encoded([row]))
        assert health.main([str(path)]) == 2
        result = capsys.readouterr()
        assert not result.out and "private-input" not in result.err
