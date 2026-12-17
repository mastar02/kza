"""In-memory FJ1-R clocks. No model, audio files, speaker or house service."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
import journey_clock
import journey_signal
from journey_times import summarize
import test_journey_clock as source
import test_journey_effects as house

cases = source.cases


def _meter(n, i):
    data = dict.fromkeys(journey_signal.COUNTERS, 0)
    data.update(dict.fromkeys(journey_signal.METERS, n))
    if i == 0:
        data.update(extra_frames=n, detected=1, selected=1, published=1)
    return dict(
        **data,
        id=journey_signal.ROOMS[i],
        frames_complete=True,
        lag_us=[1000 * i] * n,
        wake_us=[1000 * i + 555] * n,
    )


def _example(case, kind=1):
    row = source._row(case, kind)
    events = row["events"]
    events[1]["body"].update(id="ambient", room=source.ROOM)
    pcm = dict(pcm_sha256="f" * 64, rate=16000, samples=25600)
    events[2]["body"].update(
        **pcm,
        shadow="",
        shadow_ms=0,
        wake=0.9,
        rms=0.01,
        leading_speech_cut=False,
        ambiguous=False,
        solo=True,
    )
    events[3:3] = [
        source._event("asr", 1_810_234, pcm),
        source._event(
            "asr_end", 1_921_345, dict(start=3, latency_ms=83, text=case["text"])
        ),
    ]
    for e in events:
        if e["event"] == "tail_end":
            e["body"]["start"] = 5
    expected = house._trial(case)
    row.update({key: expected[key] for key in ("chunks", "speech", "case", "house")})
    events[-2]["body"]["value"]["path"] = expected["events"][1]["body"]["value"]["path"]
    # The distinct mock receipt can be observed *before* the live stream.
    events.insert(
        -3, source._event("play_end", 5_460_000, expected["events"][3]["body"])
    )
    events.append(source._live("tts", 12_600_000, source.T + 5475, status="completed"))
    row["audio"].update(eof_wait_us=1_800_555, shutdown_us=45_000)
    n = case["samples"] // 1280
    row["audio"].update(frames=n, rooms=[_meter(n, i) for i in range(4)])
    return row


@pytest.fixture(autouse=True)
def no_files(monkeypatch):
    def locate(_root, _case, row):
        return {
            i: dict(complete=True)
            for i, e in enumerate(row["events"])
            if e["event"] == "publication"
        }

    monkeypatch.setattr(journey_signal, "locate", locate)


def _checks(case, row, *, paired=True):
    events = row["events"]
    joins = []
    for i, e in enumerate(events):
        if e["event"] == "asr":
            finish = next(
                (
                    j
                    for j, f in enumerate(events)
                    if f["event"] == "asr_end" and f["body"]["start"] == i
                ),
                None,
            )
            joins.append(
                dict(
                    start=i,
                    finish=finish,
                    paired=finish is not None and (paired or bool(joins)),
                )
            )
    return journey_clock.check(case, row), journey_signal.check(None, case, row, joins)


def _run(case, row, **kwargs):
    checked, signal = _checks(case, row, **kwargs)
    return summarize([row], [checked], [signal])


def _event(row, kind):
    return next(e for e in row["events"] if e["event"] == kind)


@pytest.mark.parametrize("kind", [1, 4, 5])
def test_first_command_and_late_listener_clocks_and_no_raw_output(cases, kind):
    case = cases["off"]
    row = _example(case, kind)
    original = deepcopy(row)
    report = _run(case, row)
    assert row == original
    assert report["commands"] == report["waves"] == 1
    assert not report["gaps"] and report["tail"] == {"quiet": 1}
    assert all(n == 0 for n in report["missing"].values())
    assert {k: v["p50"] for k, v in report["timing_ms"].items()} == dict(
        publication_to_asr_start=10.23,
        publication_to_asr_end=121.34,
        asr_rpc=111.11,
        asr_worker=83,
        publication_to_turn_received=10700.32,
        publication_to_tts_started_received=10700.32,
        publication_to_tts_completed_received=10800,
        publication_to_mock_play_end=3660,
        age_turn=3900,
        age_last_receipt_bound=4200,
        tail_rpc=1800.22,
    )
    wire = json.dumps(report)
    assert all(
        secret not in wire
        for secret in (
            case["id"],
            case["text"],
            source.ID,
            "ambient",
            "f" * 64,
            "lease",
            *row["speech"],
        )
    )
    assert "audible" not in wire and "gpu" not in wire


def test_percentiles_calculated_after_correlating_not_added(cases):
    case = cases["off"]
    rows = [_example(case) for _ in range(3)]
    for row, (before, rpc) in zip(rows, [(1, 99), (50, 1), (99, 2)], strict=True):
        row["events"][3]["us"] = 1_800_000 + before * 1000
        row["events"][4]["us"] = 1_800_000 + (before + rpc) * 1000
        row["events"][4]["body"]["latency_ms"] = 1
    clocks, signals = zip(*(_checks(case, row) for row in rows), strict=True)
    result = summarize(rows, list(clocks), list(signals))["timing_ms"]
    assert result["publication_to_asr_start"]["p50"] == 50
    assert result["asr_rpc"]["p50"] == 2
    assert result["publication_to_asr_end"] == dict(n=3, p50=100, p95=101, p99=101)


@pytest.mark.parametrize("missing", ["publication", "turn", "tts", "play_end"])
def test_missing_reception_does_not_get_substituted_by_emission(cases, missing):
    case = cases["off"]
    row = _example(case)
    event = row["events"][2] if missing == "publication" else _event(row, missing)
    event["us"] = None
    result = _run(case, row)
    assert result["gaps"]["unclocked_event"] == 1
    assert result["timing_ms"]["age_turn"]["n"] == 1
    assert result["timing_ms"]["asr_rpc"]["n"] == 1
    assert (
        result["missing"][
            {
                "publication": "publication_to_asr_end",
                "turn": "publication_to_turn_received",
                "tts": "publication_to_tts_started_received",
                "play_end": "publication_to_mock_play_end",
            }[missing]
        ]
        == 1
    )


@pytest.mark.parametrize("key", ["id", "room", "kind"])
def test_turn_from_other_source_never_supplies_response(cases, key):
    case = cases["off"]
    row = _example(case)
    turn = _event(row, "turn")["body"]
    if key == "kind":
        turn["value"][key] = source.KINDS[5]
    else:
        turn[key] = "other-private"
    result = _run(case, row)
    assert result["gaps"]["turn_unbound"] == 1
    assert result["tail"] == {"unbound": 1}
    assert result["missing"]["publication_to_turn_received"] == 1
    assert result["missing"]["publication_to_mock_play_end"] == 1
    assert result["missing"]["age_last_receipt_bound"] == 1
    assert not result["missing"]["asr_rpc"]


@pytest.mark.parametrize(
    "key", ["lease", "zone", "interrupted", "tts", "completion", "order"]
)
def test_unbound_or_incomplete_playback_is_not_timed(cases, key):
    case = cases["off"]
    row = _example(case)
    if key == "lease":
        row["chunks"][-1]["id"] = "unrelated"
    elif key == "zone":
        row["chunks"][0]["zone"] = "wrong"
    elif key == "interrupted":
        _event(row, "play_end")["body"].update(interrupted=True, completed=False)
    elif key == "tts":
        _event(row, "tts")["body"]["id"] = "another"
    elif key == "completion":
        row["events"][-1]["body"]["value"]["status"] = "cancelled"
    else:
        e = _event(row, "play_end")
        row["events"].remove(e)
        row["events"].append(dict(e, us=12_700_000))
    result = _run(case, row)
    assert result["missing"]["publication_to_mock_play_end"] == 1
    assert result["missing"]["publication_to_tts_started_received"] == int(key == "tts")
    assert result["missing"]["publication_to_tts_completed_received"] == int(
        key in ("tts", "completion")
    )


def test_reread_never_repairs_the_primary_or_changes_its_timing(cases):
    case = cases["off"]
    row = _example(case)
    row["events"].extend(
        [
            dict(row["events"][3], us=12_800_000),
            source._event(
                "asr_end",
                12_900_000,
                dict(start=len(row["events"]), text="later", latency_ms=2),
            ),
        ]
    )
    assert _run(case, row)["timing_ms"]["asr_worker"]["p50"] == 83
    report = _run(case, row, paired=False)
    assert report["gaps"]["no_paired_primary"] == 1
    assert (
        report["missing"]["publication_to_asr_end"]
        == report["missing"]["asr_worker"]
        == 1
    )


def test_interleaved_duplicate_same_bytes_new_epoch_cannot_supply_first(cases):
    case = cases["off"]
    row = _example(case)
    e = deepcopy(row["events"][2])
    e["body"]["capture_epoch"] = 1
    row["events"].insert(3, e)
    _event(row, "asr_end")["body"]["start"] += 1
    _event(row, "tail_end")["body"]["start"] += 1
    result = _run(case, row)
    assert result["gaps"]["primary_after_boundary"] == 1
    assert result["commands"] == 1 and result["gaps"]["multiple_commands"] == 1
    assert all(n == 1 for n in result["missing"].values())


def test_tail_state_epoch_and_age_are_independent(cases):
    case = cases["off"]
    row = _example(case)
    _event(row, "tail")["body"]["epoch"] = 1
    result = _run(case, row)
    assert result["tail"] == {"unbound": 1} and result["missing"]["tail_rpc"] == 1
    assert result["timing_ms"]["age_turn"]["p99"] == 3900
    _event(row, "tail")["body"]["epoch"] = 0
    _event(row, "tail_end")["us"] = 4_600_001
    result = _run(case, row)
    assert (
        result["tail"] == {"expired": 1} and result["timing_ms"]["tail_rpc"]["n"] == 1
    )
    row["events"][2]["body"].update(captured_ms=0, test_captured_ms=0)
    result = _run(case, row)
    assert (
        result["missing"]["age_turn"]
        == result["missing"]["age_last_receipt_bound"]
        == 1
    )
    assert result["timing_ms"]["publication_to_asr_end"]["n"] == 1


def test_per_mic_frames_exclude_reopened_timers_without_masking_holes(cases):
    case = cases["off"]
    rows = [_example(case) for _ in range(2)]
    first, second = (row["audio"]["rooms"] for row in rows)
    n = first[0]["frames"]
    first[1].update(recoveries=2, frames_complete=False, lag_us=[999999] * n)
    first[2].update(inferred=n - 1, wake_us=[10] * (n - 1), frames_complete=False)
    second[2].update(inferred=n + 1, wake_us=[5000] * (n + 1), frames_complete=False)
    first[3].update(submitted=0, lag_us=[], frames_complete=False)
    clocks, signals = zip(*(_checks(case, row) for row in rows), strict=True)
    result = summarize(rows, list(clocks), list(signals))
    desk, living, kitchen, hall = result["microphones"].values()
    assert desk["complete_waves"] == 2 and desk["counts"]["extra_frames"] == 2 * n
    assert desk["lag_ms"]["n"] == 2 * n and desk["lag_ms"]["p95"] == 0
    assert living["reopened_waves"] == 1 and living["counts"]["recoveries"] == 2
    assert living["lag_ms"]["n"] == living["wake_ms"]["n"] == n
    assert living["excluded_lag"] == living["excluded_wake"] == n
    assert living["lag_ms"]["p99"] == 1
    assert (
        kitchen["missing_frames"]["inferred"]
        == kitchen["extra_counts"]["inferred"]
        == 1
    )
    assert kitchen["wake_ms"] == dict(n=2 * n, p50=5, p95=5, p99=5)
    assert hall["missing_frames"]["submitted"] == n and hall["lag_ms"]["n"] == n
    assert result["gaps"] == dict(incomplete_frames=2, reopened_mic=1)


def test_unpublished_wave_and_query_are_distinct_denominators(cases):
    case = cases["time"]
    row = _example(case)
    assert _run(case, row)["tail"] == {"not_required": 1}
    row["events"] = row["events"][:2]
    row["audio"]["rooms"][0]["published"] = 0
    row.update(speech=[], chunks=[])
    report = _run(case, row)
    assert report["waves"] == 1 and report["commands"] == 0
    assert report["gaps"]["no_command"] == 1
    assert all(
        p == dict(n=0, p50=None, p95=None, p99=None)
        for p in report["timing_ms"].values()
    )
    assert report["microphones"]["hall"]["complete_waves"] == 1


@pytest.mark.parametrize("error", ["late", "before", "unrelated"])
def test_uncorrelated_receipt_is_not_timed(cases, error):
    case = cases["off"]
    row = _example(case)
    first = row["history"]["roots"][0]
    if error == "unrelated":
        first["request_id"] = "automated"
    elif error == "late":
        first["at"] = row["end_ms"] + 1
    else:
        first["at"] = source.T + 4899
    result = _run(case, row)
    assert result["missing"]["age_last_receipt_bound"] == 1
    assert result["timing_ms"]["age_turn"]["p95"] == 3900


@pytest.mark.parametrize(
    "bad,code",
    [
        ("order", "fj_clock_order"),
        ("time", "fj_clock_order"),
        ("translation", "fj_clock_translation"),
        ("rpc", "fj_times_primary"),
        ("reference", "fj_times_reply"),
        ("sample", "fj_times_primary"),
        ("meter", "fj_counts"),
        ("age", "fj_times_alignment"),
        ("shape", "fj_times_inputs"),
    ],
)
def test_invalid_or_crossed_timing_evidence_fails_closed(cases, bad, code):
    case = cases["off"]
    row = _example(case)
    checked, evidence = _checks(case, row)
    if bad == "order":
        row["events"][4]["us"] = row["events"][3]["us"] - 1
    elif bad == "time":
        row["events"][4]["us"] = False
    elif bad == "translation":
        row["events"][2]["body"]["captured_ms"] += 1
    elif bad == "rpc":
        evidence["primary_read"]["rpc_ms"] += 1
    elif bad == "reference":
        row["events"][4]["body"]["start"] = 2
    elif bad == "sample":
        row["events"][3]["body"]["pcm_sha256"] = "e" * 64
    elif bad == "meter":
        row["audio"]["rooms"][2]["wake_us"].pop()
    elif bad == "age":
        checked["age_turn_ms"] += 1
    with pytest.raises(Invalid, match=code):
        summarize([row], [checked], [] if bad == "shape" else [evidence])


def test_eof_and_shutdown_do_not_extend_the_command_or_hide_timeouts(cases):
    case = cases["off"]
    row = _example(case)
    before = _run(case, row)
    row["audio"].update(eof_wait_us=2_000_000, eof_timeout=True)
    del row["audio"]["shutdown_us"]
    after = _run(case, row)
    assert after["rig_ms"]["eof_wait"]["p50"] == 2000
    assert after["rig_ms"]["shutdown"]["n"] == 0
    assert after["gaps"] == {"eof_timeout": 1, "missing_shutdown": 1}
    assert before["timing_ms"] == after["timing_ms"]
    row["audio"]["eof_wait_us"] -= 1
    with pytest.raises(Invalid, match="fj_times_eof"):
        _run(case, row)


def test_unknown_or_out_of_range_live_times_cannot_supply_playback(cases):
    case = cases["off"]
    row = _example(case)
    row["events"][-1]["us"] = 14_001_000
    result = _run(case, row)
    assert result["gaps"]["trace_outside_run"] == 1
    assert result["missing"]["publication_to_tts_completed_received"] == 1
    assert result["missing"]["publication_to_mock_play_end"] == 0
    row["events"][-1]["body"]["emitted_ms"] = row["end_ms"] + 1
    result = _run(case, row)
    assert result["gaps"]["event_outside_run"] == 1
    assert result["missing"]["publication_to_mock_play_end"] == 1


def test_no_rows_no_percentiles_or_implicit_time_values():
    result = summarize([], [], [])
    assert result["waves"] == result["commands"] == 0
    assert all(
        m["lag_ms"]["n"] == m["counts"]["observed"] == 0
        for m in result["microphones"].values()
    )
    assert all(p["p99"] is None and p["n"] == 0 for p in result["timing_ms"].values())


@pytest.mark.parametrize("label,before", [("time", "asr_end"), ("off", "tail_end")])
def test_playback_before_a_synchronous_reply_is_not_this_commands_end(
    cases, label, before
):
    case = cases[label]
    row = _example(case)
    events = row["events"]
    receipt = _event(row, "play_end")
    events.remove(receipt)
    boundary = _event(row, before)
    events.insert(events.index(boundary), dict(receipt, us=boundary["us"]))
    result = _run(case, row)
    assert result["gaps"]["mock_play_unbound"] == 1
    assert result["missing"]["publication_to_mock_play_end"] == 1
    assert result["missing"]["publication_to_turn_received"] == 0
