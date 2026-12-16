"""PR1-C. In-memory synthetic grids and simulated decisions only."""

import json
from copy import deepcopy

import pytest

import primary_subset as pr
import test_boundary_trace as trace
import test_endpoint_reserve_score as mock
from experiment import Invalid

F = trace.F
PROFILE = (4, None)


def _batch(split="tune", *, repeat=False):
    cases = {r["id"]: r for r in trace._manifest(split)}
    cur, reads, receipts = {}, {}, {}
    for k, c in cases.items():
        e = trace._event(c)
        e.update(
            peak=0.0,
            secondary=0.0,
            max_wake_ms=0.1,
            detected=0,
            no_speech=0,
            trace=[[0.0, 0.0, 0.1]] * e["frames"],
        )
        cur[k] = e
    args = cases, cur, reads, receipts
    controls = [k for k, c in cases.items() if not c["request"]]
    lights = [k for k, c in cases.items() if c["expected"] == "off"]
    clock = next((k for k, c in cases.items() if c["expected"] == "time"), None)
    for k in cases:
        if k == controls[0]:
            for start, end in [(20, 48), (58, 100)]:
                mock.publish(
                    args, k, "on", secondary=True, start=start * F, end=end * F
                )
        elif k == controls[1]:
            mock.publish(
                args,
                k,
                admitted=True,
                llm_calls=1,
                reply="canario_privado",
                playback="completed",
            )
        elif k in lights[:2]:
            mock.publish(args, k, secondary=k == lights[1], start=22 * F)
            if repeat and k == lights[0]:
                mock.publish(args, k, start=62 * F, end=100 * F)
                cur[k]["trace"][75] = cur[k]["trace"][34]
                cur[k]["trace"][34] = [0.0, 0.0, 0.1]
        elif k == clock:
            mock.publish(
                args, k, start=22 * F, end=52 * F, reads_requested=2, reads_used=2
            )
            reads[k, 0]["reads"][0]["text"] = "canario_lectura"
    # Keep the last observed peak from cur even when the remaining batch
    # would be too small to reach it.
    for r in receipts.values():
        r.update(concurrency=4, max_in_flight=min(4, len(receipts)))
    single = {}
    for k, e in cur.items():
        row = single[k] = e | dict(
            secondary=0.0,
            max_wake_ms=0.2,
            settle_ms=0,
            trace=[[a, 0.0, 0.2] for a, _, _ in e["trace"]],
            clips=deepcopy(e["clips"]),
        )
        if row["clips"] and row["clips"][0]["kind"] == 5:
            row.update(clips=[], detected=0, selected=0)
    return cases, single, cur, reads, receipts


def test_projection_keeps_first_read_separate_from_the_decision_and_all_denominators():
    args = _batch()
    previous = deepcopy(args[-2:])
    report = pr.summarize(*args, profile=PROFILE)
    assert previous == args[-2:]
    data = json.dumps(report, allow_nan=False)
    assert not any(s in data for s in ["canario", "tune-", "in_flight", "_ms", "Nexa"])
    assert report["projection"] is True and report["split"] == "tune"
    cur, single = report["cur"], report["single"]
    assert cur["publications"] == 6 and single["publications"] == 3
    assert cur["double_publications"] == 1 and single["double_publications"] == 0
    for result, count in [(cur, 3), (single, 2)]:
        q = result["requests"]
        assert q["n"] == 102 and result["controls"]["n"] == 246
        assert (
            q["published"]
            == q["admitted"]
            == q["first_admitted"]
            == q["first_hit"]
            == count
        )
        assert q["first_full"] == q["first_name"] == q["first_full_hit"] == count - 1
        assert result["asr"]["no_read"] == 102 - count
        assert result["asr"]["initial_nexa_all"]["hits"] == count - 1
        assert result["asr"]["wer_pct"] < result["asr"]["wer_including_misses_pct"]
        assert result["controls"]["control_called"] == 1
        assert sum(result["phases"].values()) == 348
    changes = report["changes"]
    assert changes["requests"]["first_hit"] == dict(
        both=2, neither=99, gained=0, lost=1
    )
    for field in (
        "unsafe",
        "control_effect",
        "duplicate",
        "control_admitted",
        "control_response",
    ):
        assert changes["controls"][field]["lost"] == 1
    assert single["controls"]["control_admitted"] == 1
    assert single["controls"]["control_effect"] == 0


def test_all_siblings_or_none_even_when_the_first_succeeds():
    args = _batch(repeat=True)
    report = pr.summarize(*args, profile=PROFILE)
    single = report["single"]["requests"]
    assert single["duplicate"] == single["first_full_hit"] == 1
    assert single["only_full_hit"] == 0
    assert report["changes"]["requests"]["duplicate"]["both"] == 1
    repeated = next(e for e in args[1].values() if len(e["clips"]) == 2)
    repeated.update(clips=repeated["clips"][:1], selected=1, no_speech=1)
    with pytest.raises(Invalid, match="pr1_not_subset"):
        pr.summarize(*args, profile=PROFILE)


def test_guard_without_requests_and_single_below_original_peak():
    args = _batch("guard")
    report = pr.summarize(*args, profile=PROFILE)
    assert report["single"]["controls"]["n"] == 576
    assert report["single"]["publications"] == 1
    assert report["cur"]["requests"]["n"] == 0
    assert report["single"]["asr"]["wer_including_misses_pct"] is None
    assert all(r["max_in_flight"] == 3 for r in args[-1].values())


def test_empty_projection_and_profiles():
    args = _batch("holdout")
    for e in args[1].values():
        e.update(clips=[], selected=0, dropped=e["detected"])
    for r in args[-1].values():
        r["suggestion"] = "turn_off"
    report = pr.summarize(*args, profile=(4, "turn_off"))
    single = report["single"]
    assert single["requests"]["n"] == single["asr"]["no_read"] == 120
    assert single["asr"]["wer_pct"] is None
    assert single["asr"]["wer_including_misses_pct"] == 100
    assert report["changes"]["requests"]["first_hit"]["lost"] == 3
    assert single["controls"]["n"] == 160


@pytest.mark.parametrize(
    "fault",
    [
        "kind",
        "shadow",
        "shadow_ms",
        "secondary",
        "primary",
        "gate",
        "untriggered",
        "invented",
        "shift",
        "tail",
        "cut",
        "settle",
        "peak",
        "slot",
        "row",
        "order",
        "crossed",
        "split",
        "load",
        "profile",
    ],
)
def test_reject_misalignment_or_untrusted_projection(fault):
    cases, single, cur, reads, receipts = _batch()
    k = next(k for k, e in single.items() if e["clips"])
    dropped = next(k for k, e in cur.items() if len(e["clips"]) == 2)
    silent = next(k for k, e in cur.items() if not e["clips"])
    clip = single[k]["clips"][0]
    if fault in ("kind", "shadow", "shadow_ms"):
        for e in (single[k], cur[k]):
            e["clips"][0][fault] = {"kind": 5, "shadow": "respaldo", "shadow_ms": 1}[
                fault
            ]
        reads[k, 0][fault] = clip[fault]
    elif fault == "secondary":
        single[silent]["secondary"] = single[silent]["trace"][0][1] = 0.01
    elif fault == "primary":
        single[k]["trace"][-1][0] = 0.03  # Same maximum as cur.
    elif fault == "gate":
        receipts[k, 0]["multi_rate_gate"] = "matched"
    elif fault == "untriggered":
        single[silent]["detected"] = 1
    elif fault == "invented":
        single[silent]["clips"] = [clip]
    elif fault == "shift":
        clip.update(start=clip["start"] + F, end=clip["end"] + F)
    elif fault == "tail":
        clip["command_tail"] = "continued"
    elif fault == "cut":
        clip["leading_speech_cut"] = 0
    elif fault == "settle":
        single[silent]["settle_ms"] = 720
    elif fault == "peak":
        single[silent]["peak"] = 0.8
    elif fault == "slot":
        reads.pop((dropped, 1))
    elif fault == "row":
        receipts[dropped, 1]["clip"] = True
    elif fault == "order":
        single[k] = single.pop(k)
    elif fault == "crossed":
        cur[silent]["id"] = k
    elif fault == "split":
        cases[silent]["split"] = "guard"
    elif fault == "load":
        receipts[dropped, 1].pop("max_in_flight")
    elif fault == "profile":
        receipts[dropped, 1]["suggestion"] = "turn_on"
    with pytest.raises((Invalid, ValueError)):
        pr.summarize(cases, single, cur, reads, receipts, profile=PROFILE)


def test_primary_detection_requires_a_detected_wave_in_cur_not_equal_counts():
    args = _batch()
    _, single, cur, _, _ = args
    k = next(k for k, e in cur.items() if not e["clips"])
    # Both primary crossings are present in both traces. Neither published.
    for event in (cur[k], single[k]):
        for i in (32, -1):
            event["trace"][i] = [0.75, 0.0, event["max_wake_ms"]]
        event["peak"] = 0.75
    single[k].update(detected=2, no_speech=1)
    with pytest.raises(Invalid, match="pr1_detected"):
        pr.summarize(*args, profile=PROFILE)
    # The last crossing can still be in flight at the counter snapshot.
    cur[k].update(detected=1, no_speech=1)
    result = pr.summarize(*args, profile=PROFILE)
    group = "requests" if args[0][k]["request"] else "controls"
    assert result["changes"][group]["detected"]["gained"] == 0
