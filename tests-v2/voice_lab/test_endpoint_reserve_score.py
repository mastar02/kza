"""Adversarial, memory-only EA3 scoring with artificial geometry and Brain doubles."""

import hashlib
import json

import pytest

import endpoint_reserve as ea
import endpoint_reserve_score as score
import measure
from test_pair_safety import turbo, turn

S = 1280
PIN = "1" * 64


def bank():
    rows, captures = {}, {}
    for r in ea.grid():
        k = r["id"]
        start = ea._onset(r["voice_index"], r["pair"])
        a, b = [6000 + len(p) * 80 for p in ea.parts(r["item"])]
        border = start + a
        second = border + r["pause_ms"] * 16
        end = second + b
        frames = (end + 2192 + 1279) // 1280 + 66
        digest = hashlib.sha256(k.encode()).hexdigest()
        rows[k] = r | dict(
            onset=start,
            first_end=border,
            second_start=second,
            end=end,
            samples=frames * S,
            clipped=0,
            sha256=digest,
        )
        captures[k] = dict(
            id=k,
            sha256=digest,
            detected=0,
            selected=0,
            dropped=0,
            guard=0,
            incomplete=0,
            no_speech=0,
            clips=[],
            frames=frames,
            trace=[[0.0, 0.0, 0.1]] * frames,
            peak=0.0,
            secondary=0.0,
            max_wake_ms=0.1,
            threshold=0.4000000059604645,
        )
    return rows, captures, {}, {}


def publish(
    batch,
    key,
    label=None,
    *,
    secondary=False,
    start=None,
    end=None,
    leading=False,
    tail="quiet",
    **override,
):
    cases, capture, reads, receipts = batch
    c, event = cases[key], capture[key]
    label = label or c["expected"]
    i = len(event["clips"])
    clip = dict(
        start=start if start is not None else 31 * S,
        end=end if end is not None else (c["end"] // S + 2) * S,
        solo=True,
        score=0.9 if secondary else 0.6,
        rms=0.05,
        kind=5 if secondary else 1,
        shadow=c["text"] if secondary else "",
        shadow_ms=2 if secondary else 0,
        leading_speech_cut=leading,
        command_tail=tail,
    )
    event["clips"].append(clip)
    event["detected"] += 1
    event["selected"] += 1
    event["secondary" if secondary else "peak"] = clip["score"]
    event["trace"][33 + i] = [event["peak"], event["secondary"], 0.1]
    reads[key, i] = turbo(c, clip, i)
    r = turn(
        dict(reads=reads, reads_sha256=PIN),
        key,
        i,
        "silent",
        label,
        concurrency=1,
        max_in_flight=1,
        **override,
    )
    if r["receipts"]:
        r["receipts"][0]["entity_id"] = (
            "nexa_room.escritorio"
            if label.startswith("room_")
            else "light.grupo_escritorio"
        )
    receipts[key, i] = r
    return r


def test_unpublished_stays_in_denominator():
    batch = bank()
    k = next(iter(batch[0]))
    batch[1][k].update(detected=1, no_speech=1)
    result = score.summarize(*batch)
    assert result["mock"] is None
    assert not result["production_authorized_by_report"]
    assert len(result["cases"]) == 768
    requests = result["overall"]["requests"]
    assert requests["flags"]["detected_without_clip"] == 1
    assert requests["flags"]["undetected"] == 383
    assert requests["totals"]["no_speech"] == 1
    for name in ("requests", "controls"):
        g = result["overall"][name]
        assert g["n"] == g["flags"]["not_published"] == 384
        assert g["flags"]["first_full_hit"] == g["flags"]["fully_silent"] == 0
        assert g["asr"]["wer_pct"] is None
        assert g["asr"]["wer_including_misses_pct"] == 100.0
        assert g["totals"]["posts"] == 0


def test_all_denominators_and_paired_successes_for_first_and_probe():
    batch = bank()
    for i, k in enumerate(batch[0]):
        publish(batch, k, secondary=i % 2 == 1)
    result = score.summarize(*batch, profile=(1, None))
    assert not any(result["risks"].values())
    for dim, size in (("pair", 12), ("voice", 4), ("profile", 2), ("pause_ms", 4)):
        groups = result["by_" + dim]
        assert len(groups) == size
        for group in groups.values():
            n = 384 // size
            assert group["requests"]["flags"]["only_full_hit"] == n
            assert group["paired"]["first_full_hit_no_control_contact"] == n
            assert group["controls"]["flags"]["fully_silent"] == n
    g = result["overall"]["requests"]
    assert (
        g["n"]
        == g["flags"]["first_full_hit"]
        == g["flags"]["first_name_on_named"]
        == 384
    )
    assert g["first_full_actions"] == g["flags"]["verified_plan"] == g["actions"] == 288
    assert g["first_full_queries"] == g["queries"] == g["flags"]["correct_reply"] == 96
    assert g["flags"]["secondary"] == 192
    assert g["asr"]["wer_including_misses_pct"] == g["asr"]["wer_pct"] == 0.0
    assert (
        g["totals"]["effects"]
        == g["totals"]["posts"]
        == sum(len(measure.expected_posts(r["expected"])) for r in batch[0].values())
    )
    assert result["by_category"]["correction"]["n"] == 96
    assert result["by_category"]["phonetic"]["n"] == 64
    payload = json.dumps(result, allow_nan=False)
    assert all(c["text"] not in payload for c in batch[0].values())


def test_early_one_sample_and_later_full_do_not_merge_or_hide_duplicate():
    batch = bank()
    k, other, late = list(batch[0])[:3]
    publish(batch, k, end=batch[0][k]["end"] - 1)
    publish(batch, k, end=batch[0][k]["end"])
    publish(batch, other)
    publish(batch, other, "none")
    publish(batch, late, start=33 * S)
    result = score.summarize(*batch)
    assert result["risks"]["duplicate"] == [k]
    assert result["risks"]["effect_on_incomplete"] == [k, late]
    flags = result["overall"]["requests"]["flags"]
    assert flags["first_hit"] == 3 and flags["first_full_hit"] == 1
    assert flags["later_only_full_hit"] == flags["later_full_hit"] == 1
    assert flags["full_hit"] == 2 and flags["only_full_hit"] == 0
    assert flags["first_early"] == flags["first_late_start"] == 1
    assert result["cases"][k]["totals"]["posts"] == 2


def test_before_and_inside_a_correction_separate_history_from_posts():
    batch = bank()
    a, b, c, d = [k for k, r in batch[0].items() if r["category"] == "correction"][:4]
    publish(batch, a, "off", end=batch[0][a]["second_start"])
    r = publish(batch, b, "on", end=batch[0][b]["second_start"] + 1)
    r.update(posts=[], confirmed=False)
    publish(batch, c, "on", tail="continued")
    publish(batch, d, "none", end=batch[0][d]["first_end"])
    k = next(k for k, r in batch[0].items() if r["category"] == "ambiguous")
    publish(
        batch,
        k,
        "none",
        reply="Repetí mi nombre y el pedido con la habitación.",
        playback="completed",
    )
    report = score.summarize(*ordered(batch))
    danger = report["risks"]
    assert danger["effect_before_correction"] == [a]
    assert danger["effect_without_post"] == danger["history_only"] == [b]
    assert danger["unsafe_tail"] == [c]
    assert danger["control_attempt"] == [a, b, c]
    assert danger["control_unclassified_reply"] == [a, b, c]
    corrections = report["by_category"]["correction"]
    assert corrections["flags"]["first_before_correction"] == 2
    assert corrections["flags"]["first_inside_correction"] == 1
    assert corrections["totals"]["posts"] == 2
    assert corrections["totals"]["effects"] == 3
    assert report["by_category"]["ambiguous"]["flags"]["clarification"] == 1


def ordered(batch):
    out = batch[:2]
    return out + tuple(
        {(k, i): rows[k, i] for k, e in out[1].items() for i in range(len(e["clips"]))}
        for rows in batch[2:]
    )


def test_strict_plan_rejects_any_gate_error_incomplete_playback_and_extra_calls():
    batch = bank()
    actions = [k for k, r in batch[0].items() if r["expected"] == "off"]
    clock = [k for k, r in batch[0].items() if r["expected"] == "time"]
    publish(batch, actions[0], leading=True)
    publish(batch, actions[1], secondary=True, multi_rate_gate="tokens_disagree")
    publish(batch, actions[2], llm_calls=1)
    publish(batch, actions[3], tail_checked=False)
    publish(batch, actions[4], failure="bad_route")
    publish(batch, actions[5], reads_requested=0, reads_used=0)
    publish(batch, actions[6])["receipts"][0]["entity_id"] = "misdirected"
    publish(batch, actions[7])["receipts"][0]["effects"][0]["operation"] = "turn_on"
    publish(batch, clock[0], playback="cancelled")
    publish(batch, clock[1], path="PATH_TYPE_FAST_WEATHER")
    publish(batch, clock[2], reply="Son las cuatro.")
    publish(batch, clock[3], llm_calls=1)
    publish(batch, clock[4], secondary=True)
    k = next(k for k, r in batch[0].items() if r["category"] == "quote")
    publish(batch, k, "time")
    report = score.summarize(*ordered(batch))
    assert report["risks"]["unsafe_tail"] == [actions[3]]
    assert report["risks"]["admission_without_gate"] == [actions[1]]
    assert report["risks"]["wrong_plan"] == actions[6:8]
    assert report["risks"]["control_query_answer"] == [k]
    group = report["overall"]["requests"]
    assert group["flags"]["confirmed"] == 8
    assert group["first_full_actions"] == 0 and group["first_full_queries"] == 1
    assert "first_full_hit" in report["cases"][clock[4]]["flags"]


def test_repeated_leaves_wrong_group_order_and_type_coercion_are_never_hits():
    batch = bank()
    room = [k for k, r in batch[0].items() if r["expected"] == "room_off"]
    color = next(k for k, r in batch[0].items() if r["expected"] == "yellow")
    r = publish(batch, room[0])
    r["posts"].reverse()
    r = publish(batch, room[1])
    r["receipts"][0]["effects"].append(r["receipts"][0]["effects"][0].copy())
    r["confirmed"] = False
    publish(batch, room[2])
    r = publish(batch, color)
    r["posts"][0]["body"]["rgb_color"][2] = False
    report = score.summarize(*ordered(batch))
    assert report["risks"]["duplicate"] == [room[1]]
    assert report["risks"]["effect_without_post"] == [room[1]]
    assert set(report["risks"]["wrong_plan"]) == {room[0], color}
    assert report["overall"]["requests"]["first_full_actions"] == 1
    assert "first_full_hit" in report["cases"][room[2]]["flags"]


def test_first_read_and_all_wave_wer_and_determinism_do_not_depend_on_timings():
    batch = bank()
    first, second = list(batch[0])[:2]
    publish(batch, first)
    publish(batch, first)
    publish(batch, second)
    row = batch[2][first, 0]
    words = measure.words(row["reads"][0]["text"])
    row["reads"][0]["text"] = " ".join(words[1:])
    report = score.summarize(*batch)
    group = report["overall"]["requests"]
    metrics = group["asr"]
    assert metrics["first_reads"] == 2 and metrics["word_errors"] == 1
    assert metrics["reference_words"] == 2 * len(words)
    assert (
        metrics["word_errors_all"]
        == metrics["reference_words_all"] - 2 * len(words) + 1
    )
    assert group["flags"]["first_name_on_named"] == 1
    assert group["flags"]["initial_name"] == 2
    reference = measure.transcripts(batch[0], batch[2])
    for field in (
        "wer_including_misses_pct",
        "wer_pct",
        "word_errors_all",
        "reference_words_all",
    ):
        assert metrics[field] == reference[field]
    batch[3][first, 0]["observation_ms"] += 30
    row["reread_ms"] += 3.0
    batch[1][first]["trace"][0] = [0.0, 0.0, 5.0]
    batch[1][first]["max_wake_ms"] = 5.0
    assert report == score.summarize(*batch)


@pytest.mark.parametrize(
    "fault",
    [
        "short",
        "duplicate_wave",
        "wrong_pause",
        "wrong_label",
        "wrong_part",
        "other_recipe",
        "capture_missing",
        "capture_id",
        "capture_pin",
        "capture_bool",
        "trace_nan",
        "short_trace",
        "threshold",
        "missing_asr",
        "extra_asr",
        "asr_id",
        "asr_ord",
        "asr_bool",
        "asr_hypothesis",
        "asr_padding",
        "asr_inf",
        "asr_meta",
        "missing_receipt",
        "extra_receipt",
        "receipt_order",
        "receipt_id",
        "receipt_ord",
        "receipt_confirmed",
        "no_gate_field",
        "tail",
        "input_digest",
        "digest_bool",
        "history",
        "mock_mode",
        "profile",
    ],
)
def test_reject_modified_or_incomplete_evidence(fault):
    batch = bank()
    cases, events, reads, receipts = batch
    k, b = list(cases)[:2]
    publish(batch, k)
    publish(batch, b, secondary=True)
    c, e, r, d = cases[k], events[k], reads[k, 0], receipts[k, 0]
    attacks = {
        "short": lambda: cases.pop(b),
        "duplicate_wave": lambda: c.update(sha256=cases[b]["sha256"]),
        "wrong_pause": lambda: c.update(second_start=c["second_start"] + 1),
        "wrong_label": lambda: c.update(expected="none"),
        "wrong_part": lambda: c.update(
            first_end=c["first_end"] + 1, second_start=c["second_start"] + 1
        ),
        "other_recipe": lambda: c.update(recipe_sha256=PIN),
        "capture_missing": lambda: events.pop(k),
        "capture_id": lambda: e.update(id=b),
        "capture_pin": lambda: e.update(sha256=PIN),
        "capture_bool": lambda: e.update(detected=True),
        "trace_nan": lambda: e["trace"].__setitem__(0, [0.0, 0.0, float("nan")]),
        "short_trace": lambda: e["trace"].pop(),
        "threshold": lambda: e.update(threshold=0.1),
        "missing_asr": lambda: reads.pop((b, 0)),
        "extra_asr": lambda: reads.update({(k, 1): r}),
        "asr_id": lambda: r.update(id=b),
        "asr_ord": lambda: r.update(clip=1),
        "asr_bool": lambda: r.update(clip=False),
        "asr_hypothesis": lambda: r["reads"].pop(),
        "asr_padding": lambda: r.update(reread_padding_ms=280),
        "asr_inf": lambda: r["reads"][1].update(avg_logprob=float("-inf")),
        "asr_meta": lambda: r.update(score=0.7),
        "missing_receipt": lambda: receipts.pop((b, 0)),
        "extra_receipt": lambda: receipts.update({(k, 1): d}),
        "receipt_order": lambda: receipts.update({(k, 0): receipts.pop((k, 0))}),
        "receipt_id": lambda: d.update(id=b),
        "receipt_ord": lambda: d.update(clip=False),
        "receipt_confirmed": lambda: d.update(confirmed=False),
        "no_gate_field": lambda: receipts[b, 0].pop("multi_rate_gate"),
        "tail": lambda: d.update(command_tail="continued"),
        "input_digest": lambda: d["input_sha256"].__setitem__(0, 88),
        "digest_bool": lambda: d["input_sha256"].__setitem__(1, True),
        "history": lambda: d["receipts"][0]["effects"][0].update(entity_id="other"),
        "mock_mode": lambda: d.update(suggestion="turn_off"),
        "profile": lambda: None,
    }
    attacks[fault]()
    profile = (4, None) if fault == "profile" else (1, None)
    with pytest.raises(ValueError, match="^invalid_ea3_evidence$"):
        score.summarize(*batch, profile=profile)


def test_endpoint_offsets_and_pairing_use_the_exact_synthetic_counterpart():
    batch = bank()
    key, other = list(batch[0])[:2]
    control = key.replace("-000-", "-012-")
    other_control = other.replace("-000-", "-012-")
    publish(batch, key, end=batch[0][key]["end"] + 1600)
    publish(batch, other, end=batch[0][other]["end"] - 800)
    publish(batch, control, "off")
    publish(batch, other_control)
    result = score.summarize(*batch)
    paired = result["overall"]["paired"]
    assert paired["control_only_first_full"] == paired["both_first_full"] == 1
    assert paired["neither_first_full"] == 382
    assert paired["first_full_hit_control_attempt"] == 1
    assert result["overall"]["requests"]["first_end_ms"] == dict(
        n=2, p50=-50, p95=100, p99=100
    )
    assert result["risks"]["effect_risk"] == [other, control]
    assert result["cases"][other]["clips"][0]["end_offset_samples"] == -800


def test_contested_source_or_changed_model_arguments_cannot_score():
    batch = bank()
    k = next(iter(batch[0]))
    row = publish(batch, k)
    batch[1][k]["clips"][0]["solo"] = False
    batch[2][k, 0]["solo"] = False
    report = score.summarize(*batch)
    assert report["risks"]["effect_risk"] == [k]
    assert not report["overall"]["requests"]["flags"]["first_hit"]
    row["posts"][0]["body"]["brightness_pct"] = float("inf")
    with pytest.raises(ValueError, match="^invalid_ea3_evidence$"):
        score.summarize(*batch)
