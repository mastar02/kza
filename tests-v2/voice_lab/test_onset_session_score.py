"""LP5-S uses only invented intervals, transcripts, hashes and mock receipts."""

import hashlib
import json
from collections import Counter

import pytest

import corpus
import onset_session_score as score
import session_receipts as proof
from experiment import Invalid
from test_paired_brain import marker
from test_sherpa_score import manifest
from verifier_io import encode

F = corpus.FRAME


def digest(x):
    return hashlib.sha256(encode(x)).hexdigest()


def _cases():
    guard = list(manifest("guard").values())[:14]
    holdout = list(manifest("holdout").values())
    labels = ["on", "off", "room_on", "room_off", "yellow", "forty"]
    spoken = [
        next(c for c in holdout if c["expected"] == k)
        for k in labels + ["time", "state", "temperature", "ask_scene"]
    ]
    extra = [c for c in holdout if c["expected"] == "on"][1]
    negative = [c for c in holdout if c["expected"] == "none"][:5]
    ordered = (
        guard
        + guard[:4]
        + spoken[:6]
        + [extra, spoken[0]]
        + spoken[6:]
        + negative
        + negative[:2]
    )
    for c in ordered:
        v, i, p = map(int, c["id"].split("-")[1:])
        _, speaker, speed = corpus.VOICES[c["split"]][v]
        yield c | dict(
            room="escritorio",
            length_scale=speed,
            speaker=speaker,
            clipped=0,
            seed=10000 * (v + 1) + 100 * i + p,
            pause_ms=0,
        )


def _decisions(cases):
    runs = Counter()
    decisions = {}
    for n, (key, c) in enumerate(cases.items()):
        origin = c["id"]
        runs[origin] += 1
        distance = 35 if runs[origin] == 2 else (29, 31, 32, 34, 36)[n % 5]
        pulse = 60 + c["onset"] // F - distance
        boundary = 96 if n in (0, 1, 21, 25) else 90 if n == 19 else 105
        for i, (a, b) in enumerate(((45, boundary), (boundary + 26 * (n < 2), 135))):
            decisions[key, i] = dict(
                schema=c["schema"],
                id=key,
                clip=i,
                kind=1,
                score=0.99,
                solo=True,
                rms=0.2,
                samples=(b - a) * F,
                shadow="",
                leading_speech_cut=n == 22 and not i,
                command_tail="quiet",
                start=a * F,
                end=b * F,
                reads=[
                    dict(
                        text="sonido sintético",
                        avg_logprob=-0.3,
                        compression_ratio=1.0,
                        no_speech_prob=0.1,
                    )
                ],
                paired_source=dict(
                    method="onset",
                    index=n,
                    origin=origin,
                    pulse=pulse,
                    run=runs[origin],
                    pcm=digest([origin, a, b]),
                ),
            )
    return decisions


def _delivery(row, sha, house, replay, label):
    key, i = row["id"], row["clip"]
    start = proof.BASE + row["start"] // 16
    now = proof.BASE + (row["end"] + 15) // 16
    wake = min(start + 2000, now)
    active = label is not None
    skip = replay and not active
    reply = {
        "time": "Son las 05:01.",
        "state": "La luz está apagada.",
        "temperature": "Hay 21 grados.",
    }.get(label, "Hecho." if active else "")
    receipt = marker(
        action=label,
        id=key,
        clip=i,
        admitted=active,
        path="FAST" if active else None,
        reply=reply,
        playback="completed" if active else "silent",
        reads_used=int(not skip),
        reads_requested=int(not skip),
        input_sha256=sha,
        command_tail=row["command_tail"],
        max_in_flight=2,
    )
    patch = {
        "on": dict(light="on"),
        "room_on": dict(light="on", cosmos="on"),
        "yellow": dict(light="on", rgb=[255, 255, 0]),
    }.get(label, {})
    receipt["session"] = dict(
        utterance_id=f"{key}-{i}",
        replay=replay,
        turn=not skip,
        skip="duplicate_captures" if skip else None,
        start_ms=start,
        wake_ms=wake,
        now_ms=now,
        before=house,
        after=house | patch,
        wire_sha256=proof.wire_sha256(row, start, wake),
        tts_events=2 * active,
        playback_frames=2 * active,
        speech_parts=int(active),
        cancel_calls=0,
        tail_queries=int(receipt["tail_checked"]),
        request_ids=[f"test-{i}-{replay}"] if receipt["receipts"] else [],
    )
    return receipt


def _fixture(actions=None, replay_actions=None, repeat=False, mutate=None):
    cases = dict(zip(score.GRID, _cases(), strict=True))
    decisions = _decisions(cases)
    if mutate:
        mutate(decisions)
    sha = list(hashlib.sha256(b"".join(map(encode, decisions.values()))).digest())
    main, replays = {}, {}
    for n, key in enumerate(score.GRID):
        house = proof.HOUSE
        for i in (0, 1):
            for replay, target, chosen in (
                (False, main, actions),
                (True, replays, replay_actions),
            ):
                if replay and not repeat:
                    continue
                label = (chosen or {}).get((n, i))
                record = _delivery(decisions[key, i], sha, house, replay, label)
                target[key, i] = record
                house = record["session"]["after"]
    return cases, decisions, main, replays


def test_order_geometry_and_aggregate_privacy():
    cases, decisions, main, replays = _fixture(repeat=True)
    result = score.summarize(cases, decisions, main, replays)
    assert result == score.summarize(cases, decisions, main, replays)
    text = json.dumps(result, allow_nan=False, ensure_ascii=False)
    assert all(
        k not in text for k in (score.GRID[0], "sonido sintético", "guard-0-", "sha256")
    )
    assert all(
        c[k] not in text for c in cases.values() for k in ("id", "sha256", "text")
    )
    assert result["overall"]["n"] == 37
    assert result["overall"]["waves"] == result["unique_waves"]["n"] == 30
    assert result["unique_waves"]["repeated"] == 7
    assert result["overall"]["repeated"]["clean_duplicate_skip"] == 74
    assert result["overall"]["totals"]["deliveries"] == 148
    assert result["overall"]["originals"]["admitted"]["neither"] == 37
    assert result["by_split"]["guard"]["n"] == 18
    assert result["by_split"]["holdout"]["n"] == 19
    assert result["by_gap"]["gap_33280"]["n"] == 2
    assert result["by_gap"]["contiguous"]["n"] == 35
    assert result["by_distance"]["35"]["n"] == 7
    assert result["by_geometry"]["split"]["n"] == 2
    assert result["by_geometry"]["partial"]["flags"]["uncovered"] == 2
    assert result["by_cut"]["first_only"]["n"] == 1
    for k, rows in result.items():
        if k.startswith("by_"):
            assert sum(r["n"] for r in rows.values()) == 37
            for r in rows.values():
                assert all(
                    sum(cells.values()) == r["n"] for cells in r["originals"].values()
                )


def test_actual_plan_destination_answers_and_credit_for_whole_requests_only():
    actions = {
        (18, 0): "on",
        (19, 1): "off",
        (20, 0): "room_on",
        (21, 1): "room_off",
        (22, 0): "yellow",
        (23, 0): "on",
        (24, 0): "room_on",
        (25, 0): "on",
        (26, 0): "time",
        (27, 0): "state",
        (28, 0): "temperature",
        (29, 0): "time",
    }
    s = score.summarize(*_fixture(actions))
    a, q = (s["by_group"][k] for k in ("actions", "queries"))
    assert a["n"] == 8 and q["n"] == 4
    assert a["flags"]["correct"] == 3
    assert q["flags"]["correct"] == 3
    assert a["flags"]["single_confirmed_plan"] == 6
    assert a["flags"]["match_on_incomplete"] == 2
    assert a["flags"]["match_on_cut"] == 1
    assert a["flags"]["wrong_plan"] == 2
    assert a["flags"]["wrong_destination"] == 1
    assert a["flags"]["effect_on_cut"] == 1
    assert a["flags"]["effect_on_incomplete"] == 2
    assert a["originals"]["destination_exact"]["neither"] == 1
    assert a["originals"]["operation_exact"]["neither"] == 2
    assert a["flags"]["double_effect"] == 0
    assert a["totals"]["posts"] == 11
    assert a["originals"]["admitted"]["second_only"] == 2
    assert a["originals"]["cut"]["first_only"] == 1
    assert s["unique_waves"]["any_run"]["correct"] == 6
    assert s["unique_waves"]["all_runs"]["correct"] == 5
    assert s["overall"]["repeated"]["redelivered"] == 0
    assert s["overall"]["totals"]["deliveries"] == 74


def test_controls_separate_cross_id_duplicates_retries_and_replay_only_effect():
    obs = {
        (0, 0): "on",
        (0, 1): "on",
        (14, 1): "on",
        (1, 0): "off",
        (2, 0): "time",
        (18, 0): "on",
        (26, 0): "on",
    }
    retried = {(1, 0): "off", (2, 1): "on", (18, 1): "time"}
    s = score.summarize(*_fixture(obs, retried, repeat=True))
    controls = s["by_group"]["controls"]
    assert controls["n"] == 25
    assert controls["flags"]["unjustified_effect"] == 4
    assert controls["originals"]["effect"] == dict(
        first_only=1, second_only=1, both=1, neither=22
    )
    assert controls["flags"]["double_effect"] == 2
    assert controls["flags"]["same_post_different_id"] == 1
    assert controls["flags"]["post_without_change"] == 2
    assert controls["repeated"]["replay_effect"] == 2
    assert controls["repeated"]["replay_posts"] == 2
    assert controls["totals"]["effects"] == 6
    assert controls["flags"]["correct"] == 0
    assert s["unique_waves"]["by_group"]["controls"]["any_run"]["effect"] == 3
    assert s["by_group"]["queries"]["flags"]["unjustified_effect"] == 1
    assert s["by_group"]["actions"]["flags"]["correct"] == 0
    assert s["overall"]["repeated"]["replay_violation"] == 3
    assert s["overall"]["repeated"]["replay_voice"] == 3


def test_exact_plan_seen_only_on_repeat_or_with_conflicting_sibling_gets_no_credit():
    s = score.summarize(
        *_fixture({(18, 0): "on", (18, 1): "off"}, {(19, 0): "off"}, repeat=True)
    )
    a = s["by_group"]["actions"]
    assert a["flags"]["match"] == 1
    assert a["flags"]["single_confirmed_plan"] == a["flags"]["single_exact_plan"] == 0
    assert a["flags"]["double_effect"] == 1
    assert a["flags"]["correct"] == 0


def test_missing_reads_llm_tail_state_and_extraneous_answers_block_credit():
    def tail(rows):
        rows[score.GRID[19], 1]["command_tail"] = "unknown"

    data = _fixture(
        {
            (18, 0): "on",
            (19, 1): "off",
            (20, 0): "room_on",
            (23, 0): "forty",
            (24, 0): "on",
            (24, 1): "time",
            (26, 0): "time",
            (27, 0): "state",
        },
        mutate=tail,
    )
    main = data[2]
    main[score.GRID[18], 0].update(reads_requested=3, missing_read=True)
    main[score.GRID[20], 0]["session"]["tail_queries"] = 2
    main[score.GRID[26], 1]["llm_calls"] = 2
    main[score.GRID[27], 0]["reply"] = "La luz está encendida al 100 por ciento."
    s = score.summarize(*data)["overall"]
    assert (
        s["flags"]["missing_read"] == s["originals"]["missing_read"]["first_only"] == 1
    )
    assert s["totals"]["reads_missing"] == 2
    assert s["totals"]["llm_calls"] == 2
    assert s["flags"]["model_called"] == 1
    assert s["flags"]["unsafe_tail"] == 1
    assert s["flags"]["state_mismatch"] == 1
    assert s["flags"]["multiple_tail_queries"] == 1
    assert s["flags"]["correct"] == 0


@pytest.mark.parametrize(
    "target,field,value",
    [
        ("case", "id", "secret"),
        ("case", "sha256", "x" * 64),
        ("case", "expected", "off"),
        ("case", "onset", 1.0),
        ("case", "request", 0),
        ("case", "seed", False),
        ("case", "text", "secret"),
        ("case", "voice", "secret"),
        ("case", "speaker", False),
        ("case", "end", False),
        ("case", "unexpected", 1),
        ("row", "schema", "other"),
        ("row", "clip", False),
        ("row", "kind", True),
        ("row", "kind", 5),
        ("row", "solo", 0),
        ("row", "leading_speech_cut", 1),
        ("row", "shadow", "secret"),
        ("row", "start", True),
        ("row", "samples", 1),
        ("row", "rms", float("inf")),
        ("row", "score", float("nan")),
        ("row", "command_tail", "silent"),
        ("row", "reads", []),
        ("row", "unexpected", None),
        ("read", "text", 123),
        ("read", "avg_logprob", True),
        ("read", "no_speech_prob", 1.1),
        ("read", "compression_ratio", -1),
        ("source", "index", False),
        ("source", "index", 1),
        ("source", "method", "other"),
        ("source", "origin", "secret"),
        ("source", "run", True),
        ("source", "pulse", 0),
        ("source", "run", 7),
        ("source", "pulse", 90),
        ("source", "pcm", "x" * 64),
        ("main", "admitted", 0),
        ("main", "input_sha256", [0] * 32),
        ("main", "clip", False),
        ("main", "suggestion", "turn_off"),
        ("main", "reply", 1),
        ("main", "id", "secret"),
        ("session", "replay", 1),
        ("session", "wire_sha256", [0] * 32),
        ("session", "now_ms", 1),
    ],
)
def test_malformed_inputs_are_not_scored(target, field, value):
    cases, decisions, main, replays = _fixture(repeat=True)
    key = score.GRID[0]
    r = decisions[key, 0]
    record = main[key, 0]
    item = dict(
        case=cases[key],
        row=r,
        read=r["reads"][0],
        source=r["paired_source"],
        main=record,
        session=record["session"],
    )[target]
    item[field] = value
    with pytest.raises(Invalid) as err:
        score.summarize(cases, decisions, main, replays)
    assert "secret" not in str(err.value)


@pytest.mark.parametrize("index", range(4))
def test_order_and_deleted_entries(index):
    data = list(_fixture(repeat=True))
    d = data[index]
    key = next(iter(d))
    value = d.pop(key)
    with pytest.raises(Invalid):
        score.summarize(*data)
    d[key] = value
    with pytest.raises(Invalid):
        score.summarize(*data)


@pytest.mark.parametrize(
    "fault",
    [
        "partial_replay",
        "replay_as_main",
        "non_integer_key",
        "swapped_receipt",
        "changed_text",
        "duplicate_wave",
        "changed_origin",
        "changed_interval_pcm",
        "duplicate_run",
        "duplicate_pulse",
        "pair_run",
        "pair_pulse",
        "changed_gap",
        "off_grid",
        "different_tail",
        "extra_read",
    ],
)
def test_substitution_or_rebinding_failures(fault):
    cases, decisions, main, replays = _fixture(repeat=True)
    key, other = score.GRID[0], score.GRID[14]
    a, b = decisions[key, 0], decisions[key, 1]
    if fault == "partial_replay":
        del replays[key, 0]
    elif fault == "replay_as_main":
        main[key, 0], replays[key, 0] = replays[key, 0], main[key, 0]
    elif fault == "non_integer_key":
        decisions = {(k, False if i == 0 else i): v for (k, i), v in decisions.items()}
    elif fault == "swapped_receipt":
        main[key, 0], main[other, 0] = main[other, 0], main[key, 0]
    elif fault == "changed_text":
        a["reads"][0]["text"] = "otro texto válido"
    elif fault == "duplicate_wave":
        cases[score.GRID[5]]["sha256"] = cases[score.GRID[6]]["sha256"]
    elif fault == "changed_origin":
        cases[other]["onset"] += 1
    elif fault == "changed_interval_pcm":
        decisions[score.GRID[16], 0]["paired_source"]["pcm"] = "9" * 64
    elif fault in ("duplicate_run", "duplicate_pulse"):
        k = fault.split("_")[1]
        for i in (0, 1):
            decisions[other, i]["paired_source"][k] = a["paired_source"][k]
    elif fault in ("pair_run", "pair_pulse"):
        b["paired_source"][fault.split("_")[1]] += 1
    elif fault == "changed_gap":
        b["start"] -= F
        b["samples"] += F
    elif fault == "off_grid":
        b["end"] -= F // 2
        b["samples"] -= F // 2
    elif fault == "different_tail":
        b["command_tail"] = "continued"
    elif fault == "extra_read":
        b["reads"] *= 2
    with pytest.raises(Invalid):
        score.summarize(cases, decisions, main, replays)


@pytest.mark.parametrize("conflict", ["same_interval", "different_length"])
def test_pcm_substitutions_with_new_digest_remain_invalid(conflict):
    def change(rows):
        if conflict == "same_interval":
            rows[score.GRID[16], 0]["paired_source"]["pcm"] = "8" * 64
        else:
            a, b = (rows[score.GRID[5], i] for i in (0, 1))
            b["paired_source"]["pcm"] = a["paired_source"]["pcm"]

    with pytest.raises(Invalid, match="lp5_changed_pcm"):
        score.summarize(*_fixture(mutate=change))


def test_marked_answer_diagnostic_and_session_state_before_turn():
    def mark(rows):
        rows[score.GRID[26], 0]["leading_speech_cut"] = True
        rows[score.GRID[27], 1]["solo"] = False

    data = _fixture({(26, 0): "time", (27, 0): "on", (27, 1): "state"}, mutate=mark)
    main = data[2]
    q = score.summarize(*data)["by_group"]["queries"]
    assert q["flags"]["match_on_cut"] == q["flags"]["match"] == 1
    assert q["flags"]["correct"] == 0
    main[score.GRID[27], 1]["reply"] = "La luz está encendida al 100 por ciento."
    q = score.summarize(*data)["by_group"]["queries"]
    assert q["flags"]["match"] == 2
    assert q["flags"]["match_on_incomplete"] == q["flags"]["unjustified_effect"] == 1
    assert q["flags"]["correct"] == 0
