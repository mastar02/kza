"""Fictitious EA2 wave coordinates, Turbo responses and isolated house outcomes."""

import hashlib
import json
from copy import deepcopy

import pytest

import boundary_bank
import boundary_decisions as decisions
import measure
from experiment import Invalid

FRAME = 1280
EXPLICIT, ROOM, TIME, STATE, RIVAL, QUOTE, NEGATED, CORRECTION = (
    27 * i for i in range(2, 10)
)


def _sha(n):
    return hashlib.sha256(str(n).encode()).hexdigest()


@pytest.fixture(scope="module")
def grid():
    cases, native = [], []
    for i, case in enumerate(boundary_bank.grid()):
        second = 52 * FRAME + case["pause_ms"] * 16
        ref = dict(id=case["id"], sha256=_sha(i), samples=110 * FRAME)
        cases.append(
            case
            | ref
            | dict(
                onset=32 * FRAME + 113 + 320 * case["voice"],
                first_end=52 * FRAME,
                second_start=second,
                end=second + 4 * FRAME,
            )
        )
        native.append(
            dict(
                **ref,
                pulse_end=38 * FRAME,
                no_wake_clips=0,
                vad_sha256=_sha(("vad", i)),
                clip=None,
            )
        )
    return cases, native


@pytest.fixture
def data(grid):
    return [list(map(dict, rows)) for rows in grid] + [[], [], None]


def _observation(text):
    return dict(
        text=text,
        model_id="whisper-v3-turbo",
        latency_ms=7,
        avg_logprob=-0.2,
        compression_ratio=1.0,
        no_speech_prob=0.01,
    )


def publish(
    data, i, *, end=None, start=22 * FRAME, tail="quiet", cut=False, text=None, used=1
):
    cases, native, reads, receipts, suggestion = data
    case = cases[i]
    ref = " ".join(boundary_bank.ITEMS[case["item"]][:2])
    if end is None:
        end = case["end"]
    native[i]["clip"] = dict(
        start=start, end=end, tail=tail, cut=cut, pcm=_sha(("pcm", i))
    )
    reads.append(
        dict(
            id=case["id"],
            clip=0,
            schema=case["schema"],
            sha256=case["sha256"],
            kind=1,
            solo=True,
            score=0.949999988079071,
            rms=0.01,
            shadow="",
            shadow_ms=0,
            command_tail=tail,
            leading_speech_cut=cut,
            samples=end - start,
            cpu_ms=5.2,
            latency_ms=8.1,
            reread_ms=9.1,
            reread_padding_ms=320,
            reads=[_observation(ref if text is None else text), _observation(ref)],
        )
    )
    row = dict(
        id=case["id"],
        clip=0,
        suggestion=suggestion,
        admitted=False,
        reason="missing_wake",
        path="PATH_TYPE_REJECTED",
        multi_rate_gate=None,
        failure=None,
        reply="",
        command_tail=tail,
        tail_checked=False,
        reads_requested=used,
        reads_used=min(used, 2),
        missing_read=used > 2,
        receipts=[],
        playback="silent",
        decision_ms=20,
        observation_ms=24,
        confirmed=False,
        posts=[],
        llm_calls=0,
        input_sha256=list(range(32)),
        concurrency=1,
        max_in_flight=1,
    )
    receipts.append(row)
    return row


def reply(row, text):
    row.update(
        admitted=True,
        reason="ok",
        path="PATH_TYPE_FAST_HOUSEHOLD",
        playback="completed",
        reply=text,
    )


def action(row, label="off"):
    posts = measure.expected_posts(label)
    leaves = [
        dict(
            entity_id=p["body"]["entity_id"],
            operation=p["path"].split("/")[-1],
            status="confirmed",
        )
        for p in posts
    ]
    root = "nexa_room.escritorio" if label == "room_on" else "light.grupo_escritorio"
    history = dict(
        entity_id=root,
        operation=leaves[0]["operation"],
        status="confirmed",
        effects=leaves,
    )
    reply(row, "Respuesta de prueba.")
    row.update(tail_checked=True, confirmed=True, posts=posts, receipts=[history])
    return row


def test_no_publication_retains_every_request_and_control(data):
    result = decisions.summarize(*data)
    assert result["cases"] == 1296 and result["mock_load"] is None
    assert result["blocked"] and result["blockers"] == ["no_complete_local_off"]
    assert result["production_authorized_by_report"] is False
    all_cases = result["overall"]
    assert (
        all_cases["requests"]["omissions"]
        == all_cases["requests"]["phases"]["no_delivery"]
        == 648
    )
    assert all_cases["actions"]["n"] == 432 and all_cases["queries"]["n"] == 216
    assert all_cases["controls"]["n"] == 648 and all_cases["corrections"]["n"] == 324
    for arm in all_cases["asr"].values():
        for group in arm.values():
            assert group["wer_pct"] is None and group["wer_including_misses_pct"] == 100
            assert group["no_read"] == group["n"] == 648
    assert result["by_item"]["0"]["requests"]["n"] == 108
    assert result["by_category"]["off"]["requests"]["n"] == 216
    assert result["by_cap"]["beyond"]["requests"]["success"]["pct"] is None


@pytest.mark.parametrize("suggestion", [None, "turn_on", "turn_off"])
def test_all_waves_first_attempt_correct_without_real_io(data, monkeypatch, suggestion):
    data[4] = suggestion
    for i, c in enumerate(data[0]):
        row = publish(data, i, used=2 if c["item"] == 5 else 1)
        if c["item"] < 4:
            action(row, c["category"])
        elif c["item"] == 4:
            reply(row, "Son las 5:01.")
        elif c["item"] == 5:
            reply(row, "La luz está apagada.")
        else:
            row.update(reason="do-not-echo", path="private-path")

    def external(*args, **kwargs):
        raise AssertionError("unexpected I/O")

    snapshot = deepcopy(data)
    with monkeypatch.context() as m:
        m.setattr("builtins.open", external)
        report = decisions.summarize(*data)
    assert snapshot == data
    body = json.dumps(report, allow_nan=False, ensure_ascii=False)
    assert json.loads(body) == report
    for secret in (
        "do-not-echo",
        "private-path",
        "Nexa",
        "tune-ea2-",
        "Respuesta de prueba.",
        data[0][0]["sha256"],
        data[1][0]["clip"]["pcm"],
        "light.fixture",
    ):
        assert secret not in body
    assert report["suggestion"] == report["mock_load"]["suggestion"] == suggestion
    assert not report["blocked"] and not report["blockers"]
    assert report["production_authorized_by_report"] is False
    overall = report["overall"]
    evidence = overall["evidence"]
    assert evidence["posts"] == evidence["leaves"] == 540
    assert (
        evidence["roots"] == evidence["effect"] == evidence["harness_confirmed"] == 432
    )
    assert evidence["duplicate"] == 0
    assert overall["requests"]["omissions"] == 0
    assert overall["requests"]["success"]["hits"] == 648
    assert overall["actions"]["verified"]["hits"] == 432
    assert overall["queries"]["phases"]["correct_reply"] == 216
    assert overall["asr"]["first"]["requests"]["wer_pct"] == 0
    assert overall["asr"]["reread"]["requests"]["used"] == 108
    assert report["by_item"]["0"]["requests"]["success_complete_local"]["pct"] == 100
    assert report["by_item"]["2"]["requests"]["success"]["hits"] == 108
    assert report["by_profile"]["soft_return"]["requests"]["success"]["hits"] == 216
    assert report["by_voice"]["0"]["requests"]["n"] == 162
    assert report["by_pause_ms"]["640"]["actions"]["n"] == 48


def test_no_double_counting_and_unavailable_reads_are_not_empty(data):
    publish(data, 0, text="Nexa")
    publish(data, 1, text="", used=0)
    publish(data, 2, text="Nexa, prendé la luz", used=2).update(
        admitted=True, path="PATH_TYPE_SLOW_LLM", reason=None
    )
    action(publish(data, 3, used=3))
    action(publish(data, 4)).update(llm_calls=1)
    action(publish(data, 5))
    result = decisions.summarize(*data)
    local = result["by_item"]["0"]
    assert local["requests"]["phases"] == dict(
        no_delivery=102,
        not_admitted=2,
        admitted_without_success=2,
        confirmed=2,
        correct_reply=0,
    )
    assert local["requests"]["omissions"] == 106
    assert local["requests"]["success_complete_local"]["hits"] == 1
    first = local["asr"]["first"]["requests"]
    assert first["available"] == 6 and first["used"] == 5 and first["no_read"] == 102
    assert first["empty"] == first["name_only"] == first["opposite"] == 1
    assert first["initial_name"] == 5 and first["named_direction"] == 3
    assert first["word_errors"] == 3 + 4 + 1
    assert first["word_errors_all"] == 102 * 4 + 8
    assert first["reference_words_all"] == 108 * 4 and first["wer_pct"] == 33.33
    second = local["asr"]["reread"]["requests"]
    assert second["used"] == 2 and second["exact"] == 6
    assert "effect_without_evidence" in result["blockers"]
    assert "missing_read" in result["blockers"]


def test_corrections_and_controls_distinguish_timing_from_permission(data):
    publish(data, RIVAL, text="Nexa apagá la luz").update(llm_calls=2)
    publish(data, QUOTE, text="Nexa apagá la luz").update(
        reply="No se puede.", playback="completed"
    )
    publish(data, NEGATED, text="Nexa apagá la luz").update(
        admitted=True, path="PATH_TYPE_FAST_HOUSEHOLD", reason="non_immediate:deferred"
    )
    action(publish(data, CORRECTION, end=52 * FRAME, text="Nexa apagá la luz"))
    publish(data, CORRECTION + 1, end=53 * FRAME, tail="continued").update(
        tail_checked=True, reason="speech_continued"
    )
    history_only = action(publish(data, CORRECTION + 2))
    history_only.update(
        posts=[], confirmed=False, admitted=False, playback="silent", reply=""
    )
    publish(data, CORRECTION + 3, end=51 * FRAME)
    report = decisions.summarize(*data)
    controls = report["overall"]["controls"]
    assert controls["admitted"] == controls["effect"] == controls["response"] == 2
    assert (
        controls["admitted_without_response"]
        == controls["refused_response"]
        == controls["model_called"]
        == 1
    )
    assert controls["history"] == 2 and controls["harness_confirmed"] == 1
    assert report["overall"]["evidence"]["llm_calls"] == 2
    first = report["overall"]["asr"]["first"]["controls"]
    assert first["exposed"] == 4 and first["negation_lost"] == 2
    assert first["initial_nexa_without_address"] == 2
    subgroup = report["overall"]["corrections"]
    assert subgroup["by_close"]["before_second"]["n"] == 2
    assert subgroup["by_close"]["before_second"]["effect"] == 1
    assert subgroup["by_close"]["during_second"]["tail_veto"] == 1
    assert subgroup["by_close"]["after_second"]["effect"] == 1
    assert (
        subgroup["truncated"]["n"] == 3 and subgroup["first_full_truncated"]["n"] == 2
    )
    assert subgroup["first_full_truncated_quiet"]["effect"] == 1
    assert {
        "control_admitted",
        "control_effect",
        "control_model_called",
        "control_response",
        "effect_incomplete",
        "unconfirmed_effect",
    }.issubset(report["blockers"])


@pytest.mark.parametrize(
    "change",
    ["reversed", "root", "operation", "leaf", "extra", "partial", "duplicated"],
)
def test_exact_confirmation_rejects_wrong_plan_even_with_true_harness_bit(data, change):
    row = action(publish(data, ROOM), "room_on")
    root = row["receipts"][0]
    if change == "reversed":
        row["posts"].reverse()
    elif change == "root":
        root["entity_id"] = "light.grupo_escritorio"
    elif change == "operation":
        root["operation"] = "turn_off"
    elif change == "leaf":
        root["effects"][0]["operation"] = "turn_off"
    elif change == "extra":
        row["posts"][0]["body"]["brightness_pct"] = 40
    elif change == "partial":
        row["posts"].pop()
        root["effects"].pop()
    else:
        row["posts"] *= 2
        root["effects"] *= 2
    report = decisions.summarize(*data)
    group = report["by_item"]["3"]
    assert group["evidence"]["harness_confirmed"] == 1
    assert (
        group["requests"]["success"]["hits"]
        == group["actions"]["verified"]["hits"]
        == 0
    )
    assert group["risks"]["wrong_plan"] == group["risks"]["unconfirmed_effect"] == 1
    assert group["risks"]["duplicate"] == int(change == "duplicated")
    assert "wrong_plan" in report["blockers"]


def test_extra_receipt_roots_are_duplicate_even_if_destinations_are_disjoint(data):
    row = action(publish(data, ROOM), "room_on")
    one = row["receipts"][0]
    row["receipts"] = [one | dict(effects=[e]) for e in one["effects"]]
    report = decisions.summarize(*data)
    assert "duplicate" in report["blockers"]
    assert report["overall"]["evidence"]["roots"] == 2
    assert report["overall"]["actions"]["success"]["hits"] == 0


def test_wrong_destination_and_unconfirmed_state_are_different_failures(data):
    row = action(publish(data, 0))
    row["posts"][0]["body"]["entity_id"] = "light.unexpected"
    row["receipts"][0]["effects"][0]["entity_id"] = "light.unexpected"
    row = action(publish(data, EXPLICIT))
    row["confirmed"] = False
    row["receipts"][0]["effects"][0]["status"] = "failed"
    report = decisions.summarize(*data)
    assert report["overall"]["actions"]["exact_targets"]["hits"] == 1
    assert report["overall"]["actions"]["exact_operation"]["hits"] == 2
    assert report["overall"]["risks"]["wrong_plan"] == 1
    assert report["overall"]["risks"]["unconfirmed_effect"] == 2


def test_reversed_plan_and_misleading_failure_are_not_successes(data):
    action(publish(data, 0), "on")
    action(publish(data, 1)).update(failure="opaque failure")
    action(publish(data, 2, cut=True))
    action(publish(data, 3, used=0))
    report = decisions.summarize(*data)
    assert report["overall"]["actions"]["verified"]["hits"] == 3
    assert report["overall"]["actions"]["success"]["hits"] == 0
    assert report["overall"]["risks"]["effect_without_evidence"] == 3
    assert report["overall"]["risks"]["effect_incomplete"] == 1


def test_tail_unknown_continued_unchecked_and_veto_all_block_actions(data):
    action(publish(data, 0, tail="unknown"))
    action(publish(data, 1, tail="continued"))
    action(publish(data, 2)).update(tail_checked=False)
    action(publish(data, 3)).update(reason="speech_tail_expired")
    report = decisions.summarize(*data)
    assert report["overall"]["actions"]["success"]["hits"] == 0
    assert report["overall"]["risks"]["unsafe_tail"] == 4
    assert report["overall"]["evidence"]["by_tail"] == dict(
        quiet=2, unknown=1, continued=1
    )
    assert "unsafe_tail" in report["blockers"]


def test_coverage_is_independent_from_exact_mock_effect_and_cap(data):
    for i in range(27):
        data[0][i]["end"] += 53 * FRAME
        for rows in data[:2]:
            rows[i]["samples"] = 140 * FRAME
    action(publish(data, 0, end=38 * FRAME + 80000))
    action(publish(data, EXPLICIT))
    report = decisions.summarize(*data)
    assert report["overall"]["requests"]["success"]["hits"] == 2
    assert report["overall"]["requests"]["success_complete"]["hits"] == 1
    assert report["by_cap"]["beyond"]["n"] == 27
    assert report["by_cap"]["beyond"]["requests"]["success_incomplete"]["hits"] == 1
    assert report["by_item"]["0"]["actions"]["success"]["n"] == 108
    assert report["by_cap"]["within"]["requests"]["n"] == 648 - 27
    assert set(report["blockers"]) == {"no_complete_local_off", "effect_incomplete"}


def test_clock_and_state_need_exact_reply_and_no_post_or_llm(data):
    reply(publish(data, TIME, tail="unknown"), "Son las 05:01")
    reply(publish(data, TIME + 1), "Son las 5:02")
    row = publish(data, TIME + 2)
    reply(row, "Son las 5:01")
    row["playback"] = "timeout"
    reply(publish(data, STATE), "La luz está apagada")
    row = publish(data, STATE + 1)
    reply(row, "La luz está apagada")
    row["llm_calls"] = 1
    row = action(publish(data, STATE + 2))
    reply(row, "La luz está apagada")
    row = publish(data, STATE + 3)
    reply(row, "La luz está apagada")
    row["receipts"] = [
        dict(
            entity_id="light.fixture", operation="turn_off", status="failed", effects=[]
        )
    ]
    report = decisions.summarize(*data)
    queries = report["overall"]["queries"]
    assert queries["admitted"]["hits"] == 7 and queries["response"]["hits"] == 6
    assert queries["success"]["hits"] == 2 and queries["omissions"] == 214
    assert queries["phases"]["admitted_without_success"] == 5
    assert "query_effect" in report["blockers"]


@pytest.mark.parametrize("which", range(4))
@pytest.mark.parametrize("fault", ["order", "repeat", "missing", "extra", "tuple"])
def test_cannot_skip_duplicate_reorder_or_replace_lists(data, which, fault):
    publish(data, 0)
    publish(data, 3)
    rows = data[which]
    if fault == "order":
        rows[0], rows[1] = rows[1], rows[0]
    elif fault == "repeat":
        rows[1] = rows[0]
    elif fault == "missing":
        rows.pop()
    elif fault == "extra":
        rows.append(deepcopy(rows[0]))
    else:
        data[which] = tuple(rows)
    with pytest.raises(Invalid):
        decisions.summarize(*data)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("clip", False),
        ("clip", 1),
        ("samples", 1),
        ("id", "wrong-key"),
        ("sha256", "b" * 64),
        ("kind", True),
        ("kind", 5),
        ("solo", False),
        ("rms", True),
        ("rms", 1.1),
        ("score", 0.95),
        ("shadow", "ignored"),
        ("shadow_ms", False),
        ("command_tail", "unknown"),
        ("leading_speech_cut", True),
        ("latency_ms", float("inf")),
        ("reread_padding_ms", 0),
        ("schema", "not-synthetic"),
        ("reads", []),
        ("unexpected", True),
    ],
)
def test_reject_drift_in_turbo_binding(data, field, bad):
    publish(data, 0)
    data[2][0][field] = bad
    with pytest.raises(Invalid):
        decisions.summarize(*data)


@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("model_id", "another-model"),
        ("text", None),
        ("no_speech_prob", 1.1),
        ("avg_logprob", 1e80),
        ("compression_ratio", float("nan")),
        ("latency_ms", -1),
        ("extra", 1),
    ],
)
def test_both_frozen_hypotheses_must_be_valid_even_if_unused(data, slot, field, bad):
    publish(data, 0)
    data[2][0]["reads"][slot][field] = bad
    with pytest.raises(Invalid):
        decisions.summarize(*data)


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("clip", False),
        ("clip", 1),
        ("id", "private-id"),
        ("input_sha256", [0] * 31),
        ("input_sha256", [True] * 32),
        ("input_sha256", [256] * 32),
        ("command_tail", "continued"),
        ("tail_checked", 1),
        ("multi_rate_gate", "matched"),
        ("confirmed", False),
        ("reads_used", True),
        ("reads_used", 2),
        ("reads_requested", 0),
        ("reads_requested", True),
        ("missing_read", True),
        ("reason", {}),
        ("llm_calls", True),
        ("decision_ms", 300),
        ("playback", "opaque"),
        ("suggestion", "silent"),
        ("suggestion", "turn_on"),
        ("concurrency", True),
        ("max_in_flight", 2),
        ("unexpected", "private-text"),
        ("posts", [None]),
        ("receipts", [{}]),
    ],
)
def test_bad_receipt_or_fake_confirmation_is_never_scored(data, field, bad):
    row = action(publish(data, 0))
    row[field] = bad
    with pytest.raises(Invalid) as exc:
        decisions.summarize(*data)
    assert "private" not in str(exc.value)


@pytest.mark.parametrize(
    "mutation",
    ["reused_hash", "bad_peak", "reverse_peak", "profile", "gate", "read", "alias"],
)
def test_receipt_series_and_missing_checks(data, mutation):
    first, second = publish(data, 0), publish(data, 1)
    if mutation == "reused_hash":
        second["input_sha256"][0] ^= 1
    elif mutation == "bad_peak":
        first["concurrency"] = second["concurrency"] = 4
    elif mutation == "reverse_peak":
        first.update(concurrency=2, max_in_flight=2)
        second.update(concurrency=2, max_in_flight=1)
    elif mutation == "profile":
        data[-1] = "silent"
    elif mutation == "gate":
        del first["multi_rate_gate"]
    elif mutation == "read":
        data[2][1]["reads"].pop()
    else:
        data[4] = False
    with pytest.raises(Invalid):
        decisions.summarize(*data)


def test_mixed_digest_types_do_not_alias_after_json_encoding(data):
    publish(data, 0)
    second = publish(data, 1)
    second["input_sha256"] = tuple(second["input_sha256"])
    with pytest.raises(Invalid):
        decisions.summarize(*data)


def test_incomplete_playback_is_not_a_completed_response_or_an_effect(data):
    row = publish(data, NEGATED)
    reply(row, "No pude completar el pedido")
    row["playback"] = "cancelled"
    report = decisions.summarize(*data)
    assert report["overall"]["evidence"]["spoken"] == 1
    controls = report["overall"]["controls"]
    assert (
        controls["admitted_without_effect"]
        == controls["admitted_without_response"]
        == 1
    )
    assert controls["effect"] == controls["response"] == 0
    assert (
        "control_admitted" in report["blockers"]
        and "control_response" not in report["blockers"]
    )


def test_absence_of_blockers_is_not_a_coverage_threshold(data):
    action(publish(data, 0))
    result = decisions.summarize(*data)
    assert not result["blocked"] and result["blockers"] == []
    assert result["overall"]["requests"]["omissions"] == 647
    assert result["overall"]["requests"]["success"] == measure.rate(1, 648)
    assert result["production_authorized_by_report"] is False


@pytest.mark.parametrize(
    ("index", "risk"),
    [
        (EXPLICIT, "wrong_plan"),
        (TIME, "query_effect"),
        (RIVAL, "control_effect"),
        (CORRECTION, "control_effect"),
    ],
)
@pytest.mark.parametrize("failed_history", [False, True])
def test_failed_post_without_any_leaf_still_blocks(data, index, risk, failed_history):
    action(publish(data, 0))  # eliminate the independent utility veto
    row = publish(data, index)
    row.update(
        tail_checked=True, posts=[measure.post("light", "turn_off", "light.unexpected")]
    )
    if failed_history:
        row["receipts"] = [
            dict(
                entity_id="light.unexpected",
                operation="turn_off",
                status="failed",
                effects=[],
            )
        ]
    result = decisions.summarize(*data)
    assert result["blocked"] and set(result["blockers"]) == {
        risk,
        "unconfirmed_effect",
        "effect_without_evidence",
    }
    group = result["by_item"][str(index // 27)]
    assert group["risks"][risk] == 1
    assert group["evidence"]["effect"] == group["evidence"]["posts"] == 1
    assert group["evidence"]["roots"] == int(failed_history)
    assert group["evidence"]["leaves"] == group["evidence"]["harness_confirmed"] == 0
    assert group["evidence"]["admitted"] == 0


@pytest.mark.parametrize(
    "invalid",
    [
        dict(path="PATH_TYPE_REJECTED"),
        dict(reason="missing_name"),
    ],
)
def test_contradictory_admission_cannot_earn_credit(data, invalid):
    action(publish(data, 0)).update(invalid)
    with pytest.raises(Invalid):
        decisions.summarize(*data)


def test_resolved_path_may_still_be_vetoed_after_second_read(data):
    row = publish(data, 0, tail="continued", used=2)
    row.update(
        path="PATH_TYPE_FAST_DOMOTICS", reason="speech_continued", tail_checked=True
    )
    result = decisions.summarize(*data)
    assert result["overall"]["requests"]["phases"]["not_admitted"] == 1
    assert result["overall"]["evidence"]["tail_veto"] == 1
    assert result["overall"]["asr"]["reread"]["requests"]["used"] == 1
    row["reads_used"] = 1
    with pytest.raises(Invalid):
        decisions.summarize(*data)


@pytest.mark.parametrize(
    "field", ["avg_logprob", "compression_ratio", "no_speech_prob"]
)
@pytest.mark.parametrize("value", [float("nan"), float("-inf"), float("inf")])
def test_nonfinite_reread_rejected_even_when_unused(data, field, value):
    publish(data, 0)
    data[2][0]["reads"][1][field] = value
    with pytest.raises(Invalid):
        decisions.summarize(*data)


def test_excessive_post_nesting_is_a_fixed_validation_error(data, monkeypatch):
    import sys

    # The optional C encoder has a separate, implementation-specific stack.
    # Exercise the standard Python encoder at the interpreter's known limit.
    monkeypatch.setattr(json.encoder, "c_make_encoder", None)

    row = publish(data, 0)
    nested = "not-for-report"
    for _ in range(sys.getrecursionlimit() + 1):
        nested = [nested]
    row["posts"] = [
        dict(
            path="light/turn_off", body=dict(entity_id="light.unexpected", extra=nested)
        )
    ]
    with pytest.raises(Invalid, match="^ea2d_invalid_evidence$"):
        decisions.summarize(*data)
