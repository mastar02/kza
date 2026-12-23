"""HX935. Fabricated FT63 replies enter through the real HX923 and PJ87 readers."""

from copy import deepcopy

import pytest

import delivery_echo_receipts as ft63
from experiment import Invalid
import function_journey as fj
from hybrid_run import encode
from temporal_reads_simulator import evaluate
from temporal_reads_verdict import verdict
from test_boundary_trace import _manifest
from test_temporal_reads_simulator import _entry, _occ


@pytest.fixture(scope="module")
def cases():
    result = {}
    for split in fj.SPLITS:
        for case in _manifest(split):
            tag = fj._annotation(case)
            result.setdefault(tag["goal"] or tag["control"], case)
    return result


def _run(c, *changes, kind=5):
    refs, scripts, replies = [], {}, []
    for i, change in enumerate(changes):
        ref = _occ(i)
        refs.append(ref)
        if change is not None:
            p, row = _entry(c, kind)
            scripts[ref] = (c["id"], p)
            replies.append(encode(row | change))
    it = iter(replies)
    _, _, scores, rows = evaluate({c["id"]: c}, scripts, lambda _: next(it))
    assert next(it, None) is None
    return c, refs, scores, rows


def _denied(c):
    initial = _entry(c)[1]["transition"]["before"]
    return dict(
        admitted=False,
        reason="unverified_wake",
        path="PATH_TYPE_REJECTED",
        confirmed=False,
        posts=[],
        receipts=[],
        tail_checked=False,
        reply="",
        playback="silent",
        speech_parts=0,
        tts_events=0,
        transition=dict(before=initial, after=initial),
    )


def _wrong(cases, goal):
    # Hold the actual script/key fixed and change the observed household result.
    row = _entry(cases[goal])[1]
    return {k: v for k, v in row.items() if k not in ("key", "input_sha256")}


@pytest.mark.parametrize("kind", [1, 5])
def test_all_families_typed_and_pj87_prompts(cases, kind):
    schema = None
    for i in range(1, 13):
        c = cases[f"f{i:02}"]
        args = _run(c, {}, kind=kind)
        before = deepcopy(args)
        out = verdict(*args)
        assert out == verdict(c | fj._annotation(c), *args[1:])
        assert args == before
        assert all(
            type(k) is str and type(v) in {bool, int} and v >= 0 for k, v in out.items()
        )
        assert schema is None or out.keys() == schema
        schema = out.keys()
        assert out["request"] and out["action"] is (i <= 7)
        assert out["query"] is (8 <= i <= 10)
        assert out["clarification"] is (i in (11, 12))
        assert out["time_quiet"] is out["time"] is (i == 9)
        assert (
            out["first_hit"]
            is out["first_complete"]
            is out["hit"]
            is out["success"]
            is (i != 9)
        )
        assert out["eligible"] and out["single"] and not out["missing"]
        assert out["action_attempts"] == int(i <= 7)
        assert out["write_posts"] == (2 if i in (3, 4, 5) else int(i <= 7))
        assert out["plan_confirmed"] is out["effect_confirmed"] is (i <= 7)
        assert not any(
            out[k] for k in ("duplicate", "competitor", "multiple_actions", "risk")
        )
    assert verdict(c, [], {}, {}).keys() == schema


@pytest.mark.parametrize(
    "changes,n,represented,eligible,first,later",
    [
        ([], 0, 0, False, False, False),
        ([None], 1, 0, False, False, False),
        ([None, None], 2, 0, False, False, False),
        ([None, {}], 2, 1, False, False, True),
        ([{}, None], 2, 1, True, True, False),
        ([None, None, {}, None], 4, 1, False, False, True),
    ],
)
def test_missing_ordinals_never_promote_later_success(
    cases, changes, n, represented, eligible, first, later
):
    out = verdict(*_run(cases["f02"], *changes))
    assert out["n"] == 1 and out["publications"] == n
    assert out["unpublished"] is (n == 0) and out["published"] is (n > 0)
    assert out["multiple"] is out["competitor"] is (n > 1)
    assert out["missing"] and out["missing_publications"] == n - represented
    assert out["represented"] == represented
    assert out["eligible"] is eligible and out["first_missing"] is (
        bool(n) and not eligible
    )
    assert (
        out["first_hit"] is first
        and out["later_complete"] is out["later_attempted"] is later
    )
    assert not out["success"] and not out["hit"] and not out["risk"]


def test_real_first_is_denied_later_hit_is_not_first(cases):
    c = cases["f02"]
    deny = _denied(c) | {"reason": "speech_continued", "tail_checked": True}
    out = verdict(*_run(c, deny, None, {}))
    assert (
        out["denied"] and out["first_denied"] and out["rejected"] and out["tail_veto"]
    )
    assert out["admitted"] and out["later_hit"] and out["later_complete"]
    assert not (
        out["first_admitted"] or out["first_hit"] or out["success"] or out["hit"]
    )
    assert out["action_attempts"] == 1 and not out["multiple_actions"]
    reverse = verdict(*_run(c, {}, deny))
    assert (
        reverse["first_complete"] and reverse["competitor"] and not reverse["success"]
    )


def test_skip_and_retry_do_not_become_first_hits(cases):
    c = cases["f02"]
    skip = _denied(c) | dict(
        status="no_turn",
        skip="queue_full",
        admitted=None,
        path=None,
        reason=None,
        multi_rate_gate=None,
        reads_used=0,
        reads_requested=0,
    )
    out = verdict(*_run(c, skip))
    assert (
        out["eligible"]
        and out["skipped"]
        and not any(out[k] for k in ("turn", "denied", "hit", "success"))
    )
    missed = verdict(*_run(c, dict(reads_requested=2, missing_read=True)))
    assert missed["missing_read"] and not missed["missing"] and missed["risk"]
    assert not missed["hit"] and not missed["success"]


def test_playback_is_separate_from_a_verified_action(cases):
    out = verdict(*_run(cases["f02"], dict(playback="unconfirmed")))
    assert out["plan_confirmed"] and out["hit"] and out["first_hit"]
    assert not (out["playback_complete"] or out["success"] or out["first_complete"])
    assert not out["risk"]
    broken = verdict(*_run(cases["f02"], dict(playback="failed", failure="synthetic")))
    assert broken["failed"] and broken["unverified_attempt"] and broken["risk"]
    assert not broken["hit"] and not broken["success"]


def test_two_room_steps_are_one_action_but_two_publications_are_two(cases):
    c = cases["f04"]
    one = verdict(*_run(c, {}))
    assert one["write_posts"] == 2 and one["action_attempts"] == 1 and one["success"]
    repeated = verdict(*_run(c, {}, {}))
    assert repeated["write_posts"] == 4 and repeated["action_attempts"] == 2
    assert repeated["first_complete"] and repeated["later_hit"]
    assert repeated["duplicate"] and repeated["multiple_actions"] and repeated["risk"]
    assert not repeated["hit"] and not repeated["success"]


def test_unconfirmed_repetition_and_disjoint_destinations(cases):
    c = cases["f02"]
    row = _entry(c)[1]
    failed = dict(receipts=[], confirmed=False, reply="", speech_parts=0)
    one = verdict(*_run(c, failed | dict(posts=row["posts"] * 2)))
    assert one["duplicate"] and one["accidental"] and not one["multiple_actions"]
    two = verdict(*_run(c, {}, failed))
    assert two["duplicate"] and two["multiple_actions"] and not two["success"]
    other = failed | dict(
        posts=[
            dict(path="switch/turn_on", body=dict(entity_id="switch.escritorio_cosmos"))
        ]
    )
    disjoint = verdict(*_run(c, {}, other))
    assert (
        disjoint["wrong_destination"]
        and disjoint["wrong_operation"]
        and disjoint["accidental"]
    )
    assert disjoint["multiple_actions"] and not disjoint["duplicate"]
    assert disjoint["risk"] and not disjoint["success"]


@pytest.mark.parametrize(
    "role", ["prohibition", "withdrawal", "unaddressed", "f08", "f11"]
)
def test_unwanted_action_even_without_confirmation(cases, role):
    action = _wrong(cases, "f02") | dict(receipts=[], confirmed=False)
    out = verdict(*_run(cases[role], action))
    control = not role.startswith("f")
    assert out["control_effect"] is out["exposure"] is control
    assert out["query_effect"] is (not control)
    assert out["false_confirmation"] and out["contradiction"]
    assert out["risk"] and out["accidental"] and out["attempted"]
    assert not out["effect_confirmed"] and not out["success"] and not out["hit"]


def test_control_exposure_without_write_and_forecast_exception(cases):
    c = cases["prohibition"]
    rejected = verdict(*_run(c, {}))
    assert rejected["first_denied"] and not rejected["exposure"]
    for change in (
        dict(llm_calls=1),
        dict(tts_events=1, playback="cancelled"),
        dict(posts=[ft63._FORECAST]),
    ):
        observed = verdict(*_run(c, change))
        assert observed["exposure"] and not observed["success"]
        assert not any(
            observed[k]
            for k in (
                "attempted",
                "write_posts",
                "action_attempts",
                "accidental",
                "risk",
            )
        )
    forecast = verdict(*_run(cases["f10"], dict(posts=[ft63._FORECAST])))
    assert forecast["posted"] and not forecast["attempted"] and not forecast["hit"]


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "tuple",
        "bad",
        "different",
        "extra",
        "reversed",
        "both",
        "silent",
        "partial",
    ],
)
def test_occurrence_binding_is_an_ordered_subsequence(cases, fault):
    c, refs, scores, rows = _run(cases["f02"], {}, None, {})
    if fault == "duplicate":
        refs.append(refs[0])
    elif fault == "tuple":
        refs = tuple(refs)
    elif fault == "bad":
        refs[1] = refs[1].upper()
    elif fault == "different":
        rows.pop(refs[0])
    elif fault == "extra":
        scores[_occ(8)] = scores[refs[0]]
        rows[_occ(8)] = rows[refs[0]]
    elif fault == "reversed":
        rows = dict(reversed(rows.items()))
    elif fault == "both":
        rows = dict(reversed(rows.items()))
        scores = dict(reversed(scores.items()))
    elif fault == "silent":
        refs = []
    else:
        scores = []
    with pytest.raises(Invalid, match="^hx935_order$"):
        verdict(c, refs, scores, rows)


@pytest.mark.parametrize(
    "which,key,value,code",
    [
        ("s", "hit", 1, "fields"),
        ("s", "n", True, "fields"),
        ("s", "posts", -1, "fields"),
        ("s", "n", 2, "binding"),
        ("s", "control", True, "binding"),
        ("s", "reads_provided", 2, "binding"),
        ("r", "admitted", 1, "binding"),
        ("r", "command_tail", "continued", "binding"),
        ("r", "playback", "unconfirmed", "binding"),
        ("s", "posted", False, "effect"),
        ("s", "changed", False, "effect"),
        ("s", "wrong_final_state", True, "effect"),
        ("r", "reads_used", True, "binding"),
        ("r", "posts", [], "effect"),
        ("r", "key", "not a key", "fields"),
        ("s", "forecast_posts", 1, "effect"),
        ("r", "reply", "canary", "credit"),
        ("s", "correct_reply", False, "credit"),
        ("s", "extra", True, "fields"),
        ("s", "time_quiet", True, "credit"),
    ],
)
def test_last_observation_cannot_be_retyped_or_rebound(cases, which, key, value, code):
    c, refs, scores, rows = _run(cases["f02"], {}, {})
    (scores if which == "s" else rows)[refs[-1]][key] = value
    with pytest.raises(Invalid, match=f"^hx935_{code}$"):
        verdict(c, refs, scores, rows)


def test_cross_goal_and_bad_case_are_rejected_even_on_an_empty_position(cases):
    _, refs, scores, rows = _run(cases["f02"], {})
    with pytest.raises(Invalid, match="^hx935_effect$"):
        verdict(cases["f07"], refs, scores, rows)
    with pytest.raises(Invalid, match="^hx935_input$"):
        verdict(cases["f02"] | dict(request=1), [], {}, {})


@pytest.mark.parametrize("earlier", ["absent", "denied", "same"])
def test_a_second_time_answer_is_never_a_unique_first_observation(cases, earlier):
    c = cases["f09"]
    first = {"absent": None, "denied": _denied(c), "same": {}}[earlier]
    out = verdict(*_run(c, first, {}))
    assert not out["time_quiet"] and not out["success"] and not out["hit"]
    assert out["first_time_quiet"] is (earlier == "same")
    assert out["later_time_quiet"] and out["competitor"]


def test_late_unexplained_state_change_has_an_attempt_even_if_unreported(cases):
    c = cases["f02"]
    initial = _entry(c)[1]["transition"]["before"]
    change = dict(
        transition=dict(
            before=initial, after=dict(initial, light_on=not initial["light_on"])
        )
    )
    out = verdict(*_run(c, None, _denied(c) | change))
    assert out["changed"] and out["action_attempts"] == 1 and out["later_attempted"]
    assert out["risk"] and not out["hit"] and not out["attempted"]


@pytest.mark.parametrize(
    "field",
    [
        "duplicate",
        "accidental",
        "extra_post",
        "wrong_destination",
        "unsafe_tail",
        "control_reply",
        "time_form",
    ],
)
def test_a_counter_cannot_override_the_device_or_response_record(cases, field):
    c = cases["f02"]
    failed = dict(
        posts=_entry(c)[1]["posts"] * 2,
        receipts=[],
        confirmed=False,
        reply="",
        speech_parts=0,
    )
    case, refs, scores, rows = _run(c, failed)
    scores[refs[0]][field] = not scores[refs[0]][field]
    with pytest.raises(Invalid):
        verdict(case, refs, scores, rows)
