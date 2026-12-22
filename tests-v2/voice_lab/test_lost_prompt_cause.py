"""WK340-S. Invented FJ1 windows, per-pass FT63 rows, PJ87 projection."""

from copy import deepcopy
from typing import get_args

import pytest

import delivery_echo_receipts as ft63
from experiment import Invalid
import function_journey as fj
from function_journey_types import Control
from hybrid_run import encode, sha
import lost_delivery
import lost_effects as wk
import lost_prompt_cause as lab
import prompt_reference as pj
import test_delivery_echo_receipts as rig
import test_lost_effects as fixture

matrix = fixture.matrix
FORWARD = dict(any=1, both=0, forward_only=1, reverse_only=0)
REVERSE = dict(any=1, both=0, forward_only=0, reverse_only=1)
BOTH = dict(any=1, both=1, forward_only=0, reverse_only=0)
SPOKEN = dict(
    admitted=True,
    reason="withdrawn_light_switch",
    path="PATH_TYPE_FAST_HOUSEHOLD",
    reply="No hice cambios en la casa.",
    speech_parts=1,
    tts_events=2,
    playback="completed",
)


def _trial(cases, entry, version, pair, *, effect=False, distinct=False, **changes):
    c = cases[entry["key"]]
    _, p, row = rig._attempt({0: c}, c["goal"], c["initial"])
    expected = (pj if version else fj).oracle(c)
    row["reply"] = expected["reply"] or ""
    if effect:
        _, _, row = rig._attempt(cases, "f02", c["initial"])
    if distinct:
        p["reads"][0]["text"] += "!"
    if pair:
        p["reads"] *= 2
    p = lost_delivery._payload(c, entry["end"] - entry["start"], 0.0625, p["reads"])
    row.update(changes)
    rig._seal(c, p, row)
    turn = ft63._wire(p, row)
    return row, ft63._score(c, p, row, turn, expected)


@pytest.fixture(scope="module")
def campaign(matrix):
    entries = fixture._entries(matrix)
    data = [matrix, entries, {}, {}, {}, {}]
    for version in (0, 1):
        for pair in (False, True):
            calls = {
                e["key"]: _trial(matrix, e, version, pair)
                for e in entries
                if e["clip"] is not None
            }
            for i, columns in enumerate(data[2 + version :: 2]):
                for order in wk.ORDERS:
                    arms = columns.setdefault(order, {})
                    for arm in wk.ARMS:
                        if ("_" in arm) == pair:
                            arms[arm] = {
                                k: deepcopy(row[i]) for k, row in calls.items()
                            }
    return data


def _replace(data, patch, entry, version, order, *, arm="base", **changes):
    r, s = _trial(data[0], entry, version, "_" in arm, **changes)
    for tree, item in ((data[2 + version], r), (data[4 + version], s)):
        patch.setitem(tree[order][arm], entry["key"], item)


def _numbers(obj):
    if type(obj) is dict:
        assert obj and all(type(k) is str for k in obj)
        for item in obj.values():
            _numbers(item)
    else:
        assert type(obj) is int and obj >= 0


def _controls(data, cancelled=False):
    return [
        e
        for e in data[1]
        if e["clip"]
        and e["cohort"] == "control"
        and (e["outcome"] == "cancelled") is cancelled
    ]


def test_every_position_prompt_and_cut_is_accounted_without_case_data(campaign):
    prior = sha(encode(campaign))
    output = lab.report(*campaign)
    assert sha(encode(campaign)) == prior
    _numbers(output)
    g = output["groups"]
    assert len(encode(output)) < 5 * 1024**2
    raw = encode(output)
    last = campaign[3]["reverse"]["reference"]
    k = next(reversed(last))
    for secret in k, last[k]["input_sha256"], campaign[0][k]["text"]:
        assert secret.encode() not in raw
    for name, n, closed in (
        ("all", 1204, 131),
        ("references", 80, 25),
        ("variants", 142, 32),
        ("controls", 982, 74),
        ("new_controls", 60, 60),
        ("cancelled", 14, 14),
    ):
        assert (g[name]["n"], g[name]["closed"]) == (n, closed)
    for label in get_args(Control):
        assert (
            g["control_" + label]["closed"]
            == g["new_" + label]["closed"] + g["cancelled_" + label]["closed"]
        )
    for arm in wk.ARMS:
        a = g["all"]["arms"][arm]
        assert a["drift"] == dict.fromkeys(
            ("input", "receipt60", "receipt81", "score60", "score81"), 0
        )
        assert a["v60"]["played"]["both"] == a["v81"]["played"]["both"] == 57
        for field in (
            "changed",
            "prompt_literal_only",
            "reply_only",
            "expected_prompt_only",
        ):
            assert a["differences"][field] == dict(BOTH, any=4, both=4)
        assert not a["differences"]["score"]["any"]
        for goal, label in (("f11", "climate"), ("f12", "scene")):
            prompt = g[goal]["arms"][arm]
            assert (
                prompt["v60"]["literal_" + label]["both"]
                == prompt["v81"]["literal_" + label]["both"]
                == 2
            )
            assert prompt["differences"]["expected_prompt_only"]["both"] == 2


def test_never_attribute_a_response_to_the_other_pass(campaign, monkeypatch):
    entry = _controls(campaign, True)[-1]
    for version, order in ((0, "forward"), (1, "reverse")):
        _replace(campaign, monkeypatch, entry, version, order, **SPOKEN)
    _replace(
        campaign,
        monkeypatch,
        entry,
        1,
        "forward",
        llm_calls=1,
        path="PATH_TYPE_SLOW_LLM",
        admitted=True,
        playback="timeout",
    )
    panel = lab.report(*campaign)["groups"]["cancelled"]["arms"]["base"]
    assert panel["v60"]["control_reply"] == FORWARD
    assert panel["v81"]["model"] == FORWARD
    assert panel["v81"]["attempt"] == panel["v81"]["played_withdrawn"] == REVERSE
    assert panel["v81"]["played_fast"] == panel["v81"]["literal_no_change"] == REVERSE
    assert not panel["v81"]["played_model"]["any"]
    assert panel["across"]["played"] == dict(
        only60=0, only81=0, both=1, same_order=0, opposite_only=1
    )
    d = panel["differences"]
    assert d["abstention_removed"] == FORWARD
    assert d["abstention_added"] == REVERSE
    assert d["changed"] == BOTH
    assert panel["drift"]["receipt60"] == panel["drift"]["receipt81"] == 1


def test_model_and_paths_without_inventing_a_speaker_or_a_success(
    campaign, monkeypatch
):
    a, b, c, d, e, f, *_ = _controls(campaign)
    for entry, opts in (
        (a, dict(SPOKEN, path="PATH_TYPE_SLOW_LLM", llm_calls=1)),
        (
            b,
            dict(
                SPOKEN,
                path="PATH_TYPE_REJECTED",
                admitted=False,
                reason="unverified_wake",
            ),
        ),
        (
            c,
            dict(
                SPOKEN, path="PATH_TYPE_SLOW_LLM", reply=rig.CANARY, reason=rig.CANARY
            ),
        ),
        (d, dict(SPOKEN, tts_events=1, playback="cancelled")),
        (e, dict(admitted=True, tts_events=1, playback="timeout")),
        (
            f,
            dict(
                SPOKEN,
                path="PATH_TYPE_FAST_DOMOTICS",
                reason="weak_named_fragment",
                reply="No entendí bien. Repetí mi nombre y el pedido.",
            ),
        ),
    ):
        _replace(campaign, monkeypatch, entry, 1, "forward", **opts)
    result = lab.report(*campaign)
    assert rig.CANARY.encode() not in encode(result)
    panel = result["groups"]["new_controls"]["arms"]["base"]
    r = panel["v81"]
    assert r["attempt"]["any"] == 6 and r["incomplete"]["any"] == 2
    assert r["played"]["any"] == r["control_reply"]["any"] == 4
    assert r["played_model"] == r["played_slow_no_call"] == FORWARD
    assert (
        r["played_denied"] == r["played_wake_veto"] == r["played_rejected"] == FORWARD
    )
    assert r["abstention"] == r["literal_no_change"] == FORWARD
    assert r["clarification"] == r["literal_repeat"] == FORWARD
    assert r["played_other"]["any"] == 2
    assert panel["across"]["played"]["only81"] == 4
    assert panel["differences"]["abstention_without_model"] == FORWARD
    assert panel["differences"]["other"]["any"] == 5
    assert not r["control_effect"]["any"]


def test_literal_swap_is_not_credit_and_effect_evidence_takes_priority(
    campaign, monkeypatch
):
    a, b, c, *_ = _controls(campaign)
    prompt = next(x for x in campaign[0].values() if x["goal"] == "f12")
    arm = "wla2_base"
    for v, oracle in enumerate((fj, pj)):
        for e in (a, b):
            _replace(
                campaign,
                monkeypatch,
                e,
                v,
                "reverse",
                arm=arm,
                **dict(SPOKEN, reply=oracle.oracle(prompt)["reply"], reason=None),
            )
    _replace(campaign, monkeypatch, b, 1, "reverse", arm=arm, effect=True)
    _replace(campaign, monkeypatch, c, 1, "reverse", arm=arm, posts=[ft63._FORECAST])
    panel = lab.report(*campaign)["groups"]["new_controls"]["arms"][arm]
    assert panel["differences"]["prompt_literal_only"] == REVERSE
    assert not panel["differences"]["expected_prompt_only"]["any"]
    assert (
        panel["v81"]["control_effect"]
        == panel["differences"]["effect_evidence"]
        == REVERSE
    )
    assert panel["differences"]["other"] == REVERSE
    assert panel["v81"]["played_contact"] == REVERSE


def test_same_receipt_rejudged_vs_changed_prompt_and_separate_input_drift(
    campaign, monkeypatch
):
    a, b = [r for r in campaign[1] if r["goal"] == "f11" and r["clip"]]
    old = fj.oracle(campaign[0][a["key"]])["reply"]
    _replace(campaign, monkeypatch, a, 1, "reverse", reply=old)
    for v in (0, 1):
        _replace(
            campaign,
            monkeypatch,
            b,
            v,
            "reverse",
            distinct=True,
            reason="observed" if v else None,
        )
    panel = lab.report(*campaign)["groups"]["f11"]["arms"]["base"]
    diff = panel["differences"]
    assert diff["expected_prompt_only"] == dict(FORWARD, any=2, forward_only=2)
    assert diff["score_only"] == diff["other"] == REVERSE
    assert panel["drift"] == dict(
        input=1, receipt60=0, receipt81=2, score60=0, score81=1
    )


def test_union_across_versions_does_not_mask_opposite_changes(campaign, monkeypatch):
    a, b, c, d, *_ = _controls(campaign)
    for e, v, order in (
        (a, 0, "forward"),
        (a, 1, "forward"),
        (a, 1, "reverse"),
        (b, 0, "reverse"),
        (c, 1, "reverse"),
    ):
        _replace(campaign, monkeypatch, e, v, order, **SPOKEN)
    _replace(
        campaign,
        monkeypatch,
        d,
        1,
        "forward",
        status="no_turn",
        admitted=None,
        reason=None,
        path=None,
        skip="invalid_audio",
        reads_used=0,
        reads_requested=0,
    )
    panel = lab.report(*campaign)["groups"]["new_controls"]["arms"]["base"]
    assert panel["across"]["control_reply"] == dict(
        only60=1, only81=1, both=1, same_order=1, opposite_only=0
    )
    assert panel["v81"]["played"] == dict(any=2, both=1, forward_only=0, reverse_only=1)
    assert panel["v81"]["skipped"] == FORWARD
    assert panel["v81"]["turn"]["both"] == 59
    assert panel["v81"]["denied"]["both"] == 57


@pytest.mark.parametrize(
    ("mutation", "code"),
    [
        ("order", "wk340s_orders"),
        ("arm", "wk340s_arms"),
        ("short", "wk340s_order"),
        ("reordered", "wk340s_order"),
        ("extra_id", "wk340s_order"),
        ("extra_field", "wk340s_wire"),
        ("truthy", "wk340s_wire"),
        ("wrong_tts", "wk340s_wire"),
        ("playback", "wk340s_projection"),
        ("extra_score", "wk334s_fields"),
        ("duplicate", "wk340s_duplicate"),
        ("key", "wk340s_binding"),
        ("input_sha256", "wk340s_binding"),
        ("version", "wk340s_projection"),
    ],
)
def test_last_receipt_or_projection_is_not_optional(
    campaign, monkeypatch, mutation, code
):
    # The last two positions in this invented bank are both F12, so a
    # cross-position substitution can have exactly the same score.
    order, arm = "reverse", "reference"
    rows, scores = (campaign[i][order][arm] for i in (3, 5))
    prev, last = list(rows)[-2:]
    assert scores[last] == scores[prev]
    put = monkeypatch.setitem
    if mutation == "order":
        monkeypatch.delitem(campaign[2], "forward")
    elif mutation == "arm":
        monkeypatch.delitem(campaign[4][order], arm)
    elif mutation == "short":
        put(campaign[3][order], arm, dict(list(rows.items())[:-1]))
    elif mutation == "reordered":
        put(campaign[5][order], arm, dict(reversed(scores.items())))
    elif mutation == "extra_id":
        put(rows, rig.CANARY, rows[last])
    elif mutation == "extra_field":
        put(rows[last], rig.CANARY, None)
    elif mutation == "truthy":
        put(rows[last], "speech_parts", True)
    elif mutation == "wrong_tts":
        put(rows[last], "tts_events", 1)
    elif mutation == "playback":
        put(rows[last], "playback", "cancelled")
    elif mutation == "extra_score":
        put(scores[last], rig.CANARY, 1)
    elif mutation == "duplicate":
        for version in (2, 3):
            branch = campaign[version][order][arm]
            put(branch, last, branch[prev])
    elif mutation == "version":
        put(rows, last, campaign[2][order][arm][last])
    else:
        put(rows[last], mutation, rows[prev][mutation])
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.report(*campaign)
