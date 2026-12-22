"""WK366-S. Invented closures, inert multi-rate receipts and PJ87 answers."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import prompt_reference as pj
import secondary_outcomes as lab
import test_bridge_proof as bank
import test_delivery_echo_receipts as rig
import test_lost_effects as fixture


matrix = fixture.matrix


def _trial(
    cases, e, *, deny=False, silent=False, effect=None, duplicate=False, **changes
):
    c = cases[e["key"]]
    expected = pj.oracle(c)
    _, p, row = rig._attempt({0: c}, c["goal"], c["initial"], kind=5)
    row["reply"] = expected["reply"] or ""
    if effect:
        _, _, row = rig._attempt(cases, effect, c["initial"], kind=5)
    if deny:
        row.update(
            admitted=False,
            path="PATH_TYPE_REJECTED",
            reason="unverified_wake",
            tail_checked=False,
            posts=[],
            receipts=[],
            confirmed=False,
            playback="silent",
            reply="",
            speech_parts=0,
            tts_events=0,
        )
        row["transition"]["after"] = row["transition"]["before"].copy()
    if silent:
        row.update(playback="unconfirmed", reply="", speech_parts=0)
    if duplicate:
        row["posts"] *= 2
        row["receipts"] *= 2
    row.update(changes)
    n = e["end"] - e["start"]
    p.update(samples=n, age_ms=240 + n // 16 - 2000, bound_age_ms=240 + n // 16)
    rig._seal(c, p, row)
    rig.echo._payload(c, p)
    return rig.echo._score(c, p, row, rig.echo._wire(p, row), expected)


def _set(data, e, arm=lab.PRIMARY, orders=lab.ORDERS, **changes):
    for order in orders:
        data[4][order][arm][e["key"]] = _trial(data[0], e, **changes)


def _group(data, goal):
    return [e for e in data[1] if e["origin"] == "new" and e["goal"] == goal]


@pytest.fixture(scope="module")
def campaign(matrix):
    entries = fixture._entries(matrix)
    new = [e for e in entries if e["origin"] == "new"]
    tapes = {
        e["clip"]: dict(
            text=e["reference"],
            avg_logprob=-0.25,
            compression_ratio=1.125,
            no_speech_prob=0.125,
        )
        for e in entries
        if e["clip"] is not None
    }
    evidence = {
        e["key"]: dict(
            clip=dict(
                bank.clip(), start=e["start"], end=e["end"], shadow=e["reference"]
            ),
            witnesses={
                name: dict(
                    text=e["reference"], latency_ms=0 if name == "parakeet" else 17.25
                )
                for name in ("parakeet", "cohere", "nano")
            },
        )
        for e in new
    }
    reads = {
        o: {a: deepcopy(tapes) for a in ("base", "wla1", "wla2")} for o in lab.ORDERS
    }
    rows = {e["key"]: _trial(matrix, e, deny=e["outcome"] != "timely") for e in new}
    scores = {o: {a: deepcopy(rows) for a in lab.ARMS} for o in lab.ORDERS}
    data = matrix, entries, reads, evidence, scores
    for goal in ("f01", "f02", "f03", "f04", "f05"):
        _set(data, _group(data, goal)[0], lab.BASELINE, deny=True)
    return data


@pytest.fixture
def data(campaign):
    return deepcopy(campaign)


def _numbers(obj):
    if type(obj) is dict:
        for v in obj.values():
            _numbers(v)
    else:
        assert type(obj) is int and obj >= 0


def test_complete_population_without_double_counting_or_payload(campaign):
    before = sha(encode(campaign))
    r = lab.report(*campaign)
    assert sha(encode(campaign)) == before
    assert r["primary"] == "wla1-cohere" and r["baseline"] == "base-parakeet"
    assert tuple(r["arms"]) == lab.ARMS and len(lab.ARMS) == 9
    _numbers(r["arms"])
    raw = encode(r)
    k = next(iter(campaign[3]))
    for value in (
        k,
        campaign[0][k]["text"],
        campaign[0][k]["sha256"],
        next(iter(campaign[2]["forward"]["base"])),
    ):
        assert value.encode() not in raw
    base = r["arms"][lab.BASELINE]
    assert base["groups"]["all"]["verifier_total_us"] == 0
    assert base["veto"] == dict(insufficient_gain=5, no_f02_gain=1)
    primary = r["arms"][lab.PRIMARY]
    assert primary["veto"] == {}
    g = primary["groups"]
    for name, n, closed, measured in (
        ("all", 1204, 131, 117),
        ("controls", 982, 74, 60),
        ("cancelled", 14, 14, 0),
        ("references", 80, 25, 25),
        ("variants", 142, 32, 32),
        ("f02", 6, 2, 2),
        ("f02_variants", 22, 4, 4),
    ):
        assert (g[name]["n"], g[name]["closed"], g[name]["measured"]) == (
            n,
            closed,
            measured,
        )
    assert g["all"]["timely_hit"] == 48
    assert base["groups"]["f02"]["wk352_correct"] == 2
    assert base["groups"]["f02"]["wk352_hit"] == 1
    assert g["all"]["verifier_total_us"] == 117 * 17250
    assert g["cancelled"]["verifier_max_us"] == 0
    assert g["references"]["vs_base"]["timely_hit"] == dict(gained=5, lost=0)
    assert g["f02"]["vs_base"]["timely_complete"] == dict(gained=1, lost=0)
    assert g["f02"]["wk352_correct"] == g["f02"]["wk352_complete"] == 2
    assert g["f09"]["time_quiet"] == 2 and not g["f09"]["timely_hit"]
    assert g["clarifications"]["timely_complete"] == 4


def test_lost_replies_and_swaps_survive_other_gains(data):
    a, b = _group(data, "f02")
    _set(data, b, deny=True)
    _set(data, b, "wla2-cohere", silent=True)
    _set(data, a, "wla1-nano", deny=True)
    arms = lab.report(*data)["arms"]
    h = arms[lab.PRIMARY]
    assert h["groups"]["f02"]["vs_base"]["timely_hit"] == dict(gained=1, lost=1)
    assert h["veto"] == dict(lost_hit=1, lost_complete=1)
    assert arms["wla2-cohere"]["veto"] == dict(lost_complete=1)
    # Four other reference gains and four successful variants are insufficient.
    assert arms["wla1-nano"]["veto"] == dict(insufficient_gain=1, no_f02_gain=1)


def test_only_intact_windows_and_timely_witnesses_can_count(data):
    a, b = _group(data, "f02")
    for e, ms in ((a, 1800), (b, 1800.25)):
        data[3][e["key"]]["witnesses"]["cohere"]["latency_ms"] = ms
    for e in data[1]:
        if e["outcome"] in ("missing_start", "missing_end", "late"):
            _set(data, e)
    h = lab.report(*data)["arms"][lab.PRIMARY]
    g = h["groups"]
    assert g["f02"]["conditional_hit"] == 2 and g["f02"]["timely_hit"] == 1
    assert g["f02"]["verifier_max_us"] == 1800250
    assert g["f02"]["verifier_total_us"] == 3600250
    for name in ("missing_start", "missing_end", "late"):
        assert g[name]["coverage"] == int(name == "late")
        assert g[name]["conditional_complete"] == 1 and not g[name]["timely_hit"]
    assert h["veto"]["unverified_contact"] == 4
    assert h["veto"]["verifier_late"] == 1


def test_independent_text_confidence_and_receipt_drift(data):
    a, b = _group(data, "f02")
    tape = data[2]["reverse"]["wla1"]
    tape[a["clip"]]["text"] += "!"
    tape[b["clip"]]["no_speech_prob"] = 0.25
    _set(data, b, "wla2-cohere", orders=("forward",), deny=True)
    arms = lab.report(*data)["arms"]
    r = arms[lab.PRIMARY]["groups"]["f02"]
    assert r["read_drift"] == r["drift"] == r["conditional_hit"] == 2
    assert r["text_drift"] == 1 and r["score_drift"] == r["timely_hit"] == 0
    assert arms[lab.PRIMARY]["veto"]["drift"] == 2
    s = arms["wla2-cohere"]["groups"]["f02"]
    assert s["score_drift"] == s["drift"] == s["timely_hit"] == 1
    assert not s["read_drift"]
    assert not arms["wla2-nano"]["veto"]


def _controls(data):
    return [e for e in _group(data, None) if e["cohort"] == "control"]


def test_empty_is_distinct_from_disagreement_or_unanswered_request(data):
    a, b, c, d, *_ = _controls(data)
    for o in lab.ORDERS:
        data[2][o]["wla1"][a["clip"]]["text"] = ""
        data[2][o]["wla1"][d["clip"]]["text"] = "Nexa, apagá la luz."
    for e, text in ((b, ""), (c, "Otra voz."), (d, "Nexa, apagá la luz.")):
        data[3][e["key"]]["witnesses"]["cohere"]["text"] = text
    for arm in lab.ARMS:
        if arm.endswith("-cohere"):
            _set(data, b, arm, multi_rate_gate=None)
    _set(data, c, orders=("reverse",), reads_requested=2, missing_read=True)
    h = lab.report(*data)["arms"][lab.PRIMARY]
    g = h["groups"]["controls"]
    assert g["primary_empty"] == g["witness_empty"] == g["text_disagreement"] == 1
    assert g["bad_gate"] == g["missing_read"] == g["wk352_control"] == 1
    assert g["exposure"] == g["wk352_hit"] == g["timely_hit"] == 0
    assert h["veto"] == dict(missing_read=1, drift=1)


def test_control_speech_attempts_and_unilateral_effects(data):
    a, b, c, *_ = _controls(data)
    _set(data, a, tts_events=1, playback="unconfirmed")
    _set(data, b, orders=("reverse",), effect="f02", duplicate=True)
    _set(data, c, llm_calls=1)
    _set(data, _group(data, "f08")[0], effect="f02")
    h = lab.report(*data)["arms"][lab.PRIMARY]
    g = h["groups"]["controls"]
    assert g["control_response"] == 2 and g["control_reply"] == 1
    assert g["exposure"] == 3 and not g["timely_complete"]
    assert h["groups"]["queries"]["query_effect"] == 1
    for flag in (
        "control_admitted",
        "control_effect",
        "query_effect",
        "drift",
        "duplicate",
        "contradiction",
        "false_confirmation",
        "model",
    ):
        assert h["veto"][flag] == 1


def test_wrong_direction_and_destination_are_never_wk352_credit(data):
    a, b = _group(data, "f02")
    _set(data, a, effect="f01")
    _set(data, b, effect="f04")
    h = lab.report(*data)["arms"][lab.PRIMARY]
    g = h["groups"]["f02"]
    assert g["wk352_correct"] == 2 and g["wk352_hit"] == 0
    # F04 changes the target and the plan compared to F02.
    assert h["veto"]["wrong_operation"] == 2
    assert h["veto"]["wrong_destination"] == 1
    assert h["veto"]["accidental"] == 2


@pytest.mark.parametrize(
    "witness,ms",
    [
        ("cohere", 0),
        ("cohere", float("inf")),
        ("nano", float("nan")),
        ("nano", False),
        ("parakeet", -1),
    ],
)
def test_invalid_observer_clock(data, witness, ms):
    last = next(reversed(data[3]))
    data[3][last]["witnesses"][witness]["latency_ms"] = ms
    with pytest.raises(Invalid, match="^wk366s_observation$"):
        lab.report(*data)


@pytest.mark.parametrize(
    "damage,reason",
    [
        ("omit_last", "wk366s_order"),
        ("evidence_order", "wk366s_order"),
        ("cancelled", "wk366s_order"),
        ("no_reverse", "wk366s_orders"),
        ("omit_arm", "wk366s_arms"),
        ("score_order", "wk366s_scores"),
        ("score_extra", "wk366s_scores"),
        ("cancelled_read", "wk366s_clips"),
        ("invalid_read", "ft63i_number"),
        ("parakeet", "wk366s_parakeet"),
        ("blank", "wk366s_wire"),
        ("witness", "wk366s_witnesses"),
        ("interval", "wk366s_clip"),
        ("kind", "wk366s_clip"),
        ("cut", "ft63m_counts"),
        ("field", "wk366s_row"),
        ("reads", "ft63m_counts"),
        ("truthy", "ft63m_row"),
    ],
)
def test_reject_misbound_or_partial_columns_through_last_pass(data, damage, reason):
    _, entries, reads, evidence, scores = data
    last = next(reversed(evidence))
    c = evidence[last]
    col = scores["reverse"]["wla2-nano"]
    cancelled = next(e for e in entries if e["outcome"] == "cancelled")
    if damage == "omit_last":
        del evidence[last]
    elif damage == "evidence_order":
        first = next(iter(evidence))
        evidence[first] = evidence.pop(first)
    elif damage == "cancelled":
        evidence[cancelled["key"]] = c
    elif damage == "no_reverse":
        del scores["reverse"]
    elif damage == "omit_arm":
        del scores["reverse"]["wla2-nano"]
    elif damage == "score_order":
        scores["reverse"]["wla2-nano"] = dict(reversed(col.items()))
    elif damage == "score_extra":
        col[cancelled["key"]] = col[last]
    elif damage == "cancelled_read":
        del reads["reverse"]["wla2"][cancelled["clip"]]
    elif damage == "invalid_read":
        reads["reverse"]["wla2"][cancelled["clip"]]["no_speech_prob"] = 1
    elif damage == "parakeet":
        c["witnesses"]["parakeet"]["text"] += "!"
    elif damage == "blank":
        c["witnesses"]["nano"]["text"] = ""
    elif damage == "witness":
        del c["witnesses"]["nano"]
    elif damage == "interval":
        c["clip"]["start"] += 1280
    elif damage == "kind":
        c["clip"]["kind"] = 5.0
    elif damage == "cut":
        c["clip"]["leading_speech_cut"] = True
    elif damage == "field":
        del col[last]["changed"]
    elif damage == "reads":
        col[last]["reads_provided"] = 2
    elif damage == "truthy":
        col[last]["hit"] = 0
    else:
        pytest.fail(damage)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.report(*data)
