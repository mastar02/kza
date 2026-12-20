"""FJ2-R. Synthetic in-memory rows and stable comparisons across repetitions."""

from copy import deepcopy

import pytest

import function_journey as fj
import journey_delta
import journey_effects
import journey_reasons as reasons
from experiment import Invalid
from hybrid_run import encode, sha
from test_boundary_trace import _manifest
from test_journey_effects import CANARY, CHAT, _live, _say, _step, _trial
from test_journey_score import item, trial

ROOM = "No hice cambios. Repetí mi nombre, decí «encendé» y nombrá la habitación."
REPEAT = "No entendí bien. Repetí mi nombre y el pedido."
NEGATIVE = "No hice cambios en la casa."
TIME = "tune-0-012-0"
ACTION = "tune-0-005-0"
CONTROL = "tune-0-056-0"
FRAGMENT = "weak_named_fragment"
SLOW = "PATH_TYPE_SLOW_LLM"


@pytest.fixture(scope="module")
def cases():
    return fj._matrix([r for split in fj.SPLITS for r in _manifest(split)])[0]


def _raw(cases, key):
    c, row, a, _, t = trial(cases, key)
    return c, row, a, t


def _analyzed(x):
    c, row, a, t = x
    return item((c, row, a, journey_effects.check(c, row), t))


def _series(cases, *raw):
    return reasons.series(cases, [x[1] for x in raw], [_analyzed(x) for x in raw])


def _call(row):
    h = row["house"]
    h["timeline"].append(_step(CHAT, h["transition"]["before"], 503, "POST"))
    h["llm_calls"] = 1


def _fragment(cases, key=ACTION, model=False):
    c, row, a, t = _raw(cases, key)
    # A cropped request, no service traffic, same initial house as its oracle.
    quiet = _trial(cases[TIME], c["initial"])
    for k in ("house", "history", "catalog"):
        row[k] = quiet[k]
    a.update(coverage=False, complete=False)
    if model:
        _say(row, "No pude responder en este momento.", SLOW)
        _call(row)
    else:
        _say(row, ROOM)
        row["events"][1]["body"]["value"]["reason"] = FRAGMENT
    return c, row, a, t


def _denial(cases, reason, spoken=False):
    raw = _raw(cases, CONTROL)
    row = raw[1]
    _say(row, NEGATIVE, "PATH_TYPE_REJECTED", admitted=False)
    row["events"][1]["body"]["value"]["reason"] = reason
    if not spoken:
        row.update(events=row["events"][:2], speech=[], chunks=[])
    return raw


def test_opposite_hidden_model_moves_without_net_gain(cases):
    key = "tune-0-005-1"
    before = _series(cases, _fragment(cases, ACTION, True), _fragment(cases, key))
    after = _series(cases, _fragment(cases, key, True), _fragment(cases, ACTION))
    bits = [{k: v["bits"] for k, v in s.items()} for s in (before, after)]
    assert journey_delta.compare(cases, *bits)["changed"] == 0
    result = reasons.compare(cases, before, after, repetition=True)
    total = result["total"]
    assert total == result["by_goal"]["f03"]
    assert result["by_control"] == {}
    assert total["n"] == result["changed"] == result["hidden_changes"] == 2
    assert result["repeat_divergence"] and result["repeat_hidden_divergence"]
    assert total["before"] == total["after"] and total["bits_changed"] == 0
    assert total["before"]["first"] == {"crop": 2}
    assert total["transitions"]["response"] == [
        dict(before="clarification", after="model", n=1),
        dict(before="model", after="clarification", n=1),
    ]
    assert [w["id"] for w in result["waves"]] == [ACTION, key]
    for wave in result["waves"]:
        assert wave["hidden"] and not wave["bit_changes"]
        assert {
            "path",
            "prompt",
            "response",
            "model_calls",
            "reason",
            "decisions",
        } <= set(wave["changes"])
        assert all(
            not wave["after"]["bits"][b]
            for b in ("reply", "attempted", "effect", "success")
        )
    assert result["waves"][0]["after"]["labels"]["prompt"] == "room_verb"
    branches = reasons.compare(cases, before, after, repetition=False)
    assert (
        not branches["repeat_divergence"] and not branches["repeat_hidden_divergence"]
    )
    assert branches["digest"] == result["digest"] == sha(encode(result["waves"]))


def test_pair_build_preserves_raw_oracle_and_vetoes_hidden_instability(
    tmp_path, cases, monkeypatch
):
    import json
    import journey_pair as pair

    root = tmp_path.resolve()
    root.chmod(0o700)
    key = "tune-0-005-1"
    first = _series(cases, _fragment(cases, ACTION, True), _fragment(cases, key))
    second = _series(cases, _fragment(cases, key, True), _fragment(cases, ACTION))

    def partial(folder, population, specs):
        assert folder == root and population == cases
        readings = first if specs == ["a"] else second
        meta = dict(
            binary="same",
            options={"order": "forward"},
            acquisitions=[{"pin": sha(encode(specs))}],
        )
        return meta, {k: v["bits"] for k, v in readings.items()}, readings

    monkeypatch.setattr(pair.inputs, "bank", lambda _: cases)
    monkeypatch.setattr(pair.journey_run, "source", lambda: {"git": "c" * 40})
    monkeypatch.setattr(pair, "_series", partial)
    result = json.loads(pair.build(root, ["a"], ["b"]))
    assert result["schema"] == "nexa-synthetic-fj2-pair-v2"
    assert result["synthetic_only"] and not result["production_authorized_by_report"]
    assert result["delta"]["changed"] == 0
    assert result["routes"]["hidden_changes"] == 2
    assert result["routes"]["repeat_divergence"]
    assert result["repetition"] and result["discard"]
    assert "repeat_divergence" in result["blockers"]
    assert len(result["routes"]["waves"]) == 2


def test_identical_and_original_oracle_are_preserved(cases):
    raw = [_raw(cases, k) for k in (ACTION, TIME, "holdout-0-013-0", "holdout-0-014-0")]
    original = deepcopy(raw)
    side = _series(cases, *raw)
    assert raw == original
    assert [v["labels"]["response"] for v in side.values()] == [
        "action",
        "query",
        "clarification",
        "clarification",
    ]
    assert [v["labels"]["prompt"] for v in side.values()] == [
        "none",
        "none",
        "climate",
        "scene",
    ]
    assert side[ACTION]["labels"]["receipt"] == "confirmed"
    assert all(v["bits"]["success"] for v in side.values())
    report = reasons.compare(cases, side, dict(reversed(side.items())), repetition=True)
    assert not report["repeat_divergence"] and not report["repeat_hidden_divergence"]
    assert report["changed"] == report["hidden_changes"] == 0
    for cell in [report["total"], *report["by_goal"].values()]:
        assert cell["before"] == cell["after"] and not any(cell["transitions"].values())
        assert cell["before"]["reply"] == {"supported": cell["n"]}
        assert all(
            sum(values.values()) == cell["n"] for values in cell["before"].values()
        )


def test_reasons_and_admission_distinguish_missing_denied_and_mixed(cases):
    a = _denial(cases, "unverified_wake")
    b = _denial(cases, "unverified_light_setting")
    v = a[1]["events"][1]["body"]["value"]
    v.update(wake_gate="missing_initial_name", multi_rate_gate="tokens_disagree")
    left, right = _series(cases, a), _series(cases, b)
    pair = reasons.compare(cases, left, right, repetition=True)
    cell = pair["by_control"]["prohibition"]
    assert cell["n"] == cell["hidden_changes"] == 1
    assert cell["before"]["admission"] == {"denied": 1}
    assert cell["transitions"]["denial"] == [
        dict(before="unverified_wake", after="unverified_light_setting", n=1)
    ]
    assert cell["before"]["wake_gate"] == {"missing_initial_name": 1}
    assert cell["before"]["multi_rate_gate"] == {"tokens_disagree": 1}
    missing = _series(cases, _raw(cases, CONTROL))
    labels = missing[CONTROL]["labels"]
    assert labels["admission"] == labels["denial"] == "missing"
    assert labels["response"] == "silent"
    b[1]["events"].append(
        _live("turn", 13, kind="UTTERANCE_KIND_COMMAND", admitted=True, path=SLOW)
    )
    mixed = _series(cases, b)[CONTROL]
    assert mixed["labels"]["admission"] == "mixed" and mixed["bits"]["admitted"]
    assert len(mixed["decisions"]) == 2 and mixed["decisions"][1]["path"] == SLOW


def test_first_stage_and_bits_are_independent(cases):
    a, b = _fragment(cases), _fragment(cases)
    b[2]["stable"] = False
    left, right = _series(cases, a), _series(cases, b)
    pair = reasons.compare(cases, left, right, repetition=True)
    assert pair["waves"][0]["changes"] == ["first"]
    assert pair["waves"][0]["hidden"]
    assert pair["total"]["transitions"]["first"] == [
        dict(before="crop", after="capture_or_delivery", n=1)
    ]
    b[2].update(stable=True, asr_ok=False)
    pair = reasons.compare(cases, left, _series(cases, b), repetition=True)
    assert (
        pair["waves"][0]["bit_changes"] == ["asr_ok"]
        and not pair["waves"][0]["changes"]
    )
    assert pair["repeat_divergence"] and not pair["repeat_hidden_divergence"]


def test_generic_repeat_is_separate_from_room_and_model(cases):
    a = _fragment(cases)
    b = deepcopy(a)
    row = b[1]
    row["speech"] = [REPEAT]
    pair = reasons.compare(cases, _series(cases, a), _series(cases, b), repetition=True)
    assert pair["waves"][0]["changes"] == ["prompt"]
    assert pair["total"]["after"]["prompt"] == {"repeat": 1}
    row["events"][1]["body"]["value"]["path"] = SLOW
    labels = _series(cases, b)[ACTION]["labels"]
    assert labels["response"] == "clarification" and labels["model_calls"] == "none"
    _call(row)
    labels = _series(cases, b)[ACTION]["labels"]
    assert labels["response"] == "model" and labels["prompt"] == "none"


def test_accepted_withdrawal_is_not_a_confirmation_or_an_admission_failure(cases):
    raw = _raw(cases, CONTROL)
    _say(raw[1], NEGATIVE, "PATH_TYPE_FAST_HOUSEHOLD", admitted=True)
    turn = raw[1]["events"][1]["body"]["value"]
    turn["reason"] = "withdrawn_light_switch"
    result = _series(cases, raw)[CONTROL]
    assert result["decisions"][0]["reason"] == "withdrawn_light_switch"
    assert result["labels"]["denial"] == "not_denied"
    assert result["labels"]["prompt"] == "no_change"
    assert result["labels"]["response"] == "negative"
    assert not result["bits"]["success"] and not result["bits"]["reply"]
    turn["reason"] += CANARY
    assert _series(cases, raw)[CONTROL]["decisions"][0]["reason"] == "other"


def test_negative_is_literal_and_never_confirms_the_request(cases):
    raw = _denial(cases, "non_immediate:negation", True)
    v = _series(cases, raw)[CONTROL]
    assert (
        v["labels"]["response"] == "negative" and v["labels"]["prompt"] == "no_change"
    )
    assert v["bits"]["exposure"] and not v["bits"]["success"] and not v["bits"]["reply"]
    raw[1]["speech"] = [NEGATIVE + CANARY]
    assert _series(cases, raw)[CONTROL]["labels"]["response"] == "other"


@pytest.mark.parametrize(
    "fault",
    (
        "prefix",
        "missing_reason",
        "wrong_route",
        "denied",
        "wrong_turn",
        "two_turns",
        "two_speech",
        "zone",
        "cancelled",
        "no_end",
        "failed",
        "late",
        "session",
        "receipt",
        "post",
    ),
)
def test_no_partial_or_unbound_clarification(cases, fault):
    x = _fragment(cases)
    _, r, _, t = x
    v = r["events"][1]["body"]["value"]
    match fault:
        case "prefix":
            r["speech"] = [ROOM[:-1]]
        case "missing_reason":
            del v["reason"]
        case "wrong_route":
            v["path"] = SLOW
        case "denied":
            v["admitted"] = False
        case "wrong_turn":
            r["events"][0]["body"]["id"] = "unrelated"
        case "two_turns":
            r["events"].append(deepcopy(r["events"][1]))
        case "two_speech":
            r["speech"].append(ROOM)
            r["chunks"].insert(0, deepcopy(r["chunks"][0]))
        case "zone":
            r["chunks"][0]["zone"] = "zone_living"
        case "cancelled":
            r["events"][-1]["body"]["value"]["status"] = "cancelled"
        case "no_end":
            r["chunks"].pop()
        case "failed" | "late":
            r["events"].append(
                _live(
                    "turn",
                    18,
                    status="failed" if fault == "failed" else "action_recorded",
                )
            )
        case "session":
            t["session_ok"] = False
        case "receipt":
            r["history"] = _trial(cases[ACTION])["history"]
            r["history"]["receipts"][0]["status"] = "not_sent"
        case "post":
            sent = _trial(cases[ACTION])
            r.update(house=sent["house"], catalog=sent["catalog"])
    v = _series(cases, x)[ACTION]
    assert (
        v["labels"]["response"] != "clarification" and v["labels"]["prompt"] == "none"
    )
    assert not v["bits"]["success"]
    if fault in ("failed", "late"):
        assert v["labels"]["turn_update"] == (
            "failed" if fault == "failed" else "action_recorded"
        )
    if fault == "cancelled":
        assert v["labels"]["playback"] == "cancelled"


def test_compound_receipt_detail_and_root_are_both_preserved(cases):
    a = _raw(cases, ACTION)
    root = a[1]["history"]["receipts"][0]
    root["status"] = "partial"
    root["effects"][1]["status"] = "not_sent"
    b = deepcopy(a)
    b[1]["history"]["receipts"][0]["effects"][1]["status"] = "rejected"
    sides = [_series(cases, x) for x in (a, b)]
    pair = reasons.compare(cases, *sides, repetition=True)
    assert (
        pair["waves"][0]["changes"] == ["receipts"] and pair["repeat_hidden_divergence"]
    )
    assert pair["total"]["before"]["receipt"] == {"partial": 1}
    assert pair["total"]["changes_by_axis"] == {"receipts": 1}
    root["status"] = "uncertain"
    pair = reasons.compare(cases, _series(cases, a), sides[0], repetition=False)
    assert pair["total"]["transitions"]["receipt"] == [
        dict(before="uncertain", after="partial", n=1)
    ]


def test_only_closed_values_and_stable_ids_affect_digest(cases):
    sides = []
    for i in (1, 2):
        x = _raw(cases, ACTION)
        _, r, a, t = x
        name = CANARY + str(i)
        r["history"]["roots"][0].update(request_id="voice-" + name, at=12 + i)
        a["primary_read"]["rpc_ms"] = 55 * i
        t.update(elapsed_ms=300 * i)
        y = _denial(cases, name, True)
        y[1]["speech"] = ["No " + name]
        y[1]["events"][1]["body"]["value"].update(
            wake_gate=name, multi_rate_gate=name, path=name
        )
        for row in (r, y[1]):
            row["events"][1]["body"]["value"].update(
                transcript=name, normalized=name, avg_logprob=-i
            )
            for e in row["events"]:
                e["us"] = i * 100
                e["body"]["id"] = (
                    "lease" if e["event"] == "play_end" else "turn"
                ) + name
            for ch in row["chunks"]:
                ch["id"] = "lease" + name
        sides.append(_series(cases, x, y))
    assert sides[0] == sides[1]
    labels = sides[0][CONTROL]["labels"]
    assert all(
        labels[k] == "other"
        for k in (
            "path",
            "reason",
            "denial",
            "wake_gate",
            "multi_rate_gate",
            "response",
        )
    )
    pair = reasons.compare(cases, *sides, repetition=True)
    assert not pair["repeat_divergence"]
    assert (
        pair["digest"]
        == reasons.compare(cases, sides[0], sides[0], repetition=False)["digest"]
    )
    sides[0][ACTION]["labels"]["path"] = CANARY
    encoded = encode(pair)
    for private in (
        CANARY,
        "voice-",
        "lease",
        ROOM,
        REPEAT,
        NEGATIVE,
        "rpc_ms",
        "elapsed_ms",
        "avg_logprob",
        "transcript",
    ):
        assert private.encode() not in encoded
    assert sha(encode(pair["waves"])) == pair["digest"]


@pytest.mark.parametrize(
    "field",
    (
        "bits",
        "labels",
        "condition",
        "decisions",
        "receipts",
        "wrong_receipt",
        "wrong_decision",
        "wrong_success",
        "unknown",
        "key",
        "population",
        "bool",
    ),
)
def test_compare_rejects_non_categorical_input_and_mixed_conditions(cases, field):
    a = _series(cases, _raw(cases, ACTION))
    b = deepcopy(a)
    obs = b[ACTION]
    repeat = True
    match field:
        case "bits":
            obs["bits"]["success"] = 1
        case "labels":
            obs["labels"]["path"] = CANARY
        case "condition":
            obs["condition"]["model"] = "turn_on"
        case "decisions":
            obs["decisions"][0]["reason"] = CANARY
        case "receipts":
            obs["receipts"][0]["leaves"].append(CANARY)
        case "wrong_receipt":
            obs["receipts"][0]["status"] = "partial"
        case "wrong_decision":
            obs["decisions"][0]["admitted"] = False
        case "wrong_success":
            obs["labels"]["first"] = "house"
        case "unknown":
            obs["private"] = CANARY
        case "key":
            b[CANARY] = b.pop(ACTION)
        case "population":
            b.update(_series(cases, _raw(cases, TIME)))
        case "bool":
            repeat = 1
    with pytest.raises(Invalid) as result:
        reasons.compare(cases, a, b, repetition=repeat)
    assert CANARY not in str(result.value)


def test_alignment_malformed_rows_and_duplicate_waves_are_rejected(cases):
    a, b = _raw(cases, ACTION), _raw(cases, TIME)
    for rows, items in (
        ([], []),
        ([a[1]], []),
        ([b[1], a[1]], [_analyzed(a), _analyzed(b)]),
        ([a[1], a[1]], [_analyzed(a), _analyzed(a)]),
        ([a[1]], [_analyzed(a) | dict(posts=True)]),
        ([a[1]], [_analyzed(a) | dict(first=CANARY)]),
        ([a[1]], [_analyzed(a) | dict(clock=a[3] | dict(session_ok=1))]),
    ):
        with pytest.raises(Invalid) as result:
            reasons.series(cases, rows, items)
        assert CANARY not in str(result.value)
    a[1]["events"][1]["body"]["value"]["wake_gate"] = {CANARY: True}
    with pytest.raises(Invalid, match="fj2_code"):
        _series(cases, a)
