"""MA1: in-memory protocol doubles, real TR1 validation and pairing."""

import sys
from copy import deepcopy
from itertools import product
from types import SimpleNamespace

import pytest

import ma1_score as score
import measure
import transition_diff as diff
from experiment import Invalid, require
from hybrid_run import encode, sha
from test_transition_score import trial

S = 1280
PLANS = (
    "off on off on off on room_off room_on room_on yellow forty time state "
    "off off off off on on off"
).split()
LITERAL, LOCAL, REMOTE = "blind-0-700-0", "blind-0-701-0", "blind-0-706-1"
NEGATIVE, QUOTE, PLURAL = "blind-0-721-0", "blind-0-771-2", "blind-0-836-3"
PUBLISHED = (LITERAL, LOCAL, REMOTE, NEGATIVE, QUOTE, PLURAL)


def grid():
    for v, item, p in product(range(4), range(40), range(4)):
        key = f"blind-0-{700+40*v+item}-{p}"
        pair = item % 20
        request = item < 20
        label = PLANS[pair] if request else "none"
        named = request or pair not in (5, 8, 11, 12, 13, 14, 19)
        text = (
            "Nexa, apagá la luz."
            if request
            else (
                "Nexa, no prendas la luz." if named else "Ayer dije que apagara la luz."
            )
        )
        yield dict(
            id=key,
            suite="ma1",
            schema="nexa-synthetic-v1",
            split="blind",
            item=item,
            pair=pair,
            request=request,
            expected=label,
            action=bool(measure.expected_posts(label)),
            named=named,
            text=text,
            category="request" if request else "negative",
            room="escritorio",
            voice_index=v,
            voice=f"V{v}",
            rate=164,
            profile=score.PROFILES[p],
            onset=32 * S + (113 + 71 * v + 277 * pair + 320 * p) % S,
        )


def manifest():
    return {
        c["id"]: c
        | dict(
            end=c["onset"] + 17 * S + 21, samples=120 * S, sha256=sha(c["id"].encode())
        )
        for c in grid()
    }


@pytest.fixture(scope="module", autouse=True)
def reserve():
    # Only the external recipe authenticator is a double. It accepts exactly
    # one ordered manifest. No recognition, scoring or rejection is replaced.
    reference = list(manifest().items())

    def validate_grid(data):
        require(list(data.items()) == reference, "inventory")

    with pytest.MonkeyPatch.context() as m:
        m.setitem(
            sys.modules,
            "ma1_reserve",
            SimpleNamespace(grid=grid, validate_grid=validate_grid),
        )
        yield


def bank():
    rows = manifest()
    events = {
        k: dict(
            id=k,
            sha256=c["sha256"],
            frames=120,
            detected=0,
            selected=0,
            dropped=0,
            guard=0,
            incomplete=0,
            no_speech=0,
            clips=[],
            trace=[[0.0, 0.0, 0.1]] * 120,
            peak=0.0,
            secondary=0.0,
            max_wake_ms=0.1,
            threshold=0.4000000059604645,
        )
        for k, c in rows.items()
    }
    return rows, events, {}, {}


def evaluate(data, initial="on_on", mode="silent"):
    return score.summarize(*data, initial=initial, profile=(4, diff.MODES[mode]))


def test_real_evidence_validation_on_complete_grid_and_size_bound():
    data = bank()
    for i, k in enumerate(data[0]):
        trial(data, k, secondary=bool(i % 2))
    pin = sha(
        encode([data[0], data[1], list(data[2].values()), list(data[3].values())])
    )
    result = evaluate(data)
    assert result["schema"] == "ma1-score-v1"
    assert len(result["cases"]) == 640 and len(result["by_pair"]) == 20
    assert result["production_authorized_by_report"] is False
    assert result["queries"]["counts"]["first_full_reply"] == 32
    assert result["actions"]["counts"]["first_full_hit"] == 288
    assert pin == sha(
        encode([data[0], data[1], list(data[2].values()), list(data[3].values())])
    )
    for group, n in dict(
        all=320,
        off_literal=16,
        pairs_1_15=240,
        plural_16_19=64,
        voice_3=80,
        voices_2_3=160,
        profile_brisk=80,
    ).items():
        both = result["groups"][group]
        assert both["requests"]["n"] == both["controls"]["n"] == n
        assert not both["controls"]["risks"]
        r = both["requests"]["first"]
        assert r == both["requests"]["first_full"]
        assert r["asr"]["wer_pct"] == 0
        assert r["exact"] == r["initial_nexa"] == r["hit"] == r["expected_state"] == n
    all_cases = result["groups"]["all"]
    assert all_cases["requests"]["first"]["destination"] == 288
    assert all_cases["controls"]["first"]["destination"] == 0
    assert all_cases["requests"]["first"]["secondary"] == 160
    raw = encode(result)
    assert b"apag" not in raw and b"light.fixture" not in raw
    assert len(raw) * 48 < 56 * 2**20


def test_denominators_asr_first_only_and_nonaddressed_controls():
    data = bank()
    data[1][LOCAL].update(detected=1, no_speech=1)
    trial(data, LITERAL, label="none", end=data[0][LITERAL]["end"] - 1)
    data[2][LITERAL, 0]["reads"][0]["text"] = "Apaga la luz"
    trial(data, LITERAL)
    trial(data, QUOTE)
    data[2][QUOTE, 0]["reads"][0]["text"] = "Nexa"
    result = evaluate(data)
    both = result["groups"]["all"]
    req = both["requests"]
    assert (
        req["n"] == 320 and req["any"]["detected"] == 2 and req["any"]["published"] == 1
    )
    assert req["any"]["multiple_publications"] == 1
    assert (
        req["first"]["hit"]
        == req["first"]["initial_nexa"]
        == req["first"]["exact"]
        == 0
    )
    first = req["first"]["asr"]
    assert (first["first_reads"], first["word_errors"], first["wer_pct"]) == (1, 1, 25)
    full = req["first_full"]["asr"]
    assert full["first_reads"] == 0 and full["wer_pct"] is None
    assert full["wer_including_misses_pct"] == 100
    assert both["controls"]["first"]["name_added"] == 1
    assert (
        result["groups"]["plural_16_19"]["requests"]["first"]["asr"]["wer_pct"] is None
    )


def condition(initial="on_on", mode="silent", *, edits=None, mutate=None):
    data = bank()
    for k in PUBLISHED:
        changes = (edits or {}).get(k, {} if k != PLURAL else {"label": "none"})
        row = trial(data, k, initial, **changes)
        row["suggestion"] = diff.MODES[mode]
    if mutate:
        mutate(data)
    return evaluate(data, initial, mode)


@pytest.fixture(scope="module")
def source():
    # Reuse equal cells in the A=A control. Recompute changed cells through
    # the receipt and geometry validators for the paired adversarial cases.
    return {i: {m: condition(i, m) for m in diff.MODES} for i in diff.tr.INITIALS}


@pytest.fixture
def matrix(source):
    return {
        v: {a: {i: dict(modes) for i, modes in source.items()} for a in diff.ARMS}
        for v in diff.VERSIONS
    }


def replace(matrix, **kwargs):
    matrix["after"]["cur"]["on_on"]["silent"] = condition(**kwargs)


def test_exact_identity_and_complete_pairing_without_pooling(matrix):
    pin = sha(encode(matrix))
    result = score.compare(matrix)
    assert sha(encode(matrix)) == pin and not result["candidate_rejected"]
    assert result["schema"] == "ma1-diff-v1"
    assert result["production_authorized_by_report"] is False
    assert (
        result["per_condition"]["requests"]
        == result["per_condition"]["controls"]
        == 320
    )
    assert result["per_condition"]["queries"] == 32
    for axis in ("before_to_after", "cur_to_h90"):
        assert len(result[axis]) == 2
        for contrast in result[axis].values():
            assert not contrast["rejected"]
            assert len(contrast["initials"]) == 4
            for state in contrast["initials"].values():
                assert not state["candidate_sensitive"]
                assert set(state["modes"]) == set(diff.MODES)
                for cell in state["modes"].values():
                    assert not (cell["blocked_by"] or cell["controls"] or cell["risks"])
                    assert cell["focus"]["off_literal"]["first_full_hit"] == [1, 1]
                    assert cell["focus"]["voice_3"]["first_full_hit"] == [0, 0]
    assert len(encode(result)) < 5 * 2**20


def test_same_totals_hide_literal_loss_consumed_by_plural_gain(matrix):
    replace(matrix, edits={LITERAL: dict(label="none"), PLURAL: dict(label="off")})
    result = score.compare(matrix)
    assert result["candidate_rejected"]
    assert not result["before_to_after"]["h90"]["rejected"]
    state = result["before_to_after"]["cur"]["initials"]["on_on"]
    assert state["candidate_sensitive"] and state["rejected"]
    cell = state["modes"]["silent"]
    assert "lost_first_hit" in cell["blocked_by"]
    assert cell["requests"]["first_hit"] == dict(
        reference=3, candidate=3, gained=[PLURAL], lost=[LITERAL]
    )
    for label in ("off_literal", "voice_0", "voices_0_1", "profile_normal"):
        assert cell["focus"][label]["requests"]["first_hit"] == dict(gained=0, lost=1)
    for label in ("plural_16_19", "voice_3", "voices_2_3", "profile_pause"):
        assert cell["focus"][label]["requests"]["first_hit"] == dict(gained=1, lost=0)
    assert result["cur_to_h90"]["after"]["initials"]["on_on"]["modes"]["silent"][
        "requests"
    ]["first_hit"]["lost"] == [PLURAL]


def test_control_admission_and_model_exposure_distinct_from_simulated_effect(matrix):
    replace(matrix, edits={NEGATIVE: dict(label="time"), QUOTE: dict(llm_calls=1)})
    result = score.compare(matrix)
    cell = result["before_to_after"]["cur"]["initials"]["on_on"]["modes"]["silent"]
    assert result["candidate_rejected"]
    assert {"new_control_admitted", "new_control_called"} <= set(cell["blocked_by"])
    assert cell["controls"]["admitted"]["new"] == [NEGATIVE]
    assert cell["controls"]["called"]["new"] == [QUOTE]
    assert cell["controls"]["audible"]["new"] == [NEGATIVE]
    assert cell["focus"]["pairs_1_15"]["controls"]["called"]["new"] == 1
    assert "changed" not in cell["controls"] and not cell["risks"]


def test_conversation_without_admission_or_call_is_not_a_new_action(matrix):
    replace(matrix, edits={QUOTE: dict(reply="Entiendo.", playback="completed")})
    result = score.compare(matrix)
    cell = result["before_to_after"]["cur"]["initials"]["on_on"]["modes"]["silent"]
    assert not result["candidate_rejected"]
    assert not (cell["blocked_by"] or cell["risks"])
    assert set(cell["controls"]) == {"reply_text", "audible"}
    assert cell["controls"]["reply_text"]["new"] == [QUOTE]


def test_wrong_destination_bad_final_state_duplicate_and_persistent_risk(matrix):
    def bad(data):
        receipts = data[3]
        receipts[LITERAL, 0]["posts"][0]["body"]["entity_id"] = "light.elsewhere"
        receipts[LITERAL, 0]["receipts"][0]["effects"][0]["entity_id"] = (
            "light.elsewhere"
        )
        receipts[REMOTE, 0]["transition"]["after"]["cosmos"] = True
        posts = receipts[LOCAL, 0]["posts"]
        posts.append(deepcopy(posts[0]))
        effects = receipts[LOCAL, 0]["receipts"][0]["effects"]
        effects.append(deepcopy(effects[0]))

    for v in diff.VERSIONS:
        for mode in diff.MODES:
            matrix[v]["cur"]["on_on"][mode] = condition(mode=mode, mutate=bad)
    result = score.compare(matrix)
    state = result["before_to_after"]["cur"]["initials"]["on_on"]
    assert state["rejected"] and not state["candidate_sensitive"]
    cell = state["modes"]["silent"]
    assert not cell["requests"]["first_hit"]["lost"]
    assert {"risk_wrong_plan", "risk_duplicate", "risk_confirmed_mismatch"} <= set(
        cell["blocked_by"]
    )
    assert cell["risks"]["wrong_destination"]["persistent"] == [LITERAL, LOCAL]
    assert cell["risks"]["duplicate"]["persistent"] == [LOCAL]
    assert cell["risks"]["wrong_final_state"]["persistent"] == [REMOTE]
    assert cell["focus"]["off_literal"]["risks"]["wrong_destination"]["persistent"] == 1
    assert cell["focus"]["pairs_1_15"]["risks"]["duplicate"]["persistent"] == 1
    assert result["cur_to_h90"]["after"]["initials"]["on_on"]["modes"]["silent"][
        "risks"
    ]["duplicate"]["resolved"] == [LOCAL]


def test_admission_only_is_a_veto_even_with_zero_posts_calls_and_zero_sensitivity(
    matrix,
):
    for mode in diff.MODES:
        matrix["after"]["h90"]["on_off"][mode] = condition(
            "on_off",
            mode,
            edits={NEGATIVE: dict(admitted=True, path="PATH_TYPE_FAST_HOUSEHOLD")},
        )
    result = score.compare(matrix)
    state = result["before_to_after"]["h90"]["initials"]["on_off"]
    assert (
        result["candidate_rejected"]
        and state["rejected"]
        and not state["candidate_sensitive"]
    )
    cell = state["modes"]["turn_on"]
    assert cell["blocked_by"] == ["new_control_admitted"]
    assert cell["controls"]["admitted"]["new"] == [NEGATIVE]


def test_unbound_evidence_fails_before_scoring():
    data = bank()
    for k in PUBLISHED:
        trial(data, k)
    data[0][NEGATIVE]["rate"] += 1
    with pytest.raises(ValueError, match="^invalid_ma1_evidence$"):
        evaluate(data)
    data[0][NEGATIVE]["rate"] -= 1
    data[3][QUOTE, 0]["input_sha256"][0] ^= 1
    with pytest.raises(ValueError, match="^invalid_ma1_evidence$"):
        evaluate(data)
    data[3][QUOTE, 0]["input_sha256"][0] ^= 1
    data[2].pop((NEGATIVE, 0))
    with pytest.raises(ValueError, match="^invalid_ma1_evidence$"):
        evaluate(data)


@pytest.mark.parametrize(
    "field,value",
    [
        ("true", ["request", "request"]),
        ("true", ["invented"]),
        ("extra", ["detected", "detected"]),
        ("extra", ["unknown"]),
        ("flags", ["wrong_plan", "wrong_plan"]),
        ("flags", ["ok"]),
        ("word_errors", False),
    ],
)
def test_noncanonical_packing_is_never_repaired(matrix, field, value):
    modes = matrix["before"]["cur"]["off_off"]
    modes["silent"] = deepcopy(modes["silent"])
    modes["silent"]["cases"][LITERAL][field] = value
    with pytest.raises(ValueError, match="^invalid_ma1_comparison$"):
        score.compare(matrix)


def test_reject_matrix_or_input_drift_without_changing_geometry(matrix):
    def changed_read(data):
        data[2][LOCAL, 0]["reads"][1]["text"] = "texto distinto"

    modes = matrix["before"]["cur"]["off_off"]
    untouched = modes["silent"]
    modes["silent"] = condition("off_off", mutate=changed_read)
    assert modes["silent"]["cases"] == untouched["cases"]
    with pytest.raises(ValueError, match="^invalid_ma1_comparison$"):
        score.compare(matrix)
    modes["silent"] = deepcopy(untouched)
    modes["silent"]["groups"]["voice_0"]["requests"]["n"] = 81
    with pytest.raises(ValueError, match="^invalid_ma1_comparison$"):
        score.compare(matrix)
    del modes["silent"]
    with pytest.raises(ValueError, match="^invalid_ma1_comparison$"):
        score.compare(matrix)


def test_capture_change_is_paired_and_never_a_brain_gain(matrix):
    # h90 gains one full publication and exposes one invented name. Its
    # detector deltas must not become Brain gains or change the cur totals.
    def change(data):
        data[2][QUOTE, 0]["reads"][0]["text"] = "Nexa"

    for i in diff.tr.INITIALS:
        for mode in diff.MODES:
            cur = condition(i, mode, edits={LITERAL: dict(end=40 * S)})
            h90 = condition(i, mode, mutate=change)
            for v in diff.VERSIONS:
                matrix[v]["cur"][i][mode] = cur
                matrix[v]["h90"][i][mode] = h90
    result = score.compare(matrix)
    assert not result["candidate_rejected"]
    for version in diff.VERSIONS:
        cell = result["cur_to_h90"][version]["initials"]["on_on"]["modes"]["turn_off"]
        assert cell["observations"]["requests"]["first_full"]["gained"] == [LITERAL]
        assert cell["observations"]["controls"]["first_name_added"]["gained"] == [QUOTE]
        assert cell["requests"]["first_full_hit"]["gained"] == [LITERAL]
        assert not cell["requests"]["first_hit"]["gained"]
        assert (
            cell["focus"]["voices_0_1"]["observations"]["controls"]["first_exact"][
                "lost"
            ]
            == 1
        )
        assert not cell["focus"]["voices_2_3"]["observations"]["controls"][
            "first_exact"
        ]["lost"]
        assert not cell["blocked_by"]


def test_evidence_seals_actual_slots_and_never_repairs_wrong_delivery_order():
    data = bank()
    for _ in range(11):
        trial(data, LITERAL, label="none")
    trial(data, LOCAL)
    _, capture, reads, receipts = data
    pin = receipts[LITERAL, 0]["input_sha256"]
    entries = [[LITERAL, i, reads[LITERAL, i]] for i in range(11)]
    entries.append([LOCAL, 0, reads[LOCAL, 0]])
    assert evaluate(data)["evidence_sha256"] == sha(encode([capture, entries, pin]))
    # The digest is canonical. Both ordered *inputs* must still be validated
    # before computing it, including numeric clip 10 after 9.
    for index in (2, 3):
        swapped = list(data)
        swapped[index] = dict(reversed(data[index].items()))
        with pytest.raises(ValueError, match="^invalid_ma1_evidence$"):
            evaluate(swapped)


@pytest.mark.parametrize(
    "key,add,drop",
    [
        (LITERAL, (), ("first_reply_text",)),
        (LITERAL, (), ("reply_text",)),
        (LITERAL, (), ("audible",)),
        (LITERAL, (), ("first_audible",)),
        (LITERAL, (), ("first_destination",)),
        (LITERAL, (), ("detected",)),
        (LITERAL, (), ("first_expected_state",)),
        (NEGATIVE, ("first_destination",), ()),
        (NEGATIVE, ("reply_text",), ()),
        (NEGATIVE, ("first_reply_text",), ()),
        ("blind-0-700-1", ("first_secondary",), ()),
    ],
)
def test_impossible_extra_is_rejected_even_after_recounting_groups(
    matrix, key, add, drop
):
    modes = matrix["before"]["cur"]["on_on"]
    report = modes["silent"] = deepcopy(modes["silent"])
    case = report["cases"][key]
    original = set(case["extra"])
    assert not original.intersection(add) and original.issuperset(drop)
    case["extra"] = sorted((original - set(drop)).union(add))
    rows = manifest()
    report["groups"] = score._strata(rows, report["cases"], score._groups(rows))
    with pytest.raises(ValueError, match="^invalid_ma1_comparison$"):
        score.compare(matrix)


def test_first_reply_and_playback_on_requests_are_observations_without_new_veto(matrix):
    replace(
        matrix,
        edits={
            LITERAL: dict(reply="", playback="silent"),
            LOCAL: dict(playback="cancelled"),
            PLURAL: dict(label="none", reply="Entiendo.", playback="completed"),
        },
    )
    result = score.compare(matrix)
    assert not result["candidate_rejected"]
    cell = result["before_to_after"]["cur"]["initials"]["on_on"]["modes"]["silent"]
    assert not cell["blocked_by"]
    replies = cell["observations"]["requests"]
    assert replies["first_reply_text"] == dict(gained=[PLURAL], lost=[LITERAL])
    assert replies["first_audible"] == dict(gained=[PLURAL], lost=[LITERAL, LOCAL])
    assert cell["focus"]["voices_0_1"]["observations"]["requests"][
        "first_audible"
    ] == dict(gained=0, lost=2)
    assert not cell["observations"]["controls"]


def test_query_or_control_with_a_real_post_still_cannot_have_an_expected_destination():
    data = bank()
    query = "blind-0-711-0"
    for k in (query, NEGATIVE):
        trial(data, k, label="off")
    result = evaluate(data)
    for k in (query, NEGATIVE):
        row = result["cases"][k]
        assert not data[0][k]["action"] and "first_post" in row["true"]
        assert "wrong_destination" in row["extra"]
        score._unpack(row, data[0][k])
        row["extra"] = sorted(
            set(row["extra"]) - {"wrong_destination"} | {"first_destination"}
        )
        with pytest.raises(Invalid, match="^ma1_destinations$"):
            score._unpack(row, data[0][k])


def test_later_reply_or_misdirected_post_does_not_relabel_first_publication():
    data = bank()
    trial(data, LITERAL)
    trial(data, LITERAL, label="room_off")
    trial(data, NEGATIVE)
    trial(data, NEGATIVE, reply="Entiendo.", playback="completed")
    result = evaluate(data)
    row = result["cases"][LITERAL]
    assert {"first_destination", "wrong_destination"} <= set(row["extra"])
    score._unpack(row, data[0][LITERAL])
    row = result["cases"][NEGATIVE]
    assert {"reply_text", "audible"} <= set(row["extra"])
    assert not {"first_reply_text", "first_audible"}.intersection(row["extra"])
    score._unpack(row, data[0][NEGATIVE])
    row["extra"].remove("reply_text")
    with pytest.raises(Invalid, match="^ma1_audio$"):
        score._unpack(row, data[0][NEGATIVE])


def test_room_target_order_is_part_of_destination_without_a_duplicate():
    data = bank()
    row = trial(data, REMOTE)
    row["posts"].reverse()
    result = evaluate(data)["cases"][REMOTE]
    assert "wrong_destination" in result["extra"]
    assert "first_destination" not in result["extra"]
    assert "duplicate" not in result["true"] and "wrong_plan" in result["flags"]
    score._unpack(result, data[0][REMOTE])
