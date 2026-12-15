"""Independent review of the session contracts using small synthetic records."""

import copy

import experiment as exp
import flow_pairs_bank as bank
import pytest
import session_receipts as proof
import session_score as score
import test_experiment as fake
import test_paired_brain as old
from test_session_brain import batch
from test_session_receipts import paired
from test_session_rust import wave


def question():
    _, group = paired()
    session = group["deliveries"][0]["session"]
    session.update(after=proof.HOUSE, request_ids=[], tail_queries=0)
    return old.marker("state", reply="La luz está apagada.", session=session)


def double(a, b, again):
    # Two native publications touch the same state question, plus an
    # independent request in the second position.
    event = old.EMPTY | {
        "clips": [old.whole(), old.whole(), old.pairs.clip(33, 55, kind=1)]
    }
    zones = [
        dict(onset=12, end=22, request=True, action=False, expected="state"),
        dict(onset=33, end=55, request=True, action=False, expected="time"),
    ]
    c = question() | {"reply": "Son las 05:01."}
    return score.evaluate(event, zones, [a, b, c], [again, None, None])


@pytest.mark.parametrize("fault", ["clean", "tail", "change", "repeat"])
def test_two_contacts_never_revive_a_whole_query_or_both_requests(fault):
    a, b = question(), question()
    again = None
    if fault == "tail":
        a["session"]["tail_queries"] = 2
        a["tail_checked"] = True
    if fault == "change":
        a["session"]["after"] = proof.HOUSE | {"light": "on"}
    if fault == "repeat":
        again = paired()[1]["deliveries"][1]
        again["reads_requested"] = 1
    actual = double(a, b, again)
    assert actual["first"]["contacts"] == 2
    assert actual["first"]["status"] == "duplicate" and not actual["first"]["whole"]
    assert not actual["first"]["correct"] and not actual["both_correct"]
    assert actual["second"]["correct"]
    assert actual["clips"][0]["multiple_tail_queries"] is (fault == "tail")
    assert actual["clips"][0]["replay_violation"] is (fault == "repeat")


@pytest.mark.parametrize("cause", ["post_on_redelivery", "state_change_without_post"])
def test_effects_on_distinct_publications_include_late_delivery_evidence(cause):
    a, b = question(), old.marker()
    again = None
    if cause == "post_on_redelivery":
        again = paired()[1]["deliveries"][1]
        again["posts"] = copy.deepcopy(b["posts"])
    else:
        a["session"]["after"] = proof.HOUSE | {"light": "on"}
    view = double(a, b, again)
    assert [c["effect"] for c in view["clips"]] == [True, True, False]
    assert view["first"]["multiple_effect_clips"] is True
    assert view["first"]["posts"] == (2 if again else 1)
    assert not view["both_correct"]


def single():
    rows = wave(0, [("prendé la luz", "quiet")])
    return rows[0], batch(rows, "current", "single", list(range(32)), None, 1)


def read(tmp_path, row, group, *, key=None):
    path = tmp_path / "one.jsonl"
    fake.write(path, group)
    return proof.load(
        path,
        {key or (row["id"], 0): row},
        bytes(range(32)).hex(),
        None,
        "current",
        "single",
    )


def test_one_delivery_accepts_json_counts_and_rejects_boolean_or_float(tmp_path):
    row, group = single()
    main, extra = read(tmp_path, row, group)
    assert list(main) == [(row["id"], 0)] and not extra
    for value in (False, 0.0, None, "0"):
        bad = copy.deepcopy(group)
        bad["skips"]["duplicate_captures"] = value
        with pytest.raises(exp.Invalid):
            read(tmp_path, row, bad)


@pytest.mark.parametrize(
    "fault",
    [
        "wave",
        "record",
        "details",
        "skip",
        "post",
        "effect",
        "peak",
        "history",
        "delivery_count",
    ],
)
def test_missing_or_wrong_structural_types_fail_as_invalid_evidence(tmp_path, fault):
    row, group = single()
    event = group["deliveries"][0]
    if fault == "wave":
        group = []
    elif fault == "record":
        group["deliveries"] = [None]
    elif fault == "details":
        event["session"] = False
    elif fault == "skip":
        event["session"]["skip"] = []
    elif fault == "post":
        event["posts"] = [None]
    elif fault == "effect":
        event["receipts"][0]["effects"] = [None]
    elif fault == "peak":
        del event["max_in_flight"]
    elif fault == "history":
        event["receipts"] = [3]
    elif fault == "delivery_count":
        group["deliveries"] = []
    with pytest.raises(exp.Invalid):
        read(tmp_path, row, group)


@pytest.mark.parametrize("field", ["tts_events", "speech_parts", "playback_frames"])
def test_completed_requires_real_mock_playback_evidence(tmp_path, field):
    row, group = single()
    group["deliveries"][0]["session"][field] = 0
    with pytest.raises(exp.Invalid):
        read(tmp_path, row, group)


def test_file_row_must_also_match_its_supplied_decision_key(tmp_path):
    row, group = single()
    with pytest.raises(exp.Invalid):
        read(tmp_path, row, group, key=(row["id"], 3))


def test_prost_golden_vector_for_last_wave_and_all_nondefault_optional_fields():
    row = wave(bank.PAIRS - 1, [("apagá la luz", "quiet")])[0]
    row.update(
        id=f"tune-90-{bank.PAIRS-1:03}-{len(bank.GAPS)-1}",
        kind=5,
        shadow="Nexa, apagá la luz",
        leading_speech_cut=True,
    )
    sha = bytes(proof.wire_sha256(row, proof.BASE, proof.BASE + 2000)).hex()
    assert sha == "e79b7cb131ca1f150a419410e5dc6e2ab654772ed7b3ca03db8ce07c79e7ce44"


@pytest.mark.parametrize("fault", ["unknown_status", "empty_speech", "unpaired_final"])
def test_completion_requires_a_known_status_and_matching_fixture_frames(
    tmp_path, fault
):
    row, group = single()
    first = group["deliveries"][0]
    if fault == "unknown_status":
        first["playback"] = "unrecognized"
    elif fault == "empty_speech":
        first["reply"] = " "
    else:
        first["session"]["playback_frames"] += 1
    with pytest.raises(exp.Invalid):
        read(tmp_path, row, group)


def test_global_peak_within_wave_must_be_uniform_even_on_a_replay(tmp_path):
    row, group = single()
    repeated = batch([row], "current", "repeat", list(range(32)), None, 1)
    repeated["deliveries"][1]["max_in_flight"] = 2
    path = tmp_path / "replayed.jsonl"
    fake.write(path, repeated)
    with pytest.raises(exp.Invalid):
        proof.load(
            path,
            {(row["id"], 0): row},
            bytes(range(32)).hex(),
            None,
            "current",
            "repeat",
        )
