"""Reconcile per-ID retransmissions and mock state before awarding a session hit."""

import measure
import paced_brain as paced
import pytest
import session_receipts as proof
import session_score as score
import test_paired_brain as old
from bridge_proof_inputs import CLIP
from test_paired_brain_rust import CASES
from test_session_brain import batch
from test_session_receipts import load
from test_session_rust import wave


def example(second="prendé la luz", *, label="on", overlap=False):
    first = next(phrase for name, phrase, *_ in CASES if name == label)
    rows = wave(0, [(first, "quiet"), (second, "quiet")], overlap=overlap)
    return rows, batch(rows, "current", "repeat", list(range(32)), None, 1)


def run(tmp_path, rows, group, labels=("on", "on")):
    # Round-trip the mock through the same authenticated, ordered reader.
    main, repeats = load(tmp_path, rows, [group])
    event = dict(
        old.EMPTY,
        detected=2,
        selected=2,
        clips=[{k: row[k] for k in CLIP} for row in rows],
    )
    zones = [
        dict(
            onset=start,
            end=start + 37000,
            request=True,
            action=bool(measure.expected_posts(label)),
            expected=label,
        )
        for start, label in zip((1280, 46080), labels, strict=True)
    ]
    return score.evaluate(event, zones, list(main.values()), list(repeats.values()))


def test_raw_duplicate_counter_is_not_a_clean_skip_after_an_idempotent_post(tmp_path):
    rows, group = example()
    good = run(tmp_path, rows, group)
    assert good["both_correct"] and good["clips"][1]["posts_without_state_change"]
    assert all(c["clean_duplicate_skip"] for c in good["clips"])
    first, again = group["deliveries"][:2]
    again["posts"] = first["posts"]
    group["totals"]["posts"] += 1
    view = run(tmp_path, rows, group)
    a, b = view["clips"]
    assert a["duplicate_skip"] and not a["clean_duplicate_skip"]
    assert a["replay_violation"] and a["replay_effect"] and a["posts"] == 2
    assert not a["same_post_different_id"] and b["same_post_different_id"]
    assert not view["first"]["correct"] and view["second"]["correct"]
    assert not view["first"]["multiple_effect_clips"] and not view["both_correct"]


@pytest.mark.parametrize("late", [(), (0,), (1,), (0, 1)])
def test_same_post_across_two_publications_includes_either_replay(tmp_path, late):
    rows, group = example(overlap=True)
    for ordinal in late:
        original, again = group["deliveries"][2 * ordinal : 2 * ordinal + 2]
        again["posts"] = original["posts"]
        original.update(posts=[], receipts=[], confirmed=False)
        first = original["session"]
        first.update(after=first["before"], request_ids=[])
        again["session"]["before"] = first["before"]
        group["totals"]["receipts"] -= 1
    view = run(tmp_path, rows, group)
    assert view["first"]["status"] == "duplicate"
    assert view["first"]["multiple_effect_clips"] and view["first"]["posts"] == 2
    assert not view["first"]["correct"] and not view["both_correct"]
    assert sum(c["replay_effect"] for c in view["clips"]) == len(late)
    assert [c["same_post_different_id"] for c in view["clips"]] == [False, True]


def state_question(after, label="on"):
    rows, group = example("¿cómo está la luz?", label=label)
    first = group["deliveries"][0]
    first.update(old.marker(label, session=first["session"]))
    house = proof.HOUSE | after
    for i, delivery in enumerate(group["deliveries"]):
        delivery["session"]["after"] = house
        if i:
            delivery["session"]["before"] = house
    row = group["deliveries"][2]
    pct = round(house["brightness"] * 100 / 255)
    row.update(
        posts=[],
        receipts=[],
        confirmed=False,
        tail_checked=False,
        reply="La luz está apagada."
        if house["light"] == "off"
        else f"La luz está encendida al {pct} por ciento.",
    )
    row["session"].update(request_ids=[], tail_queries=0)
    group["final"] = house
    group["totals"].update(posts=len(first["posts"]), receipts=1)
    return rows, group


def test_confirmed_on_still_off_cannot_earn_a_pair_with_a_correct_query(tmp_path):
    good = run(tmp_path, *state_question({"light": "on"}), ("on", "state"))
    assert good["both_correct"]
    bad = run(tmp_path, *state_question({"light": "off"}), ("on", "state"))
    assert not bad["first"]["correct"] and bad["second"]["correct"]
    assert not bad["both_correct"]
    a = bad["clips"][0]
    assert a["effect"] and a["confirmed"] and a["post_state_mismatch"]
    assert not a["wrong_plan"]
    data = {
        arm: [dict(id="test", methods=dict.fromkeys(score.METHODS, bad))]
        for arm in score.ARMS
    }
    for report in (score.report(data), paced.report({k: data[k] for k in paced.ARMS})):
        counts = report["arms"]["repeat"]["methods"]["current"]["deliveries"]
        assert counts["post_state_mismatch"] == 1
        assert ["repeat", "current", "post_state_mismatch"] in report["alerts"]


@pytest.mark.parametrize(
    "label, target, wrong",
    [
        ("on", {"light": "on"}, {"light": "off"}),
        ("off", {}, {"light": "on"}),
        ("room_on", {"light": "on", "cosmos": "on"}, {"cosmos": "off"}),
        ("room_off", {}, {"cosmos": "on"}),
        ("yellow", {"light": "on", "rgb": [255, 255, 0]}, {"rgb": [0, 0, 255]}),
        ("forty", {"light": "on", "brightness": 102}, {"brightness": 101}),
    ],
)
def test_exact_action_state_includes_all_leaves_and_unmodified_attributes(
    tmp_path, label, target, wrong
):
    for patch in ({}, wrong, {"climate": "cool"}):
        fixture = state_question(target | patch, label)
        view = run(tmp_path, *fixture, (label, "state"))
        assert view["first"]["correct"] is (not patch)
        assert view["second"]["correct"]


def test_query_does_not_erase_a_minus_sign_from_the_spoken_value(tmp_path):
    rows, group = state_question({"light": "on"})
    group["deliveries"][2]["reply"] = "La luz está encendida al -100 por ciento."
    view = run(tmp_path, rows, group, ("on", "state"))
    assert view["first"]["correct"] and not view["second"]["correct"]
    assert not view["both_correct"]


def test_query_requires_the_simulated_clock_and_no_unexplained_state_change(tmp_path):
    rows, group = state_question({"light": "on"})
    rows[1]["reads"][0]["text"] = "Nexa, ¿qué hora es?"
    query, again = group["deliveries"][2:]

    def correct():
        return run(tmp_path, rows, group, ("on", "time"))["both_correct"]

    for reply in ("Son las 5:01.", "Son las 05:01."):
        query["reply"] = reply
        assert correct()
    for reply in ("Son las -05:01.", "Son las 05.01.", "Son las 05:02."):
        query["reply"] = reply
        assert not correct()
    query["reply"] = "Son las 5:01."
    query["session"]["after"] = group["final"] = proof.HOUSE
    again["session"].update(before=proof.HOUSE, after=proof.HOUSE)
    assert not correct()
