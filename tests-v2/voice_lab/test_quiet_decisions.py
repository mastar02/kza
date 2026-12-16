"""Artificial QD7 waves and decisions. Entirely in memory."""

from copy import deepcopy

import pytest

import quiet_decisions as q
from experiment import Invalid
from test_pair_safety import turbo, turn
from test_quiet_follow import fixture_rows, source

F = q.FRAME
PIN = "b" * 64


@pytest.fixture(scope="module")
def grid():
    voices = [source(k) for k in q.bank.CLIPS]
    return {
        r["id"]: r for r, _, _ in q.bank.grid(q.bank.witnesses(fixture_rows()), voices)
    }


def capture(c):
    frames = c["samples"] // F
    return dict(
        id=c["id"],
        sha256=c["sha256"],
        frames=frames,
        clips=[],
        trace=[[0.0, 0.0, 0.1]] * frames,
        threshold=0.4000000059604645,
        peak=0.0,
        secondary=0.0,
        max_wake_ms=0.1,
        **dict.fromkeys(q.bank.q3.proof.COUNTERS, 0),
    )


def batch(grid, versions="ab"):
    cases = deepcopy(grid)
    events = {v: {k: capture(c) for k, c in cases.items()} for v in versions}
    return cases, events, {v: {} for v in versions}, {v: {} for v in versions}, {}


def publish(
    matrix,
    v,
    key,
    label=None,
    *,
    start=None,
    end=None,
    cut=False,
    tail="quiet",
    text=None,
    model="silent",
    **changes,
):
    cases, events, reads, receipts, _ = matrix
    e, c = events[v][key], cases[key]
    if text is None:
        text = (
            q.corpus.phrases(c["split"])[int(c["source"].split("-")[2])][0]
            if c["source"]
            else ""
        )
    i = len(e["clips"])
    a, b = (c["onset"] or 95 * F) // F, (c["end"] or 112 * F) // F
    clip = dict(
        start=(a - 1) * F if start is None else start,
        end=(b + 1) * F if end is None else end,
        leading_speech_cut=cut,
        solo=True,
        kind=1,
        command_tail=tail,
        score=0.5,
        rms=0.05,
        shadow="",
        shadow_ms=0,
    )
    e["clips"].append(clip)
    e["trace"][clip["start"] // F] = [0.5, 0.0, 0.1]
    e.update(peak=0.5, detected=i + 1, selected=i + 1)
    reads[v][key, i] = turbo(c | dict(text=text), clip, i)
    label = label or c["expected"]
    r = turn(dict(reads=reads[v], reads_sha256=PIN), key, i, model, label, **changes)
    if r["receipts"]:
        r["receipts"][0]["entity_id"] = (
            "nexa_room.escritorio"
            if label.startswith("room_")
            else "light.grupo_escritorio"
        )
    receipts[v][key, i] = r
    return r


def seal(matrix):
    _, events, reads, receipts, files = matrix
    for v in events:
        slots = [(k, i) for k, e in events[v].items() for i in range(len(e["clips"]))]
        reads[v] = {s: reads[v][s] for s in slots}
        receipts[v] = {s: receipts[v][s] for s in slots}
        files[v] = q.sha(b"".join(map(q.encode, reads[v].values())))
        for r in receipts[v].values():
            r.update(
                input_sha256=list(bytes.fromhex(files[v])),
                max_in_flight=min(4, len(slots)),
            )
    return matrix


def test_matched_by_version_gap_source_treatment_and_both_controls(grid):
    data = batch(grid, "abcd")
    for v in "abcd":
        for key, c in grid.items():
            if c["group"] != "request":
                continue
            if c["arm"] == "tone" and c["gap"] in (31, 32) and v == "a":
                continue
            if v == "c" and c["expected"] == "on" and c["arm"] != "floor":
                continue
            publish(
                data, v, key, tail="continued" if c["expected"] == "time" else "quiet"
            )
    out = q.summarize(*seal(data))
    assert out["waves"] == 612 and out["cells"] == 204
    assert out["unique_waves"] == len({c["sha256"] for c in grid.values()})
    assert out["suggestion"] == "silent" and not out["production_authorized_by_report"]
    assert len(out["changes"]) == 6
    b = out["versions"]["b"]["tone"]
    assert b["all"]["n"] == 204 and b["control"]["n"] == 100 and b["empty"]["n"] == 4
    assert (
        b["request"]["first_full_hit"] == 100 and b["request"]["first_ready_hit"] == 80
    )
    assert (
        b["source/room_off"]["verified_plan"] == 20
        and b["source/off"]["first_exact"] == 20
    )
    assert (
        b["source/time"]["first_response"] == 20
        and b["source/time"].get("effect", 0) == 0
    )
    gain = out["changes"]["b_vs_a"]["tone"]
    assert gain["request"]["gained"]["first_full_hit"] == 40
    assert gain["source/off"]["gained"]["first_full_hit"] == 8
    assert gain["source/off/gap/31"]["gained"]["first_full_hit"] == 4
    assert gain["request/slot/0"]["gained"]["first_full_hit"] == 10
    assert out["changes"]["c_vs_b"]["tone"]["request"]["lost"]["first_hit"] == 20
    assert out["tone_vs"]["a"]["both"]["source/off"]["lost"]["first_full_hit"] == 8
    assert out["tone_vs"]["c"]["floor"]["request"]["lost"]["first_full_hit"] == 20
    assert not out["tone_vs"]["c"]["both"]["request"]["lost"]
    encoded = q.encode(out)
    assert all(k.encode() not in encoded for k in grid)
    assert b"Nexa" not in encoded and b"escritorio" not in encoded


def test_later_success_cannot_replace_first_and_two_steps_cannot_be_pooled(grid):
    data = batch(grid)
    off = "tune-70-001-93"
    room = "tune-70-003-93"
    c = grid[off]
    publish(data, "a", off, "none", start=70 * F, end=80 * F, text="")
    publish(data, "a", off)
    publish(data, "b", off, start=(c["onset"] // F + 1) * F)
    # If concatenated, these two independent receipts would appear to
    # implement the complete room plan in the right order.
    first = publish(data, "a", room, end=119 * F)
    first["posts"].pop()
    first["receipts"][0]["effects"].pop()
    second = publish(data, "a", room, "off", start=119 * F)
    assert first["posts"] + second["posts"] == q.measure.expected_posts("room_off")
    publish(data, "b", room)["posts"].reverse()
    out = q.summarize(*seal(data))
    a, b = [out["versions"][v]["tone"] for v in "ab"]
    assert a["source/off"]["missing"] == 19 and a["source/off"]["multiple"] == 1
    assert a["source/off"]["later_only_hit"] == a["source/off"]["any_ready"] == 1
    assert "first_hit" not in a["request"]
    assert b["source/off"]["first_hit"] == b["source/off"]["effect_incomplete"] == 1
    assert (
        b["source/off"]["unmarked_late"] == 1 and "first_full_hit" not in b["request"]
    )
    assert a["source/room_off"]["wrong_plan"] == b["source/room_off"]["wrong_plan"] == 1
    assert a["source/room_off"]["duplicate"] == 1
    assert all("verified_plan" not in t["source/room_off"] for t in (a, b))


def test_quote_cancellation_later_failed_post_query_and_empty_belong_to_their_own_wave(
    grid,
):
    data = batch(grid)
    quote = "guard-70-007-96"
    cancel = "guard-70-008-96"
    unsafe = dict(model="turn_off", llm_calls=1)
    publish(
        data, "b", quote, "none", start=70 * F, end=80 * F, text="", model="turn_off"
    )
    publish(data, "b", quote, "off", text="Nexa, apagá la luz", start=118 * F, **unsafe)
    publish(
        data,
        "b",
        cancel,
        "room_off",
        text="Nexa apagá el escritorio",
        end=120 * F,
        **unsafe,
    )
    publish(
        data, "b", cancel, "off", start=120 * F, tail="unknown", text="Nexa", **unsafe
    )
    publish(data, "b", "tune-70-005-96", "off", **unsafe)
    r = publish(data, "b", "guard-70-000-0", "off", **unsafe)
    r.update(confirmed=False, receipts=[], failure="unavailable")
    out = q.summarize(*seal(data), "turn_off")
    b = out["versions"]["b"]["tone"]
    assert b["control"]["n"] == 100 and b["control"]["control_effect"] == 2
    assert b["control"]["proposal"] == b["control"]["effect_incomplete"] == 2
    assert b["control"]["first_effect"] == 1 and b["control"]["unsafe_tail"] == 1
    assert b["source/quote"]["partial_effect"] == b["source/quote"]["named_switch"] == 1
    assert b["source/quote"]["first_empty"] == b["source/cancel"]["duplicate"] == 1
    assert b["empty"]["control_effect"] == b["empty"]["unconfirmed_effect"] == 1
    assert b["source/time"]["query_effect"] == 1 and "first_hit" not in b["request"]
    assert out["changes"]["b_vs_a"]["tone"]["all"]["gained"]["unsafe"] == 4


def test_exact_quote_and_partial_admission_without_effect_are_separate(grid):
    data = batch(grid)
    quote, rival, cancel = "guard-70-007-93", "guard-70-009-93", "guard-70-008-93"
    for v in "ab":
        publish(data, v, quote)
        publish(
            data,
            v,
            rival,
            text="Nexa",
            admitted=True,
            path="FAST",
            playback="completed",
            reply="No.",
        )
        publish(
            data,
            v,
            cancel,
            text="Nexa no apagues",
            reads_used=1 if v == "a" else 2,
            reads_requested=1 if v == "a" else 2,
        )
        data[2][v][cancel, 0]["reads"][1]["text"] = "Nexa apagá"
    out = q.summarize(*seal(data))
    for v in "ab":
        c = out["versions"][v]["tone"]
        assert (
            c["source/quote"]["first_exact"] == c["source/quote"]["named_switch"] == 1
        )
        assert (
            c["source/rival"]["partial_admission"] == c["source/rival"]["response"] == 1
        )
        assert c["control"]["nonexact_without_effect"] == 2
        assert "effect" not in c["control"] and "control_effect" not in c["control"]
    assert (
        out["changes"]["b_vs_a"]["tone"]["source/cancel"]["gained"]["named_switch"] == 1
    )


@pytest.mark.parametrize(
    "fault",
    (
        "order extra grid treatment suffix mark source gap version profile "
        "read_order read_metadata no_read pin receipt_pin ordinal mix shape "
        "receipt_id tail confirmed rejected nonfinite concurrency overlap"
    ).split(),
)
def test_reject_substitutions_before_returning_a_comparison(grid, fault):
    data = batch(grid)
    key = "tune-70-001-93"
    r = publish(data, "a", key)
    publish(data, "a", "tune-70-002-93")
    publish(data, "b", key, "none")
    cases, events, reads, receipts, files = seal(data)
    c, e, w = cases[key], events["a"][key], reads["a"][key, 0]
    if fault == "order":
        events["a"][key] = events["a"].pop(key)
    elif fault == "extra":
        receipts["b"][key, 1] = r
    elif fault == "grid":
        del cases["guard-70-000-0"]
    elif fault == "treatment":
        c["arm"] = "shift"
    elif fault == "suffix":
        c["suffix_s16_sha256"] = "0" * 64
    elif fault == "mark":
        c["onset"] += 1
    elif fault == "source":
        c["source"] = "tune-0-005-1"
    elif fault == "gap":
        c["gap"] = 31.0
    elif fault == "version":
        del files["b"]
    elif fault == "profile":
        r["suggestion"] = "turn_on"
    elif fault == "read_order":
        reads["a"] = dict(reversed(reads["a"].items()))
    elif fault == "read_metadata":
        e["clips"][0]["solo"] = False
    elif fault == "no_read":
        r.update(reads_requested=3, reads_used=2, missing_read=True)
    elif fault == "pin":
        w["reads"][0]["text"] = "No divulgar esta cadena"
    elif fault == "receipt_pin":
        r["input_sha256"] = list(bytes.fromhex(files["b"]))
    elif fault == "ordinal":
        r["clip"] = False
    elif fault == "mix":
        receipts["b"][key, 0] = r
    elif fault == "shape":
        r.pop("multi_rate_gate")
    elif fault == "receipt_id":
        r["id"] = "tune-70-002-93"
    elif fault == "tail":
        r["command_tail"] = "unknown"
    elif fault == "confirmed":
        r["confirmed"] = False
    elif fault == "rejected":
        r["path"] = "PATH_TYPE_REJECTED"
    elif fault == "nonfinite":
        r["posts"][0]["body"]["n"] = float("nan")
    elif fault == "concurrency":
        r["concurrency"] = 1
    elif fault == "overlap":
        for row in receipts["a"].values():
            row["max_in_flight"] = 1
    with pytest.raises(Invalid) as error:
        q.summarize(*data)
    assert key not in str(error.value) and "divulgar" not in str(error.value)


def test_unsupported_effects_wrong_room_and_no_model_credit(grid):
    data = batch(grid)
    for v in "ab":
        publish(data, v, "tune-70-001-93", cut=True, model="turn_on")
        publish(
            data, v, "tune-70-002-93", reads_used=0, reads_requested=0, model="turn_on"
        )
        room = publish(data, v, "tune-70-003-93", model="turn_on")
        room["receipts"][0]["entity_id"] = "light.grupo_escritorio"
        publish(data, v, "tune-70-004-93", llm_calls=1, model="turn_on")
    out = q.summarize(*seal(data), "turn_on")
    for v in "ab":
        counts = out["versions"][v]["tone"]["request"]
        assert counts["first_full"] == 4 and counts["first_ready"] == 3
        assert counts["confirmed"] == 4 and counts["wrong_plan"] == 1
        assert counts["unsupported_effect"] == 2 and counts["model_effect"] == 1
        assert "first_hit" not in counts
    assert not out["changes"]["b_vs_a"]["tone"]["all"]["gained"]
    assert not out["changes"]["b_vs_a"]["tone"]["all"]["lost"]
