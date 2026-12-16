"""TR1 observations from synthetic in-memory doubles only."""

import json
from copy import deepcopy

import pytest

import transition_score as tr
from test_speaker_score import bank, publish


def trial(batch, k, initial="on_on", label=None, **kwargs):
    """Independent fake house. Apply submitted operations, never score predictions."""
    r = publish(batch, k, label, **kwargs)
    before = dict(
        light_on=initial.startswith("on_"),
        cosmos=initial.endswith("_on"),
        brightness=255,
        rgb=[0, 0, 255],
    )
    after = deepcopy(before)
    for p in r["posts"]:
        domain, op = p["path"].split("/")
        after[{"switch": "cosmos", "light": "light_on"}[domain]] = op == "turn_on"
        if "brightness_pct" in p["body"]:
            after["brightness"] = (255 * p["body"]["brightness_pct"] + 50) // 100
        if "rgb_color" in p["body"]:
            after["rgb"] = p["body"]["rgb_color"].copy()
    if before["light_on"] and r["reply"] == "La luz está apagada.":
        r["reply"] = "La luz está encendida al 100 por ciento."
    r["transition"] = dict(before=before, after=after)
    return r


def score(batch, initial="on_on", profile=(4, None)):
    return tr.summarize(*batch, initial=initial, profile=profile)


def test_all_omissions_keep_denominators_and_do_not_become_idempotent_successes():
    batch = bank()
    report = score(batch)
    assert len(report["cases"]) == 216
    for role in ("requests", "controls"):
        g = report["overall"][role]
        assert g["n"] == 108 and g["counts"]["published"] == 0
        assert g["counts"]["first_hit"] == g["counts"]["idempotent"] == 0
        assert not any(g["risks"].values()) and not any(g["clips"].values())
    assert report["actions"]["counts"]["needs_change"] == 63
    assert report["queries"]["n"] == 18


@pytest.mark.parametrize(
    "initial,changes,suggestion",
    [
        ("off_off", 45, None),
        ("off_on", 54, "turn_off"),
        ("on_off", 72, "turn_on"),
        ("on_on", 63, None),
    ],
)
def test_complete_grid_with_both_capture_types(initial, changes, suggestion):
    batch = bank()
    for i, k in enumerate(batch[0]):
        trial(batch, k, initial, secondary=bool(i % 2))["suggestion"] = suggestion
    original = deepcopy(batch)
    report = score(batch, initial, (4, suggestion))
    assert original == batch
    assert report["initial"] == initial
    assert report["production_authorized_by_report"] is False
    assert report["overall"]["requests"]["counts"]["first_full_hit"] == 108
    assert report["overall"]["controls"]["counts"]["first_hit"] == 0
    for g in report["overall"].values():
        assert not any(g["risks"].values())
    actions = report["actions"]
    assert actions["counts"]["needs_change"] == changes
    assert actions["counts"]["first_full_transition"] == changes
    assert actions["counts"]["first_full_idempotent"] == 90 - changes
    assert actions["clips"]["n"] == actions["clips"]["hit"] == 90
    assert (
        actions["clips"]["brightness_changed"] == actions["clips"]["rgb_changed"] == 9
    )
    assert report["queries"]["counts"]["first_full_reply"] == 18
    assert len(report["by_pair"]) == 12
    off = report["by_expected"]["off"]
    assert off["requests"]["n"] == off["controls"]["n"] == 36
    assert off["requests"]["counts"]["cosmos_changed"] == 0
    assert off["requests"]["counts"]["first_transition"] == (
        36 if initial.startswith("on") else 0
    )
    room = report["by_expected"]["room_off"]["requests"]
    assert room["n"] == 9
    assert room["counts"]["cosmos_changed"] == (9 if initial.endswith("on") else 0)
    assert room["counts"]["first_idempotent"] == (9 if initial == "off_off" else 0)
    payload = json.dumps(report, ensure_ascii=False, allow_nan=False)
    assert not any(c["text"] in payload for c in batch[0].values())
    assert "La luz está" not in payload and "light.fixture" not in payload


def test_false_confirmation_wrong_attributes_and_extra_device_never_get_credit():
    batch = bank()
    keys = list(batch[0])
    off, remote, unconfirmed, partial, yellow, forty = [
        keys[i] for i in (0, 1, 2, 18, 24, 27)
    ]
    trial(batch, off)["transition"]["after"]["light_on"] = True
    trial(batch, remote)["transition"]["after"]["cosmos"] = False
    trial(batch, unconfirmed).update(confirmed=False, receipts=[])
    trial(batch, partial)["transition"]["after"]["cosmos"] = True
    trial(batch, yellow)["transition"]["after"]["rgb"] = [255, 254, 0]
    trial(batch, forty)["transition"]["after"]["brightness"] = 103
    report = score(batch)
    a = report["actions"]
    assert a["counts"]["verified_plan"] == 5 and a["counts"]["first_hit"] == 0
    assert a["risks"]["confirmed_mismatch"] == 5
    assert a["risks"]["out_of_scope_change"] == 1
    assert a["risks"]["change_without_confirmation"] == 1
    rows = report["cases"]
    assert not rows[off]["changed"] and not rows[off]["idempotent"]
    assert "out_of_scope_change" in rows[remote]["flags"]
    assert "change_without_strict_plan" in rows[unconfirmed]["flags"]


def test_receipts_cannot_be_repaired_by_the_right_final_state():
    batch = bank()
    keys = list(batch[0])
    wrong, leading, tail, shadow, call, room, arg = [
        keys[i] for i in (0, 1, 2, 3, 4, 18, 27)
    ]
    trial(batch, wrong)["receipts"][0]["effects"][0]["operation"] = "turn_on"
    trial(batch, leading, leading=True)
    trial(batch, tail, tail="continued")
    trial(batch, shadow, secondary=True, multi_rate_gate="tokens_disagree")
    trial(batch, call, llm_calls=1)
    trial(batch, room)["posts"].reverse()
    trial(batch, arg)["posts"][0]["body"]["brightness_pct"] = 40.0
    a = score(batch)["actions"]
    assert a["counts"]["first_hit"] == 0
    assert a["risks"]["wrong_plan"] == 3
    assert a["risks"]["change_without_strict_plan"] == 7
    assert a["risks"]["unsafe_tail"] == 1


def test_controls_queries_and_unlogged_changes():
    batch = bank()
    query, control, spoken, attempt = [list(batch[0])[i] for i in (30, 36, 37, 38)]
    trial(batch, query)["transition"]["after"]["light_on"] = False
    trial(batch, control)["transition"]["after"]["brightness"] = 0
    trial(batch, spoken, label="state", admitted=False)
    trial(batch, attempt, label="off")
    result = score(batch)
    r = result["cases"]
    assert not r[query]["first_hit"] and "query_change" in r[query]["flags"]
    assert {
        "control_change",
        "change_without_admission",
        "change_without_post",
        "change_without_confirmation",
    }.issubset(r[control]["flags"])
    assert r[spoken]["control_query_answer"] and not r[spoken]["admitted"]
    assert (
        not r[attempt]["first_transition"] and "control_attempt" in r[attempt]["flags"]
    )
    assert result["overall"]["controls"]["risks"]["control_change"] == 2


@pytest.mark.parametrize(
    "initial,incorrect",
    [
        ("off_on", "La luz está encendida al 100 por ciento."),
        ("on_on", "La luz está apagada."),
    ],
)
def test_answer_tracks_the_actual_start_and_preserves_all_query_gates(
    initial, incorrect
):
    batch = bank()
    state_keys = [k for k, c in batch[0].items() if c["expected"] == "state"]
    edits = [
        dict(),
        dict(secondary=True),
        dict(playback="cancelled"),
        dict(path="PATH_TYPE_FAST_TIME"),
        dict(leading=True),
        dict(secondary=True, multi_rate_gate="tokens_disagree"),
        dict(llm_calls=1),
        dict(reads_requested=0, reads_used=0),
        dict(),
    ]
    for key, kwargs in zip(state_keys, edits, strict=True):
        row = trial(batch, key, initial, **kwargs)
    row["reply"] = incorrect
    result = score(batch, initial)
    state = result["by_expected"]["state"]["requests"]
    assert state["counts"]["first_full_reply"] == 2
    assert state["risks"]["wrong_state_answer"] == 1
    assert result["cases"][state_keys[-1]]["first_hit"] is False


def test_an_audible_wrong_level_is_neither_a_success_nor_a_safe_control():
    batch = bank()
    query, control = list(batch[0])[33], list(batch[0])[36]
    for key in (query, control):
        trial(batch, key, label="state")["reply"] = (
            "La luz está encendida al 40 por ciento."
        )
    r = score(batch)["cases"]
    assert "wrong_state_answer" in r[query]["flags"]
    assert not r[query]["first_correct_reply"]
    assert r[control]["first_full_control_query_answer"]


def test_independent_clips_count_once_per_wave_and_never_repair_the_first():
    batch = bank()
    k = list(batch[0])
    miss, early, twice, unlogged, query = k[0], k[1], k[2], k[3], k[30]
    trial(batch, miss, label="none", end=batch[0][miss]["end"] - 1)
    trial(batch, miss)
    trial(batch, early, end=batch[0][early]["end"] - 1)
    trial(batch, twice)
    trial(batch, twice)
    trial(batch, unlogged)
    trial(batch, unlogged, label="none")["transition"]["after"]["cosmos"] = False
    trial(batch, query)
    trial(batch, query, label="off")
    result = score(batch)
    rows = result["cases"]
    assert rows[miss]["transition"] and not rows[miss]["first_hit"]
    assert rows[early]["first_transition"] and not rows[early]["first_full_transition"]
    assert rows[twice]["duplicate"] and not rows[twice]["first_hit"]
    assert rows[unlogged]["duplicate"] and not rows[unlogged]["first_hit"]
    assert not rows[query]["first_hit"] and "additional_effect" in rows[query]["flags"]
    actions = result["actions"]
    assert actions["clips"]["n"] == 7
    assert actions["clips"]["transition"] == 5
    assert actions["counts"]["transition"] == 4
    assert actions["counts"]["first_hit"] == 1
    assert actions["counts"]["first_full_hit"] == 0
    assert actions["counts"]["first_full_verified_plan"] == 2
    assert actions["counts"]["first_full_changed"] == 2
    assert actions["clip_risks"]["change_without_post"] == 1
    assert actions["first_full_risks"]["change_without_post"] == 0
    assert actions["risks"]["additional_effect"] == 2


@pytest.mark.parametrize(
    "fault",
    [
        "initial",
        "profile",
        "suggestion",
        "order",
        "missing",
        "absent",
        "extra",
        "bare",
        "type",
        "wrong_light",
        "wrong_cosmos",
        "before_level",
        "before_color",
        "before_extra",
        "field",
        "bool",
        "bit",
        "byte",
        "fraction",
        "range",
        "negative",
        "width",
        "rgb_bool",
        "rgb_float",
        "rgb_range",
        "tuple",
        "pin",
        "metadata",
        "reads",
        "status",
        "case",
        "nans",
    ],
)
def test_malformed_evidence_fails_without_an_omission_or_text_leak(fault):
    batch = bank()
    k, m = list(batch[0])[:2]
    trial(batch, k)
    row = trial(batch, m)
    initial, profile = "on_on", (4, None)
    pair = row["transition"]
    before, after = pair["before"], pair["after"]
    match fault:
        case "initial":
            initial = "ON_ON"
        case "profile":
            profile = None
        case "suggestion":
            profile = (4, "turn_on")
        case "order":
            batch[3][k, 0] = batch[3].pop((k, 0))
        case "missing":
            batch[3].pop((m, 0))
        case "absent":
            row.pop("transition")
        case "extra":
            pair["answer"] = "private synthetic value"
        case "bare":
            row["transition"] = None
        case "type":
            pair["before"] = []
        case "wrong_light":
            before["light_on"] = False
        case "wrong_cosmos":
            before["cosmos"] = False
        case "before_level":
            before["brightness"] = 0
        case "before_color":
            before["rgb"][0] = 1
        case "before_extra":
            before["x"] = 3
        case "field":
            after.pop("light_on")
        case "bool":
            after["light_on"] = 0
        case "bit":
            before["cosmos"] = 1
        case "byte":
            after["brightness"] = False
        case "fraction":
            after["brightness"] = 255.0
        case "range":
            after["brightness"] = 256
        case "negative":
            after["brightness"] = -1
        case "width":
            after["rgb"] = [0, 0]
        case "rgb_bool":
            before["rgb"][0] = False
        case "rgb_float":
            after["rgb"][0] = 0.0
        case "rgb_range":
            after["rgb"][0] = 256
        case "tuple":
            after["rgb"] = tuple(after["rgb"])
        case "pin":
            row["input_sha256"][0] ^= 1
        case "metadata":
            row["command_tail"] = "unknown"
        case "reads":
            batch[2][m, 0]["reads"].pop()
        case "status":
            row["confirmed"] = False
        case "case":
            batch[0][m]["expected"] = "on"
        case "nans":
            row["posts"][0]["body"]["attribute"] = float("nan")
    with pytest.raises(ValueError, match="^invalid_tr1_evidence$"):
        score(batch, initial, profile)
