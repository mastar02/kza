"""LQ1-B. Synthetic evidence only, without waveforms or model execution."""

import hashlib
import json
from copy import deepcopy

import pytest

import endpoint_reserve as ea
import modal_reserve as lq
import modal_score as score
import speaker_score as ks2
import transition_score as tr
from test_speaker_score import bank as ks1_bank
from test_transition_score import trial


def bank():
    manifest, capture = {}, {}
    pairs = lq.recipe()["pairs"]
    for case in lq.grid():
        k = case["id"]
        digest = hashlib.sha256(k.encode()).hexdigest()
        start = ea._onset(case["voice_index"], case["pair"])
        first, second = (6000 + 80 * len(p) for p in lq.parts(case["item"], pairs))
        a = start + first
        b = a + case["pause_ms"] * 16
        end = b + second
        frames = (end + 2192 + 1279) // 1280 + 66
        manifest[k] = case | dict(
            onset=start,
            first_end=a,
            second_start=b,
            end=end,
            samples=1280 * frames,
            clipped=0,
            sha256=digest,
        )
        capture[k] = dict(
            id=k,
            sha256=digest,
            frames=frames,
            detected=0,
            selected=0,
            dropped=0,
            guard=0,
            incomplete=0,
            no_speech=0,
            clips=[],
            trace=[[0.0, 0.0, 0.1]] * frames,
            peak=0.0,
            secondary=0.0,
            max_wake_ms=0.1,
            threshold=0.4000000059604645,
        )
    return manifest, capture, {}, {}


def evaluate(batch, initial="on_on", profile=(4, None)):
    return score.summarize(*batch, initial=initial, profile=profile)


@pytest.mark.parametrize(
    "initial,changes,suggestion",
    [
        ("off_off", 72, None),
        ("off_on", 96, "turn_off"),
        ("on_off", 96, "turn_on"),
        ("on_on", 72, None),
    ],
)
def test_full_grid_retains_plans_and_distinguishes_transition_from_idempotence(
    initial, changes, suggestion
):
    batch = bank()
    for i, k in enumerate(batch[0]):
        trial(batch, k, initial, secondary=bool(i % 2))["suggestion"] = suggestion
    original = deepcopy(batch)
    report = evaluate(batch, initial, (4, suggestion))
    assert original == batch
    assert report["schema"] == "lq1-score-v1"
    assert report["production_authorized_by_report"] is False
    assert report["mock"] == dict(concurrency=4, suggestion=suggestion)
    assert report["initial"] == initial
    assert list(report["cases"]) == list(batch[0])
    assert len(report["cases"]) == 288
    assert report["queries"]["n"] == 0
    assert len(report["by_pair"]) == 12
    for role in ("requests", "controls"):
        group = report["overall"][role]
        assert group["n"] == 144 and not any(group["risks"].values())
        assert all(g[role]["n"] == 12 for g in report["by_pair"].values())
        assert {k: g[role]["n"] for k, g in report["by_expected"].items()} == {
            "off": 48,
            "on": 48,
            "room_off": 24,
            "room_on": 24,
        }
    actions = report["actions"]["counts"]
    assert actions["first_full_hit"] == 144
    assert actions["first_full_transition"] == changes
    assert actions["first_full_idempotent"] == 144 - changes
    assert report["overall"]["controls"]["counts"]["first_hit"] == 0
    raw = json.dumps(report, ensure_ascii=False, allow_nan=False)
    assert not any(c["text"] in raw for c in batch[0].values())


def test_omissions_do_not_count_and_grids_cannot_cross():
    batch = bank()
    report = evaluate(batch)
    for g in report["overall"].values():
        assert g["n"] == 144
        assert g["counts"]["published"] == g["counts"]["first_full_hit"] == 0
    with pytest.raises(ValueError, match="^invalid_lq1_evidence$"):
        evaluate(ks1_bank())
    with pytest.raises(ValueError, match="^invalid_ks2_evidence$"):
        ks2.summarize(*batch, profile=(4, None))
    with pytest.raises(ValueError, match="^invalid_tr1_evidence$"):
        tr.summarize(*batch, initial="on_on", profile=(4, None))


def test_effect_despite_control_and_mismatched_confirmation_remain_risks():
    batch = bank()
    first, command, control = [list(batch[0])[i] for i in (0, 1, 36)]
    trial(batch, first)["transition"]["after"]["light_on"] = True
    trial(batch, command, end=batch[0][command]["end"] - 1)
    trial(batch, control, label="off")
    cases = evaluate(batch)["cases"]
    assert (
        not cases[first]["first_hit"] and "confirmed_mismatch" in cases[first]["flags"]
    )
    assert cases[command]["first_hit"] and not cases[command]["first_full_hit"]
    assert (
        "control_change" in cases[control]["flags"] and not cases[control]["first_hit"]
    )


def test_right_state_cannot_override_secondary_gate_or_unsafe_tail():
    batch = bank()
    secondary, tail = list(batch[0])[:2]
    trial(batch, secondary, secondary=True, multi_rate_gate="tokens_disagree")
    trial(batch, tail, tail="continued")
    report = evaluate(batch)
    actions = report["actions"]
    assert actions["counts"]["changed"] == 2
    assert actions["counts"]["first_full_hit"] == 0
    assert actions["risks"]["admission_without_gate"] == 1
    assert actions["risks"]["unsafe_tail"] == 1
    assert actions["risks"]["change_without_strict_plan"] == 2


def test_internally_consistent_relabelling_cannot_make_a_control_actionable():
    batch = bank()
    control = list(batch[0])[36]
    batch[0][control].update(
        category="request", expected="off", request=True, action=True
    )
    trial(batch, control)
    with pytest.raises(ValueError, match="^invalid_lq1_evidence$"):
        evaluate(batch)


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", "blind-90-000-1"),
        ("recipe_sha256", "0" * 64),
        ("voice_sha256", "1" * 64),
        ("speaker", True),
        ("request", 1),
        ("voice_index", 0.0),
        ("expected", "on"),
        ("extra", None),
        ("seed", 0),
        ("pause_ms", 600),
        ("onset", 0),
        ("first_end", False),
        ("second_start", 0),
        ("end", 1),
        ("samples", 1280),
        ("clipped", False),
        ("sha256", "A" * 64),
    ],
)
def test_grid_is_closed_and_typed(field, value):
    batch = bank()
    key = next(iter(batch[0]))
    batch[0][key][field] = value
    if field == "sha256":
        batch[1][key][field] = value
    with pytest.raises(ValueError, match="^invalid_lq1_evidence$"):
        evaluate(batch)


@pytest.mark.parametrize("mutation", ["duration", "reuse", "drop", "capture_pin"])
def test_aligned_inputs_must_still_match_each_other(mutation):
    batch = bank()
    manifest, events = batch[:2]
    a, b = list(manifest)[:2]
    if mutation == "duration":
        # Preserve pause, onset, end and sample count, but drift a cached piece.
        manifest[b]["first_end"] += 1
        manifest[b]["second_start"] += 1
    if mutation == "reuse":
        events[b]["sha256"] = manifest[b]["sha256"] = manifest[a]["sha256"]
    if mutation == "drop":
        del manifest[a], events[a]
    if mutation == "capture_pin":
        events[b]["sha256"] = events[a]["sha256"]
    with pytest.raises(ValueError, match="^invalid_lq1_evidence$"):
        evaluate(batch)


@pytest.mark.parametrize("index", range(4))
def test_even_complete_tables_must_keep_native_order(index):
    batch = bank()
    for k in list(batch[0])[:2]:
        trial(batch, k)
    table = batch[index]
    key = next(iter(table))
    table[key] = table.pop(key)
    with pytest.raises(ValueError, match="^invalid_lq1_evidence$"):
        evaluate(batch)


@pytest.mark.parametrize(
    "mutation",
    ["missing", "pin", "state", "rgb", "mixed", "proposal", "profile", "concurrency"],
)
def test_receipts_observations_and_load_are_still_bound(mutation):
    batch = bank()
    a, b = list(batch[0])[:2]
    trial(batch, a)
    r = trial(batch, b)
    if mutation == "missing":
        del batch[3][b, 0]
    if mutation == "pin":
        r["input_sha256"][0] ^= 1
    if mutation == "state":
        del r["transition"]
    if mutation == "rgb":
        r["transition"]["after"]["rgb"][2] = True
    if mutation == "mixed":
        r["transition"]["before"]["cosmos"] = False
    if mutation == "proposal":
        r["suggestion"] = "turn_on"
    if mutation == "concurrency":
        r["concurrency"] = 1
    with pytest.raises(ValueError, match="^invalid_lq1_evidence$"):
        evaluate(batch, profile=None if mutation == "profile" else (4, None))
