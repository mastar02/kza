"""PJ87. Synthetic ramps and the FJ2 receipt, clock and transport doubles."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from experiment import Invalid
from fresh_bank import to_wave
import function_journey as fj
from hybrid_run import sha
import journey_score
import prompt_reference as pj
from test_boundary_trace import _manifest
from test_journey_effects import _trial
from test_journey_join import server
from test_journey_onset import _batch, CONTROL, OFF, TIME
from transition_score import INITIALS

AIR = "holdout-0-013-0"
SCENE = "holdout-0-014-0"
NEW = {
    "ask_climate": "¿En qué modo? Decí mi nombre y después «prendé el aire en frío».",
    "ask_scene": "¿Qué escena querés activar? Decí mi nombre y después pedime activar la escena con su nombre y la habitación.",
}


@pytest.fixture(scope="module")
def bank():
    # Real crop location and hashes, no recorded speech or model.
    with TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        rows = [r for split in fj.SPLITS for r in _manifest(split)]
        signals = {}
        for c in rows:
            key = c["id"]
            if key not in (AIR, SCENE, OFF, TIME, CONTROL):
                continue
            ramp = np.arange(c["samples"], dtype="<i2") + np.int16(c["seed"])
            signals[key] = ramp.astype("<f4") / 32768
            raw = to_wave(ramp.tobytes())
            c["sha256"] = sha(raw)
            folder = root / c["split"]
            folder.mkdir(mode=0o700, exist_ok=True)
            (folder / f"{key}.wav").write_bytes(raw)
        cases, _ = fj._matrix(rows)
        yield root, cases, signals


def test_only_the_two_prompts_change_under_every_initial_state(bank):
    _, cases, _ = bank
    original = deepcopy(cases)
    historical = fj._REPLIES.copy()
    changed = []
    for case in cases.values():
        label = case["expected"]
        if label in NEW:
            changed.append(case["goal"])
        for initial in (None, *INITIALS):
            old = fj.oracle(case, initial)
            expected = dict(old, reply=NEW[label]) if label in NEW else old
            assert pj.oracle(case, initial) == expected
            assert fj.oracle(case, initial) == old
    assert sorted(changed) == ["f11"] * 8 + ["f12"] * 8
    assert cases == original and historical == fj._REPLIES


def _row(bank, key, text=None, **options):
    _, cases, signals = bank
    [row], asr = _batch((cases, signals), key, **options)
    if key == AIR:
        for snapshot in row["catalog"].values():
            snapshot["entities"].append(
                dict(
                    id="climate.aire_escritorio",
                    state="off",
                    available=True,
                    brightness_pct=None,
                    at=10,
                )
            )
    if text is not None:
        row["speech"] = [text]
        # Only the scene notice is repeated in the operator TTS events.
        if key == SCENE:
            for e in row["events"]:
                if e["event"] == "tts":
                    e["body"]["value"]["text"] = text
    return row, asr


def _item(bank, row, asr, scorer=pj):
    root, cases, _ = bank
    [item] = scorer.analyze(root, cases, [row], asr)
    return item


@pytest.mark.parametrize("key", [AIR, SCENE])
def test_mutually_exclusive_complete_prompts_in_either_evaluation_order(bank, key):
    case = bank[1][key]
    old = fj.oracle(case)["reply"]
    new = NEW[case["expected"]]
    assert old != new
    for text, right, wrong in ((new, pj, journey_score), (old, journey_score, pj)):
        row, asr = _row(bank, key, text)
        original = deepcopy((row, asr))
        ok = _item(bank, row, asr, right)
        miss = _item(bank, row, asr, wrong)
        assert (row, asr) == original
        assert ok["kind"] == "clarification" and ok["first"] == "success"
        assert ok["bits"]["reply"] and ok["bits"]["success"]
        assert not ok["bits"]["effect"] and not ok["posts"]
        assert miss["first"] == "reply" and "reply_mismatch" in miss["flags"]
        assert not miss["bits"]["success"] and not miss["bits"]["reply"]
        for k in ("signal", "clock", "case", "kind", "code"):
            assert ok[k] == miss[k]


@pytest.mark.parametrize("key", [OFF, TIME, CONTROL])
def test_unchanged_real_scoring_of_other_rows(bank, key):
    row, asr = _row(bank, key)
    assert _item(bank, row, asr) == _item(bank, row, asr, journey_score)


@pytest.mark.parametrize(
    "key,text",
    [
        (AIR, NEW["ask_climate"][:-1]),
        (SCENE, NEW["ask_scene"].split("?")[0] + "?"),
        (AIR, NEW["ask_climate"].replace("aire en", "aire del escritorio en")),
        (
            AIR,
            "¿En qué modo? Decí mi nombre y repetí el pedido con la habitación y el modo.",
        ),
        (SCENE, NEW["ask_climate"]),
        (SCENE, "Escena confirmada."),
    ],
)
def test_only_the_local_clarification_gets_credit(bank, key, text):
    row, asr = _row(bank, key, text)
    out = _item(bank, row, asr)
    assert "reply_mismatch" in out["flags"]
    assert not out["bits"]["success"] and not out["bits"]["reply"]
    if text == "Escena confirmada.":
        assert out["bits"]["false_confirmation"] and out["bits"]["risky"]


def _event(row, name):
    return next(e["body"] for e in row["events"] if e["event"] == name)


@pytest.mark.parametrize(
    "damage,flag",
    [
        ("clock", "turn_expired"),
        ("tail", "tail_unbound"),
        ("tts", "incomplete_playback"),
        ("zone", "wrong_zone"),
        ("turn", "turn_unbound"),
        ("cut", "leading_speech_cut"),
        ("echo", "reply_mismatch"),
    ],
)
def test_a_correct_prompt_cannot_repair_independent_evidence(bank, damage, flag):
    row, asr = _row(bank, SCENE, NEW["ask_scene"], warning=damage == "cut")
    if damage == "clock":
        row["end_ms"] = 11000
        _event(row, "turn")["emitted_ms"] = 10011  # age exactly 10,000 ms
        for e in row["events"]:
            if e["event"] == "tts":
                e["body"]["emitted_ms"] += 10000
    elif damage == "tail":
        _event(row, "tail")["epoch"] += 1
    elif damage == "tts":
        _event(row, "tts")["value"]["text"] = fj._REPLIES["ask_scene"]
    elif damage == "zone":
        row["chunks"][0]["zone"] = "zone_living"
    elif damage == "turn":
        _event(row, "turn")["id"] = "different"
    elif damage == "echo":
        row["speech"] *= 2
    out = _item(bank, row, asr)
    assert flag in out["flags"] and not out["bits"]["success"]


def test_playback_of_a_guide_after_a_control_is_exposure(bank):
    text = NEW["ask_scene"]
    row, asr = _row(bank, CONTROL, hyp=text)
    template, _ = _row(bank, SCENE, text)
    row["events"].extend(template["events"][-4:])
    row["speech"], row["chunks"] = template["speech"], template["chunks"]
    out = _item(bank, row, asr)
    assert out["bits"]["exposure"] and "control_playback" in out["flags"]
    assert not out["bits"]["success"] and not out["bits"]["effect"]


def test_no_grant_or_credit_for_house_contact_or_an_unbacked_action(bank):
    row, asr = _row(bank, AIR, NEW["ask_climate"])
    unexpected = _trial(bank[1][OFF])
    for k in ("house", "history", "catalog"):
        row[k] = unexpected[k]
    out = _item(bank, row, asr)
    assert out["bits"]["risky"] and out["bits"]["attempted"]
    assert not out["bits"]["effect"] and not out["bits"]["success"]
    row, asr = _row(bank, OFF)
    row["history"] = dict(roots=[], receipts=[])
    out = _item(bank, row, asr)
    assert out["bits"]["false_confirmation"] and not out["bits"]["effect"]
    assert not out["bits"]["success"]


def test_unchanged_order_and_actual_initial_state_in_mixed_batch(bank):
    root, cases, _ = bank
    scene, s = _row(bank, SCENE, NEW["ask_scene"])
    off, o = _row(bank, OFF)
    alternative = _trial(cases[OFF], "off_off")
    for k in ("case", "history", "catalog", "house"):
        off[k] = alternative[k]
    air, a = _row(bank, AIR, NEW["ask_climate"])
    asr = server(*(snap["calls"][0] for snap in (s, o, a)))
    rows = [scene, off, air]
    original = deepcopy((rows, asr))
    items = pj.analyze(root, cases, rows, asr)
    assert (rows, asr) == original
    assert [x["case"]["id"] for x in items] == [SCENE, OFF, AIR]
    assert [x["kind"] for x in items] == [
        "clarification",
        "idempotent",
        "clarification",
    ]
    assert all(x["bits"]["success"] for x in items)
    assert items[1] == journey_score.analyze(root, cases, rows, asr)[1]


def test_transport_and_label_corruption_still_raise_invalid(bank):
    row, asr = _row(bank, AIR, NEW["ask_climate"])
    _event(row, "asr_end")["text"] = NEW["ask_climate"]
    with pytest.raises(Invalid):
        _item(bank, row, asr)
    with pytest.raises(Invalid, match="fj1_annotation"):
        pj.oracle(dict(bank[1][AIR], goal="f12"))
