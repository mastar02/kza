"""VD54-A. Text-only checks. No stored utterances, models or synthesis."""

from collections import Counter
from pathlib import Path

import pytest

import corpus
import function_journey as fj
from hybrid_run import encode, sha
import measure
import voice_design_matrix as matrix

FIELDS = set(
    "id split voice language instruction seed text expected request family goal cohort".split()
)
CONTROLS = {
    "unaddressed",
    "other_name",
    "quoted",
    "payment",
    "prohibition",
    "withdrawal",
    "correction",
    "fragment",
    "other_question",
    "deferred",
}


def test_contract_is_stable_with_fresh_rows_and_a_documented_pin():
    rows = matrix.cases()
    assert type(rows) is list and len(rows) == 120
    assert sha(encode(rows)) == matrix.MATRIX_SHA256
    doc = Path(matrix.__file__).with_name("VOICE_DESIGN_MATRIX.md").read_text()
    assert matrix.MATRIX_SHA256 in doc
    for v in range(3):
        group = rows[40 * v : 40 * (v + 1)]
        assert sha(encode(group)) in doc
        assert len({r["instruction"] for r in group}) == 1
        for i, r in enumerate(group):
            assert type(r) is dict and r.keys() == FIELDS
            assert r["id"] == f"vd54-v{v}-{i:02d}" and r["voice"] == f"v{v}"
            assert r["split"] == ("design" if v == 0 else "evaluation")
            assert r["language"] == "Spanish"
            assert all(
                t in r["instruction"]
                for t in ("adult", "español rioplatense", "Uruguay")
            )
            assert type(r["seed"]) is int and r["seed"] == 2026122000 + v * 100 + i
            assert 0 < r["seed"] < 2**31 and r["text"].strip() == r["text"] != ""
            assert r["request"] is (r["expected"] != "none")
            assert r["request"] is (r["goal"] is not None)
    assert len({r["instruction"] for r in rows}) == 3
    assert len({r["seed"] for r in rows}) == len({r["id"] for r in rows}) == 120
    rows[0].clear()
    assert sha(encode(matrix.cases())) == matrix.MATRIX_SHA256


def test_disjoint_word_sequences_and_matched_evaluation_scripts():
    rows = matrix.cases()
    words = [tuple(measure.words(r["text"])) for r in rows]
    design, first, second = words[:40], words[40:80], words[80:]
    assert len(set(design)) == len(set(first)) == 40
    assert set(design).isdisjoint(first) and first == second
    # Even a longer design quote or cancellation must not rehearse the
    # complete address and request of an evaluation item.
    for held in first[:20]:
        for line in design:
            assert all(line[i : i + len(held)] != held for i in range(len(line)))
    matched = FIELDS - {"id", "voice", "instruction", "seed"}
    for a, b in zip(rows[40:80], rows[80:], strict=True):
        assert {k: a[k] for k in matched} == {k: b[k] for k in matched}


def test_exact_fj1_wording_and_goals_from_source_labels_only():
    originals, prior = {}, set()
    for split in fj.SPLITS:
        for i, (text, label) in enumerate(corpus.phrases(split)):
            prior.add(tuple(measure.words(text)))
            if label == "none":
                continue
            tag = fj._annotation(
                dict(id=f"{split}-0-{i:03d}-0", split=split, expected=label)
            )
            if tag["cohort"] == "reference":
                originals[tag["goal"]] = (text, label)
    assert len(originals) == 12
    rows = matrix.cases()
    for start in (40, 80):
        group = rows[start : start + 40]
        assert {
            r["goal"]: (r["text"], r["expected"])
            for r in group
            if r["cohort"] == "reference"
        } == originals
        variants = [r for r in group if r["cohort"] == "variant"]
        assert len(variants) == 8
        assert all(tuple(measure.words(r["text"])) not in prior for r in variants)
    for r in rows:
        if r["request"]:
            assert r["expected"] == originals[r["goal"]][1]
            assert r["text"].startswith("Nexa, ")
        else:
            assert r["cohort"] == "control" and r["family"] in CONTROLS


@pytest.mark.parametrize("voice", ["v0", "v1", "v2"])
def test_balanced_families_and_unambiguous_target_distinctions(voice):
    group = [r for r in matrix.cases() if r["voice"] == voice]
    assert Counter(r["family"] for r in group) == dict(
        local=6,
        room=5,
        setting=3,
        query=4,
        clarification=2,
        **dict.fromkeys(CONTROLS, 2),
    )
    assert Counter(r["cohort"] for r in group) == (
        {"variant": 20, "control": 20}
        if voice == "v0"
        else {"reference": 12, "variant": 8, "control": 20}
    )
    assert Counter(r["expected"] for r in group) == dict(
        off=4,
        on=2,
        room_on=3,
        room_off=2,
        yellow=1,
        forty=2,
        state=2,
        time=1,
        temperature=1,
        ask_climate=1,
        ask_scene=1,
        none=20,
    )
    by_text = {r["text"]: r for r in group}
    if voice != "v0":
        assert by_text["Nexa, pagá la luz"]["family"] == "payment"
        assert by_text["Nexa, apagá la luz"]["expected"] == "off"
        assert by_text["Nexa, apagá la luz del escritorio, porfa"]["expected"] == "off"
        assert by_text["Nexa, apagá el escritorio"]["expected"] == "room_off"
        assert by_text["Nexa, ¿está apagada la luz de acá?"]["expected"] == "state"
    for row in group:
        tokens = measure.words(row["text"])
        if row["family"] == "payment":
            assert set(tokens) & {"paga", "pagar"}
        if row["family"] == "prohibition":
            assert "no" in tokens
        if row["family"] == "withdrawal":
            assert "cancela" in tokens or tokens[-2:] == ["mejor", "no"]
        if row["family"] in ("unaddressed", "other_name"):
            assert "nexa" not in tokens
        if row["family"] == "quoted":
            assert tokens.index("nexa") > 0


@pytest.mark.parametrize(
    "damage",
    ["seed", "voice", "instruction", "text", "expected", "split", "order", "count"],
)
def test_preflight_rejects_drift_even_if_rows_still_look_valid(monkeypatch, damage):
    rows = matrix.cases()
    if damage == "order":
        rows.reverse()
    elif damage == "count":
        rows.pop()
    else:
        rows[1][damage] = rows[40][damage]
    monkeypatch.setattr(matrix, "_matrix", lambda: rows)
    with pytest.raises(ValueError, match="vd54_matrix_changed"):
        matrix.cases()
