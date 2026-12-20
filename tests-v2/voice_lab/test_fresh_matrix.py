"""VD86-T. Test only public scripts, ordering and labels before synthesis."""

from collections import Counter
from pathlib import Path

import pytest

import corpus
import fresh_matrix as matrix
import function_journey as fj
from hybrid_run import encode, sha
from measure import words
import voice_design_matrix as vd54

FIELDS = set(
    "id split voice language instruction seed text expected request family goal cohort".split()
)
CONTROLS = (
    ["other_name"] * 4
    + ["unaddressed"] * 3
    + ["quoted"] * 2
    + ["other_question"] * 2
    + ["fragment"] * 4
    + ["prohibition"] * 3
    + ["withdrawal"] * 3
    + ["payment"] * 2
    + ["television"] * 2
    + ["correction", "conversation"]
    + ["echo"] * 4
    + ["conversation"]
)
SHARED = set(range(12)) | {43, 44, 59, 60, 61, 62}


def _words(group):
    return [tuple(words(row["text"])) for row in group]


def test_sealed_vd54_schema_and_distinct_instructions_before_synthesis():
    rows = matrix.cases()
    assert type(rows) is list and len(rows) == 384
    doc = Path(matrix.__file__).with_name("FRESH_MATRIX.md").read_text()
    assert sha(encode(rows)) == matrix.MATRIX_SHA256
    assert matrix.MATRIX_SHA256 in doc
    assert len({id(row) for row in rows}) == 384
    assert len({row["seed"] for row in rows}) == 384
    assert len({row["instruction"] for row in rows}) == 6
    assert {row["instruction"] for row in rows}.isdisjoint(
        row["instruction"] for row in vd54.cases()
    )
    for v in range(6):
        group = rows[v * 64 : (v + 1) * 64]
        assert sha(encode(group)) in doc
        assert len({r["instruction"] for r in group}) == 1
        for i, row in enumerate(group):
            assert type(row) is dict and row.keys() == FIELDS
            assert row["id"] == f"vd86-v{v}-{i:02d}"
            assert row["voice"] == f"v{v}"
            assert row["split"] == ("design" if v < 2 else "evaluation")
            assert row["language"] == "Spanish"
            assert row["text"] == row["text"].strip() != ""
            assert all(
                term in row["instruction"]
                for term in ("ficticia", "adult", "español rioplatense", "Uruguay")
            )
            assert type(row["seed"]) is int and row["seed"] == 2026126000 + v * 100 + i
            assert row["request"] is (i < 32)
            assert row["request"] is (row["goal"] is not None)
            assert row["request"] is (row["expected"] != "none")
            assert row["cohort"] == (
                "reference" if i < 12 else "variant" if i < 32 else "control"
            )
    rows[0].clear()
    rows.reverse()
    assert sha(encode(matrix.cases())) == matrix.MATRIX_SHA256


def test_anchors_in_f_order_and_new_variants_outside_the_previous_grids():
    refs, prior = {}, set()
    for split in fj.SPLITS:
        for i, (text, expected) in enumerate(corpus.phrases(split)):
            prior.add(tuple(words(text)))
            if expected != "none":
                tag = fj._annotation(
                    dict(id=f"{split}-0-{i:03d}-0", split=split, expected=expected)
                )
                if tag["cohort"] == "reference":
                    refs[tag["goal"]] = text, expected
    assert len(refs) == 12
    old = set(_words(vd54.cases()))
    rows = matrix.cases()
    for v in range(6):
        group = rows[v * 64 : (v + 1) * 64]
        assert [r["goal"] for r in group[:12]] == [f"f{i:02d}" for i in range(1, 13)]
        assert group[1]["text"] == "Nexa, apagá la luz"
        assert group[3]["text"] == "Nexa, apagá el escritorio"
        for r in group[:12]:
            assert (r["text"], r["expected"]) == refs[r["goal"]]
        for r in group[:32]:
            assert r["expected"] == refs[r["goal"]][1]
            assert words(r["text"])[0] == "nexa"
        lines = _words(group)
        assert {i for i, line in enumerate(lines) if line in prior} == set(range(12))
        # The article-only refusal probe was also in VD54.
        assert {i for i, line in enumerate(lines) if line in old} == set(range(12)) | {
            43
        }


def test_matched_scripts_within_partition_but_no_variant_embedded_across_partitions():
    rows = matrix.cases()
    scripts = [rows[v * 64 : (v + 1) * 64] for v in range(6)]
    fields = FIELDS - {"id", "voice", "instruction", "seed"}
    for v, group in enumerate(scripts):
        base = scripts[0 if v < 2 else 2]
        for a, b in zip(group, base, strict=True):
            assert all(a[k] == b[k] for k in fields)
    d, e = _words(scripts[0]), _words(scripts[2])
    assert len(set(d)) == len(set(e)) == 64
    assert len(set(d) | set(e)) == 110
    for own, other in ((d, e), (e, d)):
        assert {i for i, text in enumerate(own) if text in other} == SHARED
        for variant in own[12:32]:
            for text in other:
                assert all(
                    variant != text[i : i + len(variant)] for i in range(len(text))
                )


@pytest.mark.parametrize("voice", range(6))
def test_request_mix_and_controls_have_a_specific_role(voice):
    group = matrix.cases()[64 * voice : 64 * (voice + 1)]
    assert Counter(r["family"] for r in group[:32]) == dict(
        local=9, room=9, setting=4, query=6, clarification=4
    )
    assert Counter(r["expected"] for r in group) == dict(
        on=4,
        off=5,
        room_on=5,
        room_off=4,
        yellow=2,
        forty=2,
        state=2,
        time=2,
        temperature=2,
        ask_climate=2,
        ask_scene=2,
        none=32,
    )
    for family in ("local", "room"):
        sample = [r["text"] for r in group[12:32] if r["family"] == family]
        assert any("…" in s for s in sample)
        assert any("por favor" in s for s in sample)
        assert any("¿me" in s for s in sample)
        assert all(("la luz" in s) == (family == "local") for s in sample)
    assert [r["family"] for r in group[32:]] == CONTROLS
    assert [r["text"] for r in group[43:45]] == ["Nexa, apagá la", "Nexa, apagá el"]
    assert {words(r["text"])[0] for r in group[32:36]} == {
        "alexa",
        "nexia",
        "nexus",
        "nexo",
    }
    for r in group[32:]:
        ts = words(r["text"])
        if r["family"] in {
            "other_name",
            "unaddressed",
            "other_question",
            "payment",
            "conversation",
            "echo",
        }:
            assert "nexa" not in ts
        if r["family"] == "other_question":
            assert r["text"].startswith("¿") and r["text"].endswith("?")
        if r["family"] == "quoted":
            assert ts.index("nexa") > 0 and "«Nexa," in r["text"]
        if r["family"] in {"prohibition", "correction"}:
            assert "no" in ts
        if r["family"] == "withdrawal":
            assert "cancela" in ts or ts[-2:] == ["mejor", "no"]
        if r["family"] == "payment":
            assert {"paga", "pagar"} & set(ts) and "luz" in ts
        if r["family"] == "echo":
            assert "Decí mi nombre" in r["text"]
    assert group[63]["text"] == (
        "El sábado de tarde fuimos a la feria y después tomamos mate en la rambla."
        if voice < 2
        else "Llegamos temprano a la plaza y todavía quedaban bizcochos para el mate."
    )


@pytest.mark.parametrize("damage", [*sorted(FIELDS), "count", "order"])
def test_preflight_rejects_tampering_even_without_synthesis(monkeypatch, damage):
    rows = matrix.cases()
    if damage == "count":
        rows.pop()
    elif damage == "order":
        rows.reverse()
    else:
        rows[1][damage] = "changed"
    monkeypatch.setattr(matrix, "_matrix", lambda: rows)
    with pytest.raises(ValueError, match="^vd86_matrix_changed$"):
        matrix.cases()
