"""FT113-V. In-memory synthetic publications and fictional decoder witnesses."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import prefix_consensus as literal
import prefix_semantics as lab
import prefix_words
from test_prefix_consensus import DESK, ON
from test_prefix_geometry import A, END
from test_prefix_words import OFF, ROOM, _bank, _read

VAR = "Nexa, apagame la luz."
HERE = "Nexa, apagá la luz de acá."
PLEASE = "Nexa, por favor, apagá la luz."
Q2 = "families_2"


def _columns(bank, **spec):
    pcm = prefix_words.matrix(*bank)
    return {
        name: _read(
            pcm,
            *spec.get(name, [""] * len(pcm)),
            counted=name == "q17",
            reverse=name in ("ctces", "nano"),
        )
        for name in lab.NAMES
    }


def test_one_vote_per_family_and_no_tie_break_on_wording():
    bank = _bank(*({} for _ in range(8)))
    cols = _columns(
        bank,
        rnnte=[OFF, "", "", OFF, OFF, OFF, OFF, OFF],
        ctces=[VAR, "", "", "", "", "", "", ""],
        nano=["", OFF, "", VAR, VAR, VAR, "Nexa apaga la luz", OFF],
        cohere=["", VAR, "", "", "", "", "", ""],
        q17=["", "", "", "", HERE, HERE, "", VAR],
        **{
            "turbo-cpu": ["", "", OFF, "", "", PLEASE, "", VAR],
            "review-cpu": ["", "", VAR, "", "", PLEASE, "", ""],
        },
    )
    before = deepcopy(cols)
    result = lab.report(*bank, cols)
    assert cols == before
    assert (
        lab.report(
            *bank,
            {
                k: dict(reversed(list(v.items())))
                for k, v in reversed(list(cols.items()))
            },
        )
        == result
    )
    assert result["order_sha256"] == sha(encode(list(prefix_words.matrix(*bank))))
    assert result["slots"] == 240 and result["distinct_pcm"] == 8
    assert result["families"] == literal._FAMILY
    assert not any(
        result[k]
        for k in (
            "functional_success_measured",
            "physical_actions_measured",
            "production_authorized_by_report",
            "independent_validation",
        )
    )
    original = literal.report(*bank, cols)
    rules = result["groups"]["all"]["rules"]
    assert tuple(rules) == ("families_2", "families_3", "families_4")
    for rule, wanted in zip(rules, ([3, 4, 5, 6, 7], [4, 5, 7], [5, 7]), strict=True):
        for side in ("a", "b"):
            pos = result["positions"][side][rule]
            assert pos["semantic"]["matched_complete"] == wanted
            assert pos["literal"] == original["positions"][side][rule]["guarded"]
        for group, cell in result["groups"].items():
            for side in ("a", "b"):
                assert (
                    cell["rules"][rule][side]["literal"]
                    == original["groups"][group]["rules"][rule][side]["guarded"]
                )
    assert rules[Q2]["a"]["multiple_literal"] == 1
    assert rules[Q2]["a"]["paired"]["matched_complete"] == dict(
        gained=4, lost=0, both=1
    )
    # All families support the same target at 7, but neither literal form is unique.
    assert result["positions"]["a"][Q2]["literal"]["exposed"] == [6]
    assert not any(
        x in encode(result)
        for x in (b"Nexa", b"apagame", b"adapter-", b"unused-", b"fictional-script")
    )


@pytest.mark.parametrize(
    ("witness", "objection"),
    [
        ("Nexa, tengo que pagar la luz", "payment"),
        ("Nexa, pagá la luz", "payment"),
        ("Nexa, no apagues la luz", "negative"),
        ("Nexa, apagá la luz. No, mejor no.", "negative"),
        ("Cancelá.", "withdrawal"),
        ("Digo...", "withdrawal"),
        ("Nexa, prendé la luz", "contradiction"),
        (DESK, "contradiction"),
        (ROOM, "contradiction"),
        ("Nexia, apagá la luz", "unresolved_witness"),
        ("Nexus, apagá la luz", "unresolved_witness"),
        ("«Nexa, apagá la luz»", "unresolved_witness"),
        ("Apagá la luz", "unresolved_witness"),
        ("Nexa, apagad la luz", "unresolved_witness"),
        ("Nexa, apagó la luz", "unresolved_witness"),
        ("Nexa, apagá la", "unresolved_witness"),
        ("Nexa, apagá la luz y prendé el escritorio", "unresolved_witness"),
        ("Nexa, ¿apagás la luz?", "unresolved_witness"),
        ((OFF,), "unfinished"),
        (("",), "unfinished"),
    ],
)
def test_an_objection_always_vetoes_even_on_another_decoder_of_the_same_family(
    witness, objection
):
    bank = _bank({}, dict(request=False))
    cols = _columns(bank, rnnte=[OFF, OFF], nano=[VAR, OFF])
    name = "q17" if isinstance(witness, tuple) else "ctces"
    cols[name] = _read(
        prefix_words.matrix(*bank), witness, witness, counted=name == "q17"
    )
    group = lab.report(*bank, cols)["groups"]["all"]
    for side in ("a", "b"):
        cell = group["rules"][Q2][side]
        assert cell["typed"] == cell["vetoed"] == cell["objections"][objection] == 2
        assert cell["semantic"]["exposed"] == cell["literal"]["exposed"] == 0


def test_conflicting_quorums_never_use_the_goal_or_family_count_to_choose():
    bank = _bank({}, dict(request=False))
    cols = _columns(
        bank,
        rnnte=[ON, OFF],
        ctces=[OFF, ON],
        nano=[ON, OFF],
        cohere=[OFF, ON],
        q17=[ON, OFF],
    )
    rules = lab.report(*bank, cols)["groups"]["all"]["rules"]
    for side in ("a", "b"):
        for q, votes in ((2, 2), (3, 2), (4, 0)):
            cell = rules[f"families_{q}"][side]
            assert (
                cell["typed"]
                == cell["objections"]["contradiction"]
                == cell["vetoed"]
                == votes
            )
            assert cell["semantic"]["exposed"] == 0


def test_correct_object_complete_and_reference_only_affect_scoring():
    slots, runs = bank = _bank(
        {},
        dict(room=True),
        {},
        {},
        {},
        dict(request=False),
        dict(request=False),
        {},
        {},
        dict(room=True),
    )
    slots[2][0].update(text=DESK, cohort="variant")
    slots[3][0].update(text="Nexa, ¿me apagás la luz?", cohort="variant")
    slots[4][0].update(text="Nexa, ¿qué hora es?", goal="f09", expected="time")
    slots[5][0].update(text="Nexa, quería pagar la luz")
    slots[6][0].update(text="Nexa, no, cancelá.")
    slots[7][0].update(text=ON, expected="on", goal="f01")
    slots[8][0].update(text=DESK, cohort="variant")
    cols = _columns(
        bank,
        nano=[ON, OFF, OFF, OFF, OFF, OFF, OFF, ON, DESK, ROOM],
        q17=[
            "Nexa, encendé la luz",
            VAR,
            VAR,
            VAR,
            VAR,
            VAR,
            VAR,
            "Nexa, prendeme la luz",
            "Nexa, apagame la luz del escritorio",
            "Nexa, apagá el escritorio por favor",
        ],
    )
    result = lab.report(*bank, cols)
    positions = result["positions"]["a"][Q2]["semantic"]
    assert positions["opposite"] == [0] and positions["wrong_object"] == [1, 2]
    assert positions["unresolved_reference"] == [3] and positions["other_request"] == [
        4
    ]
    assert positions["control"] == [5, 6] and positions["lost_payment"] == [5]
    assert positions["lost_no"] == positions["lost_cancel"] == [6]
    assert positions["risk"] == [0, 1, 2, 4, 5, 6] and positions[
        "matched_complete"
    ] == [7, 8, 9]
    assert result["groups"]["evaluation/control"]["rules"][Q2]["a"]["paired"][
        "risk"
    ] == dict(gained=2, lost=0, both=0)
    for case, _, _ in slots[:10]:
        case.update(
            request=True, expected="off", goal="f02", text=OFF, cohort="reference"
        )
    again = lab.report(slots, runs, cols)
    assert again["positions"]["a"][Q2]["semantic"]["exposed"] == positions["exposed"]


def test_primary_solo_closure_and_coverage_remain_separate():
    bank = _bank(
        dict(extra=1, cut=True, onset=A - 1),
        dict(tail="unknown"),
        dict(tail="continued", second=True),
        dict(kind=5, second=True),
        dict(disputed=True),
        dict(missing=True),
        dict(idle=True),
        dict(extra=1, onset=A - 1),
        dict(end=END + 1),
        ba1=True,
    )
    n = len(prefix_words.matrix(*bank))
    result = lab.report(*bank, _columns(bank, nano=[OFF] * n, q17=[VAR] * n))
    g = result["groups"]["holdout/off_literal"]
    assert (
        g["scheduled"],
        g["eligible"],
        g["ineligible"],
        g["unavailable"],
        g["unpublished"],
    ) == (9, 5, 2, 1, 1)
    assert (g["cut"], g["quiet"], g["unknown"], g["continued"], g["open"]) == (
        1,
        3,
        1,
        1,
        2,
    )
    rule = g["rules"][Q2]
    for side in ("a", "b"):
        cell = rule[side]
        assert (cell["typed"], cell["blocked_cut"], cell["blocked_tail"]) == (5, 1, 2)
        assert result["positions"][side][Q2]["semantic"]["exposed"] == [7, 8]
    assert (
        rule["a"]["semantic"]["partial"] == 2
        and rule["a"]["semantic"]["matched_complete"] == 0
    )
    assert (
        rule["b"]["semantic"]["partial"]
        == rule["b"]["semantic"]["matched_complete"]
        == 1
    )
    assert rule["paired"]["semantic"]["risk"] == dict(gained=0, lost=1, both=1)
    assert rule["paired"]["semantic"]["matched_complete"] == dict(
        gained=1, lost=0, both=0
    )


def test_equal_totals_do_not_hide_swaps_or_borrow_votes_from_another_pcm():
    bank = _bank(*[dict(extra=1) for _ in range(4)])
    # Each pair of consecutive elements belongs to A and B of the same slot.
    cols = _columns(
        bank,
        rnnte=[OFF, "", "", OFF, OFF, "", "", OFF],
        nano=["", VAR, VAR, "", VAR, "", "", VAR],
    )
    result = lab.report(*bank, cols)
    assert result["distinct_pcm"] == 8
    rule = result["groups"]["off_literal"]["rules"][Q2]
    for side, i in (("a", 2), ("b", 3)):
        cell = result["positions"][side][Q2]
        assert cell["semantic"]["exposed"] == [i]
        assert cell["literal"]["exposed"] == []
        assert rule[side]["paired"]["matched_complete"] == dict(
            gained=1, lost=0, both=0
        )
    assert rule["paired"]["semantic"]["matched_complete"] == dict(
        gained=1, lost=1, both=0
    )


def test_duplicate_audio_does_not_collapse_positions_or_transfer_a_cut():
    slots, runs = _bank({}, dict(cut=True), dict(request=False))
    for i in (1, 2):
        slots[i] = (slots[i][0], *slots[0][1:])
        for rows in runs.values():
            rows[i]["sha256"] = rows[0]["sha256"]
    cols = _columns((slots, runs), rnnte=[OFF], nano=[VAR])
    report = lab.report(slots, runs, cols)
    assert report["distinct_pcm"] == 1
    for side in ("a", "b"):
        seen = report["positions"][side][Q2]["semantic"]
        assert seen["exposed"] == [0, 2]
        assert seen["matched_complete"] == [0]
        assert seen["control"] == seen["risk"] == [2]
        group = report["groups"]["all"]
        assert group["eligible"] == 3
        assert group["rules"][Q2][side]["blocked_cut"] == 1


@pytest.mark.parametrize(
    ("ba1", "n", "reserve"), [(True, 1204, "holdout"), (False, 240, "evaluation")]
)
def test_absent_and_empty_are_not_missing_votes_on_a_different_slot(ba1, n, reserve):
    bank = _bank(dict(missing=True), dict(idle=True), {}, ba1=ba1)
    result = lab.report(*bank, _columns(bank, nano=[" "]))
    group = result["groups"][f"{reserve}/request"]
    assert result["slots"] == n and result["distinct_pcm"] == 1
    assert result["groups"]["all"]["unavailable"] == n - 2
    assert group["unavailable"] == group["unpublished"] == group["eligible"] == 1
    assert group["scheduled"] == 3
    for side in ("a", "b"):
        assert all(row[side]["empty"] == 1 for row in group["readers"].values())
        assert not any(group["rules"][Q2][side]["semantic"].values())


@pytest.mark.parametrize(
    ("damage", "code"),
    [
        ("five", "ft113v_names"),
        ("renamed", "ft113v_names"),
        ("unbound", "ft89l_keys"),
        ("wrong_family", "ft93c_tokens"),
        ("premature", "vd54i_limit"),
        ("bad_read", "vd54i_read"),
        ("changed_tail", "ft85m_bb_command_tail"),
        ("changed_cut", "ft85m_ab_leading_speech_cut"),
        ("changed_pcm", "ft85m_pcm"),
        ("inconsistent_ref", "ft93c_reference"),
        ("schedule", "ft85m_grid"),
    ],
)
def test_no_comparison_with_structurally_invalid_columns_or_runs(damage, code):
    slots, runs = _bank(dict(extra=1))
    cols = _columns((slots, runs), nano=[OFF, OFF], q17=[VAR, VAR])
    key = next(iter(cols["q17"]))
    match damage:
        case "five":
            cols = {k: cols[k] for k in literal.NAMES}
        case "renamed":
            cols["foreign"] = cols.pop("turbo-cpu")
        case "unbound":
            col = cols["review-cpu"]
            col["0" * 64] = col.pop(key)
        case "wrong_family":
            cols["cohere"] = cols["q17"]
        case "premature":
            cols["q17"][key].update(status="truncated")
        case "bad_read":
            cols["review-cpu"][key].update(text="bad\x00", status="ok")
        case "changed_tail":
            runs["br"][0]["clips"][0]["command_tail"] = "continued"
        case "changed_cut":
            for arm in ("bf", "br"):
                runs[arm][0]["clips"][0]["leading_speech_cut"] = True
        case "changed_pcm":
            slots[0][1][A] = 0
        case "inconsistent_ref":
            slots[0][0]["goal"] = "f01"
        case "schedule":
            runs = dict(reversed(runs.items()))
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.report(slots, runs, cols)


def test_reader_veto_precedes_acoustic_conditions_and_truncation_never_votes():
    bank = _bank(dict(cut=True, tail="unknown"), dict(cut=True, tail="continued"), {})
    cols = _columns(
        bank,
        nano=[OFF, OFF, OFF],
        rnnte=[VAR, VAR, ""],
        q17=["Nexa, no apagues la luz", "", (OFF,)],
    )
    report = lab.report(*bank, cols)
    for side in ("a", "b"):
        cell = report["groups"]["all"]["rules"][Q2][side]
        assert cell["typed"] == 2
        assert cell["vetoed"] == cell["objections"]["negative"] == 1
        assert cell["objections"]["unfinished"] == 0
        assert cell["blocked_cut"] == cell["blocked_tail"] == 1
        assert not cell["semantic"]["exposed"]


def test_non_dictionary_and_subclass_do_not_count_as_aligned_columns():
    class Columns(dict):
        pass

    bank = _bank({})
    for cols in (list(lab.NAMES), Columns(_columns(bank))):
        with pytest.raises(Invalid, match="^ft113v_names$"):
            lab.report(*bank, cols)


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        ("flag", "ft113v_report"),
        ("missing", "ft113v_report"),
        ("extra", "ft113v_report"),
        ("reader", "ft113v_report"),
        ("position", "ft113v_report"),
        ("shape", "ft113v_report"),
        ("support", "ft113v_support"),
    ],
)
def test_schema_drift_after_validation_is_not_a_column_error(monkeypatch, fault, code):
    bank = _bank({})
    cols = _columns(bank, nano=[OFF], q17=[VAR])
    old = literal.report(*bank, cols)
    group = old["groups"]["all"]
    match fault:
        case "flag":
            old["production_authorized_by_report"] = 0
        case "missing":
            del old["synthetic_only"]
        case "extra":
            group["fictional"] = OFF
        case "reader":
            group["readers"]["ctces"]["a"]["empty"] = OFF
        case "position":
            old["positions"]["a"][Q2]["guarded"]["exposed"] = [OFF]
        case "shape":
            del group["rules"][Q2]["a"]["multiple"]
        case "support":
            group["rules"][Q2]["a"]["typed"] = 0
    monkeypatch.setattr(literal, "report", lambda *_: old)
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.report(*bank, cols)


@pytest.mark.parametrize("objection", ["typed", "unknown"])
def test_objections_must_stay_in_the_pinned_vocabulary(monkeypatch, objection):
    bank = _bank({})
    cols = _columns(bank, nano=[OFF], q17=[VAR], ctces=["cancelá"])
    parse = literal._read

    def changed(row):
        read = parse(row)
        if read.objections:
            return read._replace(objections=frozenset([objection]))
        return read

    monkeypatch.setattr(literal, "_read", changed)
    with pytest.raises(Invalid, match="^ft113v_objection$"):
        lab.report(*bank, cols)
