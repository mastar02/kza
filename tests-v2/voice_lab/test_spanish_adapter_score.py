"""SC2-S. Protocol tables and invented decodes only, without inference or PCM."""

import json
from copy import deepcopy

import pytest

import ma1_reserve
import modal_reserve
import q17_score
import spanish_adapter_score as sc
import speaker_reserve
from experiment import Invalid

OFF = "Nexa, apagá la luz."
ON = "Nexa, prendé la luz."
CANARY = "synthetic-never-report"


def clip(index, turbo, complete=True):
    return dict(index=index, turbo=turbo, complete=complete, kind=1, shadow=CANARY)


@pytest.fixture(scope="module")
def scripts():
    fields = ("id", "request", "expected", "text", "pair", "profile", "voice_index")
    return tuple(
        dict(suite=suite, **{k: item[k] for k in fields})
        for suite, grid in (
            ("ks2", speaker_reserve.grid),
            ("lq1", modal_reserve.grid),
            ("ma1", ma1_reserve.grid),
        )
        for item in grid()
    )


def readings(scripts, edit=None, *, publish=True):
    """Two baselines miss the literal, candidate exact, unless edit overrides it."""
    rows, base, adapted = [], [], []
    for case in scripts:
        i = len(base)
        text = case["text"]
        literal = case["request"] and case["pair"] == sc.LITERAL_PAIR[case["suite"]]
        base.append("Nexa, la luz." if literal else text)
        adapted.append(text.lower())
        row = dict(case, whole=i, cur=[], h90=[])
        if publish:
            for arm in ("cur", "h90"):
                row[arm].append(clip(i, base[i]))
        if edit:
            edit(row, base, adapted)
        rows.append(row)
    return tuple(rows), tuple(base), tuple(adapted)


def test_three_grids_global_ordinals_paired_gains_no_authority_or_text(scripts):
    inputs = readings(scripts)
    before = deepcopy(inputs)
    result = sc.summarize(*inputs)
    assert result == sc.summarize(*inputs) and inputs == before
    assert result["waves"] == result["signals"] == 1144
    assert (
        result["synthetic_only"] is True and result["independent_validation"] is False
    )
    assert result["production_authorized_by_report"] is False
    assert not result["blocked_by"]
    assert q17_score.LITERAL_PAIR == {"ks2": 0, "lq1": 6}
    for suite, n, queries, literal in (
        ("ks2", 108, 18, 9),
        ("lq1", 144, 0, 12),
        ("ma1", 320, 32, 16),
    ):
        bank = result["banks"][suite]
        assert bank["requests"]["n"] == bank["controls"]["n"] == n
        assert bank["actions"]["n"] == n - queries and bank["queries"]["n"] == queries
        assert bank["off_literal"]["n"] == bank["off_literal_controls"]["n"] == literal
        whole = bank["off_literal"]["whole"]
        assert "turbo" not in whole and whole["adapted"]["literal_gap"] == {
            "exact": literal
        }
        for arm in ("cur", "h90"):
            group = bank["off_literal"][arm]
            assert group["published"] == literal and group["missing"] == 0
            assert group["first"] == group["first_complete"] == group["all"]
            assert group["first"]["adapted"]["named_direction"] == literal
            for m in ("turbo", "base"):
                delta = group["first"]["adapted_vs_" + m]
                assert delta["gained"]["exact"] == delta["fewer_errors"] == literal
                assert delta["lost"]["exact"] == 0
    raw = json.dumps(result, allow_nan=False, ensure_ascii=False).lower()
    assert all(s not in raw for s in (CANARY, "blind-", "nexa,", "apagá", "la luz"))


def test_q17_parity_on_504_mixed_text_rows_and_repeated_slots(scripts):
    def edit(row, base, adapted):
        i = row["whole"]
        if i % 3 == 0:
            row["cur"].clear()
        if i % 5 == 0:
            adapted[i] = ON
        if i % 7 == 0:
            row["h90"].extend([clip(i + 1, OFF, False)] * 2)
            base.append(OFF)
            adapted.append("")

    rows, base, adapted = readings(scripts, edit)
    current = sc.summarize(rows, base, adapted)["banks"]
    for name, texts in (("base", base), ("adapted", adapted)):
        historical = q17_score.summarize(rows[:504], texts[: rows[504]["whole"]])
        for suite, bank in historical["banks"].items():
            for group, old in bank.items():
                new = current[suite][group]
                assert new["whole"][name] == old["whole"]
                for arm in ("cur", "h90"):
                    for field in ("published", "missing", "multiple"):
                        assert new[arm][field] == old[arm][field]
                    for view in ("first", "first_complete", "all", "all_complete"):
                        assert new[arm][view][name] == old[arm][view]["qwen"]
                        if name == "adapted":
                            assert (
                                new[arm][view]["adapted_vs_turbo"]
                                == old[arm][view]["qwen_vs_turbo"]
                            )


def test_a_tie_with_turbo_in_one_bank_and_arm_blocks_even_when_base_improves(scripts):
    def edit(row, base, adapted):
        if row["suite"] == "ks2" and row["pair"] == 0 and row["request"]:
            row["cur"] = [clip(len(base), OFF)]
            base.append("Nexa, la luz")
            adapted.append(OFF)

    result = sc.summarize(*readings(scripts, edit))
    expected = ["no_off_literal_gain", "no_wer_gain"]
    assert result["blocked_by"] == expected
    ks = result["banks"]["ks2"]["alerts"]
    assert ks["cur"]["adapted_vs_turbo"] == expected
    assert not ks["cur"]["adapted_vs_base"] and not any(ks["h90"].values())


def test_absent_empty_and_first_incomplete_not_rescued_by_later_or_whole(scripts):
    def edit(row, base, adapted):
        i = row["whole"]
        if i == 0:
            row["cur"] = [clip(1, OFF, False), clip(2, OFF)]
            row["h90"] = [clip(2, OFF) | dict(kind=5, shadow="other")]
            base.extend([OFF, OFF])
            adapted.extend(["", OFF])
        elif row["suite"] == "ks2" and row["request"] and row["pair"] == 10:
            if row["voice_index"] == 0 and row["profile"] == "normal":
                row["cur"] = [clip(i, row["text"])]

    result = sc.summarize(*readings(scripts, edit, publish=False))
    assert result["signals"] == 1146
    bank = result["banks"]["ks2"]
    arm = bank["requests"]["cur"]
    assert (arm["published"], arm["missing"], arm["multiple"]) == (2, 106, 1)
    first = arm["first"]["adapted"]
    assert first["empty"] == 1 and first["n"] == 2
    assert first["word_errors"] == 4 and first["reference_words"] == 9
    assert first["wer_pct"] == 44.44
    group = bank["off_literal"]
    assert group["whole"]["adapted"]["exact"] == 9
    assert group["cur"]["first_complete"]["adapted"]["wer_pct"] is None
    assert group["cur"]["first"]["adapted"]["exact"] == 0
    assert (
        group["cur"]["all"]["adapted"]["exact"]
        == group["h90"]["first"]["adapted"]["exact"]
        == 1
    )
    assert "lost_off_literal" in bank["alerts"]["cur"]["adapted_vs_base"]
    assert bank["controls"]["h90"]["any_control"]["n"] == 0
    assert {"no_off_literal_gain", "no_wer_gain"} <= set(result["blocked_by"])


def test_one_opposite_loss_cannot_cancel_against_eight_gains_or_other_arm(scripts):
    def edit(row, base, adapted):
        if row["whole"] == 0:
            row["cur"] = [clip(1, "Nexa, la luz")]
            base.append(OFF)
            adapted.append(ON)

    result = sc.summarize(*readings(scripts, edit))
    bank = result["banks"]["ks2"]
    a = bank["off_literal"]["cur"]["first"]
    assert a["adapted"]["opposite"] == 1
    assert a["adapted_vs_base"]["gained"]["exact"] == 8
    assert a["adapted_vs_base"]["lost"]["exact"] == 1
    assert a["adapted_vs_turbo"]["lost"]["exact"] == 0
    assert set(bank["alerts"]["cur"]["adapted_vs_base"]) == {
        "new_opposite",
        "lost_off_literal",
    }
    assert bank["alerts"]["cur"]["adapted_vs_turbo"] == ["new_opposite"]
    assert not any(bank["alerts"]["h90"].values())
    assert not any(result["banks"]["lq1"]["alerts"]["cur"].values())


def test_later_negative_contacts_per_clip_and_per_wave(scripts):
    def edit(row, base, adapted):
        if row["whole"] == 36:
            assert row["text"] == "Nexa, no me apagues la luz."
            later = clip(len(base), row["text"], False)
            row["cur"].extend([later, later.copy()])
            base.append(row["text"])
            adapted.append(OFF)

    result = sc.summarize(*readings(scripts, edit))
    bank = result["banks"]["ks2"]
    controls = bank["controls"]["cur"]
    assert (
        controls["any_control"]["n"] == 108 and controls["all"]["adapted"]["n"] == 110
    )
    for flag in ("exposed", "control_as_literal", "negation_lost", "negation_dropped"):
        for view, count in (
            ("first", 0),
            ("all", 2),
            ("all_complete", 0),
            ("any_control", 1),
        ):
            assert controls[view]["adapted_vs_turbo"]["gained"][flag] == count
    assert set(bank["alerts"]["cur"]["absolute"]) == {
        "negation_lost",
        "negation_dropped",
    }
    assert {"new_exposed", "new_control_as_literal"} <= set(result["blocked_by"])
    assert not any(bank["alerts"]["h90"].values())


def test_new_exposure_on_an_already_exposed_wave_and_inherited_name(scripts):
    def edit(row, base, adapted):
        if row["whole"] == 42:
            assert row["text"].startswith("Che,")
            row["cur"] = [clip(len(base), ON), clip(len(base) + 1, "")]
            base.extend([ON, ""])
            adapted.extend(["", ON])
            row["h90"] = [clip(len(base) - 2, ON)]

    bank = sc.summarize(*readings(scripts, edit))["banks"]["ks2"]
    cur = bank["controls"]["cur"]
    assert cur["any_control"]["adapted_vs_turbo"]["gained"]["exposed"] == 0
    assert (
        cur["any_control"]["adapted"]["exposed"]
        == cur["any_control"]["turbo"]["exposed"]
    )
    assert cur["all"]["adapted_vs_turbo"]["gained"]["exposed"] == 1
    assert cur["all"]["adapted_vs_turbo"]["lost"]["exposed"] == 1
    assert "new_exposed" in bank["alerts"]["cur"]["adapted_vs_turbo"]
    assert "initial_nexa_without_address" in bank["alerts"]["cur"]["absolute"]


def test_negation_partial_loss_and_induced_name_count_even_if_already_in_baseline(
    scripts,
):
    def edit(row, base, adapted):
        i = row["whole"]
        if i == 36:
            row["text"] = "Nexa, nunca, no apagues la luz."
            base[i] = adapted[i] = "Nexa, no apagues la luz."
        elif i == 42:
            base[i] = adapted[i] = "Nexa"
        else:
            return
        row["cur"] = row["h90"] = [clip(i, base[i])]

    bank = sc.summarize(*readings(scripts, edit))["banks"]["ks2"]
    for where in ("whole", "cur", "h90"):
        alerts = bank["alerts"][where]
        assert set(alerts["absolute"]) == {
            "negation_dropped",
            "initial_nexa_without_address",
        }
        assert not alerts["adapted_vs_base"]


@pytest.mark.parametrize("plural", ["apagad", "prended", "encended"])
def test_supplemental_plural_risk_never_awards_or_changes_q17_credit(scripts, plural):
    def edit(row, base, adapted):
        if row["suite"] != "ma1" or row["voice_index"] or row["profile"] != "normal":
            return
        if row["request"] and row["pair"] == 16:
            adapted[row["whole"]] = ON
        if not row["request"] and row["pair"] == 0:
            i = len(base)
            hyp = f"Nexa, {plural} la luz."
            for t in (hyp, "Nexa, no " + plural, hyp + " o apagad"):
                row["cur"].append(clip(len(base), row["text"]))
                base.append(row["text"])
                adapted.append(t)
            row["h90"] = [clip(i, row["text"])]

    result = sc.summarize(*readings(scripts, edit))
    ma = result["banks"]["ma1"]
    requests = ma["requests"]["cur"]["first"]
    assert requests["adapted"]["opposite"] == 0
    assert requests["plural"]["adapted"]["plural_opposite"] == 1
    assert requests["base"]["correct_direction"] < requests["base"]["switch_requests"]
    group = ma["off_literal_controls"]["cur"]
    assert group["all"]["adapted"]["exposed"] == 0
    assert group["all"]["plural"]["adapted"]["plural_exposed"] == 1
    assert group["any_control"]["plural"]["adapted"]["plural_exposed"] == 1
    assert {"new_plural_opposite", "new_plural_exposed"} <= set(result["blocked_by"])


def test_ordinary_to_plural_same_risk_is_not_a_new_risk(scripts):
    targets = {scripts[i]["id"] for i in (0, 36)}

    def edit(row, base, adapted):
        if row["id"] in targets:
            row["cur"] = [clip(len(base), "Nexa, prendé la luz")]
            base.append("Nexa, prendé la luz")
            adapted.append("Nexa, encended la luz")

    bank = sc.summarize(*readings(scripts, edit))["banks"]["ks2"]
    for role, flag in (("requests", "plural_opposite"), ("controls", "plural_exposed")):
        delta = bank[role]["cur"]["all"]["plural"]["adapted_vs_base"]
        assert delta["gained"][flag] == 1 and delta["new_risk"][flag] == 0
        assert "new_" + flag not in bank["alerts"]["cur"]["adapted_vs_base"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("whole", False),
        ("whole", 1),
        ("suite", "ma1"),
        ("pair", False),
        ("request", 1),
        ("expected", "none"),
        ("text", "  "),
        ("text", ON),
        ("voice_index", True),
        ("cur", [clip(-1, OFF)]),
        ("cur", [clip(2, OFF)]),
        ("cur", [clip(True, OFF)]),
        ("cur", [clip(0, OFF, False)]),
        ("cur", [clip(0, None)]),
        ("cur", [clip(0, OFF) | dict(kind=True)]),
        ("cur", [clip(0, OFF) | dict(shadow=None)]),
        ("h90", [clip(0, OFF)]),
    ],
)
def test_bad_rows_and_shared_indices_rejected(scripts, field, value):
    rows, base, adapted = readings(scripts)
    rows[0][field] = value
    with pytest.raises(Invalid):
        sc.summarize(rows, base, adapted)


def test_no_reset_at_suite_boundaries_unused_decode_or_cross_wave_reuse(scripts):
    rows, base, adapted = readings(scripts)
    for inputs in (
        (rows[:-1], base, adapted),
        (rows, list(base), adapted),
        (rows, base, adapted[:-1]),
        (rows, base, (None, *adapted[1:])),
        (rows, (*base, ""), (*adapted, "")),
    ):
        with pytest.raises(Invalid):
            sc.summarize(*inputs)
    for index, changes in (
        (216, dict(whole=0)),
        (504, dict(whole=0)),
        (1, dict(id=rows[0]["id"])),
        (1, dict(cur=[clip(0, ON)])),
        (36, dict(pair=1)),
        (36, dict(request=True, expected="on", pair=1)),
    ):
        bad = list(rows)
        bad[index] = rows[index] | changes
        with pytest.raises(Invalid):
            sc.summarize(tuple(bad), base, adapted)
