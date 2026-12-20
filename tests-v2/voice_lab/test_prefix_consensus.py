"""FT93-C. All PCM, publications and text here are test doubles."""

from copy import deepcopy

import pytest

from experiment import Invalid
import function_journey as fj
from hybrid_run import encode, sha
import prefix_consensus as lab
import prefix_words
from test_boundary_trace import _manifest
from test_prefix_geometry import A, END
from test_prefix_words import _bank, _read, CONTROL, OFF, ROOM
import voice_design_matrix as design

ON = "Nexa, prendé la luz."
DESK = "Nexa, apagá la luz del escritorio."
KEY = "families_2"


def _columns(bank, default="", **by_reader):
    pcm = prefix_words.matrix(*bank)
    return {
        name: _read(
            pcm,
            *by_reader.get(name, [default] * len(pcm)),
            counted=name == "q17",
            reverse=name == "nano",
        )
        for name in lab.NAMES + lab.OPTIONAL
        if name in lab.NAMES or name in by_reader
    }


def _pair(bank, columns, group="all", key=KEY):
    return lab.report(*bank, columns)["groups"][group]["rules"][key]


def test_every_pair_but_one_vote_per_family_and_per_scheduled_position():
    bank = _bank(*({} for _ in range(5)))
    columns = _columns(
        bank,
        rnnte=[OFF, "", "", "Nexa apaga la luz", OFF],
        ctces=[OFF, "", "", "", ""],
        nano=["", OFF, "", OFF, OFF],
        cohere=["", OFF, "", "", ""],
        q17=["", "", "", "", OFF],
        **{"review-cpu": ["", "", OFF, "", OFF], "turbo-cpu": ["", "", OFF, "", OFF]},
    )
    original = deepcopy(columns)
    result = lab.report(*bank, columns)
    assert columns == original
    assert lab.report(*bank, dict(reversed(list(columns.items())))) == result
    assert result["order_sha256"] == sha(encode(list(prefix_words.matrix(*bank))))
    assert result["distinct_pcm"] == 5
    rules = result["groups"]["all"]["rules"]
    assert len(rules) == 21 + 3
    for name, indices in {
        "rnnte+ctces": [0],
        "nano+cohere": [1],
        "turbo-cpu+review-cpu": [2, 4],
        KEY: [3, 4],
        "families_3": [4],
        "families_4": [4],
    }.items():
        assert result["positions"]["a"][name]["guarded"]["matched_complete"] == indices
        assert rules[name]["b"]["raw"]["exposed"] == len(indices)
    assert (
        not result["physical_actions_measured"]
        and not result["functional_success_measured"]
    )
    assert (
        not result["production_authorized_by_report"]
        and not result["independent_validation"]
    )
    for term in (
        b"fictional-script",
        b"adapter-",
        b"Nexa",
        b"escritorio",
        b"unused-",
        b"synthetic-sentinel",
    ):
        assert term not in encode(result)


@pytest.mark.parametrize(
    ("witness", "flag"),
    [
        ("Nexa, paga la luz", "payment"),
        ("Nexa, tengo que pagar", "payment"),
        ("Nexa, no apagues la luz", "negative"),
        ("Cancelá.", "withdrawal"),
        ("Nexa, apagá la luz. Mejor no.", "negative"),
        ("Digo...", "withdrawal"),
        (ON, "contradiction"),
        (ROOM, "contradiction"),
        (DESK, "contradiction"),
        ("«Nexa, apagá la luz»", "unresolved_witness"),
        ("Nexo, apagá la luz", "unresolved_witness"),
        ("Nexa, ¿apagó la luz?", "unresolved_witness"),
        ("Apagá la luz", "unresolved_witness"),
        ((OFF,), "unfinished"),
        (("",), "unfinished"),
    ],
)
def test_other_witness_veto_cannot_repair_a_control_or_supply_a_vote(witness, flag):
    bank = _bank(dict(request=False))
    columns = _columns(bank, rnnte=[OFF], nano=[OFF], q17=[witness])
    group = lab.report(*bank, columns)["groups"]["control"]
    for key in ("rnnte+nano", KEY):
        x = group["rules"][key]["a"]
        assert x["literal"] == x["raw"]["control"] == x["raw"]["lost_no"] == 1
        assert x[flag] == x["vetoed"] == 1 and x["guarded"]["exposed"] == 0
    assert group["rules"]["rnnte+q17"]["a"]["literal"] == 0
    if isinstance(witness, tuple):
        assert group["readers"]["q17"]["a"]["truncated"] == 1
        assert group["readers"]["q17"]["a"]["imperative"] == 0


def test_typed_agreement_is_not_literal_or_authorization():
    forms = [
        "Nexa, apagame la luz.",
        "Nexa, por favor, apagá la luz.",
        "Nexa, apagá la luz de acá.",
    ]
    bank = _bank({}, {}, {})
    columns = _columns(bank, rnnte=[OFF] * 3, nano=forms)
    result = _pair(bank, columns)["a"]
    assert result["ready"] == result["typed"] == 3 and result["literal"] == 0
    # A third voter confirms the surface. The remaining compatible reader
    # neither vetoes nor contributes to that surface's family threshold.
    columns = _columns(bank, rnnte=[OFF] * 3, nano=forms, q17=[OFF] * 3)
    rules = lab.report(*bank, columns)["groups"]["request"]["rules"]
    assert rules[KEY]["a"]["guarded"]["matched_complete"] == 3
    assert rules["families_3"]["a"]["literal"] == 0


def test_conflicting_quorums_have_no_label_or_reader_tie_break():
    bank = _bank({}, dict(request=False))
    columns = _columns(
        bank, rnnte=[ON, OFF], ctces=[OFF, ON], nano=[ON, OFF], cohere=[OFF, ON]
    )
    rules = lab.report(*bank, columns)["groups"]["all"]["rules"]
    assert rules[KEY]["a"]["multiple"] == 2 and rules[KEY]["a"]["raw"]["exposed"] == 0
    for name in ("rnnte+nano", "ctces+cohere"):
        assert rules[name]["a"]["raw"]["exposed"] == 2
        assert rules[name]["a"]["guarded"]["exposed"] == 0


@pytest.mark.parametrize(
    "text",
    [
        "",
        "¿Nexa, apagá la luz?",
        "Nexa, ¿me apagás la luz?",
        "«Nexa, apagá la luz»",
        "Nexa, apagó la luz.",
        "Nexa, apagá la",
        "Nexa, apagá la luz y prendé el escritorio",
        "Nexa, apagad la luz.",
        "Nexa, no apagues la luz",
        "Apagá la luz.",
        "Nexa, pagá la luz.",
    ],
)
def test_shared_non_imperative_never_votes_even_with_an_initial_name(text):
    bank = _bank({})
    group = lab.report(*bank, _columns(bank, text))["groups"]["all"]
    assert group["rules"][KEY]["b"]["raw"]["exposed"] == 0
    x = group["readers"]["rnnte"]["a"]
    assert x["empty"] == int(not text) and x["imperative"] == 0
    if text.startswith("¿"):
        assert x["vd54_literal"] == 1


def test_held_cut_tail_and_source_are_non_negotiable_even_after_extension():
    bank = _bank(
        dict(extra=1, cut=True, onset=A - 100),
        dict(tail="unknown"),
        dict(tail="continued", second=True),
        dict(kind=5, second=True),
        dict(disputed=True),
        dict(missing=True),
        dict(idle=True),
        {},
    )
    columns = _columns(bank, OFF)
    result = lab.report(*bank, columns)
    g = result["groups"]["request"]
    assert [
        g[k]
        for k in ("scheduled", "unavailable", "unpublished", "ineligible", "eligible")
    ] == [8, 1, 1, 2, 4]
    assert [g[k] for k in ("cut", "unknown", "continued", "quiet", "open")] == [
        1,
        1,
        1,
        2,
        1,
    ]
    assert g["complete_a"] == 3 and g["complete_b"] == 4
    for arm in ("a", "b"):
        row = g["rules"][KEY][arm]
        assert (
            row["literal"] == 4 and row["blocked_tail"] == 2 and row["blocked_cut"] == 1
        )
        assert result["positions"][arm][KEY]["raw"]["exposed"] == [7]


def test_paired_recoveries_partial_risks_and_compensating_lost_matches():
    bank = _bank(
        dict(extra=1, onset=A - 1),
        dict(extra=1),
        dict(extra=1),
        dict(extra=2, end=END + 1),
        dict(extra=2, request=False),
    )
    texts = [OFF, OFF, OFF, "", "", OFF, OFF, OFF, CONTROL, OFF]
    columns = _columns(bank, nano=texts, q17=texts)
    result = lab.report(*bank, columns)
    g = result["groups"]
    rows = g["off_literal"]["rules"][KEY]
    assert rows["a"]["raw"]["partial"] == 2
    assert rows["b"]["raw"]["partial"] == 1
    assert rows["paired"]["guarded"]["matched_complete"] == dict(
        gained=2, lost=1, both=0
    )
    assert rows["paired"]["raw"]["risk"] == dict(gained=0, lost=1, both=1)
    assert g["control/changed"]["rules"][KEY]["paired"]["raw"]["control"]["gained"] == 1
    assert result["positions"]["b"][KEY]["guarded"]["matched_complete"] == [0, 2]
    assert result["positions"]["b"][KEY]["guarded"]["risk"] == [3, 4]
    assert g["evaluation/off_literal"]["scheduled"] == 4


def test_two_readers_must_share_one_clip_and_the_same_arm():
    bank = _bank(dict(extra=2), dict(extra=1))
    columns = _columns(bank, nano=[OFF, "", OFF, ""], rnnte=["", OFF, "", OFF])
    for side in ("a", "b"):
        row = _pair(bank, columns)[side]
        assert row["empty"] == 2 and row["ready"] == row["literal"] == 0


def test_raw_shared_errors_signals_by_position_without_changing_the_rule():
    bank = _bank(
        {}, {}, dict(room=True), {}, {}, dict(request=False), dict(request=False), {}
    )
    slots, _ = bank
    slots[3][0].update(goal="f09", expected="time", text="Nexa, ¿qué hora es?")
    slots[4][0].update(text=DESK, cohort="variant")
    slots[5][0].update(text="Nexa, tengo que pagar la luz")
    slots[6][0].update(text="Nexa, apagá la luz. No, cancelá.")
    slots[7][0].update(text="Nexa, ¿me apagás la luz?", cohort="variant")
    texts = [ON, DESK, OFF, OFF, OFF, OFF, OFF, OFF]
    columns = _columns(bank, ctces=texts, nano=texts)
    result = lab.report(*bank, columns)
    pos = result["positions"]["a"][KEY]["guarded"]
    assert pos["opposite"] == [0] and pos["wrong_object"] == [1, 2, 4]
    assert pos["other_request"] == [3] and pos["control"] == [5, 6]
    assert pos["unresolved_reference"] == [7] and pos["matched_complete"] == []
    assert pos["lost_payment"] == [5] and pos["lost_no"] == pos["lost_cancel"] == [6]
    assert pos["risk"] == list(range(7))
    for case, _, _ in slots[:8]:
        case.update(
            text=OFF, expected="off", goal="f02", cohort="reference", request=True
        )
    relabeled = lab.report(*bank, columns)
    assert pos["exposed"] == relabeled["positions"]["a"][KEY]["guarded"]["exposed"]


@pytest.mark.parametrize(
    ("damage", "code"),
    [
        ("reader", "ft93c_names"),
        ("unknown", "ft93c_names"),
        ("short", "ft89l_keys"),
        ("substitute", "ft89l_keys"),
        ("alias", "ft89l_keys"),
        ("q17", "ft93c_tokens"),
        ("ctces", "ft93c_tokens"),
        ("count", "vd54i_tokens"),
        ("premature", "vd54i_limit"),
        ("truncated", "vd54i_empty"),
        ("extra", "vd54i_read"),
        ("unicode", "vd54i_read"),
        ("status", "vd54i_empty"),
        ("cut", "ft85m_ab_leading_speech_cut"),
        ("tail", "ft93c_tail"),
        ("reverse", "ft85m_bb_command_tail"),
        ("origin", "ft85m_pcm"),
        ("reference", "ft93c_reference"),
        ("script", "ft93c_reference"),
        ("schedule", "ft85m_grid"),
    ],
)
def test_misalignment_and_tampering_raise_specific_neutral_errors(damage, code):
    slots, runs = _bank(dict(extra=1))
    cols = _columns((slots, runs), OFF)
    col = cols["rnnte"]
    k, j = col
    match damage:
        case "reader":
            del cols["cohere"]
        case "unknown":
            cols["foreign"] = col
        case "short":
            del col[k]
        case "substitute":
            col["0" * 64] = col.pop(k)
        case "alias":
            cols["rnnte"] = (col, col)
        case "q17":
            cols["q17"] = col
        case "ctces":
            cols["ctces"] = cols["q17"]
        case "count":
            cols["q17"][k]["tokens"] = True
        case "premature":
            cols["q17"][j].update(tokens=63, status="truncated")
        case "truncated":
            col[k]["status"] = "truncated"
        case "extra":
            col[j]["label"] = "private-sentinel"
        case "unicode":
            col[k]["text"] = "bad\x00"
        case "status":
            col[k]["status"] = "empty"
        case "cut":
            for arm in ("bf", "br"):
                runs[arm][0]["clips"][0]["leading_speech_cut"] = True
        case "tail":
            for arm in runs.values():
                arm[0]["clips"][0]["command_tail"] = "bogus"
        case "reverse":
            runs["br"][0]["clips"][0]["command_tail"] = "continued"
        case "origin":
            slots[0][1][A] = 0
        case "reference":
            slots[0][0]["text"] = "   "
        case "script":
            slots[0][0]["goal"] = "f01"
        case "schedule":
            runs = dict(reversed(runs.items()))
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.report(slots, runs, cols)


def test_each_grid_keeps_all_unobserved_slots_without_inventing_a_denominator():
    ba1 = list(fj._matrix([c for s in fj.SPLITS for c in _manifest(s)])[0].values())
    vd54 = [case for case in design.cases() for _ in range(2)]
    for grid, counts in ((ba1, (1204, 222, 982, 6)), (vd54, (240, 120, 120, 4))):
        slots = [(case, None, None) for case in grid]
        runs = {arm: [None] * len(slots) for arm in ("af", "bf", "br", "ar")}
        result = lab.report(slots, runs, {name: {} for name in lab.NAMES})
        groups = result["groups"]
        assert (
            tuple(
                groups[name]["scheduled"]
                for name in ("all", "request", "control", "off_literal")
            )
            == counts
        )
        for split in {case["split"] for case in grid}:
            s = groups["split/" + split]
            assert (
                s["scheduled"]
                == s["unavailable"]
                == sum(
                    groups[f"{split}/{k}"]["scheduled"] for k in ("request", "control")
                )
            )
            assert (
                s["eligible"]
                == s["open"]
                == s["rules"][KEY]["b"]["raw"]["matched_complete"]
                == 0
            )
        assert result["distinct_pcm"] == 0
        with pytest.raises(Invalid, match="^ft89l_bank$"):
            lab.report(
                slots * 2,
                {k: v * 2 for k, v in runs.items()},
                {name: {} for name in lab.NAMES},
            )


def test_pcm_dedup_does_not_mix_eligibility_or_references():
    slots, runs = _bank({}, dict(cut=True), dict(request=False))
    for i in (1, 2):
        slots[i] = (slots[i][0], *slots[0][1:])
        for rows in runs.values():
            rows[i]["sha256"] = rows[0]["sha256"]
    cols = _columns((slots, runs), OFF)
    assert len(cols["rnnte"]) == 1
    result = lab.report(slots, runs, cols)
    assert result["distinct_pcm"] == 1
    pos = result["positions"]["a"][KEY]["guarded"]
    assert (
        pos["exposed"] == [0, 2]
        and pos["matched_complete"] == [0]
        and pos["control"] == [2]
    )
