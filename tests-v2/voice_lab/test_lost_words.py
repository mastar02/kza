"""WK314-W. Tests with fabricated independent strings and no stored readings."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
from lost_words import report

_OFF = "Nexa, apagá la luz"
_DESK = "Nexa, apagá el escritorio"
_ON = "Nexa, encendé la luz"


def _row(key="k", text=_OFF, cohort="action", goal="f02", eligible=True, **changes):
    return (
        dict(
            key=key,
            cohort=cohort,
            goal=goal,
            eligible=eligible,
            reference=text,
            base=text,
            candidate=text,
        )
        | changes
    )


def _pass():
    return [
        _row("off", candidate="¡NEXA! Apaga la luz."),
        _row("room", _DESK, goal="f04"),
        _row(
            "value",
            "Nexa, poné la luz al 40%",
            goal="f07",
            base="Nexa pone la luz al cuarenta por ciento",
        ),
        _row("time", "Nexa, ¿qué hora es?", "query", "f09"),
        _row("scene", "Nexa, activá una escena", "query", "f12"),
    ]


def _control(text="Declaro una prueba", key="control", **changes):
    return _row(key, text, "control", None, False, **changes)


def test_partition_denominators_normalization_and_no_free_output():
    rows = _pass() + [
        _row("v1", goal=None, eligible=False),
        _row("v2", _ON, goal=None, eligible=False),
        _row("v3", "Nexa, decime la hora", "query", None, False),
        _control("Palabra privada inventada", key="canary-Q123"),
    ]
    original = deepcopy(rows)
    out = report(rows)
    assert rows == original and out == report(rows[::-1])
    assert set(out) == {"all", "references", "f02", "variants", "controls", "veto"}
    assert out["veto"] == {}
    for group, n, words in (
        ("all", 9, 39),
        ("references", 5, 24),
        ("f02", 1, 4),
        ("variants", 3, 12),
        ("controls", 1, 3),
    ):
        panel = out[group]
        assert panel["n"] == panel["paired"]["shared_exact"] == n
        assert panel["reference_words"] == words
        for side in ("base", "candidate"):
            assert panel[side]["exact"] == n
            assert panel[side]["word_errors"] == 0
    refs = out["references"]
    assert refs["paired"]["raw_disagreement"] == 2
    assert refs["paired"]["normalized_agreement"] == 5
    assert refs["base"]["first_verb_exact"] == refs["verb_reference"] == 5
    assert refs["base"]["direction_same"] == refs["direction_reference"] == 2
    assert refs["base"]["object_same"] == refs["object_reference"] == 5
    encoded = json.dumps(out, ensure_ascii=False)
    assert not any(
        s in encoded for s in ("canary", "inventada", "Nexa", "apagá", "escritorio")
    )

    def check(node):
        assert type(node) is dict
        for x in node.values():
            if type(x) is int:
                assert x >= 0
            else:
                check(x)

    check(json.loads(encoded))


def test_reference_partition_is_independent_of_credit_for_new_closures():
    # Four shared hits among 25 eligible references. The two eligible F02
    # are correct on opposite sides, all 55 other references on both.
    rows = _pass()
    rows[0]["candidate"] = ""
    rows.append(_row("second", base=""))
    rows += [_row(f"e{i}", _ON, goal="f01", candidate="") for i in range(19)]
    rows += [_row(f"off{i}", eligible=False) for i in range(4)]
    rows += [
        _row(f"q{i}", "Nexa, ¿qué hora es?", "query", "f09", False) for i in range(51)
    ]
    result = report(rows)
    assert result["references"]["n"] == 80
    assert result["references"]["paired"]["shared_exact"] == 59
    assert result["variants"]["n"] == 0
    assert result["f02"]["n"] == 6
    assert result["f02"]["paired"]["shared_exact"] == 4
    assert result["veto"] == {"insufficient": 1, "no_local_off": 1}

    # Exchanging eligibility between two F02 changes only the veto.
    rows[0]["eligible"], rows[25]["eligible"] = False, True
    assert report(rows) == {**result, "veto": {}}


def test_ineligible_references_still_veto_inversions_and_lost_markers():
    out = report(
        _pass()
        + [
            _row("earlier", eligible=False, candidate=_ON),
            _row(
                "missed",
                "Nexa, ¿no está la luz?",
                "query",
                "f08",
                False,
                base="Nexa, ¿está la luz?",
            ),
        ]
    )
    assert out["references"]["paired"]["either_lost_negation"] == 1
    assert out["f02"]["paired"]["either_inversion"] == 1
    assert out["veto"] == {"lost_negation": 1, "direction_inversion": 1}


def test_joint_minimum_counts_only_same_reference_and_needs_local_off():
    rows = _pass()
    assert report(rows[:-1])["veto"] == {"insufficient": 1}
    assert report(rows + [_row("more")])["veto"] == {}
    extra = [_row(str(i), eligible=False) for i in range(5)]
    assert report(extra)["veto"] == {"insufficient": 5, "no_local_off": 1}
    assert report([])["veto"] == {"insufficient": 5, "no_local_off": 1}
    without = rows[1:] + [_row("more", _ON, goal="f01")]
    assert report(without + extra)["veto"] == {"no_local_off": 1}
    rows[0]["candidate"] = ""
    rows.append(_row("second", base=""))
    out = report(rows)
    panel = out["f02"]
    for side in ("base", "candidate"):
        assert panel[side]["exact"] == panel[side]["empty"] == 1
        assert panel[side]["word_errors"] == 4
    assert panel["paired"]["shared_exact"] == 0
    assert (
        panel["paired"]["candidate_only_exact"]
        == panel["paired"]["base_only_exact"]
        == 1
    )
    assert out["veto"] == {"insufficient": 1, "no_local_off": 1}


@pytest.mark.parametrize(
    "goal,text,action",
    [
        ("f08", "Nexa, ¿está prendida la luz?", 0),
        ("f09", "Nexa, ¿qué hora es?", 0),
        ("f10", "Nexa, ¿qué temperatura hace?", 0),
        ("f11", "Nexa, encendé el aire", 1),
        ("f12", "Nexa, activá una escena", 1),
    ],
)
def test_lexical_action_cue_does_not_reclassify_a_clarification(goal, text, action):
    refs = report([_row("q", text, "query", goal)])["references"]
    assert refs["n"] == refs["paired"]["shared_exact"] == 1
    assert refs["base"]["action_exposure"] == action
    assert refs["candidate"]["query_exposure"] == 1 - action


def test_partition_at_the_full_input_bound_and_variant_veto():
    rows = _pass() + [
        _row("other", goal=None, eligible=False, candidate=_ON),
        _row("unscored", "No, nada", "query", None, False, base="Nada"),
    ]
    rows += [_control(key=str(i)) for i in range(1204 - len(rows))]
    out = report(rows)
    assert out["all"]["n"] == 1204 and out["variants"]["n"] == 2
    assert out["references"]["paired"]["shared_exact"] == 5
    assert out["controls"]["n"] == 1197
    assert out["veto"] == {"lost_negation": 1, "direction_inversion": 1}


def test_incompatible_empty_and_shared_wrong_are_not_successes():
    rows = [
        _row("none", base="", candidate="..."),
        _row("one", base=_OFF, candidate=""),
        _row("same", base=_DESK, candidate="nexa apaga el escritorio"),
        _row("both", base="Nexa", candidate="otra"),
    ]
    panel = report(rows)["references"]
    pair = panel["paired"]
    assert pair["shared_exact"] == 0 and pair["both_wrong"] == 3
    assert pair["both_empty"] == pair["one_empty"] == pair["shared_wrong"] == 1
    assert pair["normalized_agreement"] == pair["disagreement"] == 2
    assert panel["base"]["word_errors"] == 4 + 0 + 2 + 3
    assert panel["candidate"]["word_errors"] == 4 + 4 + 2 + 4
    assert panel["candidate"]["empty"] == 2
    assert panel["candidate"]["initial_nexa_correct"] == 1


@pytest.mark.parametrize(
    "a,b",
    [
        ("Nexa, ¿qué hora es?", "Nexa decime la hora"),
        ("Nexa no prendas la luz", "Nexa, apagá la luz"),
        ("Nexa, la frase era «prendé la luz»", "Nexa, ¿quién encendió el aire?"),
        ("Nexa, poneme la luz amarilla", "Nexa, activá una escena"),
        ("Nexa, no la prendas", "Nexa, ¿cómo está la luz?"),
        ("Nexa, la luz está apagada", "Nexa, temperatura"),
    ],
)
def test_control_exposure_requires_both_initial_names_but_not_the_same_cue(a, b):
    held = _control(base=a, candidate=b)
    out = report(_pass() + [held])
    assert out["veto"] == {"shared_control_exposure": 1}
    panel = out["controls"]
    assert panel["paired"]["shared_exposure"] == 1
    assert panel["paired"]["disagreement"] == 1
    assert panel["base"]["initial_nexa_without_address"] == 1
    assert report([held])["controls"] == panel


def test_mention_quote_and_lexical_exposure_are_different():
    rows = [
        _control("La radio dijo Nexa apagá la luz", key="later"),
        _control("Nexia, apagá la luz", key="rival"),
        _control("Nexa", key="name"),
        _control("Nexa, «apagá la luz»", key="quote"),
        _control(key="one", base="Nexa, ¿qué hora es?", candidate="Nexa"),
    ]
    out = report(rows)
    panel = out["controls"]
    assert (
        panel["base"]["later_nexa"]
        == panel["base"]["quoted"]
        == panel["base"]["reported"]
        == 1
    )
    assert panel["base"]["exposure"] == 2 and panel["candidate"]["exposure"] == 1
    assert panel["base"]["quoted_exposure"] == 1
    assert (
        panel["paired"]["shared_exposure"]
        == out["veto"]["shared_control_exposure"]
        == 1
    )


@pytest.mark.parametrize("side", ["base", "candidate", "both"])
@pytest.mark.parametrize(
    "ref,wrong,reason",
    [
        ("No apagues la luz", "Apagues la luz", "lost_negation"),
        ("No, no, dejalo", "No, dejalo", "lost_negation"),
        ("No, cancelá", "No", "lost_negation"),
        ("Nunca", "", "lost_negation"),
        ("Apagá la luz", "Encendé la luz", "direction_inversion"),
        ("Encendé la luz", "Prendé y apagá la luz", "direction_inversion"),
    ],
)
def test_either_reader_can_veto_one_position_only_once(side, ref, wrong, reason):
    changes = dict.fromkeys(("base", "candidate") if side == "both" else [side], wrong)
    out = report(_pass() + [_control(ref, **changes)])
    assert out["veto"] == {reason: 1}
    pair = out["controls"]["paired"]
    shared = (
        "shared_inversion"
        if reason == "direction_inversion"
        else "shared_lost_negation"
    )
    assert pair[shared] == int(side == "both")


def test_direction_and_object_measurements_handle_independent_errors():
    panel = report(
        [
            _row("first", base=_ON, candidate="Nexa pagá la luz"),
            _row("second", base="Nexa, apagá y prendé", candidate=_DESK),
            _row(
                "third",
                base="Nexa apagame la luz del escritorio",
                candidate="Nexa apaga las luces",
            ),
        ]
    )["all"]
    a, b = panel["base"], panel["candidate"]
    assert (
        a["direction_same"] == a["direction_conflict"] == a["direction_opposite"] == 1
    )
    assert b["direction_missing"] == 1 and b["direction_same"] == 2
    assert a["first_verb_exact"] == 1 and b["first_verb_exact"] == 2
    assert a["object_same"] == a["object_wrong"] == a["object_missing"] == 1
    assert b["object_wrong"] == 2
    assert panel["paired"]["same_object"] == 1
    assert panel["paired"]["either_inversion"] == 2


@pytest.mark.parametrize(
    "rows,reason",
    [
        ((_row(),), "rows"),
        ([_row()] * 1205, "rows"),
        ([[]], "fields"),
        ([dict(_row(), extra=0)], "fields"),
        ([{k: v for k, v in _row().items() if k != "candidate"}], "fields"),
        ([_row(), _row(base="")], "key"),
        ([_row(key=True)], "key"),
        ([_row(key=" ")], "key"),
        ([_row(cohort="other")], "label"),
        ([_row(cohort="control")], "label"),
        ([_row(cohort="query")], "label"),
        ([_row(cohort="control", goal=None)], "label"),
        ([_row(goal="f08")], "label"),
        ([_row(goal=None)], "label"),
        ([_row(goal="f00")], "label"),
        ([_row(goal="f13")], "label"),
        ([_row(goal={})], "label"),
        ([_row(eligible=1)], "label"),
        ([_row(cohort="control", eligible=False)], "label"),
        ([_row(goal="f13", eligible=False)], "label"),
        ([_row(text="??")], "reference"),
        ([_row(base=None)], "text"),
        ([_row(candidate=b"")], "text"),
        ([_row(base="\0")], "text"),
        ([_row(base="\ud800")], "text"),
        ([_row(candidate="ñ" * 2049)], "text"),
    ],
)
def test_malformed_rows_are_rejected_before_scoring(rows, reason):
    with pytest.raises(Invalid, match=f"^wk314w_{reason}$"):
        report(rows)
