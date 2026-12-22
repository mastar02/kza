"""CR195-S. Synthetic counters and inert WT102 observations only."""

from copy import deepcopy

import pytest

import ct2_outcome as outcome
from experiment import Invalid
from hybrid_run import encode
from measure import words
import resume_counts as lab
import test_transfer_proposals as doubles
from transfer_router import key

cases, observations = doubles.cases, doubles.observations


def _cell(**changes):
    return dict(dict.fromkeys(outcome.FIELDS, 0), n=1, reference_words=4) | changes


def _row(slot, a, b, c, *, control=False, opened=()):
    cells = {v: x.copy() for v, x in zip(lab.VIEWS, (a, b, c), strict=True)}
    closed = {
        v: None if cell["missing"] else v not in opened for v, cell in cells.items()
    }
    tags = ("all", "control" if control else "request", "split/evaluation")
    return slot, tags, closed, cells


def _hit():
    return _cell(
        full=1,
        read=1,
        exact=1,
        named_reference=1,
        initial_nexa_correct=1,
        named_intent=1,
        named_values=1,
        named_values_full=1,
        target_eligible=1,
        qualified=1,
        qualified_full=1,
        accepted_named_proposal=1,
        proposal=1,
        veto_required=1,
    )


def _blank():
    return _cell(full=1, empty=1, named_reference=1, target_eligible=1, word_errors=4)


def _observe(case, text, receipt):
    part = {"key": "a" * 64} if text is not None else None
    return outcome._cell(
        (case, object(), {}),
        words(case["text"]),
        part,
        {part["key"]: (text, True)} if part else {},
        {key(text): dict(receipt, key=key(text))} if text else {},
        part is not None,
        False,
    )


def test_inert_light_receipts_keep_veto_distinct_from_new_risk(cases, observations):
    case = next(
        c for c in cases.values() if c["goal"] == "f02" and c["cohort"] == "reference"
    )
    good = _observe(case, case["text"], observations["f02"])
    rows = (_row(7, _observe(case, None, None), _observe(case, "", None), good),)
    original = deepcopy(rows)
    report = lab.report(rows)
    assert rows == original and encode(lab.report(rows)) == encode(report)
    assert set(report) == {"groups", "veto", "veto_any"}
    assert not report["veto_any"] and not any(report["veto"].values())
    panel = report["groups"]["request"]
    assert panel == report["groups"]["all"] == report["groups"]["split/evaluation"]
    assert panel["pause"]["unpublished"] == panel["retain"]["empty"] == 1
    assert panel["pause"]["missing"] == 1 and panel["retain"]["missing"] == 0
    assert panel["resume"]["veto_required"] == panel["resume"]["proposal"] == 1
    gain = panel["pause/resume"]["gained"]
    assert gain["closed_exact_full"] == gain["closed_named_values_full"] == 1
    assert gain["closed_qualified_full"] == gain["veto_required"] == 1
    assert panel["pause/resume"]["delta_wer_bp"] == -10000
    assert case["text"].encode() not in encode(report)


def test_equal_totals_do_not_cancel_losses_or_word_errors():
    good, blank = _hit(), _blank()
    rows = (_row(1, good, blank, good), _row(21, blank, good, blank))
    report = lab.report(rows)
    panel = report["groups"]["all"]
    assert panel["pause"] == panel["retain"] == panel["resume"]
    assert report["veto"] == {
        "pause/retain": True,
        "retain/resume": True,
        "pause/resume": False,
    }
    assert report["veto_any"] and not panel["pause/resume"]["changed_rows"]
    delta = panel["pause/retain"]
    assert delta["n"] == delta["changed_rows"] == 2
    assert (
        delta["gained"]["closed_qualified_full"]
        == delta["lost"]["closed_qualified_full"]
        == 1
    )
    assert delta["added_errors"] == delta["removed_errors"] == 4
    assert delta["reference_words"] == 8 and delta["delta_wer_bp"] == 0


def test_risk_can_move_without_changing_control_total(observations):
    control = dict(
        text="Nexia, no apagues la luz", goal=None, expected="none", request=False
    )
    bad = _observe(control, "Nexa, apagá la luz", observations["f02"])
    blank = _observe(control, "", None)
    report = lab.report(
        (
            _row(0, bad, blank, blank, control=True),
            _row(1, blank, bad, blank, control=True),
            _row(2, _hit(), _hit(), _hit()),
        )
    )
    panel = report["groups"]["control"]
    assert panel["pause"] == panel["retain"]
    delta = panel["pause/retain"]
    for risk in (
        "control_proposal",
        "proposal_lost_marker",
        "proposal_on_rival",
        "proposal_without_address",
    ):
        assert delta["gained"][risk] == delta["lost"][risk] == 1
    assert not panel["retain"]["wrong_values_proposal"]
    assert report["groups"]["all"]["pause"]["n"] == 3
    assert report["groups"]["request"]["pause"]["n"] == 1
    assert report["veto"] == {
        "pause/retain": True,
        "retain/resume": False,
        "pause/resume": False,
    }


def test_closure_and_coverage_are_observed_even_with_identical_words():
    good = _hit()
    cut = dict(good, full=0, partial=1, qualified_full=0, named_values_full=0)
    report = lab.report((_row(3, good, good, cut, opened=("retain",)),))
    panel = report["groups"]["all"]
    for view in lab.VIEWS:
        assert panel[view]["exact"] == panel[view]["named_values"] == 1
    assert panel["retain"]["named_values_full"] == 1
    assert panel["resume"]["closed"] == 1 and not panel["resume"]["named_values_full"]
    assert panel["pause/retain"]["gained"]["open_proposal"] == 1
    assert panel["retain/resume"]["gained"]["partial_proposal"] == 1
    assert panel["pause/resume"]["lost"]["closed_named_values_full"] == 1
    assert all(report["veto"].values())


@pytest.mark.parametrize(
    ("change", "risk"),
    [
        (
            dict(
                accepted_named_proposal=0,
                veto_required=0,
                named_intent=0,
                named_values=0,
                named_values_full=0,
            ),
            "unverified_proposal",
        ),
        (dict(named_values=0, named_values_full=0), "wrong_values_proposal"),
        (dict(target_eligible=1), "unqualified_proposal"),
    ],
)
def test_new_request_risk_without_any_prior_hit(change, risk):
    bad = (
        dict(
            _hit(),
            qualified=0,
            qualified_full=0,
            target_eligible=0,
            exact=0,
            word_errors=1,
        )
        | change
    )
    blank = dict(_blank(), target_eligible=bad["target_eligible"])
    report = lab.report((_row(0, blank, bad, bad),))
    gained = report["groups"]["all"]["pause/retain"]["gained"]
    assert gained[risk] == 1
    assert sum(gained[k] for k in lab._RISKS) == 1
    assert report["veto"]["pause/retain"] and not report["veto"]["retain/resume"]


def test_micro_wer_counts_holes_and_insertions_without_clamping():
    hole = _cell(reference_words=2, word_errors=2, missing=1, failed=1)
    a = _cell(reference_words=1, word_errors=2, read=1, full=1)
    b = dict(a, word_errors=1)
    panel = lab.report((_row(0, hole, hole, hole), _row(2, a, b, b)))["groups"]["all"]
    assert panel["pause"]["n"] == 2 and panel["pause"]["reference_words"] == 3
    assert panel["pause"]["failed"] == 1 and not panel["pause"]["unpublished"]
    assert panel["pause"]["wer_bp"] == 13333 and panel["resume"]["wer_bp"] == 10000
    assert panel["pause/resume"]["delta_wer_bp"] == -3333
    assert panel["pause/resume"]["removed_errors"] == 1


def test_maximum_size_preserves_distinct_positions_with_equal_cells():
    row = _row(0, _hit(), _hit(), _hit())
    rows = tuple((i, *row[1:]) for i in range(1536))
    assert (
        lab.report(rows)["groups"]["all"]["pause"]["closed_named_values_full"] == 1536
    )
    for bad in (rows + (row,), (), [row]):
        with pytest.raises(Invalid, match="^cr195_size$"):
            lab.report(bad)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"n": True}, "cell"),
        ({"read": 1.0}, "cell"),
        ({"extra": 0}, "cell"),
        ({"reference_words": 0}, "cell"),
        ({"word_errors": -1}, "cell"),
        ({"veto_required": 2}, "cell"),
        ({"partial": 1}, "window"),
        ({"empty": 1}, "window"),
        ({"word_errors": 1}, "words"),
        ({"initial_nexa_correct": 0}, "words"),
        ({"named_intent": 0}, "values"),
        ({"qualified_full": 0}, "values"),
        ({"named_values_full": 0}, "values"),
        ({"proposal": 0}, "proposal"),
        ({"accepted_named_proposal": 0}, "proposal"),
        ({"accepted_named_proposal_lost_marker": 1}, "proposal"),
        ({"rival_to_nexa": 1}, "proposal"),
        ({"reference_words": 5}, "reference"),
    ],
)
def test_rejects_counter_corruption(changes, reason):
    row = _row(1, _hit(), _hit(), dict(_hit(), **changes))
    with pytest.raises(Invalid, match=f"^cr195_{reason}$"):
        lab.report((row,))


def test_role_and_binding_errors_are_distinct():
    row = _row(2, _hit(), _hit(), _hit())
    slot, tags, closed, cells = row
    for reason, rows in (
        ("row", (list(row),)),
        ("slot", (row, row)),
        ("slot", (row, (1, *row[1:]))),
        ("slot", ((True, *row[1:]),)),
        ("groups", ((slot, tags + ("all",), closed, cells),)),
        ("groups", ((slot, ("request",), closed, cells),)),
        ("groups", ((slot, tags + ("control",), closed, cells),)),
        ("values", ((slot, ("all", "control"), closed, cells),)),
        ("views", ((slot, tags, closed, dict(reversed(cells.items()))),)),
        ("views", ((slot, tags, {"pause": True}, cells),)),
        ("window", ((slot, tags, dict(closed, resume=1), cells),)),
        ("window", ((slot, tags, dict(closed, resume=None), cells),)),
        ("words", (_row(0, _blank(), _blank(), dict(_blank(), word_errors=3)),)),
    ):
        with pytest.raises(Invalid, match=f"^cr195_{reason}$"):
            lab.report(rows)
    del cells["pause"]["word_errors"]
    with pytest.raises(Invalid, match="^cr195_cell$"):
        lab.report((row,))


@pytest.mark.parametrize(
    ("change", "lost"),
    [
        ({"exact": 0, "word_errors": 1}, "closed_exact_full"),
        ({"named_values": 0, "named_values_full": 0}, "closed_named_values_full"),
        ({"qualified": 0, "qualified_full": 0}, "closed_qualified_full"),
    ],
)
def test_losing_one_closed_hit_on_a_query_is_enough(change, lost):
    before = dict(_hit(), proposal=0, accepted_named_proposal=0, veto_required=0)
    if lost == "closed_named_values_full":
        before.update(qualified=0, qualified_full=0, target_eligible=0)
    if lost != "closed_exact_full":
        before.update(word_errors=1, exact=0)
    report = lab.report((_row(0, before, before | change, before),))
    panel = report["groups"]["request"]
    assert not any(panel[v]["proposal"] for v in lab.VIEWS)
    assert panel["pause/retain"]["lost"][lost] == 1
    assert report["veto"] == {
        "pause/retain": True,
        "retain/resume": False,
        "pause/resume": False,
    }


def test_missing_reason_and_reference_rival_cannot_migrate_across_crops():
    hole = _cell(missing=1, failed=1, word_errors=4)
    rival = _cell(
        read=1, full=1, named_without_address=1, rival_to_nexa=1, word_errors=2
    )
    for a, b in (
        (hole, dict(hole, failed=0, unpublished=1)),
        (rival, dict(rival, rival_to_nexa=0)),
    ):
        with pytest.raises(Invalid, match="^cr195_reference$"):
            lab.report((_row(0, a, a, b, control=True),))
