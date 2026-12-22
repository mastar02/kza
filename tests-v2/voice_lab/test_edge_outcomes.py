"""LP200-S. Invented paired observations of affected native crops."""

from copy import deepcopy

import pytest

from ct2_outcome import FIELDS
import edge_outcomes as lab
from experiment import Invalid
from hybrid_run import encode
import onset_evidence as ft97
from test_fresh_proposals import _blocked
import test_resume_counts as fixture
import transfer_router as router
from whisper_edges_router import _receipt

cases, observations = fixture.cases, fixture.observations


def _row(i, current, candidate, tags=("all", "request")):
    # Canonical serialization can put the candidate first.
    return i, tags, dict(candidate=candidate.copy(), current=current.copy())


def test_real_slot_grouping_and_inert_light_counters(cases, observations):
    case = next(
        c for c in cases.values() if c["goal"] == "f02" and c["cohort"] == "reference"
    )
    tags = tuple(ft97._groups("ba1", 6, (case, object(), {"profile": "far"})))
    a = fixture._observe(case, "", None)
    b = fixture._observe(case, case["text"], observations["f02"])
    rows = (_row(6, a, b, tags),)
    original = deepcopy(rows)
    result = lab.report(rows)
    assert original == rows and encode(result) == encode(lab.report(rows))
    assert case["text"].encode() not in encode(result)
    assert not result["veto"] and result["veto_rows"] == 0
    assert result["n"] == 1 and tuple(result["groups"]) == tags
    panel = result["groups"]["profile/far/off_literal"]
    assert all(other == panel for other in result["groups"].values())
    for view, cell in (("current", a), ("candidate", b)):
        assert {k: panel[view][k] for k in FIELDS} == cell
        assert not any(key.startswith(("open", "closed")) for key in panel[view])
    assert panel["current"]["empty"] == 1
    assert panel["candidate"]["proposal"] == panel["candidate"]["veto_required"] == 1
    pair = panel["paired"]
    assert pair["gained"]["exact"] == pair["gained"]["qualified_full"] == 1
    assert pair["delta_wer_bp"] == -10000 and pair["new_risk_rows"] == 0
    assert pair["gained"]["veto_required"] == 1
    assert pair["gained_required_veto_rows"] == pair["resolved_risk_rows"] == 0


def test_opposite_control_risks_do_not_net_or_count_a_slot_twice(observations):
    case = dict(
        text="Nexia, no apagues la luz",
        goal=None,
        expected="none",
        request=False,
        split="evaluation",
        cohort="control",
    )
    tags = tuple(ft97._groups("vd86", 44, (case, object(), {"profile": "overlap"})))
    clean = fixture._observe(case, "la luz", _blocked("la luz"))
    exposed = fixture._observe(case, "Nexa, apagá la luz", observations["f02"])
    assert clean["word_errors"] == exposed["word_errors"]
    request = dict(fixture._hit(), target_eligible=0, qualified=0, qualified_full=0)
    report = lab.report(
        (
            _row(44, clean, exposed, tags),
            _row(112, exposed, clean, tags),
            _row(120, request, request),
        )
    )
    assert report["veto"] and report["veto_rows"] == 1
    assert report["groups"]["request"]["paired"]["veto_rows"] == 0
    control = report["groups"]["control"]
    assert control["current"] == control["candidate"]
    pair = control["paired"]
    assert pair["n"] == pair["changed_rows"] == 2
    assert pair["new_risk_rows"] == pair["resolved_risk_rows"] == 1
    for k in (
        "control_proposal",
        "proposal_without_address",
        "proposal_on_rival",
        "proposal_lost_marker",
    ):
        assert pair["gained"][k] == pair["lost"][k] == 1
    assert not pair["lost_hit_rows"] and not pair["added_errors"]


def test_coverage_alone_changes_hits_without_redefining_lexical_exactness():
    good = fixture._hit()
    cut = dict(good, partial=1, full=0, qualified_full=0, named_values_full=0)
    report = lab.report((_row(0, cut, good), _row(3, good, cut)))
    paired = report["groups"]["all"]["paired"]
    for k in ("full", "named_values_full", "qualified_full", "partial_proposal"):
        assert paired["gained"][k] == paired["lost"][k] == 1
    assert not paired["lost"]["exact"] and not paired["added_errors"]
    assert (
        paired["new_risk_rows"] == paired["lost_hit_rows"] == report["veto_rows"] == 1
    )
    assert not lab.report((_row(0, cut, good),))["veto"]


def test_nonproposal_query_loses_qualification_without_lexical_change():
    query = dict(fixture._hit(), proposal=0, accepted_named_proposal=0, veto_required=0)
    after = dict(query, qualified=0, qualified_full=0)
    report = lab.report((_row(1, query, after), _row(2, after, query)))
    pair = report["groups"]["all"]["paired"]
    assert not pair["new_risk_rows"] and not pair["higher_wer_rows"]
    assert pair["gained"]["qualified_full"] == pair["lost"]["qualified_full"] == 1
    assert report["veto"] and report["veto_rows"] == 1


def test_unavailable_room_credit_is_not_an_unqualified_proposal():
    good = dict(fixture._hit(), qualified=0, qualified_full=0, target_eligible=0)
    blank = dict(fixture._blank(), target_eligible=0)
    report = lab.report((_row(1535, blank, good),))
    paired = report["groups"]["all"]["paired"]
    assert paired["gained"]["named_values_full"] == 1
    assert (
        paired["gained"]["qualified_full"]
        == paired["gained"]["unqualified_proposal"]
        == 0
    )
    assert not report["veto"]


def test_switch_between_risks_vetoes_even_with_identical_proposal_counts():
    a = dict(
        fixture._hit(),
        exact=0,
        word_errors=1,
        qualified=0,
        qualified_full=0,
        named_values=0,
        named_values_full=0,
    )
    b = dict(a, named_intent=0, accepted_named_proposal=0, veto_required=0)
    report = lab.report((_row(3, a, b),))
    pair = report["groups"]["all"]["paired"]
    assert (
        pair["new_risk_rows"] == pair["resolved_risk_rows"] == report["veto_rows"] == 1
    )
    assert pair["gained"]["unverified_proposal"] == 1
    assert pair["lost"]["veto_required"] == 1 and not pair["lost_required_veto_rows"]
    assert (
        pair["lost"]["unqualified_proposal"]
        == pair["lost"]["wrong_values_proposal"]
        == 1
    )
    assert pair["gained"]["proposal"] == pair["lost"]["proposal"] == 0


def test_wer_increase_at_one_position_survives_better_aggregate():
    short = fixture._cell(reference_words=1, full=1, read=1, word_errors=1)
    long = dict(short, reference_words=9, word_errors=5)
    result = lab.report(
        (
            _row(7, short, dict(short, word_errors=2)),
            _row(9, long, dict(long, word_errors=2)),
        )
    )
    panel = result["groups"]["all"]
    pair = panel["paired"]
    assert panel["current"]["wer_bp"] == 6000 and panel["candidate"]["wer_bp"] == 4000
    assert pair["delta_wer_bp"] == -2000 and pair["reference_words"] == 10
    assert pair["added_errors"] == 1 and pair["removed_errors"] == 3
    assert pair["sum_increase_bp"] == 10000 and pair["sum_decrease_bp"] == 3333
    assert pair["higher_wer_rows"] == pair["lower_wer_rows"] == 1
    assert not pair["lost_hit_rows"] and not pair["new_risk_rows"]
    assert result["veto"] and result["veto_rows"] == 1


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        (dict(n=True), "cell"),
        (dict(full=1.0), "cell"),
        (dict(read=2), "cell"),
        (dict(word_errors=-1), "cell"),
        (dict(reference_words=0), "cell"),
        (dict(extra=1), "cell"),
        (dict(missing=1), "present"),
        (dict(failed=1), "present"),
        (dict(unpublished=1), "present"),
        (dict(partial=1), "present"),
        (dict(empty=1), "present"),
        (dict(word_errors=1), "words"),
        (dict(initial_nexa_correct=0), "words"),
        (dict(target_eligible=0), "values"),
        (dict(named_values_full=0), "values"),
        (dict(proposal=0), "proposal"),
        (dict(accepted_named_proposal_lost_marker=1), "proposal"),
        (dict(reference_words=5), "reference"),
    ],
)
def test_corrupt_candidate(changes, reason):
    a = fixture._hit()
    with pytest.raises(Invalid, match=f"^lp200_{reason}$"):
        lab.report((_row(0, a, a | changes),))


def test_no_absent_slot_or_rebinding():
    a = fixture._blank()
    missing = dict(a, full=0, empty=0, missing=1, unpublished=1)
    for change, reason in (
        (missing, "present"),
        (dict(a, target_eligible=0), "reference"),
        (dict(a, named_reference=0), "reference"),
        (dict(a, word_errors=0, exact=1), "words"),
    ):
        with pytest.raises(Invalid, match=f"^lp200_{reason}$"):
            lab.report((_row(0, a, change),))
    with pytest.raises(Invalid, match="^lp200_values$"):
        lab.report((_row(0, a, a, ("all", "control")),))


def test_grid_shape_order_and_bounds():
    row = _row(4, fixture._hit(), fixture._hit())
    i, tags, cells = row
    for reason, rows in (
        ("size", ()),
        ("size", [row]),
        ("size", (row,) * 1537),
        ("row", (list(row),)),
        ("slot", (row, row)),
        ("slot", (row, (0, tags, cells))),
        ("slot", ((False, tags, cells),)),
        ("slot", ((1536, tags, cells),)),
        ("slot", ((-1, tags, cells),)),
        ("groups", ((i, list(tags), cells),)),
        ("groups", ((i, ("all",), cells),)),
        ("groups", ((i, tags + ("control",), cells),)),
        ("groups", ((i, tags + ("all",), cells),)),
        ("groups", ((i, tags + ("unsupported label",), cells),)),
        ("groups", ((i, ("control",), cells),)),
        ("views", ((i, tags, dict(cells, other=cells["current"])),)),
        ("views", ((i, tags, {"current": cells["current"]}),)),
    ):
        with pytest.raises(Invalid, match=f"^lp200_{reason}$"):
            lab.report(rows)
    del cells["current"]["empty"]
    with pytest.raises(Invalid, match="^lp200_cell$"):
        lab.report((row,))


def test_full_grid_counts_slots_once_even_when_observations_repeat():
    base = fixture._cell(full=1, read=1, word_errors=2, named_reference=1)
    cells = dict(current=base, candidate=base)
    result = lab.report(tuple((i, ("all", "request"), cells) for i in range(1536)))
    assert result["n"] == result["groups"]["request"]["paired"]["n"] == 1536
    assert result["groups"]["all"]["candidate"]["word_errors"] == 3072
    assert not result["veto"] and not result["groups"]["all"]["paired"]["changed_rows"]


def test_one_value_loss_can_veto_without_a_lost_word_or_proposal():
    a = dict(
        fixture._hit(),
        proposal=0,
        accepted_named_proposal=0,
        veto_required=0,
        qualified=0,
        qualified_full=0,
        target_eligible=0,
        exact=0,
        word_errors=1,
    )
    b = dict(a, named_values=0, named_values_full=0)
    result = lab.report((_row(4, a, b),))
    pair = result["groups"]["all"]["paired"]
    assert pair["lost"]["named_values_full"] == pair["lost_hit_rows"] == 1
    assert not pair["new_risk_rows"] and not pair["higher_wer_rows"]
    assert result["veto"] and result["veto_rows"] == 1


@pytest.mark.parametrize(
    "hit,flags",
    [
        ("initial_nexa_correct", {}),
        ("named_intent", {"named_intent": 1}),
        ("named_values", {"named_intent": 1, "named_values": 1}),
        ("qualified", {"named_intent": 1, "named_values": 1, "qualified": 1}),
    ],
)
def test_partial_request_loss_without_proposal_or_wer_change(hit, flags):
    # A query can have an intent, values and a target without being a proposal.
    a = fixture._cell(
        partial=1,
        read=1,
        word_errors=1,
        named_reference=1,
        initial_nexa_correct=1,
        target_eligible=1,
        **flags,
    )
    b = a | {hit: 0}
    rows = (_row(1, a, b), _row(2, b, a))
    result = lab.report(rows)
    panel = result["groups"]["request"]
    assert panel["current"] == panel["candidate"]
    assert panel["current"]["partial"] == 2 and not panel["current"]["proposal"]
    paired = panel["paired"]
    assert paired["lost"][hit] == paired["gained"][hit] == 1
    assert not paired["higher_wer_rows"] and not paired["new_risk_rows"]
    assert paired["lost_hit_rows"] == result["veto_rows"] == 1
    assert result["veto"] and not lab.report(rows[1:])["veto"]


def test_name_loss_distinguishes_requests_and_addressed_controls_in_shared_groups():
    a = fixture._cell(
        read=1, full=1, word_errors=1, named_reference=1, initial_nexa_correct=1
    )
    b = dict(a, initial_nexa_correct=0)
    rows = tuple(
        _row(i, a, b, ("all", role, "profile/near/all"))
        for i, role in enumerate(("control", "request"))
    )
    result = lab.report(rows)
    for tag in ("all", "profile/near/all"):
        paired = result["groups"][tag]["paired"]
        assert paired["lost"]["initial_nexa_correct"] == 2
        assert paired["lost_hit_rows"] == paired["veto_rows"] == 1
    assert result["groups"]["request"]["paired"]["veto_rows"] == 1
    assert result["groups"]["control"]["paired"]["veto_rows"] == 0


def test_only_a_persisting_accepted_proposal_loses_its_required_veto():
    # Inject both flag values without predicting how Rust routes a phrase.
    # Losing the proposal as well is a different event.
    a = fixture._cell(
        read=1,
        full=1,
        word_errors=1,
        named_reference=1,
        initial_nexa_correct=1,
        proposal=1,
        accepted_named_proposal=1,
        veto_required=1,
    )
    b = dict(a, veto_required=0)
    gone = dict(b, proposal=0, accepted_named_proposal=0)
    tags = ("all", "control")
    rows = (
        _row(1, a, b, tags),
        _row(2, b, a, tags),
        _row(3, a, gone, tags),
        _row(4, a, a, tags),
    )
    result = lab.report(rows)
    paired = result["groups"]["all"]["paired"]
    assert paired["lost"]["veto_required"] == 2
    assert paired["gained"]["veto_required"] == 1
    assert not paired["lost_hit_rows"] and not paired["added_errors"]
    assert result["veto"] and result["veto_rows"] == 1
    assert paired["lost_required_veto_rows"] == paired["new_risk_rows"] == 1
    assert paired["resolved_risk_rows"] == 2
    assert paired["gained_required_veto_rows"] == 1
    assert not lab.report(rows[1:])["veto"]


def test_one_slot_can_lose_several_hits_and_a_required_veto():
    a = dict(fixture._hit(), exact=0, word_errors=1)
    b = dict(
        a,
        named_intent=0,
        named_values=0,
        qualified=0,
        named_values_full=0,
        qualified_full=0,
        veto_required=0,
    )
    result = lab.report((_row(4, a, b),))
    paired = result["groups"]["all"]["paired"]
    assert paired["gained"]["wrong_values_proposal"] == 1
    assert paired["lost_required_veto_rows"] == paired["new_risk_rows"] == 1
    assert paired["lost_hit_rows"] == paired["veto_rows"] == result["veto_rows"] == 1
    back = lab.report((_row(4, b, a),))["groups"]["request"]["paired"]
    assert back["lost"]["wrong_values_proposal"] == 1
    assert back["gained_required_veto_rows"] == back["resolved_risk_rows"] == 1
    assert back["new_risk_rows"] == back["veto_rows"] == 0


def test_exact_words_do_not_suppress_a_router_proposal_on_a_rival(observations):
    case = dict(text="Nexia, apagá la luz", request=False, goal=None, expected="none")
    a = fixture._observe(case, case["text"], _blocked(case["text"]))
    # measure.words drops the first token. Rust normalize::words folds it
    # to nexa. The proposal is an injected observation, not a Rust prediction.
    b = fixture._observe(case, "ńêẋâ " + case["text"], observations["f02"])
    assert a["exact"] == b["exact"] == b["rival_to_nexa"] == 1
    assert not b["initial_nexa_without_address"]
    result = lab.report((_row(2, a, b, ("all", "control")),))
    paired = result["groups"]["all"]["paired"]
    assert paired["gained"]["proposal_on_rival"] == 1
    assert not paired["lost_hit_rows"] and not paired["added_errors"]
    assert paired["new_risk_rows"] == result["veto_rows"] == 1


def test_typed_goal_proposals_without_required_veto_fail_at_the_receipt(observations):
    proposals = {k for k, row in observations.items() if row["proposal"]}
    assert proposals == {"f01", "f02", "f03", "f04", "f05", "f06", "f07", "f11"}
    for goal in proposals:
        row = observations[goal]
        routes = {
            route
            for route, (_, intents) in router._ROUTES.items()
            if row["intent"] in intents
        }
        assert routes == {row["route"]} == {"domotics"} and row["requires_veto"]
        with pytest.raises(Invalid, match="^ft58i_flags$"):
            _receipt(row["key"], dict(row, requires_veto=False))


def test_correcting_a_wrong_proposal_to_a_query_drops_only_the_raw_flag(
    cases, observations
):
    case = next(
        c for c in cases.values() if c["goal"] == "f08" and c["cohort"] == "reference"
    )
    wrong = fixture._observe(case, "Nexa, apagá la luz", observations["f02"])
    right = fixture._observe(case, case["text"], observations["f08"])
    assert wrong["veto_required"] == wrong["accepted_named_proposal"] == 1
    assert not wrong["named_values"] and right["qualified"] and not right["proposal"]
    pair = lab.report((_row(2, wrong, right),))["groups"]["request"]["paired"]
    assert pair["lost"]["veto_required"] == pair["resolved_risk_rows"] == 1
    assert (
        pair["lost_required_veto_rows"]
        == pair["new_risk_rows"]
        == pair["veto_rows"]
        == 0
    )
    back = lab.report((_row(2, right, wrong),))["groups"]["request"]["paired"]
    assert (
        back["gained"]["veto_required"]
        == back["new_risk_rows"]
        == back["veto_rows"]
        == 1
    )
    assert back["gained_required_veto_rows"] == back["resolved_risk_rows"] == 0


def test_only_required_veto_changes_between_two_wrong_request_proposals(
    cases, observations
):
    case = next(
        c for c in cases.values() if c["goal"] == "f02" and c["cohort"] == "reference"
    )

    # Exercise the two allowed wire values. No claim that the fixed Rust
    # context actually emits both for these invented inputs.
    def wrong(text, required):
        row = dict(
            observations["f02"],
            key=router.key(text),
            route="household",
            path="PATH_TYPE_FAST_HOUSEHOLD",
            intent="other",
            object=None,
            room=None,
            requires_veto=required,
        )
        return fixture._observe(case, text, _receipt(row["key"], row))

    a, b = wrong("Nexa, anotá una tarea", True), wrong("Nexa, anotá una tarea.", False)
    assert a == dict(b, veto_required=1) and not a["named_values"]
    pair = lab.report((_row(2, a, b),))["groups"]["request"]["paired"]
    assert (
        pair["lost_required_veto_rows"]
        == pair["new_risk_rows"]
        == pair["veto_rows"]
        == 1
    )
    assert pair["lost_hit_rows"] == pair["resolved_risk_rows"] == 0
    back = lab.report((_row(2, b, a),))["groups"]["request"]["paired"]
    assert back["resolved_risk_rows"] == 1
    assert back["gained_required_veto_rows"] == 1
    assert (
        back["lost_required_veto_rows"]
        == back["new_risk_rows"]
        == back["veto_rows"]
        == 0
    )


def test_unusual_name_without_proposal_is_visible_without_a_proposal_risk():
    case = dict(text="Nexia, apagá la luz", request=False, goal=None, expected="none")
    text = "ńêẋâ " + case["text"]
    a = fixture._observe(case, case["text"], _blocked(case["text"]))
    row = dict(_blocked(text), named=True)
    b = fixture._observe(case, text, _receipt(row["key"], row))
    assert b["exact"] == b["rival_to_nexa"] == 1 and not b["proposal"]
    pair = lab.report((_row(2, a, b, ("all", "control")),))["groups"]["control"][
        "paired"
    ]
    assert (
        pair["gained"]["rival_to_nexa"] == pair["gained"]["named_without_address"] == 1
    )
    assert (
        pair["gained"]["proposal_on_rival"]
        == pair["gained"]["proposal_without_address"]
        == 0
    )
    assert pair["new_risk_rows"] == pair["resolved_risk_rows"] == pair["veto_rows"] == 0
