"""FT58-S. Synthetic manifests and categorical doubles of the Rust observations."""

import pytest

import function_journey as fj
from test_boundary_trace import _manifest
from test_transfer_router import _json, _row
from transfer_proposals import match, qualified_match, same
import transfer_router as router


@pytest.fixture(scope="module")
def cases():
    return fj._matrix([c for split in fj.SPLITS for c in _manifest(split)])[0]


@pytest.fixture(scope="module")
def observations(cases):
    refs = {c["goal"]: c for c in cases.values() if c["cohort"] == "reference"}
    # Build the observed FT58-I categories independently of the comparison table.
    shorthand = dict(room_only=True, targeted=True)
    lookup = dict(proposal=False, reading=True, object=None, room=None)
    clock = dict(route="time", path="PATH_TYPE_FAST_TIME")
    weather = dict(route="weather", path="PATH_TYPE_FAST_WEATHER")
    # home_state_query resolved this read after the initial route.
    state = dict(
        route="slow_llm",
        path="PATH_TYPE_SLOW_LLM",
        proposal=False,
        reading=True,
        requires_veto=False,
    )
    scene = dict(
        route="home_clarification",
        room=None,
        object="scene",
        proposal=False,
        abstain=True,
    )
    facts = {
        "f01": dict(intent="light_on"),
        "f02": dict(intent="light_off"),
        "f03": dict(intent="room_on", **shorthand),
        "f04": dict(intent="room_off", **shorthand),
        "f05": dict(intent="room_on", **shorthand),
        "f06": dict(intent="yellow", color="yellow"),
        "f07": dict(intent="brightness", percent=40),
        "f08": dict(intent="light_state", **state),
        "f09": dict(intent="time", **clock, **lookup),
        "f10": dict(intent="temperature", **weather, **lookup),
        "f11": dict(intent="ask_climate", object="climate"),
        "f12": dict(intent="ask_scene", **scene),
    }
    result = {}
    for goal, fact in facts.items():
        key = router.key(refs[goal]["text"])
        result[goal] = router._receipt(_json(_row(key) | fact), key)
    return result


def test_all_references_variants_and_controls_against_all_projections(
    cases, observations
):
    assert len(cases) == 1204 and len(observations) == 12
    assert sum(c["cohort"] == "control" for c in cases.values()) == 982
    for case in cases.values():
        goal = case["goal"]
        for candidate, row in observations.items():
            equivalent = goal == candidate or {goal, candidate} == {"f03", "f05"}
            assert match(case, row) is equivalent
            assert qualified_match(case, row) is equivalent
    for goal, a in observations.items():
        for other, b in observations.items():
            assert same(a, b) is (goal == other or {goal, other} == {"f03", "f05"})


def test_category_only_is_independent_of_admission_or_surface(cases, observations):
    row = observations["f02"]
    assert same(row, dict(reversed(row.items())))
    variant = cases["holdout-0-001-0"]
    for k, v in dict(
        key="0" * 64,
        named=False,
        path="PATH_TYPE_REJECTED",
        route="rejected",
        accepted=False,
        requires_veto=False,
    ).items():
        # Deliberately vary one metadata field after validation. Neither function
        # performs the provider's consistency checks or a wake/permission check.
        changed = row | {k: v}
        assert match(variant, changed) and same(row, changed)
    assert match(variant | {"text": "unrelated fixture", "named": False}, row)


def test_invalid_reference_never_changes_a_control_into_a_goal(cases, observations):
    case = cases["tune-0-001-0"]
    for edit in (
        dict(request=False),
        dict(request=1),
        dict(goal="f01"),
        dict(goal=None),
        dict(expected="other"),
        dict(control="withdrawal"),
        dict(cohort="control"),
        dict(room="living"),
    ):
        assert not match(case | edit, observations["f02"])


def test_all_destination_and_role_fields_matter(cases, observations):
    case = cases["tune-0-001-0"]
    a = observations["f02"]
    for k, v in dict(
        intent="light_on",
        object="climate",
        room="living",
        room_only=True,
        targeted=True,
        explicit_room=True,
        percent=0,
        color="other",
        other_slots=True,
        reading=True,
        proposal=False,
        abstain=True,
    ).items():
        b = a | {k: v}
        assert not match(case, b)
        assert not same(a, b) and not same(b, a)


def test_mixed_slot_room_alias_and_reading_never_receive_partial_credit(
    cases, observations
):
    refs = {c["goal"]: c for c in cases.values() if c["cohort"] == "reference"}
    for goal, edit in [
        ("f01", dict(targeted=True)),  # room qualifier or individual fixture
        ("f02", dict(room=None)),
        ("f02", dict(room="other")),
        ("f03", dict(targeted=False)),
        ("f04", dict(room_only=False)),
        ("f05", dict(room="cocina")),
        ("f06", dict(color="other")),
        ("f06", dict(percent=40)),
        ("f07", dict(percent=39)),
        ("f07", dict(percent=41)),
        ("f07", dict(color="yellow")),
        ("f07", dict(percent=40.0)),
        ("f08", dict(room="hall")),
        ("f08", dict(reading=False, abstain=True)),
        ("f09", dict(intent="other", reading=False, abstain=True)),  # date
        ("f10", dict(room="escritorio")),  # indoor, not outside
        ("f10", dict(intent="other", reading=False, abstain=True)),  # forecast
        ("f11", dict(other_slots=True)),
        ("f11", dict(proposal=False, abstain=True)),
        ("f12", dict(proposal=True, abstain=False)),
        ("f12", dict(object=None)),
    ]:
        row = observations[goal]
        changed = row | edit
        assert not same(changed, row) and not match(refs[goal], changed)
        assert not qualified_match(refs[goal], changed)


def test_equal_misses_are_not_successes(cases, observations):
    date = observations["f09"] | dict(intent="other", reading=False, abstain=True)
    forecast = observations["f10"] | dict(intent="other", reading=False, abstain=True)
    assert same(date, forecast)
    assert not any(
        match(case, date) or match(case, forecast) for case in cases.values()
    )


def test_no_coercion_missing_or_extra_semantic_fields(cases, observations):
    row = observations["f02"]
    for changed in [
        row | dict(room_only=0),
        row | dict(proposal=1),
        row | dict(percent=False),
        row | dict(room=[]),
        row | dict(intent="custom"),
        row | dict(answer="off"),
        {k: v for k, v in row.items() if k != "object"},
    ]:
        assert not match(cases["tune-0-001-0"], changed)
        assert not same(row, changed) and not same(changed, changed)


def test_explicit_room_extends_only_four_lighting_goals(cases, observations):
    for goal, base in observations.items():
        scoped = base | dict(targeted=True, explicit_room=True)
        fixture = base | dict(targeted=True, explicit_room=False)
        assert not same(scoped, base) and not same(scoped, fixture)
        assert same(scoped, scoped.copy())
        eligible = goal in {"f01", "f02", "f06", "f07"}
        if eligible:
            assert router._receipt(_json(scoped), scoped["key"]) == scoped
        for case in cases.values():
            assert not match(case, scoped)
            assert qualified_match(case, scoped) is (eligible and case["goal"] == goal)
            if eligible:
                assert not qualified_match(case, fixture)


def test_explicit_room_never_repairs_other_slots_or_destination(cases, observations):
    refs = {c["goal"]: c for c in cases.values() if c["cohort"] == "reference"}
    for goal in ("f01", "f02", "f06", "f07"):
        scoped = observations[goal] | dict(targeted=True, explicit_room=True)
        assert qualified_match(refs[goal], scoped)
        for edit in (
            dict(targeted=False),
            dict(room=None),
            dict(room="other"),
            dict(room="living"),
            dict(room_only=True),
            dict(object="scene"),
            dict(other_slots=True),
            dict(color="other"),
            dict(percent=41),
            dict(explicit_room=1),
            dict(reading=True, proposal=False),
        ):
            assert not qualified_match(refs[goal], scoped | edit)
