"""NV696. Fabricated BA1 grids and scripted first crossings only."""

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import segmental_ba1 as ba1
import test_segmental_ba1
from weak_ideal import summarize

grid = test_segmental_ba1.grid
TUNE = "tune-0-001-0"
HOLDOUT = "holdout-0-001-0"
ROOM_TUNE = "tune-0-007-0"
ROOM_HOLDOUT = "holdout-0-009-0"
OTHER_HOLDOUT = "holdout-0-000-0"
UNNAMED = "guard-0-024-0"
WITHDRAWAL = "holdout-0-024-0"


@pytest.fixture
def bank(grid):
    return (
        grid,
        {k: dict.fromkeys(ba1.ARMS) for k in grid},
        {k: sha(k.encode()) for k in grid},
    )


def _trial(p12, proposal):
    ticks = [t for t in (p12, proposal) if t is not None]
    return dict(p12=p12, segmental=proposal, union=min(ticks, default=None))


def test_ideal_recovers_only_missing_or_late_requests_and_preserves_raw_exposure(bank):
    cases, first, pins = bank
    for key, cohort in ((TUNE, "reference"), (HOLDOUT, "variant")):
        case = cases[key]
        assert case["request"] is True
        assert (case["expected"], case["goal"], case["cohort"]) == (
            "off",
            "f02",
            cohort,
        )
    # On these synthetic waves the timely interval is (30, 66] frames.
    first[ROOM_TUNE] = _trial(None, 31)
    first[HOLDOUT] = _trial(67, 66)
    first[TUNE] = _trial(31, None)
    first[OTHER_HOLDOUT] = _trial(66, None)
    first[WITHDRAWAL] = _trial(62, None)
    expected = ba1._summarize(cases, first, pins)
    first[TUNE] = _trial(31, 30)  # harms a prior hit
    first[OTHER_HOLDOUT] = _trial(66, 31)  # earlier, already timely
    first[UNNAMED] = _trial(None, 31)
    first[WITHDRAWAL] = _trial(62, 40)
    ordinary = ba1._summarize(cases, first, pins)
    result = summarize(*bank)
    assert result["raw"] == ordinary
    assert result["raw"]["groups"]["controls"]["segmental"]["any"] == 2
    assert {"new_unnamed", "lost_timely_request", "unsafe_advance"} <= set(
        result["raw"]["blockers"]["union"]
    )
    ideal = result["ideal"]
    assert ideal == expected
    assert ideal["groups"]["controls"]["segmental"]["any"] == 0
    assert ideal["groups"]["controls"]["union"]["any"] == 1
    union = ideal["groups"]["requests"]["union"]
    assert union["timely_gained"] == 2
    assert union["timely_from_late"] == union["timely_from_missing"] == 1
    assert union["timely_lost"] == 0
    assert ideal["groups"]["requests"]["p12"] == ordinary["groups"]["requests"]["p12"]
    assert ideal["groups"]["f02"]["union"]["timely_gained"] == 1
    assert ideal["groups"]["off_literal"]["union"]["timely_gained"] == 0
    assert ideal["splits"]["tune"]["room_off"]["union"]["timely_gained"] == 1
    assert ideal["splits"]["holdout"]["f02"]["union"]["timely_gained"] == 1
    assert ideal["blockers"]["segmental"]
    assert result["blockers"] == []
    assert result["continue_verifier"] is result["synthetic_only"] is True
    for key in (
        "independent_validation",
        "physical_actions_measured",
        "production_authorized_by_report",
    ):
        assert result[key] is False
    assert encode(result) == encode(
        summarize(cases, dict(reversed(first.items())), dict(reversed(pins.items())))
    )


@pytest.mark.parametrize(
    "gains, blockers",
    [
        ((), {"no_off_gain", "no_unseen_voice_gain", "no_f02_gain"}),
        ((TUNE,), {"no_off_gain", "no_unseen_voice_gain"}),
        ((TUNE, OTHER_HOLDOUT), {"no_off_gain"}),
        ((HOLDOUT,), {"no_off_gain"}),
        ((ROOM_TUNE, ROOM_HOLDOUT), {"no_f02_gain"}),
        ((TUNE, ROOM_HOLDOUT), set()),
    ],
)
def test_gains_are_per_position_not_sums_over_overlapping_groups(bank, gains, blockers):
    _, first, _ = bank
    for key in gains:
        first[key] = _trial(None, 42)
    result = summarize(*bank)
    assert result["ideal"]["groups"]["all"]["union"]["timely_gained"] == len(gains)
    panels = result["ideal"]["splits"]
    assert panels["guard"]["off"]["n"] == 0
    for split, keys in (
        ("tune", {TUNE, ROOM_TUNE}),
        ("holdout", {HOLDOUT, ROOM_HOLDOUT}),
    ):
        off = panels[split]["off"]
        assert off["n"] > 0
        assert off["union"]["timely_gained"] == len(keys.intersection(gains))
    assert sorted(result["blockers"]) == sorted(blockers)
    assert result["continue_verifier"] is (not blockers)


def test_early_or_existing_p12_cannot_be_displaced_to_create_a_gain(bank):
    _, first, _ = bank
    for voice, pair in enumerate(((12, 31), (31, 31), (66, 31))):
        first[f"tune-{voice}-001-0"] = _trial(*pair)
    first[HOLDOUT] = _trial(None, 30)
    first[ROOM_HOLDOUT] = _trial(None, 67)
    first[UNNAMED] = _trial(122, 16)
    result = summarize(*bank)
    assert (
        result["raw"]["groups"]["requests"]["segmental"]["timely_from_premature"] == 1
    )
    assert result["ideal"]["groups"]["all"]["segmental"]["any"] == 0
    assert result["ideal"]["groups"]["all"]["union"]["timely"] == 2
    assert result["continue_verifier"] is False


@pytest.mark.parametrize(
    "field,value,reason",
    [
        ("p12", 11, "tick"),
        ("p12", True, "tick"),
        ("segmental", 15, "tick"),
        ("segmental", 123, "tick"),
        ("segmental", 31.0, "tick"),
        ("union", 31.0, "union"),
        ("union", 41, "union"),
        ("union", None, "union"),
        ("extra", None, "row"),
    ],
)
def test_invalid_tick_or_wrong_first_crossing_is_not_a_miss(bank, field, value, reason):
    _, first, _ = bank
    key = next(reversed(first))
    first[key] = _trial(41, 31)
    first[key][field] = value
    with pytest.raises(Invalid, match=f"^nv696_{reason}$"):
        summarize(*bank)


def test_incomplete_or_reused_evidence_cannot_raise_the_ceiling(bank):
    cases, first, pins = bank
    with pytest.raises(Invalid, match="^wn7m_population$"):
        summarize({}, {}, {})
    last = next(reversed(cases))
    for values in (first, pins):
        missing = values.pop(last)
        with pytest.raises(Invalid, match="^nv696_rows$"):
            summarize(*bank)
        values[last] = missing
    for invalid in (pins[TUNE], "not-a-pin", None):
        pins[last] = invalid
        with pytest.raises(Invalid, match="^nv696_pcm$"):
            summarize(*bank)
