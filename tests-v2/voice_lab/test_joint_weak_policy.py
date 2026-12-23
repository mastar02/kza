"""NV713. Real WK266/WK264 panels from fabricated labels and first crossings."""

from copy import deepcopy
from itertools import product

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from joint_weak_policy import blockers
import segmental_ba1 as ba
import segmental_grid as grid
import test_segmental_ba1

F = 1280
TUNE = "tune-0-001-0"
F02 = "holdout-0-001-0"
ROOM = "holdout-0-009-0"
ON = "holdout-0-000-0"
OFF = "hf2-0-00-0"
grid_ba1 = test_segmental_ba1.grid


def _ba(cases, updates=None):
    # P12 saturates all 24 tune off requests; a holdout F02 is recovered.
    hits = {
        k: grid._first(
            35
            if c["split"] == "tune" and c["expected"] in ("off", "room_off")
            else None,
            None,
        )
        for k, c in cases.items()
    }
    hits[F02] = grid._first(None, 31)
    hits.update({k: grid._first(*v) for k, v in (updates or {}).items()})
    return ba._summarize(cases, hits, {k: sha(k.encode()) for k in cases})


def _other(name, updates=None):
    if name == "hf2":
        cases = {
            c.key: dict(
                role=c.group,
                family=c.intent,
                profile=c.profile,
                voice=c.voice,
                pair=c.pair,
                name_onset=26 * F,
            )
            for c in grid.hf2.fw.grid()
        }
        gains = [OFF, *(f"hf2-0-04-{i}" for i in range(4))]
    else:
        cases = {
            f"{role}-{i}": dict(
                role=role,
                family=family,
                profile=profile,
                addressed=role in ("direct", "negated", "cancel"),
            )
            for role in grid.wn4.ROLES
            for i, (_, family, profile) in enumerate(
                product(range(4), grid.wn4.FAMILIES, grid.wn4.PROFILES)
            )
        }
        gains = ["direct-0"]
    for c in cases.values():
        c.update(onset=26 * F, end=35 * F)
    hits = {k: grid._first(None, 31 if k in gains else None) for k in cases}
    hits.update({k: grid._first(*v) for k, v in (updates or {}).items()})
    return grid._report(name, cases, hits)


@pytest.fixture(scope="module")
def valid(grid_ba1):
    return dict(ba1=_ba(grid_ba1), hf2=_other("hf2"), wn4=_other("wn4"))


def test_saturated_tune_and_exact_minimum_elsewhere_leave_original_veto_intact(valid):
    before = encode(valid)
    assert valid["ba1"]["blockers"]["union"] == ["no_off_gain"]
    assert valid["ba1"]["splits"]["tune"]["off"]["p12"]["timely"] == 24
    assert valid["ba1"]["blockers"]["segmental"]
    assert blockers(valid) == []
    assert encode(valid) == before


@pytest.mark.parametrize(
    "updates, reasons",
    [
        ({TUNE: (None, None)}, ["no_off_gain_tune"]),
        ({TUNE: (None, 31)}, []),
        (
            {TUNE: (35, 30)},
            [
                "lost_timely_request",
                "new_premature",
                "unsafe_advance",
                "no_off_gain_tune",
            ],
        ),
        ({F02: (None, None), ROOM: (None, 31)}, ["no_f02_gain_holdout"]),
        (
            {F02: (None, None), ON: (None, 31)},
            ["no_off_gain_holdout", "no_f02_gain_holdout"],
        ),
        (
            {F02: (None, None)},
            ["no_unseen_voice_gain", "no_off_gain_holdout", "no_f02_gain_holdout"],
        ),
        ({F02: (67, 66)}, []),
        (
            {F02: (None, 31), "holdout-0-003-0": (35, 30), ROOM: (None, 31)},
            [
                "lost_timely_request",
                "new_premature",
                "unsafe_advance",
                "no_f02_gain_holdout",
            ],
        ),
        ({ON: (None, 67)}, ["new_late"]),
        ({"guard-0-024-0": (None, 32)}, ["new_unnamed", "new_control"]),
        ({"holdout-0-024-0": (39, 38)}, ["unsafe_advance", "advanced_control"]),
    ],
)
def test_ba1_gain_is_per_split_and_holdout_f02_is_separate(
    valid, grid_ba1, updates, reasons
):
    reports = dict(valid, ba1=_ba(grid_ba1, updates))
    assert blockers(reports) == ["ba1_" + reason for reason in reasons]


def test_saturated_holdout_still_requires_f02_and_cannot_erase_losses(valid, grid_ba1):
    updates = {
        k: (35, None)
        for k, c in grid_ba1.items()
        if c["split"] == "holdout" and c["expected"] in ("off", "room_off")
    }
    updates[ON] = (None, 31)
    reports = dict(valid, ba1=_ba(grid_ba1, updates))
    assert blockers(reports) == ["ba1_no_f02_gain_holdout"]
    updates[F02] = (35, 30)
    reasons = blockers(dict(valid, ba1=_ba(grid_ba1, updates)))
    assert "ba1_no_off_gain_holdout" in reasons
    assert "ba1_lost_timely_request" in reasons


@pytest.mark.parametrize(
    "name, updates, reasons",
    [
        ("hf2", {OFF: (46, 45)}, ["no_new_timely_off"]),
        ("hf2", {"hf2-0-04-0": (None, None)}, ["fewer_than_five_new"]),
        ("hf2", {"hf2-0-12-0": (36, 35)}, ["advanced_control"]),
        ("hf2", {"hf2-0-28-0": (None, 31)}, ["new_mention", "new_control"]),
        ("hf2", {"hf2-0-28-0": (31, 32)}, []),
        ("wn4", {"direct-0": (26, 27)}, ["no_direct_gain"]),
        ("wn4", {"negated-0": (None, 31)}, ["new_control"]),
        ("wn4", {"cancel-0": (38, 37)}, ["advanced_control"]),
        ("wn4", {"negated-0": (32, 32), "cancel-0": (33, 35)}, []),
        (
            "wn4",
            {"quoted-0": (None, 46)},
            ["new_unaddressed", "new_late", "new_control"],
        ),
        (
            "wn4",
            {"direct-1": (32, 26), "direct-2": (None, 27)},
            ["timely_lost", "unsafe_advance", "new_premature"],
        ),
        ("wn4", {"direct-1": (32, 27)}, []),
    ],
)
def test_union_exposures_and_losses_cannot_be_offset(valid, name, updates, reasons):
    reports = {**valid, name: _other(name, updates)}
    assert blockers(reports) == [name + "_" + r for r in reasons]


def test_role_overlays_are_not_counted_twice_and_order_is_stable(valid, grid_ba1):
    reports = dict(
        ba1=_ba(grid_ba1, {TUNE: (None, None)}),
        hf2=_other("hf2", {"hf2-0-28-0": (32, 31)}),
        wn4=_other(
            "wn4",
            {"negated-0": (None, 32), "cancel-0": (33, 32), "rival-0": (None, 31)},
        ),
    )
    before = deepcopy(reports)
    expected = [
        "ba1_no_off_gain_tune",
        "hf2_advanced_control",
        "wn4_new_unaddressed",
        "wn4_new_control",
        "wn4_advanced_control",
    ]
    assert blockers(reports) == expected
    assert reports == before
    reports["ba1"]["splits"] = dict(reversed(reports["ba1"]["splits"].items()))
    assert blockers(dict(reversed(reports.items()))) == expected


@pytest.mark.parametrize(
    "path, value",
    [
        ("ba1.cases", 1204.0),
        ("ba1.synthetic_only", 1),
        ("ba1.blockers.union", []),
        ("ba1.splits.tune.off.union.timely", 23),
        ("ba1.splits.holdout.f02.union.timely_gained", True),
        ("hf2.bank", "wn4"),
        ("hf2.groups.phonetic.n", 191),
        ("hf2.summary.paired.union.new_timely_off", 2),
        ("hf2.summary.paired.union.timely_requests.gained", 4),
        ("hf2.blockers.union", ["fewer_than_five_new"]),
        ("wn4.summary.arms.union.timely_requests", 0),
        ("wn4.groups.negated.paired.union.advanced", False),
        ("wn4.groups.directed_veto.n", 64),
        ("wn4.groups.unaddressed", None),
        ("wn4.production_authorized_by_report", True),
    ],
)
def test_damaged_summary_is_invalid_not_a_policy_outcome(valid, path, value):
    data = deepcopy(valid)
    target = data
    *prefix, key = path.split(".")
    for name in prefix:
        target = target[name]
    target[key] = value
    with pytest.raises(Invalid, match="^nv713_"):
        blockers(data)


def test_incomplete_or_internally_mixed_reports_cannot_clear_a_veto(valid):
    with pytest.raises(Invalid, match="^nv713_banks$"):
        blockers({"ba1": valid["ba1"]})
    changed = _other("wn4", {"negated-0": (None, 32)})
    changed["groups"]["negated"] = valid["wn4"]["groups"]["negated"]
    with pytest.raises(Invalid, match="^nv713_partition$"):
        blockers(dict(valid, wn4=changed))


def test_wn4_agreeing_totals_cannot_hide_a_negated_exposure(valid):
    changed = _other("wn4", {"negated-0": (None, 31)})
    for panel in (
        changed["summary"],
        changed["groups"]["negated"],
        changed["groups"]["directed_veto"],
    ):
        panel["arms"]["union"]["control_exposures"] = 0
        pair = panel["paired"]["union"]["control_exposures"]
        pair["gained"] = 0
        pair["neither"] += 1
    with pytest.raises(Invalid, match="^nv713_clock$"):
        blockers(dict(valid, wn4=changed))
