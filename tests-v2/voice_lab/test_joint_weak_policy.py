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
        # A control may move from late to in-window without a request gain.
        ("hf2", {"hf2-0-24-0": (46, 45)}, ["advanced_control"]),
        ("wn4", {"negated-0": (46, 45)}, ["advanced_control"]),
        ("hf2", {"hf2-0-28-0": (None, 31)}, ["new_mention", "new_control"]),
        ("hf2", {"hf2-0-28-0": (31, 32)}, []),
        ("wn4", {"direct-0": (26, 27)}, ["no_direct_gain", "no_off_gain"]),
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
            ["timely_lost", "unsafe_advance", "new_premature", "no_off_gain"],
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
        ("ba1.splits.holdout.f02.union.timely_from_missing", True),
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


def test_ba1_omitting_a_new_late_hit_even_in_matching_totals_is_invalid(
    valid, grid_ba1
):
    report = _ba(grid_ba1, {"tune-0-000-0": (None, 67)})
    assert blockers(dict(valid, ba1=report)) == ["ba1_new_late"]
    for panels in (report["groups"], report["splits"]["tune"]):
        for name in ("all", "requests"):
            panel = panels[name]
            assert panel["p12"]["late"] == 0
            assert panel["union"]["late"] == panel["union"]["late_added"] == 1
            panel["union"]["late_added"] = 0
    report["blockers"]["union"].remove("new_late")
    with pytest.raises(Invalid, match="^nv713_union$"):
        blockers(dict(valid, ba1=report))


@pytest.mark.parametrize("field", ["both", "gained", "lost", "neither"])
def test_wn4_each_off_transition_must_fit_the_matching_request_cell(valid, field):
    # Keep each matrix and its margins internally balanced. Only the subset
    # relation between requests and off requests is broken.
    updates = {"direct-2": (31, None)}
    if field == "both":
        updates = {"direct-2": (31, 26), "direct-3": (None, 31)}
    elif field == "neither":
        updates = {f"direct-{i}": (31, None) for i in range(64)}
    report = _other("wn4", updates)
    for panel in (report["summary"], report["groups"]["direct"]):
        changes = panel["paired"]["union"]
        off = changes["timely_off"]
        off[field] += 1
        off["both" if field == "neither" else "neither"] -= 1
        assert off[field] > changes["timely_requests"][field]
        for arm, edge in (("p12", "lost"), ("union", "gained")):
            panel["arms"][arm]["timely_off"] = off["both"] + off[edge]
    with pytest.raises(Invalid, match="^nv713_pair$"):
        blockers(dict(valid, wn4=report))


@pytest.mark.parametrize("name", ["hf2", "wn4"])
def test_off_gain_requires_all_saturated_or_strict_progress(valid, name):
    if name == "hf2":
        keys = [c.key for c in grid.hf2.fw.grid() if c.intent == "off"]
        more = {"hf2-0-05-0": (None, 31), "hf2-0-05-1": (None, 31)}
        # WK264 always requires an off hit on a previously missing wave.
        inherited = ["hf2_no_new_timely_off"]
    else:
        keys = [f"direct-{i}" for i in range(64) if i % 16 < 2]
        more = {"direct-2": (None, 31), "direct-3": (None, 31)}
        inherited = []

    def check(updates):
        report = _other(name, updates)
        before = encode(report)
        reasons = blockers({**valid, name: report})
        assert encode(report) == before
        return reasons

    full = {**dict.fromkeys(keys, (31, None)), **more}
    assert check(full) == inherited
    gap = name + "_no_off_gain"
    assert check({**full, keys[-1]: (None, None)}) == [*inherited, gap]
    assert check({**full, keys[-1]: (None, 31)}) == []
    loss = [
        name + "_" + r
        for r in ("timely_lost", "unsafe_advance", "new_premature", "no_off_gain")
    ]
    full[keys[0]] = (31, 26)
    assert check(full) == [*inherited, *loss]
    assert check({**full, keys[-1]: (None, 31)}) == loss


def test_control_timing_is_visible_once_even_with_the_same_request_veto(
    valid, grid_ba1
):
    updates = {"holdout-0-024-0": (35, 30), "guard-0-024-0": (None, 67)}
    expected = {
        "ba1_unsafe_advance",
        "ba1_new_unnamed",
        "ba1_new_control",
        "ba1_advanced_control",
        "ba1_lost_timely_control",
        "ba1_new_premature",
        "ba1_new_late",
    }
    for extra in ({}, {"tune-0-000-0": (None, 30), ON: (None, 67)}):
        report = _ba(grid_ba1, {**updates, **extra})
        prior = encode(report)
        assert sorted(blockers(dict(valid, ba1=report))) == sorted(expected)
        assert prior == encode(report)


@pytest.mark.parametrize("from_missing", [5, 4])
def test_off_gain_from_late_must_also_be_a_request_gain_from_late(valid, from_missing):
    # All five improved requests were originally missing. Marking the only off
    # as recovered from late contradicts the partition or the late matrix.
    report = deepcopy(valid["hf2"])
    for panel in (report["summary"], report["groups"]["request"]):
        panel["paired"]["union"]["new_timely_off"] = 0
        panel["paired"]["union"]["new_timely"] = from_missing
    report["blockers"]["union"] = ["no_new_timely_off"]
    with pytest.raises(Invalid, match="^nv713_union$"):
        blockers(dict(valid, hf2=report))


@pytest.mark.parametrize("name,role", [("hf2", "request"), ("wn4", "direct")])
@pytest.mark.parametrize("field", ["new_timely", "advanced", "unsafe_advance"])
def test_disjoint_grid_transitions(valid, name, role, field):
    # Late to timely, missing to late and timely to premature.
    keys = [f"hf2-0-05-{i}" if name == "hf2" else f"direct-{i + 2}" for i in range(3)]
    updates = dict(zip(keys, [(46, 45), (None, 46), (31, 26)], strict=True))
    report = _other(name, updates)
    reports = {**valid, name: report}
    assert name + "_timely_lost" in blockers(reports)
    for panel in (report["summary"], report["groups"][role]):
        panel["paired"]["union"][field] += 1 if field == "new_timely" else -1
    if field == "unsafe_advance":
        report["blockers"]["union"].remove("unsafe_advance")
    with pytest.raises(Invalid, match="^nv713_union$"):
        blockers(reports)


@pytest.mark.parametrize(
    "name, unsafe, updates",
    [
        ("hf2", 1, {"hf2-0-05-0": (46, 26)}),
        ("wn4", 1, {"direct-2": (46, 26)}),
        # Only HF2 also includes a newly premature crossing in unsafe.
        ("hf2", 2, {"hf2-0-05-0": (46, 26), "hf2-0-06-0": (None, 26)}),
        ("wn4", 1, {"direct-2": (46, 26), "direct-4": (None, 26)}),
        ("wn4", 0, {"direct-2": (46, 45), "direct-4": (None, 26)}),
    ],
)
def test_premature_crossing_origin(valid, name, unsafe, updates):
    report = _other(name, updates)
    reports = {**valid, name: report}
    prior = ["unsafe_advance"] if unsafe else []
    assert blockers(reports) == [name + "_" + r for r in (*prior, "new_premature")]
    # Either hide the late-to-premature advance, or count the new premature
    # wave as a new timely request too. Keep every containing panel aligned.
    for panel in (
        report["summary"],
        *report["groups"].values(),
        *report["by_profile"].values(),
    ):
        pair = panel["paired"]["union"]
        if pair["premature"]["gained"]:
            assert pair["unsafe_advance"] == unsafe
            if unsafe:
                pair["unsafe_advance"] -= 1
            else:
                pair["new_timely"] += 1
    if unsafe == 1:
        report["blockers"]["union"].remove("unsafe_advance")
    with pytest.raises(Invalid, match="^nv713_union$"):
        blockers(reports)


@pytest.mark.parametrize(
    "change",
    [
        dict(timely_from_late=0),
        dict(timely_from_late=0, timely_from_missing=2),
        dict(timely_from_late=2, timely_from_missing=0),
        dict(earlier=1),
        dict(timely_from_missing=0, timely_from_premature=1),
        dict(timely_to_premature=0, timely_to_late=1),
        dict(timely_to_missing=1),
    ],
)
def test_ba1_transition_origins_must_balance_across_all_panels(valid, grid_ba1, change):
    updates = {ON: (67, 66), "holdout-0-002-0": (31, 30), "holdout-0-004-0": (None, 67)}
    report = _ba(grid_ba1, updates)
    reports = dict(valid, ba1=report)
    assert "ba1_lost_timely_request" in blockers(reports)
    for groups in (report["groups"], report["splits"]["holdout"]):
        for name in ("all", "requests"):
            groups[name]["union"].update(change)
    with pytest.raises(Invalid, match="^nv713_union$"):
        blockers(reports)
