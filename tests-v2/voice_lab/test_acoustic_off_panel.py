"""AP956. Invented margins and publication sequences, with synthetic FJ1 labels."""

from copy import deepcopy
import json
from math import inf, nan, nextafter

import numpy as np
import pytest

from acoustic_off_panel import report
from experiment import Invalid
import function_journey as fj
from test_boundary_trace import _manifest

OFF = "tune-0-001-0"
ROOM = "tune-0-007-0"
FORTY = "holdout-0-005-0"
ROLES = {
    0: "prohibition",
    2: "other_request",
    8: "mention",
    15: "withdrawal",
    18: "deferred",
    19: "invalid_or_ambiguous",
    24: "unaddressed",
}


@pytest.fixture(scope="module")
def bank():
    # A small subset spanning every goal and every control class.
    wanted = {
        "tune": (0, 1, 4, 5, 6, 7, 8, 9, 11, 12),
        "holdout": (1, 3, 5, 9, 12, 13, 14),
        "guard": tuple(ROLES),
    }
    keep = {f"{s}-0-{i:03}-0" for s, indices in wanted.items() for i in indices}
    keep.add("holdout-0-009-1")
    return {
        c["id"]: c | fj._annotation(c)
        for split in fj.SPLITS
        for c in _manifest(split)
        if c["id"] in keep
    }


def _inputs(bank, observations):
    return (
        {k: bank[k].copy() for k in observations},
        {k: wave for k, (wave, _) in observations.items()},
        {k: seq for k, (_, seq) in observations.items()},
    )


def test_omitted_first_never_borrows_a_later_clip_and_comparisons_keep_both_signs(bank):
    data = _inputs(
        bank,
        {
            OFF: (1.0, (None, 1.0, 1.0)),
            ROOM: (-1.0, (0.0, 1.0, 1.0, 1.0)),
            "tune-0-004-0": (1.0, ()),
            "tune-0-008-0": (-1.0, (None, None)),
            "holdout-0-001-0": (1.0, (0.0, None)),
            "holdout-0-003-0": (-1.0, (1.0,)),
            "holdout-0-009-0": (1.0, (1.0,)),
            "holdout-0-009-1": (-1.0, (-1.0,)),
        },
    )
    before = deepcopy(data)
    out = report(*data, 0.5)
    assert data == before and report(*data, 0.5) == out
    group = out["total"]["off"]
    assert group["n"] == 8 and group["published"] == 7 and group["unpublished"] == 1
    assert group["multiple"] == group["short_clips"] == 4
    assert group["publications"] == 14 and group["all_short"] == 1
    assert (
        group["first_available"] == 5
        and group["any_available"] == 6
        and group["partial"] == 2
    )
    assert (
        group["margin"]
        == group["strict"]
        == dict(
            wave=4,
            first=2,
            any=4,
            clip_alarms=7,
            duplicate=2,
            extra_alarms=3,
            later_only=1,
            first_unscored_later_alarm=1,
            vs_first=dict(
                both=1,
                gained=1,
                lost=1,
                neither=2,
                omitted_positive=2,
                omitted_negative=1,
            ),
            vs_any=dict(
                both=2,
                gained=2,
                lost=1,
                neither=1,
                omitted_positive=1,
                omitted_negative=1,
            ),
        )
    )
    assert out["total"]["f02"]["strict"]["first"] == 1
    assert out["total"]["f04"]["strict"]["first"] == 1
    assert out["by_split"]["guard"]["all"]["n"] == 0
    assert out["veto"]["strict"] == dict(wave={}, first={}, any={})


def test_exact_ties_and_adjacent_native_floats_use_strict_comparisons(bank):
    tiny, above = nextafter(0.0, inf), nextafter(0.5, inf)
    data = _inputs(
        bank,
        {
            OFF: (0.5, (0.5, above)),
            ROOM: (above, (-0.0, tiny)),
            FORTY: (0.0, (tiny, nextafter(0.5, -inf))),
        },
    )
    out = report(*data, 0.5)
    groups = out["total"]
    assert [groups["off"]["strict"][k] for k in ("wave", "first", "any")] == [1, 0, 1]
    assert [groups["off"]["margin"][k] for k in ("wave", "first", "any")] == [2, 1, 2]
    assert groups["f07"]["strict"]["any"] == 0
    assert groups["f07"]["margin"]["clip_alarms"] == 2
    assert out["veto"]["strict"] == dict(wave={}, first={"no_off_alarm": 1}, any={})
    assert out["veto"]["margin"] == dict(
        wave={}, first={"false_alarm": 1}, any={"false_alarm": 1}
    )
    zero = report(*data, 0.0)
    assert zero["veto"]["strict"] == zero["veto"]["margin"]
    for group in zero["total"].values():
        assert group["margin"] == group["strict"]


def test_each_control_class_and_other_requests_can_veto_without_an_off_alarm(bank):
    observations = {f"guard-0-{i:03}-0": (1.0, (None, 1.0, 1.0)) for i in ROLES}
    observations.update({FORTY: (1.0, (1.0,)), OFF: (-1.0, ())})
    out = report(*_inputs(bank, observations), 0.25)
    guard = out["by_split"]["guard"]
    assert guard["requests"]["n"] == 0
    for role in ROLES.values():
        assert guard[role]["strict"]["wave"] == guard[role]["strict"]["duplicate"] == 1
    assert out["total"]["controls"]["strict"]["clip_alarms"] == 14
    assert out["total"]["other_requests"]["strict"]["first"] == 1
    for name in ("margin", "strict"):
        for view, expected in (("wave", 8), ("first", 1), ("any", 8)):
            assert out["veto"][name][view] == dict(false_alarm=expected, no_off_alarm=1)


def test_abstention_everywhere_blocks_each_view_and_is_not_a_paired_loss(bank):
    data = _inputs(bank, {OFF: (0.0, ()), ROOM: (-1.0, (None, None))})
    out = report(*data, 0.0)
    for cut in ("margin", "strict"):
        for view in ("wave", "first", "any"):
            assert out["veto"][cut][view] == {"no_off_alarm": 1}
        for view in ("vs_first", "vs_any"):
            pair = out["total"]["off"][cut][view]
            assert (
                pair["omitted_negative"] == 2 and pair["neither"] == pair["lost"] == 0
            )


def _conserves(total, parts):
    for field, value in total.items():
        if type(value) is dict:
            _conserves(value, [part[field] for part in parts])
        else:
            assert (
                type(value) is int
                and value >= 0
                and value == sum(part[field] for part in parts)
            )


def test_synthetic_calendar_has_exact_disjoint_subtotals_and_no_text(bank):
    values = (-1.0, 0.0, 0.2, 0.3, 1.0)
    seqs = ((), (None,), (-1.0, None, 0.9), (0.0,), (0.3, 0.4, 0.4), (None, 0.2))
    data = _inputs(bank, {k: (values[i % 5], seqs[i % 6]) for i, k in enumerate(bank)})
    out = report(*data, 0.3)
    assert out["synthetic_only"] and not out["production_authorized_by_report"]
    raw = json.dumps(out, allow_nan=False, ensure_ascii=False)
    assert json.loads(raw) == out and all(
        k not in raw and c["text"] not in raw for k, c in bank.items()
    )
    total = out["total"]
    assert [
        total[k]["n"]
        for k in (
            "all",
            "off",
            "f02",
            "f04",
            "f07",
            "other_requests",
            "controls",
            "unaddressed",
        )
    ] == [25, 8, 4, 4, 1, 10, 7, 1]
    _conserves(total, list(out["by_split"].values()))
    for panel in (total, *out["by_split"].values()):
        _conserves(panel["all"], [panel["requests"], panel["controls"]])
        _conserves(panel["controls"], [panel[k] for k in ROLES.values()])
        _conserves(panel["requests"], [panel["off"], panel["other_requests"]])
        _conserves(panel["off"], [panel["f02"], panel["f04"]])
        _conserves(panel["requests"], [panel[f"f{i:02}"] for i in range(1, 13)])
        for group in panel.values():
            for cut in ("margin", "strict"):
                row = group[cut]
                assert row["clip_alarms"] == row["any"] + row["extra_alarms"]
                assert (
                    row["any"]
                    == row["first"]
                    + row["later_only"]
                    + row["first_unscored_later_alarm"]
                )
                for view in ("first", "any"):
                    pairs = row["vs_" + view]
                    assert sum(pairs.values()) == group["n"]
                    assert pairs["both"] + pairs["gained"] == row[view]
                    assert (
                        pairs["both"] + pairs["lost"] + pairs["omitted_positive"]
                        == row["wave"]
                    )
                    assert (
                        group[view + "_available"]
                        + pairs["omitted_positive"]
                        + pairs["omitted_negative"]
                        == group["n"]
                    )


@pytest.mark.parametrize(
    "value", [0, True, False, np.float32(0.2), np.float64(0.2), nan, inf, -inf, "0.3"]
)
def test_all_margins_and_cutoff_must_be_native_finite_floats(bank, value):
    cases, waves, clips = _inputs(bank, {OFF: (1.0, (1.0,)), ROOM: (0.0, ())})
    with pytest.raises(Invalid, match="^ap956_cutoff$"):
        report(cases, waves, clips, value)
    with pytest.raises(Invalid, match="^ap956_wave$"):
        report(cases, waves | {ROOM: value}, clips, 0.0)
    with pytest.raises(Invalid, match="^ap956_clips$"):
        report(cases, waves, clips | {ROOM: (1.0, None, value)}, 0.0)


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", ROOM),
        ("cohort", "variant"),
        ("control", "mention"),
        ("goal", "f04"),
        ("action", 1),
        ("request", 1.0),
        ("expected", "on"),
        ("initial", "off_off"),
        ("named", False),
        ("split", "guard"),
        ("schema", "untrusted"),
    ],
)
def test_cannot_relabel_the_wave_to_hide_a_false_alarm(bank, field, value):
    cases, waves, clips = _inputs(bank, {OFF: (1.0, ())})
    cases[OFF][field] = value
    with pytest.raises(Invalid):
        report(cases, waves, clips, 0.0)


def test_missing_labels_unknown_id_and_mislabeled_controls_are_rejected(bank):
    key = "guard-0-015-0"
    cases, waves, clips = _inputs(bank, {key: (1.0, (1.0,))})
    for change in ({"control": "prohibition"}, {"request": True}, {"named": False}):
        with pytest.raises(Invalid):
            report({key: cases[key] | change}, waves, clips, 0.0)
    del cases[key]["goal"]
    with pytest.raises(Invalid, match="^ap956_role$"):
        report(cases, waves, clips, 0.0)
    fake = "guard-0-999-0"
    with pytest.raises(Invalid, match="^ap956_identity$"):
        report({fake: dict(bank[key], id=fake)}, {fake: 1.0}, {fake: ()}, 0.0)


def test_empty_missing_reordered_and_extra_columns_fail_closed(bank):
    cases, waves, clips = _inputs(bank, {OFF: (1.0, (1.0,)), ROOM: (-1.0, ())})
    with pytest.raises(Invalid, match="^ap956_inventory$"):
        report({}, {}, {}, 0.0)
    for i in range(3):
        data = [cases, waves, clips]
        current = data[i]
        for other in (
            dict(reversed(current.items())),
            {OFF: current[OFF]},
            current | {"x": current[ROOM]},
            list(current.items()),
        ):
            data[i] = other
            with pytest.raises(Invalid, match="^ap956_inventory$"):
                report(*data, 0.0)
    for x in (None, [], [0.0], 0.0):
        with pytest.raises(Invalid, match="^ap956_clips$"):
            report(cases, waves, clips | {ROOM: x}, 0.0)
    with pytest.raises(Invalid, match="^ap956_wave$"):
        report(cases, waves | {OFF: None}, clips, 0.0)
    with pytest.raises(Invalid, match="^ap956_cutoff$"):
        report(cases, waves, clips, -nextafter(0.0, inf))
