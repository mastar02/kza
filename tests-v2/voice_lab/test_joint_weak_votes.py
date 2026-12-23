"""NV717. Synthetic annotations and first crossings, no reader or audio."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode
from joint_weak_votes import summarize
from segmental_grid import _first
import test_segmental_ba1

grid = test_segmental_ba1.grid


def _row(tick=None, mask=None, p12=None, final=None):
    votes = None if mask is None else tuple(bit == "1" for bit in mask)
    return dict(tick=tick, votes=votes, first=_first(p12, final), opaque="canary")


def _case(role, family="off"):
    return dict(role=role, family=family, onset=26 * 1280, end=35 * 1280)


def test_all_votes_including_zero_are_distinct_from_no_proposal(grid):
    rows = {key: _row() for key in grid}
    targets = [
        k for k, c in grid.items() if c["split"] == "holdout" and c["goal"] == "f02"
    ]
    for i, key in enumerate(targets[:8]):
        rows[key] = _row(33, f"{i:03b}", final=34 if i == 7 else None)
    rows["tune-0-007-0"] = _row(32, "010")
    rows["holdout-0-009-0"] = _row(32, "100")
    rows["holdout-0-024-0"] = _row(31, "111", 35, 34)
    rows["guard-0-000-0"] = _row(31, "111", None, 32)
    before = deepcopy(rows)
    report = summarize("ba1", grid, rows)
    assert rows == before
    raw = encode(report)
    assert raw == encode(summarize("ba1", grid, dict(reversed(rows.items()))))
    assert b"canary" not in raw and all(k.encode() not in raw for k in rows)
    focus = report["f02_holdout"]
    assert focus["n"] == 16 and focus["proposed"] == focus["potential"] == 8
    assert (
        focus["votes"] == focus["potential_votes"] == {f"{i:03b}": 1 for i in range(8)}
    )
    assert focus["completed"] == focus["recovered"] == 1
    assert report["off_tune"]["votes"]["010"] == 1
    assert report["off_holdout"]["votes"]["100"] == 2
    assert report["off"]["proposed"] == 10
    assert report["withdrawal"]["control_advanced"] == 1
    assert report["prohibition"]["control_added"] == 1
    assert report["controls"]["potential"] == report["controls"]["recovered"] == 0
    assert report["all"]["n"] == 1204 and report["all"]["proposed"] == 12
    for group in report.values():
        assert len(group["votes"]) == len(group["potential_votes"]) == 8
        assert sum(group["votes"].values()) == group["proposed"]
        assert sum(group["potential_votes"].values()) == group["potential"]


@pytest.mark.parametrize(
    "tick,p12,final,potential,recovered",
    [
        (26, None, 27, 0, 1),  # Premature at closure, timely after delay.
        (27, None, 45, 1, 1),
        (27, None, None, 1, 0),  # Unanimous but completion fell outside the wave.
        (45, None, 46, 1, 0),
        (46, None, 47, 0, 0),
        (25, 26, 27, 0, 0),
        (27, 32, 39, 0, 0),  # P12 crossed while verification was running.
        (27, 46, 45, 1, 1),  # Late P12.
    ],
)
def test_timely_union_is_measured_again_after_delay(
    tick, p12, final, potential, recovered
):
    group = summarize(
        "hf2", {"k": _case("request")}, {"k": _row(tick, "111", p12, final)}
    )["off"]
    assert group["votes"]["111"] == 1
    assert group["completed"] == int(final is not None)
    assert group["potential"] == group["potential_votes"]["111"] == potential
    assert group["recovered"] == recovered


@pytest.mark.parametrize(
    "name,a,b", [("hf2", "phonetic", "mention"), ("wn4", "negated", "cancel")]
)
def test_exposure_uses_final_time_only_and_controls_never_earn_recovery(name, a, b):
    cases = {i: _case(a if i < 2 else b) for i in range(5)}
    rows = {
        0: _row(27, "111", None, 46),
        1: _row(27, "101"),
        2: _row(27, "111", 40, 39),
        3: _row(27, "111", 40, 40),
        4: _row(27, "111", 40, 41),
    }
    report = summarize(name, cases, rows)
    assert report["off"]["n"] == report["requests"]["n"] == 0
    assert report[a]["control_added"] == report[b]["control_advanced"] == 1
    assert report[a]["votes"]["101"] == 1
    assert report["all"] == report["controls"]
    assert report["all"]["potential"] == report["all"]["recovered"] == 0
    assert report["all"]["control_added"] == report["all"]["control_advanced"] == 1


def test_wn4_direct_room_off_is_a_request_outside_the_wk264_off_group():
    report = summarize(
        "wn4", {"k": _case("direct", "room_off")}, {"k": _row(27, "111", None, 28)}
    )
    assert report["requests"]["recovered"] == 1
    assert report["off"]["n"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        _row(30),
        _row(30, "111", 30, 31),
        _row(30, "111", 29, 31),
        _row(None, "111"),
        _row(30, "10"),
        dict(_row(30), votes=(True, True, 1)),
        dict(_row(30), votes=[True] * 3),
        _row(True, "100"),
        _row(30, "011", None, 31),
        _row(30, "111", None, 29),
        dict(_row(30, "111"), first=dict(p12=32, segmental=33, union=33)),
        dict(_row(30, "111"), first=dict(p12=32, segmental=33, union=32.0)),
        {},
    ],
)
def test_invalid_rows_cannot_hide_abstention_or_change_union(bad):
    with pytest.raises(Invalid, match="^nv717_"):
        summarize("wn4", {"k": _case("direct")}, {"k": bad})


def test_alignment_is_by_key():
    with pytest.raises(Invalid, match="^nv717_rows$"):
        summarize("hf2", {"k": _case("request")}, {"other": _row()})
