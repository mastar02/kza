"""Synthetic RV410 controls. No inference, audio or worker needed."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
from native_deadline import report
import parallel_run
from test_parallel_run import _trial


@pytest.mark.parametrize("replica", (1, 2))
def test_close_inclusive_even_for_explicit_silence_in_both_orders(replica):
    _, _, rows, ticks, _ = _trial(replica)
    original = deepcopy((rows, ticks))
    assert {r["order"] for r in rows} == {"AB", "BA"}
    assert any(r["marks"] == [0, 0, 0, 0] for r in rows)
    result = report(rows, ticks)
    expected = dict(
        n=24,
        started=24,
        not_started=0,
        entered=24,
        never_entered=0,
        returned=24,
        no_result=0,
        returned_without_delivery=0,
        delivered=24,
        missing=0,
        late=0,
        residual_ns=dict(n=0, total=0),
        slack_ns=dict(n=24, min=0, p50=0, p95=0, p99=0, max=0),
        margin_ms={"100": 0, "150": 0, "200": 0, "500": 0},
        veto=[],
    )
    # Dict equality alone would treat bool or float counters as integers.
    assert result == expected
    assert json.dumps(result, sort_keys=True, allow_nan=False) == json.dumps(
        expected, sort_keys=True
    )
    assert result == report(rows, ticks) and (rows, ticks) == original


@pytest.mark.parametrize("replica", (1, 2))
def test_two_absences_and_a_one_ns_overrun_can_pass_the_original_score(replica):
    trial = _trial(replica)
    _, _, rows, ticks, _ = trial
    ticks[3]["ns"] += 1
    ticks[4] = None
    rows[3]["marks"] = rows[4]["marks"] = None
    previous = parallel_run._receipt(*trial)
    assert previous["report"]["veto"] == []
    assert previous["report"]["overall"]["delivered"] == 22
    result = report(rows, ticks)
    assert result["veto"] == ["late", "missing"]
    assert result["missing"] == 2 and result["late"] == 1
    assert result["never_entered"] == result["returned_without_delivery"] == 1
    assert result["slack_ns"] == dict(n=23, min=-1, p50=0, p95=0, p99=0, max=0)
    assert result["residual_ns"] == dict(
        n=1, total=1, min=1, p50=1, p95=1, p99=1, max=1
    )


def _set_slack(row, tick, ns):
    row["probe_ns"] = 800_000_000
    tick["ns"] = row["probe_ns"] - tick["offset_ns"] - ns
    if ns < 0:
        row["marks"] = None


@pytest.mark.parametrize("replica", (1, 2))
def test_signed_nearest_ranks_and_positive_residual_cost_are_distinct(replica):
    _, _, rows, ticks, _ = _trial(replica)
    for row, tick, ns in zip(rows, ticks, range(11, -13, -1), strict=True):
        _set_slack(row, tick, ns)
    # No value returned from the reader still costs native time after close.
    ticks[-1]["returned"] = False
    result = report(rows, ticks)
    assert result["slack_ns"] == dict(n=24, min=-12, p50=-1, p95=10, p99=11, max=11)
    assert result["residual_ns"] == dict(
        n=12, total=78, min=1, p50=6, p95=12, p99=12, max=12
    )
    assert result["late"] == result["missing"] == 12
    assert result["no_result"] == 1 and result["returned_without_delivery"] == 11
    assert result["veto"] == ["late", "missing"]


def test_margins_are_inclusive_and_count_delivery_only_without_rounding():
    _, _, rows, ticks, _ = _trial()
    values = [
        ms * 1_000_000 + step for ms in (100, 150, 200, 500) for step in (-1, 0, 1)
    ]
    for i, ns in enumerate(values):
        _set_slack(rows[i], ticks[i], ns)
    expected = {"100": 11, "150": 8, "200": 5, "500": 2}
    original = report(rows, ticks)
    assert original["margin_ms"] == expected and original["veto"] == []
    # Two more clocks with ample time but neither has a deliverable reading.
    for i in (12, 13):
        _set_slack(rows[i], ticks[i], 600_000_000)
        rows[i]["marks"] = None
    ticks[12]["returned"] = False
    result = report(rows, ticks)
    assert result["margin_ms"] == expected
    assert result["veto"] == ["missing"] and result["late"] == 0
    assert result["slack_ns"]["n"] == 24 and result["slack_ns"]["max"] == 600_000_000


def test_each_absence_has_its_own_denominator_even_with_a_failed_rpc():
    _, _, rows, ticks, _ = _trial()
    for row in rows[:5]:
        row["marks"] = None
    rows[0].update(started=False, probe_ns=None)
    ticks[0] = ticks[1] = None
    ticks[2]["returned"] = False
    # The fourth native result was not delivered. The fifth coincided with
    # an unusable RPC, without evidence about the cause of the first four.
    rows[4]["B"].update(
        status="deadline", base=False, rates=False, literal=False, pair=False
    )
    rows[4]["equal"] = None
    result = report(rows, ticks)
    assert result["started"] == 23 and result["not_started"] == 1
    assert result["entered"] == 22 and result["never_entered"] == 1
    assert result["returned"] == 21 and result["no_result"] == 1
    assert result["returned_without_delivery"] == 2
    assert result["delivered"] == 19 and result["missing"] == 5
    assert result["veto"] == ["missing"]
    assert result["residual_ns"] == {"n": 0, "total": 0}


@pytest.mark.parametrize("started", (False, True))
def test_no_native_entries_never_fabricate_zero_time_measurements(started):
    _, _, rows, _, _ = _trial()
    for row in rows:
        row.update(started=started, marks=None, probe_ns=1 if started else None)
    result = report(rows, [None] * 24)
    assert result["slack_ns"] == {"n": 0}
    assert result["residual_ns"] == {"n": 0, "total": 0}
    assert result["not_started"] == (0 if started else 24)
    assert result["never_entered"] == (24 if started else 0)
    assert result["missing"] == 24 and result["veto"] == ["missing"]
    assert (
        result["no_result"]
        == result["returned_without_delivery"]
        == result["late"]
        == 0
    )


def test_one_late_return_without_value_is_still_late_at_the_last_possible_offset():
    _, _, rows, ticks, _ = _trial()
    rows[-1]["marks"] = None
    ticks[-1].update(offset_ns=rows[-1]["probe_ns"], ns=1, returned=False)
    result = report(rows, ticks)
    assert result["missing"] == result["no_result"] == result["late"] == 1
    assert result["veto"] == ["late", "missing"]
    assert result["residual_ns"]["total"] == 1
    assert result["returned_without_delivery"] == 0


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r, t: (r.pop(), t.pop()),
        lambda r, t: t.append(None),
        lambda r, t: r.reverse(),
        lambda r, t: r[-1].update(order="AB"),
        lambda r, t: r[-1].update(slot=r[-2]["slot"]),
        lambda r, t: r[-1].update(slot=r[-2]["slot"] - 1),
        lambda r, t: r[0].update(slot=-1),
        lambda r, t: r[0].update(slot=False),
        lambda r, t: r[-1].pop("slot"),
        lambda r, t: r[-1].update(started=1),
        lambda r, t: r[-1].update(marks=[False, 0, 0, 0]),
        lambda r, t: r[-1].update(probe_ns=True),
        lambda r, t: r[-1].update(probe_ns=0),
        lambda r, t: r[-1].update(probe_ns=r[-1]["B"]["ns"] + 1),
        lambda r, t: r[-1]["B"].update(ns=True),
        lambda r, t: r[-1]["A"].update(ns=1.0),
        lambda r, t: r[-1].update(text="synthetic-private"),
        lambda r, t: t[-1].update(offset_ns=False),
        lambda r, t: t[-1].update(offset_ns=-1),
        lambda r, t: t[-1].update(offset_ns=r[-1]["probe_ns"] + 1),
        lambda r, t: t[-1].update(ns=True),
        lambda r, t: t[-1].update(ns=0),
        lambda r, t: t[-1].update(ns=float(t[-1]["ns"])),
        lambda r, t: t[-1].update(returned=1),
        lambda r, t: t[-1].update(returned=False),
        lambda r, t: t[-1].update(ns=t[-1]["ns"] + 1),
        lambda r, t: t[-1].update(text="synthetic-private"),
        lambda r, t: t[-1].pop("returned"),
        lambda r, t: t.__setitem__(-1, None),
        lambda r, t: r[-1].update(started=False, marks=None, probe_ns=None),
    ],
)
def test_invalid_schedule_clocks_or_delivery_are_rejected_before_reporting(mutate):
    _, _, rows, ticks, _ = _trial()
    mutate(rows, ticks)
    with pytest.raises(Invalid, match=r"^rv(394|410)_[a-z_]+$"):
        report(rows, ticks)


def test_only_dense_lists_from_the_verified_driver():
    _, _, rows, ticks, _ = _trial()
    for r, t in (
        (tuple(rows), ticks),
        (rows, tuple(ticks)),
        (None, ticks),
        (rows, None),
    ):
        with pytest.raises(Invalid):
            report(r, t)
