"""AR413-S. Synthetic event clocks, no inference or device access."""

from copy import deepcopy

import pytest

import array_clock_score as lab
from experiment import Invalid
from hybrid_run import encode

_INDICES = (8, 10, 12, 200, 472, 474, 476, 912, 936, 938, 940, 1216)
_DELAYS = (0, 40, 240, 640, 800)


def _publication(role):
    return dict(
        role=role,
        start=23 * 1280,
        samples=50 * 1280,
        solo=True,
        ambiguous=False,
        clipped=False,
        recovered=False,
    )


def _clock(mask=1, margin=1, skew=40_000_000):
    return dict(w=47, mask=mask, margin_ns=margin, skew_ns=skew)


@pytest.fixture
def rows():
    result = []
    for run in (1, 2):
        for i in _INDICES if run == 1 else reversed(_INDICES):
            critical = i in (936, 938, 940)
            role = 2 if critical else 0
            events = [_publication(role)] if i != 1216 else []
            for arm in (None, *_DELAYS) if run == 1 else (800, 640, 240, 40, 0, None):
                witnesses = [None] * 4
                if events:
                    witnesses[role] = _clock(7 if critical else 1)
                result.append(
                    dict(
                        run=run,
                        index=i,
                        observe=arm is not None,
                        delay=arm or 0,
                        publications=deepcopy(events),
                        historical=deepcopy(events),
                        witnesses=witnesses if arm is not None else [],
                    )
                )
    return result


def _row(rows, index=936, delay=240, run=1):
    return next(
        r
        for r in rows
        if r["run"] == run
        and r["index"] == index
        and r["observe"]
        and r["delay"] == delay
    )


def test_calendar_denominators_and_reproducible_pairing(rows):
    before = deepcopy(rows)
    r = lab.report(rows)
    assert rows == before and encode(r) == encode(lab.report(rows[::-1]))
    assert not r["veto"]
    assert set(r["arms"]) == {"plain", "0", "40", "240", "640", "800"}
    assert r["total"]["all"]["n"] == 144
    assert r["total"]["all"]["observed"] == 120
    assert r["total"]["all"]["clocked"] == 110
    assert r["total"]["controls"]["published"] == 24
    assert r["total"]["controls"]["n"] == 36
    assert r["total"]["requests"]["n"] == 108
    assert r["total"]["critical"]["critical_kept"] == 30
    assert r["total"]["all"]["vs_plain_n"] == 120
    assert r["total"]["all"]["vs_zero_n"] == 96
    assert r["total"]["all"]["vs_run1_n"] == 72
    assert r["total"]["all"]["vs_historical_n"] == 144
    for run in ("1", "2"):
        assert r["by_run"][run]["all"]["n"] == 72
        for arm, cells in r["by_run_arm"][run].items():
            p = cells["all"]
            assert p["n"] == 12 and p["published"] == 11
            assert p["publications"] == 11 and p["single"] == 11
            assert p["multiple"] == p["unsupported"] == 0
            assert p["margin_n"] == p["clocked"] == (0 if arm == "plain" else 11)
            assert (
                p["margin_min_ns"]
                == p["margin_max_ns"]
                == (None if arm == "plain" else 1)
            )
            assert p["skew_max_ns"] == (None if arm == "plain" else 40_000_000)
    assert b'"witnesses"' not in encode(r)


@pytest.mark.parametrize(
    "change,issue",
    [
        ({"margin_ns": None}, "missing_close"),
        ({"margin_ns": 0}, "nonpositive_margin"),
        ({"margin_ns": -1}, "nonpositive_margin"),
        ({"skew_ns": 40_000_001}, "skew_over_40"),
    ],
)
def test_strict_margin_and_inclusive_skew_veto_only_the_affected_run(
    rows, change, issue
):
    _row(rows)["witnesses"][2].update(change)
    r = lab.report(rows)
    assert issue in r["veto"] and "critical_lost" in r["veto"]
    assert r["veto"] == sorted(set(r["veto"]))
    p = r["by_run_arm"]["1"]["240"]["critical_936"]
    assert p[issue] == p["critical_lost"] == 1
    assert p["margin_min_ns"] == change.get("margin_ns", 1)
    assert p["margin_n"] == int(change.get("margin_ns", 1) is not None)
    assert r["by_run"]["2"]["critical"]["critical_lost"] == 0
    assert r["total"]["critical"]["critical_kept"] == 29
    assert r["total"]["all"]["critical_lost"] == 1


def test_never_borrow_a_witness_clock_or_an_objection(rows):
    for row in rows:
        if row["observe"] and row["index"] == 938:
            row["witnesses"][0] = _clock(7, margin=-50, skew=70_000_000)
    r = lab.report(rows)
    assert not r["veto"]
    p = r["total"]["critical_938"]
    assert p["source_hypothetical"] == 10 and not p["source_objection"]
    assert p["margin_min_ns"] == 1 and p["skew_max_ns"] == 40_000_000
    _row(rows, 938)["witnesses"][2] = None
    r = lab.report(rows)
    assert {"missing_clock", "critical_lost", "signal_drift"} <= set(r["veto"])
    assert r["arms"]["240"]["critical_938"]["clocked"] == 1


def test_source_objection_distinguishes_published_and_hypothetical(rows):
    for row in rows:
        if row["observe"] and row["index"] in (8, 1216):
            row["witnesses"][0] = _clock(7)
    r = lab.report(rows)
    assert r["veto"] == ["source_objection"]
    assert r["total"]["requests"]["source_objection"] == 10
    assert r["total"]["controls"]["source_hypothetical"] == 10
    assert r["total"]["controls"]["source_objection"] == 0


@pytest.mark.parametrize("mask", [0, 1, 3])
def test_critical_requires_two_rivals_and_the_historical_role(rows, mask):
    for row in rows:
        if row["observe"] and row["index"] == 940:
            row["witnesses"][2]["mask"] = mask
    r = lab.report(rows)
    c = r["total"]["critical_940"]
    assert c["critical_lost"] == 10 and c["critical_kept"] == 0
    assert c["other_ineligible"] == c["unsupported"] == (10 if mask == 0 else 0)
    assert "critical_lost" in r["veto"]
    other = _row(rows, 940)
    other["publications"][0]["role"] = 3
    other["witnesses"][3] = _clock(7)
    g = lab.report(rows)["by_run_arm"]["1"]["240"]["critical_940"]
    assert g["critical_lost"] == g["vs_zero_role"] == 1


@pytest.mark.parametrize(
    "change,flag",
    [
        ("drop", "count"),
        ("duplicate", "count"),
        ("role", "role"),
        ("start", "interval"),
        ("samples", "interval"),
        ("solo", "safety"),
        ("clipped", "safety"),
        ("ambiguous", "safety"),
        ("recovered", "safety"),
    ],
)
def test_every_stress_change_is_visible_against_both_comparators(rows, change, flag):
    events = _row(rows)["publications"]
    if change == "drop":
        events.clear()
    elif change == "duplicate":
        events.append(_publication(2))
    elif change == "role":
        events[0]["role"] = 1
    elif change in ("start", "samples"):
        events[0][change] += 1280 if change == "start" else 640
    else:
        events[0].update(solo=False, **({change: True} if change != "solo" else {}))
    r = lab.report(rows)
    assert {"vs_plain_changed", "vs_zero_changed"} <= set(r["veto"])
    p = r["total"]["all"]
    assert p["vs_plain_" + flag] == p["vs_zero_" + flag] == 1
    assert p["vs_run1_changed"] == 1
    if change in ("drop", "duplicate"):
        assert p["critical_lost"] == 1
        assert p["clocked"] == 109


def test_history_is_distinct_from_comparator_and_stress(rows):
    for row in rows:
        if row["index"] == 472:
            row["historical"][0]["samples"] += 640
    r = lab.report(rows)
    assert not r["veto"]
    assert r["arms"]["plain"]["all"]["vs_historical_interval"] == 2
    _row(rows, 472, 0)["publications"][0]["samples"] += 640
    r = lab.report(rows)
    assert r["arms"]["0"]["all"]["vs_plain_interval"] == 1
    assert r["total"]["all"]["vs_zero_interval"] == 4
    assert r["total"]["all"]["vs_plain_interval"] == 1


def test_unpublished_role_can_show_signal_drift_without_fake_clocks(rows):
    _row(rows, 1216, 800, 2)["witnesses"][1] = _clock(1, margin=None, skew=90_000_000)
    _row(rows, 200, 40, 1)["witnesses"][0]["w"] += 1
    r = lab.report(rows)
    assert r["veto"] == ["signal_drift"]
    assert r["total"]["controls"]["signal_drift"] == 2
    assert r["total"]["controls"]["missing_close"] == 0


@pytest.mark.parametrize(
    "damage,reason",
    [
        ("partial", "size"),
        ("duplicate", "calendar"),
        ("run", "row"),
        ("index", "row"),
        ("delay", "row"),
        ("observe", "row"),
        ("plain_delay", "row"),
        ("extra", "row"),
        ("missing_role", "witnesses"),
        ("plain_witness", "witnesses"),
        ("mask", "clock"),
        ("w", "clock"),
        ("margin_ns", "clock"),
        ("skew_ns", "clock"),
        ("role", "event"),
        ("start", "event"),
        ("samples", "event"),
        ("solo", "event"),
        ("ambiguous", "event"),
        ("historical", "history"),
        ("unknown", "clock"),
    ],
)
def test_fail_closed_on_malformed_inventory(rows, damage, reason):
    row = _row(rows)
    if damage == "partial":
        rows.pop()
    elif damage == "duplicate":
        rows[-1] = deepcopy(rows[0])
    elif damage in ("run", "index", "delay", "observe"):
        row[damage] = {"run": True, "index": 937, "delay": 40.0, "observe": 1}[damage]
    elif damage == "plain_delay":
        rows[0]["delay"] = 40
    elif damage == "extra":
        row["private"] = "test"
    elif damage == "missing_role":
        row["witnesses"].pop()
    elif damage == "plain_witness":
        rows[0]["witnesses"] = [None] * 4
    elif damage in ("mask", "w", "margin_ns", "skew_ns", "unknown"):
        row["witnesses"][2][damage] = dict(
            mask=4, w=-1, margin_ns=False, skew_ns=-1, unknown=0
        )[damage]
    elif damage == "historical":
        row[damage].clear()
    else:
        row["publications"][0][damage] = dict(
            role=True, start=1, samples=0, solo=1, ambiguous=True
        )[damage]
    with pytest.raises(Invalid, match=f"^ar413s_{reason}$"):
        lab.report(rows)


def test_clock_and_publication_partitions_hold_even_with_multiple_issues(rows):
    _row(rows, 936)["witnesses"][2] = _clock(7, margin=-9, skew=40_000_020)
    _row(rows, 938, 640)["witnesses"][2] = _clock(7, margin=0)
    _row(rows, 940, 40)["witnesses"][2] = _clock(7, margin=None)
    _row(rows, 8, 0, 2)["witnesses"][0] = None
    _row(rows, 10, 800, 2)["publications"].append(_publication(2))
    report = lab.report(rows)
    assert report["total"]["critical"]["critical_lost"] == 3
    assert report["total"]["all"]["unsupported"] == 5
    assert report["total"]["all"]["publications"] == 133
    for n, arms in report["by_run_arm"].items():
        for arm, panels in arms.items():
            for name, p in panels.items():
                assert p["published"] + p["unpublished"] == p["n"]
                assert p["published"] == p["single"] + p["multiple"]
                assert p["margin_n"] + p["missing_close"] == p["clocked"]
                assert p["margin_n"] == p["nonpositive_margin"] + p["timely"]
                assert p["nonpositive_margin"] == p["tie_margin"] + p["negative_margin"]
                assert p["supported_two"] <= p["two"] <= p["one"] <= p["eligible"]
                if arm != "plain":
                    assert p["supported"] + p["unsupported"] == p["published"]
                    assert p["clocked"] + p["missing_clock"] == p["single"]
                    if name.startswith("critical"):
                        assert p["critical_kept"] + p["critical_lost"] == p["n"]
                assert p["vs_run1_n"] == (p["n"] if n == "2" else 0)


@pytest.mark.parametrize("change", ("safety", "interval", "count"))
def test_whole_second_run_moves_together_relative_to_first(rows, change):
    for row in rows:
        if row["run"] != 2 or row["index"] != 8:
            continue
        events = row["publications"]
        if change == "safety":
            events[0]["solo"] = False
        elif change == "interval":
            events[0]["samples"] += 640
        else:
            events.clear()
    result = lab.report(rows)
    p = result["total"]["all"]
    assert p["vs_plain_changed"] == p["vs_zero_changed"] == 0
    assert p["vs_run1_" + change] == p["vs_run1_changed"] == 6
    assert result["veto"] == ["vs_run1_changed"]


def test_compare_clocks_only_for_same_published_role_and_receipt(rows):
    # The zero-delay trial changes between repetitions. In run 2 the
    # stressed peers have positive margins again. No trial is discarded.
    _row(rows, 936, 0, 2)["witnesses"][2]["margin_ns"] = 0
    _row(rows, 938, 800, 2)["witnesses"][2]["skew_ns"] += 1
    _row(rows, 940, 800, 2)["witnesses"][2]["margin_ns"] = None
    q = _row(rows, 8, 240, 2)
    q["publications"][0]["samples"] += 640
    q["witnesses"][0]["margin_ns"] = -9
    r = lab.report(rows)
    p = r["by_run_arm"]["2"]
    assert p["0"]["all"]["vs_run1_margin_lost"] == 1
    assert p["800"]["all"]["vs_zero_margin_gained"] == 1
    assert p["800"]["all"]["vs_zero_alignment_lost"] == 1
    assert p["800"]["all"]["vs_run1_alignment_lost"] == 1
    assert p["800"]["all"]["vs_zero_clock_n"] == 11
    assert p["800"]["all"]["vs_zero_margin_n"] == 10
    assert p["240"]["all"]["vs_zero_clock_n"] == 10
    assert p["240"]["all"]["vs_zero_margin_lost"] == 0
    assert p["plain"]["all"]["vs_run1_clock_n"] == 0
    assert p["240"]["all"]["negative_margin"] == 1


@pytest.mark.parametrize("flag", ["clipped", "recovered", "ambiguous"])
def test_any_publication_guard_denies_timing_support_even_for_two_witnesses(rows, flag):
    for r in rows:
        if r["index"] == 938:
            for source in ("publications", "historical"):
                r[source][0].update(solo=False, **{flag: True})
    report = lab.report(rows)
    panel = report["total"]["critical_938"]
    assert panel["protected"] == 12
    assert panel["two"] == panel["timely"] == panel["unsupported"] == 10
    assert not panel["supported_two"]
    assert report["veto"] == ["critical_lost", "unsupported"]


def test_same_double_objection_to_a_different_room_is_a_lost_critical(rows):
    for r in rows:
        if r["index"] == 936:
            r["publications"][0]["role"] = 3
            if r["observe"]:
                r["witnesses"][3] = r["witnesses"][2]
                r["witnesses"][2] = None
    report = lab.report(rows)
    panel = report["total"]["critical_936"]
    assert panel["supported_two"] == panel["critical_lost"] == 10
    assert panel["vs_historical_role"] == 12 and not panel["vs_zero_changed"]
    assert report["veto"] == ["critical_lost"]


@pytest.mark.parametrize("where", ["historical", "publications"])
@pytest.mark.parametrize("fault", ["list", "extra", "bool", "both"])
def test_only_closed_publication_schema_can_be_aggregated(rows, where, fault):
    target = _row(rows)
    event = target[where][0]
    if fault == "list":
        target[where] = tuple(target[where])
    if fault == "extra":
        event["text"] = "synthetic"
    if fault == "bool":
        event["role"] = True
    if fault == "both":
        event["recovered"] = True
    with pytest.raises(Invalid, match="ar413s_events?"):
        lab.report(rows)
