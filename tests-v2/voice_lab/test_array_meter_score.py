"""AR380. Full invented calendars and tiny discrete evidence clocks only."""

from copy import deepcopy
from itertools import product

import pytest

import array_meter_score as score
from experiment import Invalid
from hybrid_run import encode


def _rows(reserve=False):
    if reserve:
        split, sizes, profiles = (
            "holdout",
            (2, 35, 4),
            ("gain", "equal", "opposite", "echo", "skew"),
        )
    else:
        split, sizes, profiles = "tune", (3, 58, 1), ("clear", "gain", "impact", "tie")
    rows = []
    for v, item, p, profile, r, order in product(
        *(range(n) for n in sizes),
        profiles,
        range(4 if reserve else 1),
        ("forward", "reverse"),
    ):
        group = "request" if item < (15 if reserve else 17) else "control"
        rows.append(
            dict(
                id=f"{split}-{v}-{item:03}-{p}",
                profile=profile,
                rotation=r,
                order=order,
                group="off_here" if not reserve and item == 1 else group,
                state="unpublished",
                clock=None,
            )
        )
    return rows


def _clear(row, winner=0, base=7, margin=800, *, complete=True, **edits):
    offsets = {
        f"{side}{role}": base
        for side in ("early", "late")
        for role in range(4)
        if role != winner
    }
    offsets["trim"] = base
    offsets.update(edits)
    row["state"] = (
        "clear_tie"
        if row["profile"] == "tie"
        else "clear_other"
        if winner
        else "clear_source"
    )
    # W=21. The last 80 ms interval used by the meter ends at half-frame 50.
    row["clock"] = dict(
        winner=winner,
        at=21,
        half=50 + margin // 40,
        complete=complete,
        base=base,
        offsets=offsets,
    )
    return row["clock"]


def test_calendars_all_exclusions_and_overlapping_subgroups_are_counted():
    raw, held = _rows(), _rows(True)
    for row, state in zip(raw[:3], ("protected", "multiple", "ambiguous"), strict=True):
        row["state"] = state
    held[-1]["state"] = "clock_excluded"
    _clear(raw[8], 1, base=1, margin=-40)
    _clear(raw[9], 1, base=0, margin=-80, complete=False)
    original = deepcopy(raw)
    a = score.report(raw)
    b = score.report(held, reserve=True)
    assert raw == original and a["veto"] == b["veto"] == {}
    for report, totals, runs in ((a, (696, 204, 492), 2), (b, (1400, 600, 800), 8)):
        assert len(report["by_run"]) == runs
        for g, n in zip(("all", "request", "control"), totals, strict=True):
            assert report["chronologies"]["all"][g]["n"] == n * runs
            assert report["any_run"]["all"][g]["n"] == n
            assert all(t["all"][g]["n"] == n for t in report["by_run"].values())
    p = a["chronologies"]["all"]["all"]
    assert [
        p[k] for k in ("protected", "multiple", "ambiguous", "unpublished", "clear")
    ] == [1, 1, 1, 1387, 2]
    assert [
        p[k]
        for k in ("incomplete_wave", "measured", "short_publication", "eligible", "two")
    ] == [1, 1, 1, 1, 0]
    assert p["delays"]["0"]["inclusive"] == 0
    assert a["any_run"]["all"]["off_here"]["n"] == 12
    assert a["any_run"]["all"]["off_here"]["complete_changed"] == 1
    assert a["any_run"]["clear"]["request"]["clear_other_eligible"] == 1
    assert a["any_run"]["clear"]["control"]["clear"] == 0
    assert "off_here" not in b["any_run"]["all"]
    assert b["by_run"]["3_reverse"]["skew"]["control"]["clock_excluded"] == 1
    assert len(encode(a)) + len(encode(b)) < 15 * 1024**2
    assert b"holdout-" not in encode(b) and b"tune-" not in encode(a)


def test_all_delivery_boundaries_keep_ties_separate_and_preserve_signed_changes():
    rows = _rows()
    margins = [0, 40, 80, 160, 320, 640, 6680]
    for row, ms in zip(rows[:7], margins, strict=True):
        _clear(row, margin=ms)
    _clear(rows[7], base=3)
    _clear(rows[136], base=1, late3=3)
    out = score.report(rows)
    single = out["chronologies"]["all"]["control"]["offsets"]["late3"]
    assert single["changed"] == single["one"] == 1
    assert single["two"] == single["source_gained"] == single["gained"] == 0
    panel = out["chronologies"]["all"]["request"]
    assert panel["two"] == sum(panel["margin_ms"].values()) == 7
    assert panel["clear_source_two"] == 6 and panel["clear_tie_two"] == 1
    assert all(panel["margin_ms"][str(ms)] == 1 for ms in margins)
    for i, ms in enumerate(margins[:-1]):
        d = panel["delays"][str(ms)]
        assert (d["inclusive"], d["strict"], d["tie"]) == (7 - i, 6 - i, 1)
        assert (d["lost"], d["strict_lost"]) == (i, i + 1)
    pair = out["any_run"]["clear"]["all"]
    assert pair["two"] == 1 and pair["half_changed"] == 1
    assert pair["delays"]["40"]["tie"] == pair["delays"]["40"]["lost"] == 1
    assert out["by_run"]["0_reverse"]["tie"]["request"]["two_lost"] == 1
    assert out["veto"] == {}


def test_distinguish_delay_loss_from_dependence_on_order_at_exact_tie():
    rows = _rows()
    _clear(rows[8], 1, margin=640)
    _clear(rows[9], 2, margin=640)
    out = score.report(rows)
    assert out["veto"] == {"strict_critical_lost": 1}
    panel = out["any_run"]["all"]["off_here"]
    assert panel["critical"] == panel["winner_changed"] == 1
    assert panel["clear_other_two_lost"] == 0
    assert panel["delays"]["640"]["critical_lost"] == 0
    _clear(rows[9], 2, margin=40)
    out = score.report(rows)
    assert out["veto"] == {"strict_critical_lost": 1, "delay_critical_lost": 1}
    p = out["chronologies"]["all"]["off_here"]
    assert p["critical"] == 2 and p["strict_critical_lost"] == 2
    assert p["delays"]["40"]["strict_critical_lost"] == 1
    assert p["delays"]["80"]["critical_lost"] == 1


def test_shifted_risk_and_loss_same_mix_never_cancel_or_borrow_an_origin():
    rows = _rows()
    _clear(rows[8], 2, early1=3, late0=1, late1=None)
    _clear(rows[9], 0, base=1, early1=7, late1=7)
    # Neither a tie nor clear_other on an unrelated item is a critical off.
    _clear(rows[14], 2, early1=3, late0=None)
    _clear(rows[0], 2, early1=3, late0=None)
    _clear(rows[1], 0, base=3, early1=None, late1=0)
    out = score.report(rows)
    p = out["any_run"]["clear"]["off_here"]
    assert p["critical"] == p["vetoed"] == p["state_changed"] == 1
    assert p["clear_other_two_lost"] == 1
    early = p["offsets"]["early1"]
    assert [
        early[k]
        for k in (
            "n",
            "supported",
            "changed",
            "gained",
            "lost",
            "critical_lost",
            "source_gained",
        )
    ] == [1] * 7
    late = p["offsets"]["late1"]
    assert late["unsupported"] == late["supported"] == late["critical_unsupported"] == 1
    assert late["critical_lost"] == late["vs_trim_critical_lost"] == 0
    assert p["offsets"]["late0"]["vs_trim_critical_lost"] == 1
    assert out["veto"] == dict(
        shift_source_gained=1,
        shift_critical_lost=1,
        shift_critical_unsupported=1,
        late_vs_trim_source_gained=1,
    )
    assert out["any_run"]["tie"]["off_here"]["critical"] == 0
    assert out["by_run"]["0_reverse"]["clear"]["off_here"]["offsets"]["late0"]["n"] == 0


def test_trim_is_an_independent_baseline_and_never_filled_in():
    rows = _rows()
    _clear(rows[8], 1, trim=None)
    _clear(rows[9], 1, trim=3, late2=3)
    _clear(rows[136], 0, base=3, trim=7, late1=7)
    _clear(rows[137], 0, base=7, trim=1)
    out = score.report(rows)
    p = out["chronologies"]["clear"]["off_here"]["offsets"]
    assert p["trim"]["critical_unsupported"] == p["trim"]["critical_lost"] == 1
    assert p["late2"]["compared"] == 2 and p["late2"]["vs_trim_compared"] == 1
    assert p["late2"]["critical_lost"] == 1 and p["late2"]["vs_trim_critical_lost"] == 0
    p = out["by_run"]["0_forward"]["clear"]["control"]["offsets"]
    assert p["late1"]["source_gained"] == 1 and p["late1"]["vs_trim_source_gained"] == 0
    assert "vs_trim_compared" not in p["early1"]
    assert out["veto"] == dict(
        trim_critical_unsupported=1,
        trim_critical_lost=1,
        shift_critical_lost=1,
        trim_source_gained=1,
        shift_source_gained=1,
        late_vs_trim_source_gained=1,
    )


def test_reserve_veto_in_last_chronology_and_no_independent_rotation_votes():
    rows = _rows(True)
    for row in rows[-8:]:
        _clear(row, 0, base=3, late1=7)
    rows[-1]["clock"]["offsets"]["early3"] = 7
    rows[0]["state"] = "clock_excluded"
    _clear(rows[1], 2)
    out = score.report(rows, reserve=True)
    assert out["chronologies"]["skew"]["control"]["vetoed"] == 8
    assert out["any_run"]["all"]["control"]["vetoed"] == 1
    assert out["any_run"]["all"]["control"]["offsets"]["early3"]["source_gained"] == 1
    assert out["by_run"]["3_reverse"]["skew"]["control"]["offsets_changed"] == 1
    pair = out["any_run"]["gain"]["all"]
    assert pair["clear_gained"] == pair["two_gained"] == 1 and pair["base_changed"] == 0
    assert out["veto"] == dict(shift_source_gained=1, late_vs_trim_source_gained=1)


@pytest.mark.parametrize(
    "key,value,error",
    [
        ("id", "tune-1-000-0", "calendar"),
        ("group", "request", "calendar"),
        ("order", "reverse", "calendar"),
        ("rotation", False, "calendar"),
        ("new", "unknown", "calendar"),
        ("state", "clock_excluded", "state"),
        ("state", "protected", "excluded"),
        ("state", "clear_tie", "origin"),
        ("clock", None, "clock"),
    ],
)
def test_wrong_calendar_or_state(key, value, error):
    rows = _rows()
    _clear(rows[8])
    rows[8][key] = value
    with pytest.raises(Invalid, match="^ar380_" + error + "$"):
        score.report(rows)


@pytest.mark.parametrize(
    "changes,error",
    [
        (dict(complete=0), "clock"),
        (dict(complete=False), "clock"),
        (dict(half=42), "clock"),
        (dict(half=218), "clock"),
        (dict(at=True), "clock"),
        (dict(winner=False), "clock"),
        (dict(base=True), "clock"),
        (dict(half=49), "mask"),
        (dict(base=5), "mask"),
        (dict(offsets={}), "offsets"),
        (dict(secret=1), "clock"),
    ],
)
def test_corrupt_clocks(changes, error):
    rows = _rows()
    _clear(rows[0]).update(changes)
    with pytest.raises(Invalid, match="^ar380_" + error + "$"):
        score.report(rows)


@pytest.mark.parametrize(
    "name,value,error",
    [
        ("early0", 0, "offsets"),
        ("late1", 3, "mask"),
        ("trim", True, "mask"),
        ("early2", 1.0, "mask"),
        ("late3", 6, "mask"),
    ],
)
def test_shift_shape_and_short_clip_cannot_deliver_an_objection(name, value, error):
    rows = _rows()
    _clear(rows[0], base=1, margin=-40)["offsets"][name] = value
    with pytest.raises(Invalid, match="^ar380_" + error + "$"):
        score.report(rows)


def test_canonical_order_and_coverage_including_last_rotation():
    rows = _rows(True)
    with pytest.raises(Invalid, match="^ar380_size$"):
        score.report(rows[:-1], reserve=True)
    with pytest.raises(Invalid, match="^ar380_size$"):
        score.report(rows, reserve=1)
    rows[-2:] = rows[-2:][::-1]
    with pytest.raises(Invalid, match="^ar380_calendar$"):
        score.report(rows, reserve=True)


def test_reversal_keeps_two_votes_but_changes_their_origin_and_critical_status():
    rows = _rows()
    _clear(rows[8], 3)
    _clear(rows[9], 0)
    # No timing risk may be invented from a different run's insufficient margin.
    rows[9]["clock"]["half"] = 51
    panel = score.report(rows)
    p = panel["any_run"]["all"]["off_here"]
    assert p["clear_source_two_gained"] == p["clear_other_two_lost"] == 1
    assert p["two_gained"] == p["two_lost"] == 0
    assert p["critical"] == p["delays"]["80"]["lost"] == 1
    assert p["delays"]["80"]["critical_lost"] == 0
    assert panel["veto"] == {}


def test_no_support_alone_blocks_robustness_and_cannot_invent_a_lost_vote():
    rows = _rows()
    _clear(rows[10], 1, early0=None)
    _clear(rows[11], 1)
    # An equal-strength mixture has no known source even if role 0 wins.
    _clear(rows[14], 0, base=1, early1=7, late1=7, trim=7)
    out = score.report(rows)
    p = out["any_run"]["gain"]["off_here"]["offsets"]["early0"]
    assert p["critical_unsupported"] == p["supported"] == 1
    assert p["critical_lost"] == p["lost"] == 0
    assert out["any_run"]["tie"]["off_here"]["offsets"]["early1"]["gained"] == 1
    assert out["veto"] == {"shift_critical_unsupported": 1}
