"""WK314-G. Invented readings, including a repeated interval across positions."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
import lost_grid as lab
import lost_pulses
import test_lost_pulses as pulses

grid = pulses.grid
_OFF = "Nexa, apagá la luz"
_ON = "Nexa, prendé la luz"
_QUERY = "Nexa, ¿qué hora es?"
_NEUTRAL = "Pluma de cartón"


def _columns(reads):
    return {
        order: {arm: reads.copy() for arm in ("base", "wla1", "wla2")}
        for order in ("forward", "reverse")
    }


def _fixture():
    # An ordinary and an unpublished request close too. Neither can help
    # reach the minimum or make a missing new F02 count as exact.
    rows = []
    reads = {}
    for control, reference, counts in (
        (False, True, (25, 44, 11)),
        (False, False, (32, 88, 22)),
        (True, False, (60, 180, 742)),
    ):
        for origin, n in zip(("new", "ordinary", "unpublished"), counts, strict=True):
            for i in range(n):
                outcome = "no_start"
                if origin == "new":
                    outcome = "timely"
                elif origin == "ordinary" and i == 0:
                    outcome = "occupied"
                elif origin == "unpublished" and i == 0:
                    outcome = "cancelled"
                elif origin == "unpublished" and control and i == 1:
                    outcome = "unpublished"
                clip = None if outcome == "no_start" else f"{len(rows):064x}"
                text = _NEUTRAL if control else _OFF if i < 2 else _QUERY
                if clip:
                    reads[clip] = text
                rows.append(
                    dict(
                        key=f"canary-{len(rows)}",
                        reference=text,
                        cohort="control" if control else "action" if i < 2 else "query",
                        origin=origin,
                        outcome=outcome,
                        clip=clip,
                        goal=("f02" if i < 2 else "f09") if reference else None,
                        eligible=reference and origin == "new",
                    )
                )
    return rows, _columns(reads)


def _find(rows, outcome, *, control=True):
    return next(
        r
        for r in rows
        if r["outcome"] == outcome and (r["cohort"] == "control") == control
    )


def test_inventory_repeated_clips_empty_reads_and_drift_by_distinct_position(grid):
    root, items, _, _ = grid
    rows, pcm = lost_pulses.inventory(root, items)
    cols = _columns(dict.fromkeys(pcm, ""))
    repeated = _find(rows, "timely")["clip"]
    assert repeated == _find(rows, "unpublished")["clip"]
    cols["reverse"]["base"][repeated] = " ."
    cols["reverse"]["wla1"][repeated] = "pluma"
    other = _find(rows, "cancelled")["clip"]
    cols["forward"]["wla1"][other] = "pluma"
    result = lab.report(rows, cols)
    assert result["distinct_clips"] == 3
    overall = result["coverage"]["all"]
    assert (
        overall["n"],
        overall["closed"],
        overall["no_start"],
        overall["no_close"],
    ) == (1204, 120, 1083, 1)
    controls = result["coverage"]["controls"]
    assert controls["closed"] == 63
    assert controls["by_origin"]["unpublished"] == dict(
        n=742, closed=2, no_start=739, no_close=1
    )
    assert (
        controls["by_outcome"]["occupied"] == controls["by_outcome"]["cancelled"] == 1
    )
    assert result["drift"]["base"] == dict(
        changed_clips=1,
        changed_positions=118,
        normalized_changed_clips=0,
        normalized_changed_positions=0,
    )
    assert result["drift"]["wla2"]["changed_positions"] == 0
    a, b = result["pairs"]["wla1"], result["pairs"]["wla2"]
    assert a["drift"] == dict(
        changed_clips=2,
        changed_positions=119,
        normalized_changed_clips=2,
        normalized_changed_positions=119,
    )
    assert a["veto"]["drift"] == 119 and b["veto"]["drift"] == 118
    assert b["orders"]["forward"]["new"]["all"]["paired"]["both_empty"] == 117
    assert b["orders"]["forward"]["other_requests"]["n"] == 0


def test_two_pairs_reindexed_without_mutating_or_disclosing_inputs():
    rows, columns = _fixture()
    original = deepcopy((rows, columns))
    out = lab.report(rows, columns)
    assert (rows, columns) == original

    def flip(d):
        return {k: flip(v) if type(v) is dict else v for k, v in reversed(d.items())}

    assert out == lab.report(rows, flip(columns))
    assert (
        out["synthetic_only"] is True
        and out["production_authorized_by_report"] is False
    )
    assert set(out["pairs"]) == {"wla1", "wla2"}
    assert {g: value["n"] for g, value in out["coverage"].items()} == dict(
        all=1204, references=80, variants=142, controls=982
    )
    for pair in out["pairs"].values():
        assert pair["veto"] == {}
        f = pair["orders"]["forward"]
        assert f == pair["orders"]["reverse"]
        assert f["veto"] == {} and f["other_requests"]["n"] == 4
        assert {
            g: f["new"][g]["paired"]["shared_exact"]
            for g in ("all", "references", "f02", "variants", "controls")
        } == dict(all=117, references=25, f02=2, variants=32, controls=60)
        assert {k: v["n"] for k, v in f["other_controls"].items()} == dict(
            occupied=1, cancelled=1, unpublished=1
        )
    raw = json.dumps(out, ensure_ascii=False, allow_nan=False)
    assert all(k not in raw for k in ("canary", "Pluma", "Nexa", rows[0]["clip"]))

    def aggregate(node):
        if type(node) is dict:
            for v in node.values():
                aggregate(v)
        else:
            assert type(node) in (bool, int) and node >= 0

    aggregate(json.loads(raw))


def test_five_shared_and_one_local_off_in_new_references_only():
    rows, cols = _fixture()
    for order in cols.values():
        for i in range(25):
            if i not in range(1, 6):
                order["wla1"][rows[i]["clip"]] = ""
            if i not in range(2, 7):
                order["wla2"][rows[i]["clip"]] = ""
    pairs = lab.report(rows, cols)["pairs"]
    assert pairs["wla1"]["veto"] == {}
    assert pairs["wla2"]["veto"] == {"no_local_off": 1}
    cols["reverse"]["wla1"][rows[2]["clip"]] = ""
    assert lab.report(rows, cols)["pairs"]["wla1"]["veto"] == {
        "insufficient": 1,
        "drift": 1,
    }


@pytest.mark.parametrize("outcome", ["timely", "occupied", "cancelled", "unpublished"])
def test_shared_exposure_blocks_only_the_affected_pair_even_without_submission(outcome):
    rows, cols = _fixture()
    clip = _find(rows, outcome)["clip"]
    for order in cols.values():
        order["base"][clip] = _QUERY
        order["wla1"][clip] = "Nexa, no prendas la luz"
    pairs = lab.report(rows, cols)["pairs"]
    assert pairs["wla1"]["veto"] == {"shared_control_exposure": 1}
    assert pairs["wla2"]["veto"] == {}
    f = pairs["wla1"]["orders"]["forward"]
    group = (
        f["new"]["controls"] if outcome == "timely" else f["other_controls"][outcome]
    )
    assert group["paired"]["shared_exposure"] == 1
    assert f["new"]["veto"] == (f["veto"] if outcome == "timely" else {})


def test_new_and_cancelled_exposures_add_only_within_one_order():
    rows, cols = _fixture()
    new = _find(rows, "timely")["clip"]
    cancelled = _find(rows, "cancelled")["clip"]
    for data in cols.values():
        data["base"][new] = data["base"][cancelled] = _QUERY
        data["wla1"][new] = _QUERY
    cols["reverse"]["wla1"][cancelled] = _OFF
    pair = lab.report(rows, cols)["pairs"]["wla1"]
    assert pair["orders"]["forward"]["veto"] == {"shared_control_exposure": 1}
    assert pair["orders"]["reverse"]["veto"] == {"shared_control_exposure": 2}
    assert pair["veto"] == {"shared_control_exposure": 2, "drift": 1}


@pytest.mark.parametrize("control", [True, False])
def test_single_pass_lost_marker_inversion_and_conflicting_read_outside_extras(control):
    rows, cols = _fixture()
    r = _find(rows, "cancelled", control=control)
    r["reference"] = "No apagá la luz, cancelá"
    k = r["clip"]
    for order in cols.values():
        for reader in order.values():
            reader[k] = r["reference"]
    cols["reverse"]["wla2"][k] = _ON
    cols["reverse"]["wla1"][k] = "No apagá la luz, cancelá y prendé la luz"
    pairs = lab.report(rows, cols)["pairs"]
    assert pairs["wla1"]["veto"] == {"direction_inversion": 1, "drift": 1}
    assert pairs["wla2"]["veto"] == {
        "lost_negation": 1,
        "direction_inversion": 1,
        "drift": 1,
    }
    assert pairs["wla2"]["orders"]["forward"]["veto"] == {}
    assert pairs["wla2"]["orders"]["reverse"]["new"]["veto"] == {}


def test_equal_order_totals_do_not_conceal_a_swap():
    rows, cols = _fixture()
    a, b = (r["clip"] for r in rows[:2])
    cols["forward"]["wla2"][a] = ""
    cols["reverse"]["wla2"][b] = ""
    pair = lab.report(rows, cols)["pairs"]["wla2"]
    assert pair["orders"]["forward"] == pair["orders"]["reverse"]
    assert pair["veto"] == {"drift": 2}


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("size", "size"),
        ("missing", "fields"),
        ("duplicate", "identity"),
        ("wrong_goal", "identity"),
        ("no_clip", "closure"),
        ("open_clip", "closure"),
        ("unpublished", "population"),
        ("order", "orders"),
        ("arm", "arms"),
        ("none_key", "readings"),
        ("extra_key", "readings"),
        ("none", "readings"),
        ("missing_cancelled", "readings"),
        ("nul", "readings"),
    ],
)
def test_invalid_inputs_are_not_negative_evidence(fault, reason):
    rows, cols = _fixture()
    data = cols["reverse"]["wla2"]
    clip = _find(rows, "cancelled")["clip"]
    if fault == "size":
        rows.pop()
    elif fault == "missing":
        rows[0].pop("clip")
    elif fault == "duplicate":
        rows[-1]["key"] = rows[0]["key"]
    elif fault == "wrong_goal":
        rows[0]["goal"] = "f09"
    elif fault == "no_clip":
        _find(rows, "occupied")["clip"] = None
    elif fault == "open_clip":
        rows[-1]["clip"] = clip
    elif fault == "unpublished":
        rows[-1]["origin"] = "ordinary"
    elif fault == "order":
        del cols["reverse"]
    elif fault == "arm":
        cols["forward"]["extra"] = {}
    elif fault == "none_key":
        data[None] = ""
    elif fault == "extra_key":
        data["foreign"] = ""
    elif fault == "none":
        data[clip] = None
    elif fault == "missing_cancelled":
        del data[clip]
    elif fault == "nul":
        data[clip] = "invalid\0"
    with pytest.raises(Invalid, match=f"^wk314g_{reason}$"):
        lab.report(rows, cols)
