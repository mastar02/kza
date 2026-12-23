"""HX946. Synthetic HX918 observations joined to HX926 inventories."""

from copy import deepcopy
import json

import pytest

from experiment import Invalid
from hybrid_run import encode
from temporal_reads_bank import Bank
import temporal_reads_cost as cost
from temporal_reads_feeds import feeds
from temporal_reads_house import run
from test_boundary_trace import _manifest
from test_temporal_reads_cost import _CANARY, _data
from test_temporal_reads_frame import _clip, _row
from test_temporal_reads_house import _executor
from test_temporal_reads_nano import _cut
import test_temporal_reads_scripts as fixtures

population = fixtures.population
_MS = 1_000_000


def _inputs(n=3, *, partial=False, readings=None):
    keys, wla, nano = _data(n, readings=readings)
    if partial:
        for length in (640, 1920):
            key = next(iter(_cut(length)))
            keys.insert(len(keys) // 2, key)
            for reads in wla.values():
                reads[key] = dict(_row(_clip(length)), key=key)
        wla = dict(
            forward={k: wla["forward"][k] for k in keys},
            reverse={k: wla["reverse"][k] for k in reversed(keys)},
        )
    cases = _manifest("tune")[: len(keys)]
    rows = [
        [
            k,
            c["id"],
            c["sha256"],
            c["samples"],
            1280,
            1280 + wla["forward"][k]["samples"],
        ]
        for k, c in zip(keys, cases, strict=True)
    ]
    return Bank({c["id"]: c for c in cases}, [], {}, rows, {}), wla, nano


def test_physical_clocks_and_batch_boundaries_survive_first_use_projection():
    readings = {
        d: [(i * _MS, f"{_CANARY}-{d}-{i}") for i in range(1, 224)]
        for d in ("forward", "reverse")
    }
    bank, wla, nano = _inputs(223, partial=True, readings=readings)
    keys = [row[0] for row in bank.rows]
    full = [k for k in keys if wla["forward"][k]["samples"] == 1280]
    assert [len(o["reverse"]) for o, _ in nano] == [222, 1]
    wla["reverse"][full[0]]["text"] = "alternate synthetic"
    before = deepcopy((bank, wla, nano))
    columns, report = feeds(bank, wla, nano)
    assert (bank, wla, nano) == before
    assert list(wla["reverse"]) == keys[::-1]
    assert list(columns) == ["forward", "reverse"]
    assert {k: v for k, v in report.items() if k != "joint"} == cost.report(
        keys, wla, nano
    )
    assert report["wla"]["reverse"]["first"]["wall_ns"]["max"] == 223 * _MS
    for d, (primary, texts) in columns.items():
        assert list(primary) == keys and primary == wla[d]
        assert list(texts) == full
        assert texts == {k: r["text"] for o, _ in nano for k, r in o[d].items()}
    both = report["joint"]
    assert both["n"] == 223 and both["excluded_partial_frame"] == 2
    assert columns["reverse"][1][full[-1]] == f"{_CANARY}-reverse-223"
    assert both["concurrency_measured"] is both["end_to_end_measured"] is False
    assert both["forward"]["waits_ms"]["1500"] == dict(
        parallel=dict(available=223, timeout=0),
        serial=dict(available=149, timeout=74),
    )
    raw = encode(report)
    assert json.loads(raw) == report
    assert not any(s.encode() in raw for s in (*keys, _CANARY, "alternate synthetic"))
    columns["reverse"][0][full[0]]["text"] = "changed"
    assert (bank, wla, nano) == before


@pytest.mark.parametrize("wait", [0, 100, 300, 800, 1500])
def test_max_and_sum_with_one_wait_are_strict_to_one_ns_in_both_passes(wait):
    limit = (1800 - wait) * _MS
    long = [limit + i for i in (-1, 0, 1, -11, -10, -9)]
    # Nano dominates the forward pass, WLA the reverse. Opposite digests
    # at the boundary keep totals equal while changing availability.
    readings = dict(forward=[(t, _CANARY) for t in long], reverse=[(10, _CANARY)] * 6)
    bank, wla, nano = _inputs(6, readings=readings)
    for key, t in zip(wla["reverse"], long, strict=True):
        wla["forward"][key]["wall_ns"] = 10
        wla["reverse"][key]["wall_ns"] = t
    joint = feeds(bank, wla, nano)[1]["joint"]
    for d in ("forward", "reverse"):
        assert joint[d]["waits_ms"][str(wait)] == dict(
            parallel=dict(available=4, timeout=2), serial=dict(available=1, timeout=5)
        )
        for row in joint[d]["waits_ms"]["1800"].values():
            assert row == dict(available=0, timeout=6)
    assert joint["stability"]["waits_ms"][str(wait)] == dict(
        parallel=dict(both=2, forward_only=2, reverse_only=2, neither=0),
        serial=dict(both=0, forward_only=1, reverse_only=1, neither=4),
    )


def test_empty_responses_are_observations_and_never_also_timeouts():
    rows = [(1, _CANARY), (2, ""), (3, " "), (4, "different")]
    bank, wla, nano = _inputs(4, readings=dict(forward=rows, reverse=rows))
    nano_only, wla_only, neither, both = wla["forward"]
    wla["forward"][nano_only].update(text=" ", wall_ns=1800 * _MS)
    wla["forward"][wla_only]["text"] = "only primary"
    wla["forward"][both]["text"] = "no agreement required"
    columns, report = feeds(bank, wla, nano)
    assert (
        columns["forward"][1][wla_only] == "" and columns["forward"][1][neither] == " "
    )
    joint = report["joint"]
    assert (joint["forward"]["nonempty"], joint["forward"]["empty"]) == (1, 3)
    assert (joint["reverse"]["nonempty"], joint["reverse"]["empty"]) == (2, 2)
    for mode in ("parallel", "serial"):
        assert joint["forward"]["waits_ms"]["0"][mode] == dict(available=1, timeout=0)
        assert joint["forward"]["waits_ms"]["1800"][mode] == dict(
            available=0, timeout=1
        )


def test_only_partial_frames_preserve_wla_without_inventing_nano():
    bank, wla, nano = _inputs(0, partial=True)
    assert nano == []
    columns, report = feeds(bank, wla, nano)
    joint = report["joint"]
    assert joint["n"] == 0 and joint["excluded_partial_frame"] == 2
    for d, (primary, texts) in columns.items():
        assert list(primary) == list(wla["forward"]) and primary == wla[d]
        assert texts == {} and joint[d]["empty"] == joint[d]["nonempty"] == 0
        for wait in joint[d]["waits_ms"].values():
            assert all(x == dict(available=0, timeout=0) for x in wait.values())


def test_house_consumes_both_orders_with_deduplicated_positions(population):
    bank, primary, texts = population
    wla = dict(forward=primary, reverse=dict(reversed(primary.items())))
    readings = [(100, t) for t in texts.values()]
    _, _, nano = _data(len(texts), readings=dict(forward=readings, reverse=readings))
    orders, _ = nano[0]
    for d in orders:
        orders[d] = dict(zip(texts, orders[d].values(), strict=True))
    columns, report = feeds(bank, wla, nano)
    assert report["n"] == 5 < len(bank.deliveries) and report["joint"]["n"] == 3
    for pair in columns.values():
        assert pair == (primary, texts)
    _, proof, results = run(bank, columns, _executor(bank, columns))
    assert proof["binding"] == bank.binding()
    for reasons, literals, _ in results.values():
        assert list(reasons) == list(literals) == list(bank.deliveries)


def test_both_readers_can_agree_internally_but_not_match_the_manifest_length():
    bank, wla, nano = _inputs()
    a = bank.rows[0][0]
    for reads in wla.values():
        reads[a]["samples"] += 1280
    assert cost.report(list(wla["forward"]), wla, nano)["n"] == 3
    with pytest.raises(Invalid, match="^hx946_size$"):
        feeds(bank, wla, nano)


@pytest.mark.parametrize(
    "change,code",
    [
        ("bank_order", "hx918_order"),
        ("duplicate", "hx926_digest"),
        ("malformed", "hx946_input"),
        ("off_grid", "hx926_range"),
        ("wla_reverse", "hx918_order"),
        ("wla_clock", "wt102_clock"),
        ("nano_reverse", "hx918_order"),
        ("nano_clock", "hx918_pass"),
        ("missing_batch", "hx918_batches"),
    ],
)
def test_never_repair_an_invalid_schedule_or_clock_before_validation(change, code):
    bank, wla, nano = _inputs()
    orders, _ = nano[0]
    key = bank.rows[0][0]
    if change == "bank_order":
        bank.rows.reverse()
    elif change == "duplicate":
        bank.rows[1][0] = key
    elif change == "malformed":
        bank.rows[1][1] = object()
    elif change == "off_grid":
        bank.rows[1][-1] -= 1
    elif change == "wla_reverse":
        wla["reverse"] = dict(reversed(wla["reverse"].items()))
    elif change == "wla_clock":
        wla["reverse"][key]["wall_ns"] = True
    elif change == "nano_reverse":
        orders["reverse"] = dict(reversed(orders["reverse"].items()))
    elif change == "nano_clock":
        orders["reverse"][key]["latency_ms"] = 0.5
    else:
        nano.clear()
    with pytest.raises(Invalid, match=f"^{code}$"):
        feeds(bank, wla, nano)
