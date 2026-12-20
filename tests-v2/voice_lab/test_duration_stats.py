"""RT101-T. Exercise both real catalog formats with deterministic synthetic clocks."""

from copy import deepcopy
import json

import pytest

import duration_compute as bench
import duration_inputs as inputs
import duration_stats as lab
from experiment import Invalid
from hybrid_run import encode
from test_duration_inputs import _schedule


LIMIT = 210_000_000
ZERO = [0] * 8
DIFFERENT = [2, 0, 1, 1, 2, 0, 1, 2]
PLAIN = [2, 0, 1, 1, 0, 0, 0, 0]
CAUTION = [2, 0, 1, 0, 2, 1, 1, 0]


def _fixture(lengths, *, suite="ba1", times=None):
    slots, events, activity = _schedule(lengths)
    for i, ((case, _, marks), event, active) in enumerate(
        zip(slots, events, activity, strict=True)
    ):
        if suite != "ba1":
            case["split"] = "design" if i % 2 == 0 else "evaluation"
            adapter = (
                inputs.ft97.adapter if suite == "vd54" else inputs.ft97.fresh.audio
            )
            event["id"] = active["id"] = adapter.label(i)
            marks["slot"] = i
        if i == 0:
            marks["onset"] = 0
    rows, info = inputs._inventory(suite, "1" * 64, slots, events, activity)
    catalog = bench._catalog(rows)
    passes = {}
    for j, order in enumerate(bench.ORDERS):
        load = dict(wall_ns=999_999_999 + j, cpu_ns=5, peak_rss_kib=10 + 20 * j)
        records = []
        for i, n, _ in catalog:
            wall, codes = times[i][j] if times else (1 + i, ZERO)
            records.append(
                dict(
                    position=i,
                    samples=n,
                    wall_ns=wall,
                    cpu_ns=2**53 + 1 + i,
                    codes=deepcopy(codes),
                    status="failed" if codes is None else "ok",
                )
            )
        if order == "reverse":
            records.reverse()
        passes[order] = bench._result(load, 20 + 20 * j, records)
    data = bench._receipt(catalog, passes)
    return info, bench.validate(data, rows)


def test_strict_budget_sparse_duplicated_pcm_failures_and_drift(capsys):
    # All six eligible clips have identical PCM. Their status and costs differ.
    times = {
        0: ((LIMIT - 1, DIFFERENT), (LIMIT - 1, DIFFERENT)),
        2: ((LIMIT, ZERO), (LIMIT - 1, ZERO)),
        3: ((LIMIT + 1, ZERO), (LIMIT - 1, CAUTION)),
        4: ((1, None), (LIMIT, ZERO)),
        6: ((2, PLAIN), (2, None)),
        8: ((3 * LIMIT, None), (LIMIT + 1, None)),
    }
    info, data = _fixture(
        [5120, 5119, 5120, 5120, 5120, 109441, 5120, 5119, 5120], times=times
    )
    before = encode([info, data])
    result = lab.report(info, data)
    assert before == encode([info, data])
    assert result["scheduled"] == 9 and result["eligible"] == 6
    assert result["population"]["request"] == 6
    assert result["excluded"] == dict(
        no_clip=0, missing_wave=0, too_short=2, too_long=1
    )
    assert result["prepare_budget_ns"] == 1_000_000_000 and result["budget_ns"] == LIMIT
    assert result["preparation"] == dict(
        forward=dict(
            wall_ns=999_999_999,
            cpu_ns=5,
            before_budget=True,
            peak_rss_kib=10,
            pass_peak_rss_kib=20,
        ),
        reverse=dict(
            wall_ns=1_000_000_000,
            cpu_ns=5,
            before_budget=False,
            peak_rss_kib=30,
            pass_peak_rss_kib=40,
        ),
    )
    group = result["groups"]["all"]
    assert group["n"] == 6
    assert group["forward"] == dict(
        attempts=6,
        ok=4,
        failed=2,
        ok_before_budget=2,
        at_budget=1,
        over_budget=2,
        wall_ns=dict(p50=LIMIT - 1, p95=3 * LIMIT, p99=3 * LIMIT, max=3 * LIMIT),
        cpu_ns=dict(p50=2**53 + 4, p95=2**53 + 9, p99=2**53 + 9, max=2**53 + 9),
        plain_lead160_disagree=2,
        plain_action_nonzero=2,
        lead160_action_nonzero=1,
        either_action_nonzero=2,
        action_disagree=2,
    )
    reverse = group["reverse"]
    assert reverse["failed"] == 2 and reverse["ok_before_budget"] == 3
    assert reverse["plain_lead160_disagree"] == 2 and reverse["action_disagree"] == 1
    assert group["paired"] == dict(
        both_ok=3,
        both_ok_before_budget=1,
        both_failed=1,
        status_changed=2,
        codes_changed=1,
    )
    assert result["groups"]["partial"]["paired"]["both_ok_before_budget"] == 1
    assert result["groups"]["control"]["paired"]["both_failed"] == 1
    assert result["groups"]["off_literal"]["paired"]["codes_changed"] == 1
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("suite", ["ba1", "vd54", "vd86"])
def test_aggregates_have_no_individual_records_and_no_order_dependency(suite):
    info, data = _fixture([5120, 109440], suite=suite)
    out = lab.report(info, data)
    assert out["synthetic_only"] and out["suite"] == suite
    assert (
        not out["physical_actions_measured"]
        and not out["production_authorized_by_report"]
    )
    assert not out["rpc_limits_applied"] and not out["independent_validation"]
    assert out["groups"].keys() == info["groups"].keys()
    assert out == lab.report(json.loads(encode(info)), json.loads(encode(data)))
    raw = encode(out)
    assert len(raw) < 32 * 1024
    assert all(
        k not in raw for k in (b"[", b"position", b"sha256", b'"codes"', b"test-")
    )
    empty = out["groups"]["control"]
    assert empty["n"] == 0 and not any(empty["paired"].values())
    for side in bench.ORDERS:
        for key in ("cpu_ns", "wall_ns"):
            assert empty[side][key] == dict.fromkeys(("p50", "p95", "p99", "max"))
        assert (
            empty[side]["attempts"] == empty[side]["ok"] == empty[side]["failed"] == 0
        )


def test_nearest_rank_keeps_integer_precision():
    group = lab.report(*_fixture([5120] * 100))["groups"]["all"]
    for side in bench.ORDERS:
        assert group[side]["wall_ns"] == dict(p50=50, p95=95, p99=99, max=100)
        assert group[side]["cpu_ns"] == {
            k: 2**53 + v for k, v in group[side]["wall_ns"].items()
        }


def test_sample_bounds_and_nested_populations_include_each_right_endpoint():
    lengths = [
        5120,
        64000,
        64001,
        78080,
        78081,
        80640,
        80641,
        93440,
        93441,
        102400,
        102401,
        109440,
    ]
    out = lab.report(*_fixture(lengths))
    assert [out["groups"][k]["n"] for k in inputs.BANDS] == [2] * 6
    cumulative = out["cumulative_samples"]
    assert list(cumulative) == ["64000", "78080", "80640", "93440", "102400", "109440"]
    assert [row["n"] for row in cumulative.values()] == [2, 4, 6, 8, 10, 12]
    assert cumulative["109440"] == out["groups"]["all"]
    assert cumulative["64000"] == out["groups"]["duration/le4000"]
    only_long = lab.report(*_fixture([109440]))["cumulative_samples"]
    assert only_long["102400"]["n"] == 0
    assert only_long["109440"]["n"] == 1


@pytest.mark.parametrize(
    ("path", "replacement"),
    [
        (("inventory_sha256",), "9" * 64),
        (("synthetic_only",), False),
        (("scheduled",), 5),
        (("eligible",), True),
        (("population", "request"), [0, 1, 2, 3]),
        (("population", "off_literal"), [0, 2]),
        (("population", "split/guard"), []),
        (("excluded", "no_clip"), [0]),
        (("groups", "request"), [0, 2]),
        (("groups", "off_literal"), []),
        (("groups", "partial"), [0, 2]),
        (("groups", "complete"), [3]),
        (("groups", "split/tune"), [3]),
        (("groups", "all"), [0, 3, 2]),
        (("groups", "all"), [0, 2, 2]),
        (("groups", "all"), [False, 2, 3]),
        (("groups", "duration/le4000"), [0, 2]),
        (("groups", "unknown"), []),
    ],
)
def test_rejects_population_or_membership_drift(path, replacement):
    info, data = _fixture([5120, 5119, 64001, 78081])
    field = info if len(path) == 1 else info[path[0]]
    field[path[-1]] = replacement
    with pytest.raises(Invalid):
        lab.report(info, data)


def test_rejects_wrong_bands_even_when_a_partition_and_same_counts():
    info, data = _fixture([64000, 64001])
    a, b = inputs.BANDS[:2]
    info["groups"].update({a: [1], b: [0]})
    with pytest.raises(Invalid, match="rt101t_bands"):
        lab.report(info, data)


@pytest.mark.parametrize("side", bench.ORDERS)
@pytest.mark.parametrize(
    "fault", ["order", "duplicate", "omission", "samples", "wall", "codes", "rss"]
)
def test_rejects_broken_pass_bindings(side, fault):
    info, data = _fixture([64000, 5119, 64000])
    run = data["passes"][side]
    rows = run["rows"]
    if fault == "order":
        rows.reverse()
    elif fault == "duplicate":
        rows[0] = rows[1]
    elif fault == "omission":
        rows.pop()
    elif fault == "samples":
        rows[0]["samples"] -= 1
    elif fault == "wall":
        rows[0]["wall_ns"] = True
    elif fault == "codes":
        rows[0]["codes"][7] = 1  # No address or target.
    elif fault == "rss":
        run["peak_rss_kib"] = run["load"]["peak_rss_kib"] - 1
    with pytest.raises(Invalid):
        lab.report(info, data)


def test_failures_alone_are_still_timed_and_never_code_disagreement():
    out = lab.report(*_fixture([5120], times={0: ((1, None), (LIMIT, None))}))
    group = out["groups"]["all"]
    assert group["forward"]["wall_ns"]["p50"] == 1
    assert group["forward"]["ok_before_budget"] == 0
    assert group["reverse"]["at_budget"] == 1
    assert group["reverse"]["plain_lead160_disagree"] == 0
    assert group["paired"] == dict(
        both_ok=0,
        both_ok_before_budget=0,
        both_failed=1,
        status_changed=0,
        codes_changed=0,
    )


def test_provenance_comes_from_the_inventory_and_codes_survive_late_results():
    lead = [0] * 4 + [2, 0, 2, 3]
    info, data = _fixture([5120], times={0: ((LIMIT, lead), (LIMIT + 1, ZERO))})
    data.pop("synthetic_only", None)
    data["requires_synthetic_source"] = True
    result = lab.report(info, data)
    group = result["groups"]["all"]
    assert result["synthetic_only"] is True
    assert group["forward"]["plain_action_nonzero"] == 0
    assert group["forward"]["lead160_action_nonzero"] == 1
    assert group["forward"]["either_action_nonzero"] == 1
    assert group["paired"]["codes_changed"] == 1
    assert group["paired"]["both_ok_before_budget"] == 0
    assert group["paired"]["both_ok"] == 1


@pytest.mark.parametrize(
    ("field", "wrong"),
    [
        ("rpc_limits_applied", True),
        ("catalog_sha256", "3" * 64),
        ("n", True),
        ("prepare_budget_ns", 1_000_000_001),
        ("budget_ns", 210_000_000.0),
    ],
)
def test_different_experiment_cannot_be_bound(field, wrong):
    info, data = _fixture([64000])
    data[field] = wrong
    with pytest.raises(Invalid):
        lab.report(info, data)
