"""SC2 and TD1. Synthetic clocks, resealed reports and opaque rejection."""

import pytest

import measurement_check as check
import spanish_adapter
import tdt_run
from experiment import Invalid
from hybrid_run import encode, sha
from spanish_adapter import stats

CANARY = "private-synthetic-clock-sentinel"
RUNNERS = {"td1": tdt_run, "sc2": spanish_adapter}


@pytest.fixture(params=RUNNERS)
def tag(request):
    return request.param


def measures(tag, scale=1):
    # Tight wall bound, multithreaded CPU, and deliberately anticorrelated
    # per-clip work. The two orders are independently timed.
    data = dict(load_ns=scale, peak_rss_kib=256)
    wall = scale
    if tag == "sc2":
        data.update(training_features=stats([scale] * 2160), fits_ns=[2, 3])
        wall += 2160 * scale + 5
        n = 2119
        pairs = (("greedy_pair", "combined", 2),)
    else:
        n = 637
        pairs = (
            ("base_decoder", "base_total", 2),
            ("alternative_decoder", "alternative_total", 3),
        )
    for index, order in enumerate(("forward", "reverse"), 1):
        samples = [i * scale * index for i in range(1, n + 1)]
        rows = {"encoder": stats(samples)}
        wall += sum(samples)
        for name, total, factor in pairs:
            decode = [i * factor for i in reversed(samples)]
            rows[name] = stats(decode)
            rows[total] = stats([a + b for a, b in zip(samples, decode, strict=True)])
            wall += sum(decode)
        data[order] = rows
    data.update(total_ns=wall, process_ns=wall * 3)
    return data


def reject(tag, data):
    with pytest.raises(Invalid, match=f"^{tag}_measurements$"):
        getattr(check, tag)(data)


def test_distinct_views_shared_work_and_cpu_are_not_double_charged(tag):
    data = measures(tag)
    get = getattr(check, tag)
    assert get(data) is None
    data["process_ns"] = 1
    data["total_ns"] += 20
    assert get(data) is None
    data["total_ns"] -= 21
    reject(tag, data)


@pytest.mark.parametrize("invalid", [0, -1, True, False, 1.0, "1", None, 2**63])
def test_all_metrics_must_be_bounded_positive_integers(tag, invalid):
    data = measures(tag)
    for key in ("process_ns", "peak_rss_kib", "total_ns", "load_ns"):
        reject(tag, dict(data, **{key: invalid}))
    original = data["forward"]["encoder"]
    for key in original:
        data["forward"]["encoder"] = dict(original, **{key: invalid})
        reject(tag, data)


def test_closed_objects_and_required_keys(tag):
    data = measures(tag)
    reject(tag, None)
    reject(tag, [])
    for obj in (data, data["reverse"], data["forward"]["encoder"]):
        obj[CANARY] = CANARY
        reject(tag, data)
        del obj[CANARY]
        for key in list(obj):
            old = obj.pop(key)
            reject(tag, data)
            obj[key] = old
    reject(tag, dict(data, reverse=None))
    data["forward"]["encoder"] = {}
    reject(tag, data)


@pytest.mark.parametrize(
    "invalid", [True, (1, 2), [1], [1, 2, 3], [True, 1], [0, 1], [1, 2**63]]
)
def test_two_fit_times_are_mandatory(invalid):
    reject("sc2", dict(measures("sc2"), fits_ns=invalid))


def test_cardinality_follows_the_intervals_not_the_publications(tag):
    data = measures(tag)
    if tag == "sc2":
        reject(tag, dict(data, training_features=stats([1] * 2119)))
    for row in data["reverse"].values():
        row["n"] = 690 if tag == "td1" else 2160
    reject(tag, data)


@pytest.mark.parametrize("delta", [-1, 1])
def test_total_must_be_possible_at_the_exact_nearest_ranks(delta):
    # The 50th observation percentile is the 1080th of 2160. All ranks
    # from there through max are 3. Earlier observations can range 1..3.
    data = measures("sc2")
    prefix = 1 if delta < 0 else 3
    row = stats([prefix] * 1079 + [3] * 1081)
    data["training_features"] = row
    data["total_ns"] += 10000
    check.sc2(data)
    row["total_ns"] += delta
    reject("sc2", data)


@pytest.mark.parametrize("view", ["combined", "base_total", "alternative_total"])
@pytest.mark.parametrize("order", ["forward", "reverse"])
def test_exact_subtotals_and_compatible_but_not_additive_percentiles(order, view):
    tag = "sc2" if view == "combined" else "td1"
    data = measures(tag)
    rows = data[order]
    combined = rows[view]
    decoder = rows["greedy_pair" if tag == "sc2" else view.replace("total", "decoder")]
    encoder = rows["encoder"]
    assert combined["p95_ns"] != encoder["p95_ns"] + decoder["p95_ns"]
    for change in (
        dict(total_ns=combined["total_ns"] - 1),
        dict(p50_ns=decoder["p50_ns"]),
        dict(p95_ns=combined["p99_ns"] + 1),
        dict(max_ns=decoder["max_ns"] + encoder["max_ns"] + 1),
    ):
        rows[view] = dict(combined, **change)
        reject(tag, data)


@pytest.mark.parametrize(
    "impossible",
    [
        # Both inputs have 51 values of 100, so at least one sum is 200.
        [101] * 99 + [102, 199],
        # No pair can exceed the sum of both maxima.
        [100] + [101] * 99 + [201],
        # The maximum meets both joint bounds but the median cannot be
        # below 101, even when all smaller values are paired with 100.
        [99] * 51 + [103] * 48 + [107, 200],
    ],
)
def test_valid_individual_series_and_total_cannot_mask_impossible_pairs(impossible):
    first = stats([1] * 50 + [100] * 51)
    second = first.copy()
    both = stats(impossible)
    assert both["n"] == 101
    assert both["total_ns"] == first["total_ns"] + second["total_ns"]
    ranks = check._ranks(101)
    lower = [check._series(row, 101, ranks, "invalid_row") for row in (first, second)]
    check._series(both, 101, ranks, "invalid_row")
    with pytest.raises(Invalid, match="^not_paired$"):
        check._combined(first, second, both, lower, ranks, "not_paired")


def test_total_is_checked_even_when_all_individual_ranks_fit():
    # Same quantiles and feasible total, but hidden work in one view.
    x = stats(list(range(1, 102)))
    y = stats([2] * 101)
    both = stats([i + 2 for i in range(1, 102)])
    ranks = check._ranks(101)
    minima = [check._series(row, 101, ranks, "invalid_row") for row in (x, y)]
    check._combined(x, y, both, minima, ranks, "not_paired")
    both["total_ns"] -= 1
    check._series(both, 101, ranks, "invalid_row")
    with pytest.raises(Invalid, match="^not_paired$"):
        check._combined(x, y, both, minima, ranks, "not_paired")


@pytest.mark.parametrize("fault", ["extra", "count", "total", "bool"])
def test_resealed_invalid_measurements_fail_closed(
    tag, fault, tmp_path, monkeypatch, capsys
):
    runner = RUNNERS[tag]
    root = tmp_path.resolve()
    label = f"{tag}-report-test"
    out = root / f"{label}.json"
    previous = dict(production_authorized_by_report=False, measurements=measures(tag))
    fresh = dict(previous, measurements=measures(tag, scale=2))
    monkeypatch.setattr(runner, "experiment", lambda _: fresh)
    monkeypatch.setattr(runner.resource, "setrlimit", lambda *args: None)
    out.write_bytes(encode(previous))
    out.chmod(0o600)
    original = sha(out.read_bytes())
    assert runner.run(root, out, original) == original
    row = previous["measurements"]["reverse"]["encoder"]
    if fault == "extra":
        row[CANARY] = CANARY
    elif fault == "count":
        row["n"] -= 1
    elif fault == "total":
        row["total_ns"] -= 1
    else:
        previous["measurements"]["load_ns"] = True
    forged = encode(previous)
    out.write_bytes(forged)
    assert sha(forged) != original
    assert runner.main([str(root), label, "--verify", sha(forged)]) == 2
    captured = capsys.readouterr()
    assert captured.out == f"{tag}_measurements\n" and not captured.err
    assert out.read_bytes() == forged


def test_invalid_fresh_result_never_published_or_used_for_reverification(
    tag, tmp_path, monkeypatch
):
    runner = RUNNERS[tag]
    root = tmp_path.resolve()
    out = root / f"{tag}-report-initial.json"
    fresh = dict(production_authorized_by_report=False, measurements=measures(tag))
    monkeypatch.setattr(runner, "experiment", lambda _: fresh)
    pin = runner.run(root, out)
    fresh["measurements"]["forward"][CANARY] = CANARY
    with pytest.raises(Invalid, match=f"^{tag}_measurements$"):
        runner.run(root, out, pin)
    assert sha(out.read_bytes()) == pin
    other = root / f"{tag}-report-second.json"
    with pytest.raises(Invalid, match=f"^{tag}_measurements$"):
        runner.run(root, other)
    assert not other.exists()


def test_constant_encoder_shifts_every_percentile_by_the_same_amount():
    data = measures("sc2")
    rows = data["forward"]
    rows["encoder"] = stats([100] * 2119)
    rows["combined"] = stats([2 * i + 100 for i in range(1, 2120)])
    check.sc2(data)
    # Still ordered, individually plausible and with the right totals. But a
    # constant shift cannot change ranks, even with no per-clip trace.
    rows["combined"]["p50_ns"] -= 1
    reject("sc2", data)
