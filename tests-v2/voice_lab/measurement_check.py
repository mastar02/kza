"""Validate SC2 and TD1 timing aggregates without comparing independent clocks."""

from experiment import require

_METRICS = {"load_ns", "total_ns", "process_ns", "peak_rss_kib"}
_ORDERS = ("forward", "reverse")
_QUANTILES = ((50, "p50_ns"), (95, "p95_ns"), (99, "p99_ns"), (100, "max_ns"))
_FIELDS = {"n", "total_ns", *(key for _, key in _QUANTILES)}


def _positive(value):
    return type(value) is int and 0 < value < 2**63


def _header(data, extras, reason):
    require(
        type(data) is dict
        and data.keys() == _METRICS.union(_ORDERS, extras)
        and all(_positive(data[k]) for k in _METRICS),
        reason,
    )


def _series(row, n, ranks, reason):
    require(
        type(row) is dict
        and row.keys() == _FIELDS
        and all(_positive(v) for v in row.values())
        and row["n"] == n,
        reason,
    )
    # Exact range of totals for positive samples at these nearest ranks.
    # Between two fixed observations every sample lies between their values.
    lower = upper = previous = 0
    floor = 1
    for rank, field in ranks:
        point = row[field]
        require(floor <= point, reason)
        lower += floor * (rank - previous - 1) + point
        upper += point * (rank - previous)
        previous, floor = rank, point
    require(lower <= row["total_ns"] <= upper, reason)
    # If every other sample attains its upper bound, this much work still
    # belongs to the smallest one. For constant times the bound is exact.
    return max(1, row["total_ns"] - upper + row["p50_ns"])


def _combined(left, right, both, minima, ranks, reason):
    left_min, right_min = minima
    require(left["total_ns"] + right["total_ns"] == both["total_ns"], reason)
    # Per-clip sums do not imply additive percentiles. At most i+j-2 sums
    # are below X[i]+Y[j], and at least i+j-n are at or below that value.
    for rank, field in ranks:
        point = both[field]
        require(point >= max(left[field] + right_min, right[field] + left_min), reason)
        for i, a in ranks:
            for j, b in ranks:
                if i + j - 1 <= rank:
                    require(left[a] + right[b] <= point, reason)
                if i + j - both["n"] >= rank:
                    require(point <= left[a] + right[b], reason)


def _ranks(n):
    return tuple(((n * pct + 99) // 100, key) for pct, key in _QUANTILES)


def _passes(data, n, pairs, reason):
    fields = {"encoder", *(field for pair in pairs for field in pair)}
    ranks = _ranks(n)
    elapsed = 0
    for order in _ORDERS:
        rows = data[order]
        require(type(rows) is dict and rows.keys() == fields, reason)
        lower = {k: _series(row, n, ranks, reason) for k, row in rows.items()}
        # TD1 shares one encoder call between the two decoder views.
        elapsed += rows["encoder"]["total_ns"]
        for decoder, combined in pairs:
            minima = (lower["encoder"], lower[decoder])
            _combined(
                rows["encoder"], rows[decoder], rows[combined], minima, ranks, reason
            )
            elapsed += rows[decoder]["total_ns"]
    return elapsed


def sc2(data):
    """SC2 records one greedy pair per interval and two separate fits."""
    reason = "sc2_measurements"
    _header(data, {"training_features", "fits_ns"}, reason)
    fits = data["fits_ns"]
    require(type(fits) is list and len(fits) == 2 and all(map(_positive, fits)), reason)
    _series(data["training_features"], 2160, _ranks(2160), reason)
    elapsed = data["load_ns"] + data["training_features"]["total_ns"] + sum(fits)
    elapsed += _passes(data, 2119, (("greedy_pair", "combined"),), reason)
    # Wall time also includes unmeasured checks. CPU may span several threads.
    require(elapsed <= data["total_ns"], reason)


def td1(data):
    """TD1 measures 637 distinct intervals regardless of publication reuse."""
    reason = "td1_measurements"
    _header(data, set(), reason)
    pairs = (
        ("base_decoder", "base_total"),
        ("alternative_decoder", "alternative_total"),
    )
    elapsed = data["load_ns"] + _passes(data, 637, pairs, reason)
    require(elapsed <= data["total_ns"], reason)
