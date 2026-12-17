"""PR8-B. Count each construction once, all presentation costs separately."""

from collections import Counter
from statistics import median

from arrival_stress_probe import ARMS, NEGATIVE, ORDERS, OUTSIDE, PAIRS
from experiment import require


def accuracy(rows, arm, label):
    hit = error = abstain = unlabelled_vote = unlabelled_abstain = 0
    for row in rows:
        target = row["truth"][label]
        winner = row[arm]["winner"]
        if target is None:
            unlabelled_vote += winner is not None
            unlabelled_abstain += winner is None
        elif winner is None:
            abstain += 1
        elif winner == target:
            hit += 1
        else:
            error += 1
    return dict(
        labelled=hit + error + abstain,
        hit=hit,
        error=error,
        abstain=abstain,
        unlabelled_vote=unlabelled_vote,
        unlabelled_abstain=unlabelled_abstain,
    )


def errors(row, arm):
    """Integer reference for constant direct delays only, including echoes."""
    spec = row["scene"]
    if spec["ppm"] or spec["delays"] is None:
        return []
    delays = list(spec["delays"])
    delays[0] += spec["shift"]
    return [
        lag - (delays[j] - delays[i])
        for lag, (i, j) in zip(row[arm]["pairs"], PAIRS, strict=True)
        if lag is not None and not (spec["control"] == "mute" and j == 3)
    ]


def cost(rows, arm):
    times = sorted(t for r in rows for t in r["elapsed_ns"][arm])
    require(len(times) == len(rows) * len(ORDERS), "pr8b_timing_count")
    return dict(
        calls=len(times),
        median=median(times),
        p95=times[(95 * len(times) + 99) // 100 - 1],
        maximum=times[-1],
        total=sum(times),
    )


def arm_metrics(rows, arm):
    differences = [e for r in rows for e in errors(r, arm)]
    unsupported = Counter(
        r["truth"]["unsupported"]
        for r in rows
        if r["truth"]["unsupported"] and r[arm]["winner"] is not None
    )
    return dict(
        **{k: accuracy(rows, arm, k) for k in ("origin", "initial", "final")},
        outcomes=dict(Counter(r[arm]["reason"] for r in rows)),
        unsupported_votes=dict(unsupported),
        comparable_lags=len(differences),
        wrong_lags=sum(d != 0 for d in differences),
        cost_ns=cost(rows, arm),
    )


def group(rows):
    require(rows, "pr8b_empty")
    lost = [
        r
        for r in rows
        if r["base"]["winner"] is not None and r["guard"]["winner"] is None
    ]
    flags = [f for r in rows for f in r["vetoes"]]
    return dict(
        scenes=len(rows),
        **{arm: arm_metrics(rows, arm) for arm in ARMS},
        first_changed=sum(r["truth"]["initial"] != r["truth"]["final"] for r in rows),
        lost_votes=len(lost),
        lost_supported=sum(r["truth"]["unsupported"] is None for r in lost),
        vetoed_pairs=sum(bool(f) for f in flags),
        outside=sum(bool(f & OUTSIDE) for f in flags),
        negative=sum(bool(f & NEGATIVE) for f in flags),
        both=flags.count(OUTSIDE | NEGATIVE),
    )


def summarize(rows):
    result = {"all": group(rows)}
    for family in ("edge", "polarity", "control", "clock"):
        result[family] = group([r for r in rows if r["scene"]["family"] == family])
    for echo in (False, True):
        result["echo" if echo else "plain"] = group(
            [
                r
                for r in rows
                if r["scene"]["family"] == "polarity" and r["scene"]["echo"] is echo
            ]
        )
    clock = [r for r in rows if r["scene"]["family"] == "clock"]
    for key, shift, drift in (
        ("synchronized", False, False),
        ("offset_only", True, False),
        ("drift_only", False, True),
        ("combined", True, True),
    ):
        result[key] = group(
            [
                r
                for r in clock
                if bool(r["scene"]["shift"]) == shift
                and bool(r["scene"]["ppm"]) == drift
            ]
        )
    result["by_ppm"] = {
        str(p): group([r for r in clock if r["scene"]["ppm"] == p])
        for p in sorted({r["scene"]["ppm"] for r in clock})
    }
    total = result["all"]
    result["reject_guard"] = bool(
        total["lost_votes"]
        or total["guard"]["origin"]["error"]
        or total["guard"]["unsupported_votes"]
    )
    return result
