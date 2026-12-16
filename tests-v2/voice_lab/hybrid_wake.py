"""HF1. Fixed causal comparisons for aligned synthetic wake-score vectors."""

from __future__ import annotations

import numpy as np

import measure
import wake_contrast as baseline
from experiment import require

ARMS = ("p12", "lm1", "union", "supplement", "symmetric")
CANDIDATES = ("supplement", "symmetric")
GATE = baseline.GATE_F32
FRAME = 1280
WARMUP = 11
RECENT = 6
CAP = 0.99
ODDS = 19.0


def _valid(x):
    return (
        type(x) is np.ndarray
        and x.ndim == 1
        and x.dtype == np.float32
        and x.size > WARMUP
        and not x[:WARMUP].any()
        and np.isfinite(x).all()
        and x.min() >= 0
        and x.max() <= 1
    )


def _corroborated(current, recent_other):
    """Only a live high score can trigger. Never multiply infinite odds."""
    p = min(current, CAP)
    q = float(recent_other.max())
    return current >= GATE and p * q > ODDS * (1 - p) * (1 - q)


def scan(p12, lm1):
    """Return one-based end frames, with the cold lead included in the clock."""
    require(_valid(p12) and _valid(lm1) and p12.shape == lm1.shape, "hf1_vectors")
    first = dict.fromkeys(ARMS)
    for i in range(WARMUP, len(p12)):
        a, b = float(p12[i]), float(lm1[i])
        primary, extra = a >= GATE, b >= GATE
        if not (primary or extra):
            continue
        recent = slice(i + 1 - RECENT, i + 1)
        confirmed_a = primary and _corroborated(a, lm1[recent])
        confirmed_b = extra and _corroborated(b, p12[recent])
        hits = (
            primary,
            extra,
            True,
            primary or confirmed_b,
            confirmed_a or confirmed_b,
        )
        for arm, hit in zip(ARMS, hits, strict=True):
            if hit and first[arm] is None:
                first[arm] = i + 1
    return {"frames": len(p12), "first": first}


def _earliest(a, b):
    return min((t for t in (a, b) if t is not None), default=None)


def _checked(key, case, row):
    require(
        type(key) is str
        and key
        and type(case) is dict
        and case.get("id", key) == key
        and case.get("split", "tune") == "tune"
        and case.get("schema", "nexa-synthetic-v1") == "nexa-synthetic-v1"
        and type(case.get("request")) is bool
        and type(case.get("named")) is bool
        and (not case["request"] or case["named"])
        and type(case.get("onset")) is int
        and type(case.get("samples")) is int
        and 0 <= case["onset"] < case["samples"],
        "hf1_case",
    )
    require(
        type(row) is dict
        and row.keys() == {"frames", "first"}
        and type(row["frames"]) is int
        and row["frames"] > WARMUP
        and row["frames"] * FRAME == case["samples"]
        and type(row["first"]) is dict
        and row["first"].keys() == set(ARMS)
        and all(
            t is None or (type(t) is int and WARMUP < t <= row["frames"])
            for t in row["first"].values()
        ),
        "hf1_result",
    )
    first = row["first"]
    a, b, union, supplement, symmetric = (first[arm] for arm in ARMS)
    # The P12 contribution inside symmetric is a subset of P12, so that
    # merging P12 with symmetric also reconstructs the first supplement.
    require(
        union == _earliest(a, b)
        and supplement == _earliest(a, symmetric)
        and (symmetric is None or (union is not None and symmetric >= union)),
        "hf1_inconsistent",
    )
    if a is not None and b is not None and abs(a - b) < RECENT:
        require(
            symmetric is not None and symmetric <= max(a, b), "hf1_unconfirmed_highs"
        )
    return first


def _paired(group, before, after):
    reference, candidate = group & before, group & after
    return {
        "reference": measure.rate(len(reference), len(group)),
        "candidate": measure.rate(len(candidate), len(group)),
        "gained": sorted(candidate - reference),
        "lost": sorted(reference - candidate),
    }


def _blocks(report, arm):
    reasons = baseline.blockers("tune", report)
    if report["timely_requests"]["candidate"]["hits"] < 98:
        reasons.append("timely_floor")
    if report["requests"]["lost"]:
        reasons.append("request_lost")
    if report["timely_requests"]["lost"]:
        reasons.append("timely_request_lost")
    if report["unnamed"]["gained"]:
        reasons.append("new_unnamed")
    if report["premature"]["gained"]:
        reasons.append("new_premature")
    if arm != "p12" and not report["gained_timely"]:
        reasons.append("no_timely_gain")
    return reasons


def summarize(cases, rows):
    """Evaluate fixed first crossings. The caller seals source IDs and vectors."""
    require(
        isinstance(cases, dict)
        and isinstance(rows, dict)
        and cases
        and list(cases) == list(rows),
        "hf1_case_order",
    )
    first = {key: _checked(key, case, rows[key]) for key, case in cases.items()}
    keys = set(cases)
    requests = {k for k in keys if cases[k]["request"]}
    unnamed = {k for k in keys if not cases[k]["named"]}
    groups = {
        "requests": requests,
        "unnamed": unnamed,
        "named_nonorders": keys - requests - unnamed,
    }
    early, timely = {}, {}
    for arm in ARMS:
        crossed = {k for k in keys if first[k][arm] is not None}
        early[arm] = {k for k in crossed if FRAME * first[k][arm] <= cases[k]["onset"]}
        timely[arm] = (crossed & requests) - early[arm]

    reports, blockers = {}, {}
    for arm in ARMS:
        paired = {
            k: {"reference": {"first": row["p12"]}, "candidate": {"first": row[arm]}}
            for k, row in first.items()
        }
        report = baseline.metrics(cases, paired)
        report.update(
            timely_requests=_paired(requests, timely["p12"], timely[arm]),
            gained_timely=sorted(
                timely[arm].intersection(report["requests"]["gained"])
            ),
            premature=_paired(keys, early["p12"], early[arm]),
            premature_by_group={
                group: _paired(ids, early["p12"], early[arm])
                for group, ids in groups.items()
            },
            paired_timely_delta_ms=measure.percentiles(
                [
                    (first[k][arm] - first[k]["p12"]) * 80
                    for k in timely[arm] & timely["p12"]
                ],
                signed=True,
            ),
        )
        reports[arm] = report
        blockers[arm] = _blocks(report, arm)
    return {
        "schema": "nexa-hybrid-wake-v1",
        "synthetic_only": True,
        "production_authorized_by_report": False,
        "opens_reserve": False,
        "cases": len(rows),
        "reports": reports,
        "blockers": blockers,
        "unblocked_candidates": [arm for arm in CANDIDATES if not blockers[arm]],
    }
