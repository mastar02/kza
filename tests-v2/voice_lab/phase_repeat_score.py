"""Reapply the registered lexical scorer with exactly one neutral per ballot."""

from collections import Counter

import measure
import rate_views as rate
import time_origin_score as origin
from experiment import require
from phase_repeat_inputs import COUNTS

BASES = ("A", "B", "archive")
CANDIDATES = origin.CANDIDATES
SCORES = ("avg_logprob", "no_speech_prob", "compression_ratio")
vetoes = origin.vetoes


def view(row, key):
    return row["archive"] if key == "archive" else row["views"][key]


def project(row, base):
    require(base in BASES, "unknown_neutral")
    views = {"neutral": view(row, base), **{k: view(row, k) for k in origin.PADS}}
    return dict(
        input=row["input"],
        views=views,
        ballot=origin.ballot(row["input"]["reference"], views),
    )


def contrasts(rows):
    return {k: [project(row, k) for row in rows] for k in BASES}


def row_vetoes(row):
    result = {}
    for base in BASES:
        ballot = project(row, base)
        result[base] = {k: vetoes(ballot, k) for k in CANDIDATES}
    return result


def change(row, left, right):
    a, b = (view(row, k)["read"] for k in (left, right))
    x, y = measure.words(a["text"]), measure.words(b["text"])
    prior = rate.polarity(x)
    ref = row["input"]["reference"]
    u, v = (origin.observations(ref, r["text"], prior) for r in (a, b))
    delta = dict(
        gained=[k for k in u if v[k] and not u[k]],
        lost=[k for k in u if u[k] and not v[k]],
    )
    probes = dict(input=row["input"], ballot={"changes": {right: delta}})
    differences = {k: a[k] != b[k] for k in SCORES}
    return (
        dict(
            raw_text_changed=a["text"] != b["text"],
            words_changed=x != y,
            direction_changed=prior != rate.polarity(y),
            negatives_changed=rate.markers(x) != rate.markers(y),
            scores_changed=any(differences.values()),
            scores_changed_same_words=x == y and any(differences.values()),
            scores_changed_same_text=a["text"] == b["text"]
            and any(differences.values()),
            **{k + "_changed": v for k, v in differences.items()},
        ),
        (u, v),
        vetoes(probes, right),
    )


def movements(pairs):
    out = {}
    for key in sorted({k for a, _ in pairs for k in a}):
        eligible = [(a[key], b[key]) for a, b in pairs if key in a]
        base = sum(a for a, _ in eligible)
        hits = sum(b for _, b in eligible)
        out[key] = dict(
            n=len(eligible),
            base=base,
            hits=hits,
            gained=sum(b and not a for a, b in eligible),
            lost=sum(a and not b for a, b in eligible),
            net=hits - base,
        )
    return out


def drift(rows, left, right):
    totals, reasons = Counter(), Counter()
    groups = {
        k: []
        for k in (
            "requests",
            "requests_off",
            "nonrequests",
            "intact_positive",
            "damaged",
        )
    }
    blocked = 0
    for row in rows:
        counts, flags, risks = change(row, left, right)
        totals.update(counts)
        blocked += bool(risks)
        reasons.update(risks)
        data = row["input"]
        if data["clip"]:
            continue
        ref = data["reference"]
        if ref["request"]:
            groups["requests"].append(flags)
            if rate.polarity(origin.target(ref)) == "off":
                groups["requests_off"].append(flags)
        else:
            groups["nonrequests"].append(flags)
            if origin.positive_control(ref):
                groups["intact_positive"].append(flags)
            elif ref["text"] is None:
                groups["damaged"].append(flags)
    return dict(
        n=len(rows),
        **totals,
        blocked_rows=blocked,
        reasons=dict(reasons),
        **{k: movements(v) for k, v in groups.items()},
    )


def joint(data):
    """Count overlaps by identity rather than subtracting two aggregate rates."""
    result = {}
    for key in CANDIDATES:
        totals = Counter()
        for a, b in zip(data["A"], data["B"], strict=True):
            require(a["input"] == b["input"], "misaligned_pair")
            veto = [bool(vetoes(r, key)) for r in (a, b)]
            totals.update(
                veto_both=all(veto), veto_either=any(veto), veto_one=sum(veto) == 1
            )
            first = a["input"]
            if first["clip"] or not first["reference"]["request"]:
                continue
            da, db = (r["ballot"]["changes"][key] for r in (a, b))
            totals.update(
                requests=1,
                gained_both=all("exact_text" in d["gained"] for d in (da, db)),
                lost_either=any("exact_text" in d["lost"] for d in (da, db)),
            )
        result[key] = dict.fromkeys(
            ("requests", "gained_both", "lost_either"), 0
        ) | dict(totals)
    return result


def include_net(data):
    if isinstance(data, dict):
        if {"gained", "lost"} <= data.keys():
            data["net"] = data["gained"] - data["lost"]
        for item in data.values():
            include_net(item)


def summarize(rows, cases):
    data = contrasts(rows)
    against = {key: origin.score(pairs, cases) for key, pairs in data.items()}
    include_net(against)
    for result in against.values():
        for c in result["criterion"].values():
            c["net_exact_gain"] = c["gained_exact"] - c["lost_exact"]
    return dict(
        drift={
            a + "_to_" + b: drift(rows, a, b)
            for a, b in (("A", "B"), ("archive", "A"), ("archive", "B"))
        },
        against=against,
        joint=joint(data),
    )


def eligibility(evidence):
    require(
        evidence.keys() == COUNTS.keys()
        and all(set(r) == set(BASES) for r in evidence.values()),
        "missing_split",
    )
    out = {}
    for method in CANDIDATES:
        checks = {}
        for base in BASES:
            stats = {k: v[base][method] for k, v in evidence.items()}
            net = {k: s["gained_exact"] - s["lost_exact"] for k, s in stats.items()}
            blocks = {k: s["blocked_rows"] for k, s in stats.items()}
            checks[base] = dict(
                net_exact_gain=net,
                blocked_rows=blocks,
                passed=all(net[k] > 0 for k in ("tune", "holdout"))
                and not any(blocks.values())
                and not any(s["lost_exact"] for s in stats.values()),
            )
        out[method] = dict(
            against=checks,
            merits_further_testing=all(c["passed"] for c in checks.values()),
        )
    return out
