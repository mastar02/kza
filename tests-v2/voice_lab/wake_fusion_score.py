"""WN14-S. Paired synthetic transfer only, without files or model access.

Each input is the WN8 science object, with the model under test in probs
or in FJ1's historical field wn6. The caller seals both matrix streams and
checks exact replication. Here latency refers to signal boundaries only.
"""

from collections import defaultdict
import math

from experiment import Invalid, require
from hybrid_run import encode, sha
import wake_events_score as prior

RULES = ("direction", "events", "both")
PRIMARY = "both"
_BANKS = (*prior.pairs.BENCHES, "fj1")


def _vectors(science):
    for name in prior.pairs.BENCHES:
        for row in science["observations"][name]:
            yield row["probs"]
    for row in science["journey_rows"]:
        yield row["wn6"]


def _check_fusion(candidates):
    # WN12-S has already checked exact float types, row identity, domains
    # and the presence mask against the same immutable transfer inventory.
    vectors = [_vectors(candidates[k]) for k in RULES]
    for direction, events, both in zip(*vectors, strict=True):
        if direction is None:
            require(events is both is None, "wn14s_missing")
            continue
        require(
            all(abs(math.fsum(p) - 1.0) <= 1e-12 for p in (direction, events, both)),
            "wn14s_sum",
        )
        require(
            events[2] == max(0.0, 1.0 - (events[0] + events[1])),
            "wn14s_events",
        )
        on, off = min(direction[0], events[0]), min(direction[1], events[1])
        require(tuple(both) == (on, off, max(0.0, 1.0 - (on + off))), "wn14s_both")


def _validate(bank, wn8, wn12, candidates):
    require(
        type(candidates) is dict
        and candidates.keys() == set(RULES)
        and all(type(k) is str for k in candidates),
        "wn14s_rules",
    )
    ready = prior._population(bank)
    prior._science(bank, wn8, ready)
    wn5 = encode([r["wn5"] for r in wn8["journey_rows"]])
    for report in (wn12, *(candidates[k] for k in RULES)):
        prior._science(bank, report, ready)
        require(report["semantic_sha256"] == wn8["semantic_sha256"], "wn14s_matrices")
        require(
            encode([r["wn5"] for r in report["journey_rows"]]) == wn5,
            "wn14s_baseline",
        )
    _check_fusion(candidates)
    return ready


def _comparison(name, rows, cases):
    result = prior._compare(name, rows, cases)
    # FJ1's control class other_request stays distinct from requests that
    # lack an on/off target. Only the latter enter the other_requests group.
    controls = defaultdict(list)
    fj = list(cases.values()) if name == "fj1" else None
    for i, pair in enumerate(rows):
        category = pair.before["category"]
        if category != "request":
            key = category if fj is None else fj[i]["control"]
            controls[key].append(pair)
    table = {}
    for key, group in controls.items():
        before = sum("exposed" in p.old for p in group)
        after = sum("exposed" in p.new for p in group)
        retained = sum("exposed" in p.old & p.new for p in group)
        table[key] = dict(
            n=len(group),
            before=before,
            after=after,
            retained=retained,
            introduced=after - retained,
            resolved=before - retained,
        )
    require(
        sum(v["n"] for v in table.values()) == result["controls"]["n"]
        and all(
            sum(v[k] for v in table.values()) == result["controls"][k]["exposed"]
            for k in ("before", "after")
        ),
        "wn14s_controls",
    )
    return dict(**result, by_control=table)


def _decisions(paired):
    # An abstention on a closed window and a missing window both have
    # prediction=None. Keep the closure bit, even in the decision seal.
    votes = []
    for name in _BANKS:
        refs = (paired[k][name] for k in ("wn5", "wn8", "wn12"))
        for i, group in enumerate(zip(*refs, strict=True)):
            current = group[0].after
            old = [pair.before["prediction"] for pair in group]
            votes.append((name, i, current["closed"], *old, current["prediction"]))
    return sha(encode(votes))


def _rule(bank, references, candidate):
    paired = {
        label: prior._waves(bank, ref, candidate) for label, ref in references.items()
    }
    totals = prior._totals(paired["wn5"], "after")
    require(totals["n"] == 2740 and totals["closed"] == 2567, "wn14s_population")
    issues, gains, views = set(), {}, {}
    for label, groups in paired.items():
        tables = {name: _comparison(name, groups[name], bank.cases) for name in _BANKS}
        views["vs_" + label] = tables
        gains[label] = sum(
            table["total"]["gained"] - table["total"]["lost"]
            for table in tables.values()
        )
        if gains[label] <= 0:
            issues.add("no_net_gain_vs_" + label)
        for name, table in tables.items():
            if table["literal"]["lost"]:
                issues.add(name + "_literal_loss_vs_" + label)
            for risk in prior._RISKS:
                if table["total"]["after"][risk]:
                    issues.add(name + "_" + risk)
    return dict(
        totals=totals,
        **views,
        net_gain=gains,
        decisions_sha256=_decisions(paired),
        discard=bool(issues),
        blockers=sorted(issues),
    )


def summarize(bank, wn8, wn12, candidates) -> dict:
    """Rebuild every science object. Only the predeclared both rule governs discard."""
    try:
        ready = _validate(bank, wn8, wn12, candidates)
        references = dict(wn5=None, wn8=wn8, wn12=wn12)
        rules = {k: _rule(bank, references, candidates[k]) for k in RULES}
        primary = rules[PRIMARY]
        return dict(
            schema="nexa-synthetic-wn14-score-v1",
            synthetic_only=True,
            production_authorized=False,
            independent_validation=False,
            physical_actions_measured=False,
            threshold=prior.pairs.score.CUT,
            arm="alone",
            semantic_sha256=wn8["semantic_sha256"],
            n=2740,
            closed=2567,
            missing=173,
            ready=ready,
            primary=PRIMARY,
            decisions_sha256=sha(
                encode({k: r["decisions_sha256"] for k, r in rules.items()})
            ),
            rules=rules,
            discard=primary["discard"],
            blockers=list(primary["blockers"]),
        )
    except (
        LookupError,
        TypeError,
        ValueError,
        AttributeError,
        ArithmeticError,
        RuntimeError,
    ):
        raise Invalid("wn14s_invalid") from None
