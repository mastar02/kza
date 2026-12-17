"""WN6-P. Pair authenticated synthetic WN5 and WN6 observations in memory.

The caller checks both replicas, provenance and runtime cost. Drift in anything
except the three probabilities invalidates the comparison. A comparable but
inferior candidate instead receives a report with explicit blockers.
"""

from collections import Counter, defaultdict
from typing import NamedTuple

from experiment import Invalid, require
from hybrid_run import encode, sha
import wake_complete_score as score

ARMS = score.ARMS
BENCHES = score.BENCHES
_SIZES = {"ba15": 1152, "wn4v": 384}
_RISKS = ("wrong_direction", "exposed", "incomplete_positive")
_CHOICES = ("on", "off", "abstain")


def _validated(observations):
    require(
        type(observations) is dict and observations.keys() == _SIZES.keys(),
        "wn6p_benches",
    )
    data = {}
    for bank, n in _SIZES.items():
        rows = observations[bank]
        require(type(rows) is list and len(rows) == n, "wn6p_inventory")
        data[bank] = []
        for row in rows:
            require(type(row) is dict and "probs" in row, "wn6p_row")
            probs = row["probs"]
            # JSON serializes the producer's native triples as arrays.
            if type(probs) is list:
                require(len(probs) == 3, "wn6p_probs")
                row = dict(row, probs=tuple(probs))
            data[bank].append(row)
    result = score.summarize(data)
    evidence = encode(
        {
            b: [dict(row, probs=row["probs"] is not None) for row in data[b]]
            for b in BENCHES
        }
    )
    return data, result, evidence


def _events(obs):
    pred = obs["prediction"]
    if pred is None:
        return set()
    events = set()
    if not obs["covered"]:
        events.add("incomplete_positive")
    if obs["target"] == "control":
        events.add("exposed")
    elif obs["target"] != pred:
        events.add("wrong_direction")
    elif obs["covered"]:
        events.add("correct_complete")
    return events


class _Pair(NamedTuple):
    before: dict
    after: dict
    earlier: bool
    old: set
    new: set


def _pair(a, b, arm):
    left, right = score._observe(a, arm), score._observe(b, arm)
    # 'when' compares the ordinary detector to WN1's nominal pulse/fire.
    # The complete classifier only sees its input at the WN5-E decision.
    first = min(
        (f for f in (a.get("first_primary"), a.get("first_bank")) if f is not None),
        default=None,
    )
    earlier = left["closed"] and first is not None and a["trace"]["decision"] < first
    return _Pair(left, right, earlier, _events(left), _events(right))


def _cell(pairs, before, after):
    n = len(pairs)
    require(
        before["n"] == n == after["n"]
        and all(
            before[k] == after[k]
            for k in (
                "eligible",
                "controls",
                "closed",
                "covered",
                "admitted",
                "cut_start",
                "cut_end",
                "reasons",
                "latency_ms",
            )
        ),
        "wn6p_population",
    )
    counts = Counter()
    gained, lost = [], []
    retained = Counter()
    for pair in pairs:
        counts[
            pair.before["prediction"] or "abstain",
            pair.after["prediction"] or "abstain",
        ] += 1
        retained.update(pair.old & pair.new)
        if "correct_complete" in pair.new - pair.old:
            gained.append(pair.after)
        if "correct_complete" in pair.old - pair.new:
            lost.append(pair.before)
    kept = retained["correct_complete"]
    missed = before["eligible"] - kept - len(gained) - len(lost)
    require(
        kept + len(gained) == after["correct_complete"]
        and kept + len(lost) == before["correct_complete"]
        and missed >= 0,
        "wn6p_correct",
    )
    return dict(
        n=n,
        eligible=before["eligible"],
        controls=before["controls"],
        before=before,
        after=after,
        gained=len(gained),
        lost=len(lost),
        retained=kept,
        missed_both=missed,
        gained_latency_ms=score._latency(gained),
        lost_latency_ms=score._latency(lost),
        changed=n - sum(counts[k, k] for k in _CHOICES),
        predictions={a: {b: counts[a, b] for b in _CHOICES} for a in _CHOICES},
        risks={
            k: dict(
                introduced=after[k] - retained[k],
                resolved=before[k] - retained[k],
                retained=retained[k],
            )
            for k in _RISKS
        },
    )


def _group(pairs, key):
    parts = defaultdict(list)
    for p in pairs:
        parts[str(p.before[key])].append(p)
    return dict(parts)


def _parts(pairs, bank):
    requests = [p for p in pairs if p.before["category"] == "request"]
    parts = dict(
        total=pairs,
        requests=requests,
        eligible_requests=[p for p in requests if p.before["target"] != "control"],
        controls=[p for p in pairs if p.before["target"] == "control"],
        other_requests=[p for p in requests if p.before["target"] == "control"],
        by_request_item=_group(requests, "item"),
        **{
            "by_" + k: _group(pairs, k)
            for k in ("voice", "profile", "category", "item", "target")
        },
    )
    if bank == "ba15":
        parts["literal"] = [p for p in requests if p.before["item"] == 0]
        for suffix, seq in (("requests", requests), ("literal", parts["literal"])):
            missing = [p for p in seq if p.before["history"] != "published"]
            parts["missing_" + suffix] = missing
            parts["published_" + suffix] = [
                p for p in seq if p.before["history"] == "published"
            ]
            parts["missing_clear_" + suffix] = [
                p for p in missing if p.before["when"] == "none"
            ]
    return parts


def _summary(pairs, bank, before, after):
    # Preserve WN5-S marginals exactly. The joint counts below additionally
    # distinguish unchanged totals from a gain offsetting a loss.
    groups = _parts(pairs, bank)
    require(groups.keys() == before.keys() == after.keys(), "wn6p_groups")
    out = {}
    for k, rows in groups.items():
        if type(rows) is dict:
            require(rows.keys() == before[k].keys() == after[k].keys(), "wn6p_strata")
            out[k] = {
                s: _cell(group, before[k][s], after[k][s]) for s, group in rows.items()
            }
        else:
            out[k] = _cell(rows, before[k], after[k])
    if bank == "ba15":
        for prefix in ("", "missing_"):
            early = [p for p in groups[prefix + "requests"] if p.earlier]
            out[prefix + "before_ordinary_requests"] = _cell(
                early,
                score._counts([p.before for p in early]),
                score._counts([p.after for p in early]),
            )
    return out


def _arm(a, b, arm, baseline, candidate):
    issues = set(candidate["blockers"])
    details = {}
    for bank in BENCHES:
        pairs = [_pair(x, y, arm) for x, y in zip(a[bank], b[bank], strict=True)]
        details[bank] = _summary(pairs, bank, baseline[bank], candidate[bank])
        total = details[bank]["total"]
        if total["after"]["correct_complete"] <= total["before"]["correct_complete"]:
            issues.add(bank + "_no_improvement")
    if details["ba15"]["literal"]["lost"]:
        issues.add("ba15_literal_loss")
    return dict(
        **details,
        before_blockers=baseline["blockers"],
        after_blockers=candidate["blockers"],
        discard=bool(issues),
        blockers=sorted(issues),
    )


def _pins(summary):
    return {k: summary[k] for k in ("wave_results_sha256", "decisions_sha256")}


def compare(before, after) -> dict:
    """Compare two full observations ledgers. No fitting or replica selection."""
    try:
        require(
            score.CUT == 0.99
            and ARMS == ("alone", "original", "augmented")
            and BENCHES == tuple(_SIZES),
            "wn6p_plan",
        )
        a, baseline, reference = _validated(before)
        b, candidate, evidence = _validated(after)
        require(reference == evidence, "wn6p_drift")
        return dict(
            schema="nexa-synthetic-wn6-pairs-v1",
            synthetic_only=True,
            independent_validation=False,
            production_authorized=False,
            threshold=score.CUT,
            common_sha256=sha(reference),
            before=_pins(baseline),
            after=_pins(candidate),
            arms={
                arm: _arm(a, b, arm, baseline["arms"][arm], candidate["arms"][arm])
                for arm in ARMS
            },
        )
    except (
        LookupError,
        AttributeError,
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
    ):
        raise Invalid("wn6p_malformed") from None
