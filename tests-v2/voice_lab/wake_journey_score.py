"""WN7-M. One paired direction decision per synthetic FJ1 wave, in memory.

The caller authenticates the BA1 inventory, raw PCM digests, models and
replicas. This comparison checks the evidence structure and the observed
intervals. Neither a direction nor a complete hit identifies a destination
or authorizes any action.
"""

from collections import defaultdict
import re

import boundary_trace
from experiment import Invalid, require
import function_journey as fj
from hybrid_run import encode, sha
import wake_complete_score as score
import wake_posterior_pairs as pairs

_MODELS = ("wn5", "wn6")
_FIELDS = {"id", "pcm_sha256", "trace", *_MODELS}
_CASE = boundary_trace.CASE | {"cohort", "goal", "control", "initial"}
_DIMENSIONS = ("cohort", "goal", "control", "profile", "split", "target")
_RISKS = ("exposed", "wrong_direction", "incomplete_positive")


def _population(cases):
    """Recheck each original BA1 grid and then the FJ1 annotations."""
    require(
        type(cases) is dict
        and len(cases) == 1204
        and fj.SPLITS == ("tune", "holdout", "guard")
        and score.CUT == 0.99
        and score.FRAME == boundary_trace.FRAME == 1280,
        "wn7m_population",
    )
    parts = {name: [] for name in fj.SPLITS}
    for key, c in cases.items():
        require(
            type(key) is str
            and type(c) is dict
            and c.keys() == _CASE
            and type(c["id"]) is str
            and c["id"] == key
            and type(c["split"]) is str
            and c["split"] in parts,
            "wn7m_case",
        )
        parts[c["split"]].append({k: c[k] for k in boundary_trace.CASE})
    order = []
    for split, rows in parts.items():
        name, group = boundary_trace._manifest(rows)
        require(name == split, "wn7m_split")
        order.extend(group)
    require(tuple(order) == tuple(cases), "wn7m_order")
    for c in cases.values():
        require(all(c[k] == v for k, v in fj._annotation(c).items()), "wn7m_labels")


def _check_probs(probs, closed):
    require(
        (
            type(probs) in (tuple, list)
            and len(probs) == 3
            and all(map(score._prob, probs))
            and abs(sum(probs) - 1) <= 1e-6
        )
        if closed
        else probs is None,
        "wn7m_probs",
    )


def _wave(c, row, seen):
    require(
        type(row) is dict
        and row.keys() == _FIELDS
        and type(row["id"]) is str
        and row["id"] == c["id"],
        "wn7m_row",
    )
    pin = row["pcm_sha256"]
    require(
        type(pin) is str and re.fullmatch("[a-f0-9]{64}", pin) and pin not in seen,
        "wn7m_pcm",
    )
    seen.add(pin)
    t = row["trace"]
    frames = score._trace(t)
    require(frames * score.FRAME == c["samples"], "wn7m_samples")
    for model in _MODELS:
        _check_probs(row[model], t["result"] == "closed")

    # WN5-S accepts the four direct string targets, including room_on/off.
    # Its 'alone' arm uses only the triple to choose a direction. All
    # metadata below is for grouping or post-decision coverage checks.
    shared = dict(
        voice=int(c["id"].split("-")[1]),
        profile=c["profile"],
        item=c["expected"],
        category="request" if c["request"] else c["control"],
        onset=c["onset"],
        end=c["end"],
        trace=t,
    )
    return pairs._pair(
        dict(shared, probs=row["wn5"]), dict(shared, probs=row["wn6"]), "alone"
    )


def _counts(rows):
    counts = score._counts(rows)
    return dict(
        **counts,
        abstained=counts["n"] - counts["positive"],
        without_window=counts["n"] - counts["closed"],
        closed_abstained=counts["closed"] - counts["positive"],
    )


def _cell(rows):
    return pairs._cell(
        rows, _counts([p.before for p in rows]), _counts([p.after for p in rows])
    )


def _table(parts):
    return {name: _cell(rows) for name, rows in parts.items()}


def _views(cases, waves):
    groups = {name: defaultdict(list) for name in _DIMENSIONS}
    voices = {split: defaultdict(list) for split in fj.SPLITS}
    literal = []
    for c, p in zip(cases.values(), waves, strict=True):
        for name, table in groups.items():
            label = p.before["target"] if name == "target" else c[name]
            if label is not None:
                table[label].append(p)
        voices[c["split"]][str(p.before["voice"])].append(p)
        if c["cohort"] == "reference" and c["goal"] == "f02":
            literal.append(p)
    requests = [p for p in waves if p.before["category"] == "request"]
    eligible = [p for p in requests if p.before["target"] != "control"]
    other = [p for p in requests if p.before["target"] == "control"]
    controls = groups["cohort"]["control"]
    require(
        (len(requests), len(eligible), len(other), len(controls), len(literal))
        == (222, 110, 112, 982, 6)
        and len(groups["goal"]) == 12
        and len(groups["control"]) == 7,
        "wn7m_partitions",
    )
    return dict(
        total=_cell(waves),
        requests=_cell(requests),
        eligible_requests=_cell(eligible),
        other_requests=_cell(other),
        controls=_cell(controls),
        literal=_cell(literal),
        by_voice={k: _table(v) for k, v in voices.items()},
        **{"by_" + k: _table(v) for k, v in groups.items()},
    )


def _blockers(views):
    issues = [k for k in _RISKS if views["total"]["after"][k]]
    if views["literal"]["lost"]:
        issues.append("literal_loss")
    for cohort, size, eligible in (("reference", 80, 30), ("variant", 142, 80)):
        cell = views["by_cohort"][cohort]
        require((cell["n"], cell["eligible"]) == (size, eligible), "wn7m_cohort")
        if cell["after"]["correct_complete"] <= cell["before"]["correct_complete"]:
            issues.append(cohort + "_no_improvement")
    return sorted(issues)


def summarize(cases, observations) -> dict:
    """WN5 is before and WN6 after. Root controls are the 982 FJ1 controls.

    Cell controls include any non-directional request in that cell. Thus
    total.controls is 1,094 including the separate 112 other requests.
    """
    try:
        _population(cases)
        require(
            type(observations) is list and len(observations) == len(cases), "wn7m_rows"
        )
        seen = set()
        waves = [
            _wave(c, r, seen) for c, r in zip(cases.values(), observations, strict=True)
        ]
        views = _views(cases, waves)
        issues = _blockers(views)
        decisions = dict(
            wn5=[p.before["prediction"] for p in waves],
            wn6=[p.after["prediction"] for p in waves],
        )
        return dict(
            wave_results_sha256=sha(encode(observations)),
            decisions_sha256=sha(encode(decisions)),
            discard=bool(issues),
            blockers=issues,
            **views,
        )
    except (
        LookupError,
        AttributeError,
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
    ):
        raise Invalid("wn7m_malformed") from None
