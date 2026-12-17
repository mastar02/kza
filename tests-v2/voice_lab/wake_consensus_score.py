"""WN11-S. Paired direction votes on the same synthetic transfer windows.

The caller authenticates the positional ledgers and both replicas. The digest
covers all final votes (including absent windows), never model confidence.
Coverage and labels enter the scoring only, not the vote. A vote is not an
authorization, a room assignment or evidence of an executed action.
"""

from collections import Counter, defaultdict
from itertools import combinations
from typing import NamedTuple

from experiment import Invalid, require
from hybrid_run import encode, sha
import wake_complete_score as score
import wake_journey_score as journey
import wake_literal_score as literal
import wake_posterior_pairs as pairs

PRIMARY = "wn6_wn8"
_MODELS = ("wn5", "wn6", "wn8")
_FLOORS = {"wn6_wn8_mass_01": 0.01, "wn6_wn8_mass_1": 0.1}
RULES = (*_MODELS, PRIMARY, "unanimous", "majority", *_FLOORS)


def _direction(choice):
    return choice.partition("_")[0] if choice else None


def _vote(p5, p6, p8, masses):
    """Apply fixed rules before joining the votes with any labels."""
    choices = [score._choice(p, 1.0)[1] for p in (p5, p6, p8)]
    a, b, c = choices
    common = b if b == c else None
    voiced = [p for p in choices if p is not None]
    result = dict(
        wn5=a,
        wn6=b,
        wn8=c,
        wn6_wn8=common,
        unanimous=common if a == common else None,
        majority=voiced[0] if len(voiced) >= 2 and len(set(voiced)) == 1 else None,
    )
    for key, floor in _FLOORS.items():
        obj = literal._choice(masses, floor)
        result[key] = obj if common == _direction(obj) else None
    return result


class _Row(NamedTuple):
    wave: literal._Wave
    case: dict
    choices: dict
    observations: dict
    earlier: bool


def _rows(bank, wn5, wn6, wn8, masses):
    for vector in (wn5, wn8):
        require(type(vector) is list and len(vector) == 2567, "wn11_vector")
        for p in vector:
            require(type(p) is tuple, "wn11_tuple")
            journey._check_probs(p, True)
    waves = literal._slots(bank, masses, wn6)
    result = {}
    ledger = []
    cursor = 0
    for bench, group in waves.items():
        fj = bench == "fj1"
        traces = bank.journey_rows if fj else bank.before[bench]
        cases = bank.cases.values() if fj else traces
        rows = result[bench] = []
        for i, (w, c, r) in enumerate(zip(group, cases, traces, strict=True)):
            closed = w.masses is not None
            p5 = p6 = p8 = None
            if closed:
                p5, p6, p8 = wn5[cursor], wn6[cursor], wn8[cursor]
                cursor += 1
                if not fj:
                    require(p5 == tuple(r["probs"]), "wn11_baseline")
            votes = _vote(p5, p6, p8, w.masses)
            require(votes["wn6"] == w.old, "wn11_wn6")
            ledger.append((bench, i, closed, [votes[k] for k in RULES]))
            if fj:
                r = dict(
                    r,
                    voice=int(c["id"].split("-")[1]),
                    profile=c["profile"],
                    item=c["expected"],
                    category=c["control"] or "request",
                    onset=c["onset"],
                    end=c["end"],
                )
            baseline = pairs._pair(dict(r, probs=p5), dict(r, probs=p6), "alone")
            observations = {
                key: dict(baseline.before, prediction=_direction(choice))
                for key, choice in votes.items()
            }
            rows.append(_Row(w, c, votes, observations, baseline.earlier))
    require(cursor == 2567 and len(ledger) == 2740, "wn11_population")
    return result, sha(encode(ledger))


def _groups(bench, rows):
    named = defaultdict(list)
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        w, obs = r.wave, r.observations["wn5"]
        if w.control is not None:
            named["controls"].append(r)
            by["by_control"][w.control].append(r)
        else:
            named["requests"].append(r)
            if w.target is None:
                named["other_requests"].append(r)
            else:
                named["eligible_requests"].append(r)
                named["literal_targets" if w.literal else "variants"].append(r)
                if w.literal and w.target == "off_light":
                    named["off_literal"].append(r)
        by["by_target"][obs["target"]].append(r)
        by["by_profile"][obs["profile"]].append(r)
        if bench == "fj1":
            for k in ("cohort", "goal", "split"):
                if r.case[k] is not None:
                    by["by_" + k][r.case[k]].append(r)
            voice = r.case["split"] + "_" + str(obs["voice"])
        else:
            voice = str(obs["voice"])
            by["by_category"][obs["category"]].append(r)
            by["by_item"][str(obs["item"])].append(r)
            if w.control is None:
                by["by_request_item"][str(obs["item"])].append(r)
        by["by_voice"][voice].append(r)
    named["total"] = rows
    keys = ("literal_targets", "variants", "other_requests", "controls")
    require(tuple(len(named[k]) for k in keys) == literal._COUNTS[bench], "wn11_groups")
    require(
        len(named["off_literal"]) == {"ba15": 16, "wn4v": 0, "fj1": 6}[bench],
        "wn11_off",
    )
    if bench == "ba15":
        for name in ("requests", "off_literal"):
            group = named[name]
            missing = [r for r in group if r.case["history"] != "published"]
            named["missing_" + name] = missing
            named["published_" + name] = [
                r for r in group if r.case["history"] == "published"
            ]
            named["missing_clear_" + name] = [
                r for r in missing if r.case["when"] == "none"
            ]
        for prefix in ("", "missing_"):
            named[prefix + "before_ordinary_requests"] = [
                r for r in named[prefix + "requests"] if r.earlier
            ]
    return named, by


def _changes(before, after, counts):
    ps = [
        pairs._Pair(a, b, False, pairs._events(a), pairs._events(b))
        for a, b in zip(before, after, strict=True)
    ]
    cell = pairs._cell(ps, journey._counts(before), counts)
    return {
        k: v
        for k, v in cell.items()
        if k not in ("before", "after", "n", "eligible", "controls")
    }


def _objects(key, rows):
    # WN9 is the only witness to an object. Direction remains independently
    # scorable on non-literal switches, even if the formula gate then fails.
    proposed = [(r, r.choices[key]) for r in rows if r.choices[key] is not None]
    comparable = [(r, obj) for r, obj in proposed if r.wave.target]
    right = [
        (r, obj)
        for r, obj in comparable
        if obj.partition("_")[2] == r.wave.target.partition("_")[2]
    ]
    return dict(
        correct_object=len(right),
        wrong_object=len(comparable) - len(right),
        outside_positive=sum(r.wave.literal is None for r, _ in proposed),
        correct_both_complete=sum(
            obj == r.wave.target and r.observations[key]["covered"] for r, obj in right
        ),
        correct_literal_complete=sum(
            r.wave.literal is not None
            and obj == r.wave.target
            and r.observations[key]["covered"]
            for r, obj in right
        ),
    )


def _cell(key, rows, *, paired):
    after = [r.observations[key] for r in rows]
    counts = journey._counts(after)
    counts["cut_both"] = sum(r.wave.left and r.wave.right for r in rows)
    if key in _FLOORS:
        counts.update(_objects(key, rows))
    if paired:
        for ref in ("wn5", "wn6"):
            counts["vs_" + ref] = _changes(
                [r.observations[ref] for r in rows], after, counts
            )
    return counts


def _overlap(rows):
    """No-window rows are outside all masks, not three independent misses."""
    closed = [r for r in rows if r.wave.masses is not None]
    masks = {
        name: Counter() for name in ("missed_complete", "abstained", *pairs._RISKS)
    }
    shared = defaultdict(Counter)
    for row in closed:
        observed = [row.observations[k] for k in _MODELS]
        events = [pairs._events(o) for o in observed]
        for name, counts in masks.items():
            if name == "missed_complete":
                if row.wave.target is None:
                    continue
                flags = ["correct_complete" not in e for e in events]
            elif name == "abstained":
                flags = [o["prediction"] is None for o in observed]
            else:
                flags = [name in e for e in events]
            counts["".join("1" if f else "0" for f in flags)] += 1
        for a, b in combinations(_MODELS, 2):
            x, y = row.choices[a], row.choices[b]
            if x and y:
                shared[a + "_" + b]["agree" if x == y else "opposed"] += 1
    return dict(
        n=len(rows),
        closed=len(closed),
        without_window=len(rows) - len(closed),
        masks={
            name: {f"{i:03b}": counts[f"{i:03b}"] for i in range(8)}
            for name, counts in masks.items()
        },
        both_positive={
            a + "_" + b: {k: shared[a + "_" + b][k] for k in ("agree", "opposed")}
            for a, b in combinations(_MODELS, 2)
        },
    )


def _issues(key, bench, d):
    total = d["total"]
    issues = [name for name in pairs._RISKS if total[name]]
    if not total["correct_complete"]:
        issues.append("no_complete")
    if bench == "ba15" and not d["missing_clear_requests"]["correct_complete"]:
        issues.append("no_clear_missing_request")
    if key != "wn5":
        parts = d["by_cohort"] if bench == "fj1" else {"total": total}
        for cohort in ("reference", "variant") if bench == "fj1" else ("total",):
            change = parts[cohort]["vs_wn5"]
            if change["gained"] <= change["lost"]:
                issues.append(
                    (cohort + "_" if bench == "fj1" else "") + "no_improvement"
                )
    for ref in ("wn5", "wn6"):
        if d["off_literal"]["vs_" + ref]["lost"]:
            issues.append("off_literal_loss_vs_" + ref)
    if key in _FLOORS:
        issues.extend(k for k in ("wrong_object", "outside_positive") if total[k])
        if bench != "wn4v" and not d["off_literal"]["correct_literal_complete"]:
            issues.append("no_off_literal")
    return [bench + "_" + k for k in issues]


def summarize(bank, wn5, wn6, wn8, masses) -> dict:
    """Score the canonical transfer bank. Only WN6+WN8 sets root discard."""
    try:
        groups, seal = _rows(bank, wn5, wn6, wn8, masses)
        rules = {key: dict(blockers=[]) for key in RULES}
        overlap = {}
        for bench, rows in groups.items():
            named, by = _groups(bench, rows)
            overlap[bench] = {k: _overlap(v) for k, v in named.items()}
            overlap[bench]["by_control"] = {
                k: _overlap(v) for k, v in by["by_control"].items()
            }
            for key, rule in rules.items():
                d = rule[bench] = {
                    k: _cell(key, v, paired=True) for k, v in named.items()
                }
                for dim, table in by.items():
                    d[dim] = {
                        k: _cell(key, v, paired=dim in ("by_cohort", "by_control"))
                        for k, v in table.items()
                    }
                rule["blockers"].extend(_issues(key, bench, d))
        for rule in rules.values():
            rule["blockers"].sort()
            rule["discard"] = bool(rule["blockers"])
        return dict(
            synthetic_only=True,
            independent_validation=False,
            physical_actions_measured=False,
            production_authorized_by_report=False,
            primary=PRIMARY,
            decisions_sha256=seal,
            rules=rules,
            overlap=overlap,
            blockers=rules[PRIMARY]["blockers"].copy(),
            discard=rules[PRIMARY]["discard"],
        )
    except (
        Invalid,
        ArithmeticError,
        LookupError,
        TypeError,
        ValueError,
        AttributeError,
        RuntimeError,
    ):
        raise Invalid("wn11_score_invalid") from None
