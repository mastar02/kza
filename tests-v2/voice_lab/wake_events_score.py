"""WN12-S. Pair closed-window votes in memory. No actions or model selection.

Indices are zero-based within each full bank, including abstentions. The
caller authenticates each receipt, the common matrix seal and both replicas.
"""

from dataclasses import replace
import re

from experiment import Invalid, require
from hybrid_run import encode, sha
import wake_encoder_run as wn8_run
import wake_encoder_votes as votes

pairs = votes.pairs
journey = votes.journey
_FIELDS = {
    "ready",
    "semantic_sha256",
    "observations",
    "journey_rows",
    "pairs",
    "journey",
}
_RISKS = ("exposed", "wrong_direction", "incomplete_positive")


def _population(bank):
    ready = votes._population(bank)
    # Population.inventory() marks every matrix input read-only. A view
    # keeps that operation local to this check and shares the original bytes.
    slots = [(b, i, pin, clip.view()) for b, i, pin, clip in bank.slots]
    inventory = replace(bank, slots=slots).inventory()
    require(
        sha(encode(inventory)) == wn8_run.TRANSFER and sum(ready.values()) == 2567,
        "wn12s_agenda",
    )
    return ready


def _science(bank, report, ready):
    require(
        type(report) is dict
        and report.keys() == _FIELDS
        and encode(report["ready"]) == encode(ready)
        and type(report["semantic_sha256"]) is str
        and re.fullmatch("[0-9a-f]{64}", report["semantic_sha256"]),
        "wn12s_science",
    )
    # WN6-P accepts native tuples and their JSON arrays, and checks everything
    # except the three votes against bank.before. WN7-M checks the same two
    # representations for the historical fields wn5 and wn6 of each FJ1 row.
    original = pairs.compare(bank.before, report["observations"])
    rows = report["journey_rows"]
    summary = journey.score.summarize(bank.cases, rows)
    require(
        journey._inventory(rows) == votes.inputs.FJ
        and encode(original) == encode(report["pairs"])
        and encode(summary) == encode(report["journey"]),
        "wn12s_rebuild",
    )


def _waves(bank, earlier, candidate):
    before = bank.before if earlier is None else earlier["observations"]
    after = candidate["observations"]
    by_bank = {
        b: [
            pairs._pair(a, c, "alone") for a, c in zip(before[b], after[b], strict=True)
        ]
        for b in pairs.BENCHES
    }
    rows = candidate["journey_rows"]
    if earlier is not None:
        # Both scores use the historical field wn6 for the model under test.
        rows = [
            dict(c, wn5=a["wn6"])
            for a, c in zip(earlier["journey_rows"], rows, strict=True)
        ]
    seen = set()
    by_bank["fj1"] = [
        journey.score._wave(c, r, seen)
        for c, r in zip(bank.cases.values(), rows, strict=True)
    ]
    return by_bank


def _compare(name, rows, cases):
    # BA15 item 0 and the six FJ1 f02 references are literal local off.
    # WN4-V2 off is a different phrase. The off veto also covers room_off.
    if name == "fj1":
        literal = {
            i
            for i, c in enumerate(cases.values())
            if c["cohort"] == "reference" and c["goal"] == "f02"
        }
    else:
        literal = {
            i
            for i, p in enumerate(rows)
            if p.before["category"] == "request" and p.before["item"] == 0
        }
    require(len(literal) == {"ba15": 16, "wn4v": 0, "fj1": 6}[name], "wn12s_literal")
    directions = {t: [] for t in ("on", "off", "controls", "other_requests")}
    changes, gained, lost = [], [], []
    for i, p in enumerate(rows):
        target = p.before["target"]
        key = target
        if target == "control":
            key = "other_requests" if p.before["category"] == "request" else "controls"
        directions[key].append(p)
        a, b = p.before["prediction"], p.after["prediction"]
        if a != b:
            changes.append(
                dict(
                    index=i,
                    before=a,
                    after=b,
                    target=target,
                    covered=p.before["covered"],
                    literal=i in literal,
                )
            )
        if target == "off":
            if "correct_complete" in p.new - p.old:
                gained.append(i)
            if "correct_complete" in p.old - p.new:
                lost.append(i)
    cell = journey.score._cell
    groups = {k: cell(v) for k, v in directions.items()}
    groups["literal"] = cell([p for i, p in enumerate(rows) if i in literal])
    groups["variants"] = cell(
        [
            p
            for i, p in enumerate(rows)
            if p.before["target"] == "off" and i not in literal
        ]
    )
    total = cell(rows)
    require(
        total["changed"] == len(changes)
        and groups["off"]["gained"] == len(gained)
        and groups["off"]["lost"] == len(lost)
        and groups["off"]["n"] == groups["literal"]["n"] + groups["variants"]["n"],
        "wn12s_changes",
    )
    return dict(
        total=total, **groups, changes=changes, off_gained=gained, off_lost=lost
    )


def _totals(groups, side):
    return journey.score._counts(
        [getattr(p, side) for rows in groups.values() for p in rows]
    )


def summarize(bank, wn8, wn12):
    """Rebuild both science records. Only WN12's unconditional votes decide the veto."""
    try:
        ready = _population(bank)
        for report in (wn8, wn12):
            _science(bank, report, ready)
        require(wn8["semantic_sha256"] == wn12["semantic_sha256"], "wn12s_matrices")
        require(
            encode([r["wn5"] for r in wn8["journey_rows"]])
            == encode([r["wn5"] for r in wn12["journey_rows"]]),
            "wn12s_baseline",
        )
        a, b = _waves(bank, None, wn12), _waves(bank, wn8, wn12)
        vs_wn5 = {k: _compare(k, rows, bank.cases) for k, rows in a.items()}
        vs_wn8 = {k: _compare(k, rows, bank.cases) for k, rows in b.items()}
        totals = dict(
            wn5=_totals(a, "before"), wn8=_totals(b, "before"), wn12=_totals(b, "after")
        )
        require(
            all(t["n"] == 2740 and t["closed"] == 2567 for t in totals.values())
            and totals["wn12"] == _totals(a, "after"),
            "wn12s_population",
        )
        issues = []
        for name, result in vs_wn8.items():
            current = result["total"]["after"]
            issues.extend(name + "_" + k for k in _RISKS if current[k])
            if result["off_lost"]:
                issues.append(name + "_off_loss")
        gain = totals["wn12"]["correct_complete"] - totals["wn5"]["correct_complete"]
        if gain <= 0:
            issues.append("no_net_gain")
        return dict(
            schema="nexa-synthetic-wn12-score-v1",
            synthetic_only=True,
            production_authorized=False,
            independent_validation=False,
            threshold=pairs.score.CUT,
            arm="alone",
            semantic_sha256=wn12["semantic_sha256"],
            n=2740,
            closed=2567,
            missing=173,
            ready=ready,
            totals=totals,
            vs_wn5=vs_wn5,
            vs_wn8=vs_wn8,
            net_gain=gain,
            discard=bool(issues),
            blockers=sorted(issues),
        )
    except (
        LookupError,
        TypeError,
        ValueError,
        AttributeError,
        ArithmeticError,
        RuntimeError,
    ):
        raise Invalid("wn12s_invalid") from None
