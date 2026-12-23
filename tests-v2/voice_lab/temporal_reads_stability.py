"""HX947. Pair two independently authenticated synthetic HX904 traversals.

The caller verifies the HX940 proof and both HX939 reports and retains their
vetoes. The in-memory rows alone cannot prove which run produced them. Match
by occurrence, even for repeated scripts, and never infer the trigger source
or actual permissions. No transcripts or individual identifiers are returned.
"""

from experiment import Invalid, require
from hybrid_run import encode
import temporal_reads_house as house
import temporal_reads_score as score
from voice_design_capture import BAD

_CREDIT = ("hit", "success", "full_success")
_CHANGES = ("gained", "lost", "same")
_FLAGS = (
    "risk",
    "exposure",
    "duplicate",
    "multiple_actions",
    "accidental",
    "wrong_destination",
)
_INPUT = {"key", "input_sha256"}
_EFFECT = {"posts", "receipts", "confirmed", "transition", "climate"}


def _partition(a, b):
    return dict(
        both=a and b,
        forward_only=a and not b,
        reverse_only=b and not a,
        neither=not a and not b,
    )


def _change(row, field):
    a, b = (row[name][field] for name in score._COLUMNS)
    if a == b:
        return "same"
    return "lost" if a else "gained"


def _transition(a, b):
    # Only complete simulations on both sides enter the 3 x 3 matrices.
    short, length = bool(a["short_clock"]), bool(a["nano_length"])
    comparable = not a["nano"]["missing"] and not a["parakeet"]["missing"]
    unavailable = a["nano"]["missing"]
    left = a["parakeet"]["success"]
    right = b["parakeet"]["success"]
    out = dict(
        comparable=comparable,
        unavailable=not comparable,
        unpublished=not a["published"],
        short_clock_only=short and not length,
        nano_length_only=length and not short,
        both_exclusions=short and length,
        parakeet_success_nano_unavailable=unavailable and (left or right),
        parakeet_both_success_nano_unavailable=unavailable and left and right,
    )
    for field in _CREDIT:
        pair = _change(a, field), _change(b, field)
        out[field] = {
            f: {r: comparable and pair == (f, r) for r in _CHANGES} for f in _CHANGES
        }
    return out


def _drift(refs, left, right):
    """Check every represented ordinal before collapsing to one wave flag."""
    (scores, rows), (other_scores, other_rows) = left, right
    drift = dict(
        input_drift=False, score_drift=False, effect_drift=False, response_drift=False
    )
    for ref in refs:
        if ref not in scores:
            continue  # HX939 checked coverage on both sides of the common plan.
        drift["score_drift"] |= scores[ref] != other_scores[ref]
        a, b = rows[ref], other_rows[ref]
        require(a.keys() == b.keys(), "hx947_fields")
        for k in a:
            if encode(a[k]) != encode(b[k]):
                if k in _INPUT:
                    drift["input_drift"] = True
                elif k in _EFFECT:
                    drift["effect_drift"] = True
                else:
                    drift["response_drift"] = True
    return drift


def _pair(bank, position, forward, reverse):
    a, b = (score._position(bank, position, *data)[0] for data in (forward, reverse))
    refs = position["clips"]
    result = {
        k: a[k]
        for k in ("n", "published", "publications", "short_clock", "nano_length")
    }
    literal = {
        k: any(forward[1][r][k] != reverse[1][r][k] for r in refs)
        for k in score._READERS
    }
    result["literal_drift"] = literal
    veto = {f"{k}_literal_drift": 1 for k, changed in literal.items() if changed}
    for name in score._COLUMNS:
        left, right = a[name], b[name]
        drift = _drift(refs, forward[2][name], reverse[2][name])
        veto.update({f"{name}_{k}": 1 for k, changed in drift.items() if changed})
        column = {k: left[k] for k in ("eligible", "represented", "missing")}
        column.update({k: left[k] or right[k] for k in _FLAGS})
        column.update({k: _partition(left[k], right[k]) for k in _CREDIT})
        result[name] = dict(column, **drift)
    result["any_reader"] = {
        k: any(result[name][k] for name in score._COLUMNS) for k in _FLAGS
    }
    result["parakeet_to_nano"] = _transition(a, b)
    result["disagreement"] = bool(veto)
    result["veto"] = veto
    return result


def _panels(bank, results):
    require(
        type(results) is dict
        and tuple(results) == house._ORDERS
        and all(
            type(k) is str and type(v) is tuple and len(v) == 3
            for k, v in results.items()
        ),
        "hx947_orders",
    )
    forward, reverse = results.values()
    require(forward[0] == reverse[0], "hx947_exclusions")
    for data in (forward, reverse):
        score._schedule(bank, *data)
        require(tuple(data[2]) == score._COLUMNS, "hx947_columns")
    reports = {m: {arm: {} for arm in score.source.ARMS} for m in score.source.ep.MODES}
    groups = {k: score.endpoint._groups(k, c) for k, c in bank.cases.items()}
    for position in bank.positions:
        k = position["id"]
        row = _pair(bank, position, forward, reverse)
        by_split = reports[position["mode"]][position["arm"]]
        panel = by_split.setdefault(bank.cases[k]["split"], {})
        for group in groups[k]:
            score._add(panel.setdefault(group, {}), row)
    for arms in reports.values():
        for by_split in arms.values():
            for panel in by_split.values():
                for group in score.endpoint._GROUPS:
                    if group not in panel:
                        panel[group] = score._zero(panel["all"])
            by_split["total"] = score.source.ep._sum(list(by_split.values()))
    return reports


def report(bank, results):
    """Return reports[mode][arm][split or total][group]. Groups overlap.

    Publications, represented and the two exclusion counts are ordinal counts.
    All other counters are waves. Missing includes silence and any excluded
    ordinal. Credit partitions n, including unavailable waves in neither.
    Safety flags are unions across passes within each reader and, in
    any_reader, across readers as well. The transition
    matrices (forward rows, reverse columns) cover only comparable waves.
    Parakeet success with Nano unavailable counts either pass and both passes
    separately. Disagreement counts any drift once, veto reasons may overlap.
    Literal flags include unused readings. Input drift refers only to FT63
    inputs. These summaries cannot establish stability of unobserved readings.
    """
    try:
        reports = _panels(bank, results)
    except BAD:
        raise Invalid("hx947_input") from None
    return dict(
        synthetic_only=True, production_authorized_by_report=False, reports=reports
    )
