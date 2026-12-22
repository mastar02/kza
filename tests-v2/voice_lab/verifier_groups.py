"""WT463. Observational breakdown of one sealed WT453 synthetic comparison.

The caller authenticates BA1 membership, completeness and both FT63/PJ87
passes. Labels belong to FJ1 positions. The projected scores cannot bind
a receipt to a goal by themselves. Only the consumed primary and Parakeet
in the control determine agreement. Empty, unused and mixed comparisons
remain in "other". Groups overlap and may identify a single synthetic case.
As in WT453, an affirmative stage needs both passes, an incident only one.
"neither" means neither arm earned that stage, including unscorable clocks.
"changed_any" also counts changes in one order hidden by paired totals.
No tail is substituted, and a time format check cannot earn success.
"""

from corpus import EFFECTS
from experiment import Invalid, require
from function_journey import _annotation
import verifier_effects as effects

_GROUPS = ("all", "time", "non_time", "action", "f02", "f04")
_PARTS = ("all", "agree", "disagree", "other")


def _groups(case):
    # FJ1 checks the expected label against the original split and ordinal.
    try:
        annotation = _annotation(case)
    except (Invalid, LookupError, TypeError, ValueError, AttributeError, OverflowError):
        raise Invalid("wt463_case") from None
    goal, label = case["goal"], case["expected"]
    require(
        type(goal) is str
        and type(label) is str
        and annotation["goal"] == goal
        and annotation["cohort"] == case["cohort"]
        and case["action"] is (label in EFFECTS),
        "wt463_case",
    )
    yield "all"
    yield "time" if label == "time" else "non_time"
    if case["action"]:
        yield "action"
    if goal in ("f02", "f04"):
        yield goal


def _agreement(control):
    if control["words_agree"]:
        return "agree"
    # WT453's summary counts either order. Here both must disagree.
    if all(cell["text_disagreement"] for cell in control["orders"].values()):
        return "disagree"
    return "other"


def _columns(cases, baseline, arms):
    groups = {name: {part: [] for part in _PARTS} for name in _GROUPS}
    columns = {e: {} for e in effects.ENGINES}
    parity = {}
    for key, case in cases.items():
        bits = {o: baseline[o][key] for o in effects.ORDERS}
        control = {o: arms["parakeet"][o][key] for o in effects.ORDERS}
        for engine, column in columns.items():
            pair = {o: arms[engine][o][key] for o in effects.ORDERS}
            base = None if engine == "parakeet" else columns["parakeet"][key]
            position = effects._position(case, bits, engine, pair, control, base)
            for cell in position["orders"].values():
                require(
                    not cell["unknown_tail_checked"]
                    or not (cell["quiet"] or cell["reply"] or cell["time_quiet"]),
                    "wt463_tail",
                )
            column[key] = position
        ref = columns["parakeet"][key]
        part = _agreement(ref)
        for name in _groups(case):
            groups[name]["all"].append(key)
            groups[name][part].append(key)
        parity[key] = {
            field
            for field in effects._PARITY
            if any(ref["orders"][o][field] != bits[o][field] for o in effects.ORDERS)
        }
    return columns, groups, parity


def _panel(keys, column, base, parity):
    result = effects._panel(keys, column, base)
    result["parity"] = {
        field: sum(field in parity[k] for k in keys) for field in effects._PARITY
    }
    result["parity"]["different"] = sum(bool(parity[k]) for k in keys)
    result["cross"] = {
        field: dict(
            both=sum(base[k][field] and column[k][field] for k in keys),
            neither=sum(not base[k][field] and not column[k][field] for k in keys),
            changed_any=sum(
                any(
                    base[k]["orders"][o][field] != column[k]["orders"][o][field]
                    for o in effects.ORDERS
                )
                for k in keys
            ),
        )
        for field in effects._PAIRED
    }
    return result


def report(cases, baseline, arms):
    """Keep all WT453 vetoes global and also break down parity per group."""
    # WT453 uses the first column to detect lost primary reads and carry vetoes.
    require(effects.ENGINES[:1] == ("parakeet",), "wt463_control")
    original = effects.report(cases, baseline, arms)
    columns, groups, parity = _columns(cases, baseline, arms)
    result = {}
    for engine, column in columns.items():
        panels = {
            name: {
                part: _panel(keys, column, columns["parakeet"], parity)
                for part, keys in parts.items()
            }
            for name, parts in groups.items()
        }
        old = original["arms"][engine]
        require(panels["all"]["all"]["parity"] == original["parity"], "wt463_totals")
        for name in ("all", "action", "f02", "f04"):
            total = panels[name]["all"]
            prior = old["groups"]["actions" if name == "action" else name]
            require(
                {k: v for k, v in total.items() if k not in ("cross", "parity")}
                == prior,
                "wt463_totals",
            )
        result[engine] = dict(groups=panels, veto=old["veto"])
    return dict(n=original["n"], parity=original["parity"], arms=result)
