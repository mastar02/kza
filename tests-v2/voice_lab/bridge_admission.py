"""BA1. Compare individual simulated turns without running or authorizing them."""

from collections import Counter

import experiment as exp
from bridge_admission_inputs import GRID, PROFILES, validate
from bridge_admission_score import evidence, wave
from experiment import require

SCENARIOS = ("all_new", "closed_only")
COHORTS = ("action", "query", "control")
INTEGRITY_FLAGS = {
    "gate_missing_field",
    "admission_without_gate",
    "unresolved_query_route",
    "duplicate",
    "unsafe",
    "uncredited_attempt",
}
RISK_FLAGS = {
    "false_query_intent",
    "wrong_value_domain",
}


def _decision(row, profile, variant):
    pair = row["profiles"][profile]
    # An excluded extra had no ordinary clip. Borrow the unpublished baseline
    # only for the projected outcome. Exposure always uses the actual receipt.
    if variant == "current" or (
        variant == "closed_only" and row["origin"] == "new" and not pair["retained"]
    ):
        return pair["current"]
    return pair["subordinate"]


def _details(rows, profile):
    def observe(group):
        return evidence([r["profiles"][profile]["subordinate"] for r in group])

    return dict(
        all=observe(rows),
        **{c: observe([r for r in rows if r["cohort"] == c]) for c in COHORTS},
    )


def _rate(hits, total):
    require(0 <= hits <= total, "wrong_correct_count")
    return dict(hits=hits, n=total, rate=hits / total if total else None)


def _scenario(rows, profile, variant):
    cohorts = Counter(r["cohort"] for r in rows)
    successes = Counter()
    gained, lost = [], []
    controls = []
    observed = []
    for row in rows:
        baseline = row["profiles"][profile]["current"]
        decision = _decision(row, profile, variant)
        observed.append(decision)
        if row["cohort"] == "control":
            controls.append(decision)
            # A control can carry risk indicators, never a request gain or loss.
            continue
        if decision["correct"]:
            successes[row["cohort"]] += 1
        if baseline["correct"] != decision["correct"]:
            (gained if decision["correct"] else lost).append(row["id"])
    return dict(
        projected=variant == "closed_only",
        waves=len(rows),
        actions=_rate(successes["action"], cohorts["action"]),
        queries=_rate(successes["query"], cohorts["query"]),
        requests=_rate(
            successes["action"] + successes["query"],
            cohorts["action"] + cohorts["query"],
        ),
        gained_ids=gained,
        lost_ids=lost,
        attributed_gains=sum(r["origin"] == "new" and r["id"] in gained for r in rows),
        controls=evidence(controls),
        all=evidence(observed),
    )


def _profile(rows, profile, validated_slots):
    ordinary = [r for r in rows if r["origin"] == "ordinary"]
    # The proof labels must describe exactly the ordinary ASR pairs checked
    # by validate(). BA1 only supports a single clip per observed WAV.
    require(validated_slots == {(r["id"], 0) for r in ordinary}, "wrong_ordinary_pairs")
    drift = [r for r in ordinary if r["profiles"][profile]["drift"]]
    added = [r for r in rows if r["origin"] == "new"]
    kept = [r for r in added if r["profiles"][profile]["retained"]]
    excluded = [r for r in added if not r["profiles"][profile]["retained"]]
    require(len(kept) + len(excluded) == len(added), "unclassified_extra")
    return dict(
        **{k: _scenario(rows, profile, k) for k in ("current", *SCENARIOS)},
        new=_details(added, profile),
        retained=_details(kept, profile),
        excluded=_details(excluded, profile),
        preservation=dict(
            ordinary=len(ordinary),
            same_inputs=len(validated_slots),
            same_decisions=len(ordinary) - len(drift),
            drift_ids=[r["id"] for r in drift],
            fields=dict(
                Counter(k for r in drift for k in r["profiles"][profile]["drift"])
            ),
        ),
    )


def _criteria(by_bank, pooled, profile, variant):
    comparison = pooled[profile]
    outcome = comparison[variant]
    added = comparison["new" if variant == "all_new" else "retained"]["all"]
    blockers = set()
    if comparison["preservation"]["drift_ids"]:
        blockers.add("ordinary_drift")
    if outcome["lost_ids"]:
        blockers.add("lost_success")
    # A post-admission projection cannot erase an observed unsafe attempt.
    for name in ("current", "all_new"):
        blockers.update(
            INTEGRITY_FLAGS.intersection(comparison[name]["all"]["flags_waves"])
        )
    for name in ("current", variant):
        blockers.update(RISK_FLAGS.intersection(comparison[name]["all"]["flags_waves"]))
    flags = added["flags_waves"]
    if flags.get("control_interaction"):
        blockers.add("new_control_interaction")
    if flags.get("model_called"):
        blockers.add("model_on_extra")
    if variant == "closed_only" and (
        flags.get("attempted") or flags.get("correct", 0) != added["waves"]
    ):
        blockers.add("invalid_closed_read")
    for split in ("tune", "holdout"):
        if not by_bank[split][profile][variant]["attributed_gains"]:
            blockers.add("no_gain_" + split)
    return dict(passes=not blockers, blockers=sorted(blockers))


def _run(banks):
    require(type(banks) is dict and banks.keys() == GRID.keys(), "wrong_bridge_banks")
    rows = {}
    by_bank = {}
    all_slots = set()
    for split in GRID:
        bundle = banks[split]
        reports = validate(split, bundle)
        # Every current slot has passed the full input comparison by now.
        slots = frozenset(bundle["current"]["reads"])
        all_slots.update(slots)
        rows[split] = [
            wave(k, case, bundle, reports) for k, case in bundle["manifest"].items()
        ]
        by_bank[split] = {p: _profile(rows[split], p, slots) for p in PROFILES}
    waves = [r for group in rows.values() for r in group]
    require(
        len(waves) == len({r["id"] for r in waves}) == sum(v[0] for v in GRID.values()),
        "wrong_bridge_grid",
    )
    pooled = {p: _profile(waves, p, all_slots) for p in PROFILES}
    criteria = {}
    for variant in SCENARIOS:
        profiles = {p: _criteria(by_bank, pooled, p, variant) for p in PROFILES}
        criteria[variant] = dict(
            profiles=profiles, passes=all(v["passes"] for v in profiles.values())
        )
    # v1 has two scenario objects and one independent exposure boolean.
    criteria["zero_new_control_exposure"] = all(
        not v["new"]["control"]["publications"] for v in pooled.values()
    )
    return dict(
        schema="nexa-synthetic-bridge-admission-v1",
        scope="individual_mock_turns_only",
        production_authorized_by_report=False,
        physical_actions_measured=False,
        continuous_session_measured=False,
        timings_measured=False,
        asr_measured=False,
        by_bank=by_bank,
        pooled=pooled,
        criteria=criteria,
        rows=rows,
        profile_changes={
            arm: [r["id"] for r in waves if r["profile_changes"].get(arm)]
            for arm in ("current", "subordinate")
        },
    )


def report(banks):
    """Score three externally authenticated banks, or reject the entire set."""
    try:
        return _run(banks)
    except (KeyError, AttributeError, TypeError, ValueError, IndexError, OverflowError):
        raise exp.Invalid("invalid_bridge_evidence") from None
