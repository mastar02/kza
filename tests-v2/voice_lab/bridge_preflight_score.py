"""BA4-P. Join frozen decisions to authenticated BA1 observations for scoring only."""

import bridge_admission as ba
import bridge_front as front
from experiment import require


def _check(rows, evidence, samples, choices):
    require(rows.keys() == evidence.keys() == ba.GRID.keys(), "banks")
    keys = []
    for split, grid in ba.GRID.items():
        bank = rows[split]
        extras = [r for r in bank if r["origin"] == "new"]
        require(
            (
                len(bank),
                sum(r["origin"] == "ordinary" for r in bank),
                *(sum(r["cohort"] == c for r in extras) for c in ba.COHORTS),
            )
            == grid
            and {r["id"] for r in extras} == evidence[split].keys(),
            "population",
        )
        for r in bank:
            profiles = r["profiles"]
            require(
                profiles.keys() == ba.PROFILES.keys()
                and all(not pair["drift"] for pair in profiles.values()),
                "ordinary_drift",
            )
        for r in extras:
            key = r["id"]
            require(
                key in choices
                and r["clip_sha256"] == choices[key]["clip_sha256"]
                and all(
                    "published" in pair["subordinate"]["flags"]
                    for pair in r["profiles"].values()
                ),
                "unproven_extra",
            )
            keys.append(key)
    require(keys == samples == list(choices) and len(keys) == 117, "selection")


def _counts(rows):
    return dict(
        n=len(rows),
        **{c: sum(r["cohort"] == c for r in rows) for c in ba.COHORTS},
    )


def _exposure(observations):
    # Each published clip has one verified Brain result per profile. Its
    # household history may have zero, one or several operation receipts.
    counts = ba.evidence(observations)
    return dict(
        brain_receipts=counts["publications"],
        available_reads=counts["available_reads"],
        totals=counts["totals"],
        flags_waves=counts["flags_waves"],
    )


def _accuracy(rows, profile, kept):
    def correct(r, arm):
        return r["profiles"][profile][arm]["correct"]

    ordinary = sum(correct(r, "current") for r in rows)
    added = [
        r["id"] for r in rows if r["origin"] == "new" and correct(r, "subordinate")
    ]
    gained = [k for k in added if k in kept]
    require(
        ordinary + len(added) == sum(correct(r, "subordinate") for r in rows),
        "outcome_drift",
    )
    return dict(
        n=len(rows),
        ordinary=ordinary,
        observed=ordinary + len(added),
        projected=ordinary + len(gained),
        missed_ordinary=len(rows) - ordinary,
        missed_observed=len(rows) - ordinary - len(added),
        missed_projected=len(rows) - ordinary - len(gained),
        gained_vs_ordinary=gained,
        lost_vs_observed=[k for k in added if k not in kept],
    )


def _profile(rows, observed, retained, discarded, kept, profile):
    def receipts(group):
        def read(r):
            return r["profiles"][profile]["subordinate"]

        return dict(
            all=_exposure([read(r) for r in group]),
            controls=_exposure([read(r) for r in group if r["cohort"] == "control"]),
        )

    requests = [r for r in rows if r["cohort"] != "control"]
    groups = dict(
        requests=requests,
        actions=[r for r in requests if r["cohort"] == "action"],
        queries=[r for r in requests if r["cohort"] == "query"],
        light=[
            r for r in requests if r["expected"] in ("on", "off", "yellow", "forty")
        ],
        local_off=[r for r in requests if r["local_off"]],
        light_state=[r for r in requests if r["expected"] == "state"],
        room=[r for r in requests if r["expected"] in ("room_on", "room_off")],
    )
    return dict(
        accuracy={
            name: _accuracy(group, profile, kept) for name, group in groups.items()
        },
        ordinary=_exposure([r["profiles"][profile]["current"] for r in rows]),
        observed=_exposure([r["profiles"][profile]["subordinate"] for r in rows]),
        projected=_exposure(
            [
                r["profiles"][profile]["subordinate" if r["id"] in kept else "current"]
                for r in rows
            ]
        ),
        observed_extra=receipts(observed),
        retained_extra=receipts(retained),
        discarded_extra=receipts(discarded),
    )


def _group(rows, kept):
    observed = [r for r in rows if r["origin"] == "new"]
    retained = [r for r in observed if r["id"] in kept]
    discarded = [r for r in observed if r["id"] not in kept]
    return dict(
        waves=_counts(rows),
        ordinary_publications=sum(r["origin"] == "ordinary" for r in rows),
        # Observed P12 publications are a lower bound on verification work.
        # Other candidates never delivered to Brain are outside this cohort.
        internal_verifications={
            "known": len(observed),
            "controls": sum(r["cohort"] == "control" for r in observed),
            "unpublished_measured": False,
        },
        verified_and_published=_counts(observed),
        projected_extra_publications=_counts(retained),
        discarded_publications=_counts(discarded),
        profiles={
            p: _profile(rows, observed, retained, discarded, kept, p)
            for p in ba.PROFILES
        },
    )


def report(rows, evidence, samples, choices):
    _check(rows, evidence, samples, choices)
    kept = {k for k, v in choices.items() if v["literal"] is not None}
    cuts = {}
    for split, bank in rows.items():
        # Preserve BA2's comparison, replacing only the precommitted subset.
        mask = {
            k: dict(
                named=v["named"], measurement=dict(keep=["all"] if k in kept else [])
            )
            for k, v in evidence[split].items()
        }
        cuts[split] = {p: front.score(bank, mask, "all", p) for p in ba.PROFILES}
    blockers = set(front.assess(cuts))
    all_rows = [r for bank in rows.values() for r in bank]
    mismatch = [
        r["id"]
        for r in all_rows
        if r["id"] in kept
        and r["cohort"] != "control"
        and choices[r["id"]]["literal"] != r["expected"]
    ]
    if mismatch:
        blockers.add("category_mismatch")
    if any(
        "control_interaction" in pair["subordinate"]["flags"]
        for r in all_rows
        if r["id"] in kept and r["cohort"] == "control"
        for pair in r["profiles"].values()
    ):
        blockers.add("control_interaction")

    pooled = _group(all_rows, kept)
    return dict(
        schema="nexa-synthetic-bridge-preflight-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        scope="conditional_individual_mock_turns",
        rule="literal_v1",
        choices=choices,
        by_bank={split: _group(bank, kept) for split, bank in rows.items()},
        pooled=pooled,
        comparison=cuts,
        category_mismatch=mismatch,
        blockers=sorted(blockers),
        zero_new_internal_control_checks=not pooled["internal_verifications"][
            "controls"
        ],
        zero_new_control_publications=not pooled["projected_extra_publications"][
            "control"
        ],
    )
