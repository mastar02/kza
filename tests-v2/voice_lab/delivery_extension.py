"""FT61. Rerun FT59 before attaching acoustic agreement and workload estimates.

The pinned FT59 files and FT58 tables remain immutable. Timing uses audio
positions only. Neither pass identifies a speaker or grants an action.
"""

from itertools import combinations

import delivery_agreement as agreement
import delivery_replay as delivery
from experiment import require
import profile_stage as stage
import transfer_load
import transfer_project as p
from transfer_project import _digest
import voice_design_pass as vd

BASE = ("projection", "words", "fence")
SIDES = {"forward", "reverse"}
POP = {
    "request": 222,
    "control": 982,
    "reference": 80,
    "missed": 90,
    "off_literal": 6,
    "desk_off_literal": 6,
    "holdout_request": 120,
    "holdout_control": 160,
    "holdout": 280,
}


def arms(names):
    return set(names) | {"+".join(t) for t in combinations(sorted(names), 2)}


def previous(root, pin, parent, readers):
    require(type(pin) is str and vd.PINS.fullmatch(pin), "ft61_reference")
    path = root / "ft59-projection"
    stage.private(path, folder=True)
    m = stage.record(stage.locked(path / "index.json", pin), "ft61_previous")
    require(
        m["schema"] == "nexa-synthetic-ft59-v1"
        and all(m[k] is v for k, v in p.POLICY.items())
        and m["parent"] == parent
        and m["readers"] == readers
        and m["original"] == delivery.ORIGINAL
        and m["producer"] == delivery.PRODUCER
        and m["producer_source"] == delivery.SOURCE
        and m["baseline"] == delivery.offline.BASELINE
        and m["files"].keys() == {n + ".json" for n in BASE}
        and {file.name for file in path.iterdir()} == {"index.json", *m["files"]},
        "ft61_reference_scope",
    )
    for name, key in m["files"].items():
        require(type(key) is str and vd.PINS.fullmatch(key), "ft61_reference_file")
        stage.locked(path / name, key)
    return m


def reproduce(m, proof, tables):
    require(
        proof == m["inputs"]
        and m["files"] == {name + ".json": _digest(tables[name]) for name in BASE},
        "ft61_reproduction",
    )


def report(batch, tails, primary, d, o):
    cases, views, frames, readings, ledger, baseline = batch
    return dict(
        workload=transfer_load.report(cases, views, frames, readings),
        agreement=agreement.report(
            cases, ledger, baseline, views, frames, tails, primary, d, readings, o
        ),
    )


def _concordance(tab, overlay, profile):
    """Compare FT61-B with the FT58-X counts independently for each arm."""
    for name in (
        "request",
        "control",
        "reference",
        "missed",
        "off_literal",
        "desk_off_literal",
    ):
        target = overlay[profile][name]
        block = tab[profile][name]
        quiet = block["quiet"]
        regular = block["regular"]
        require(
            target["scheduled"] == POP[name]
            and target["qualified"]["n"] == block["closed"]["qualified"]
            and target["qualified"]["quiet"] == quiet["qualified"]
            and target["qualified"]["ordinary_quiet"] == regular["qualified"]
            and target["change"]["n"] == block["closed"]["light_change"]
            and target["change"]["quiet"] == quiet["light_change"]
            and target["change"]["ordinary_quiet"] == regular["light_change"],
            "ft61_counts",
        )


def check(tables, overlay):
    a = tables["agreement"]
    w = tables["workload"]
    names = set(p.readers.NAMES)
    require(
        a["schema"] == "nexa-synthetic-ft61b-v1"
        and w["schema"] == "nexa-synthetic-ft61v-v1"
        and a["repeats_are_independent"] is False
        and w["rooms"] == [1, 2, 3, 4]
        and w["views"].keys() == {"short", "pause"}
        and a["arms"].keys() == overlay["arms"].keys() == arms(names)
        and all(
            a[k] == overlay[k]
            for k in ("ledger", "baseline", "tails", "timing", "outcomes")
        )
        and a["native_outcomes"] == tables["projection"]["outcomes"]
        and {k: v["n"] for k, v in a["cohorts"].items()} == POP,
        "ft61_tables",
    )
    for profile, groups in w["views"].items():
        for k, n in (
            ("all", 1204),
            ("request", 222),
            ("control", 982),
            ("holdout_request", 120),
            ("holdout_control", 160),
        ):
            g = groups[k]
            first = g["first"]["any"]["calls"]
            require(
                g["waves"] == n
                and first + g["absent"] == n
                and g["conditional"].keys() == names
                and g["all"]["any"]["calls"] == first + g["later"]["any"]["calls"],
                "ft61_work",
            )
        for name, record in a["arms"].items():
            require(record.keys() == SIDES, "ft61_sides")
            for side, tab in record.items():
                _concordance(tab, overlay["arms"][name][side], profile)
