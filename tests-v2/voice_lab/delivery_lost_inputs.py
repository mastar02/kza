"""WK334. Bind the six WK314 receipts to the exact synthetic FJ1 waves.

Read only the fixed inventory, never acquire audio or run a recognizer. The
original driver is immutable. A newer scorer must reproduce its vetoes.
"""

from pathlib import Path

import numpy as np

import delivery_echo
import experiment as exp
from experiment import require
import hybrid_run
from hybrid_run import encode, sha
import journey_inputs as fj
import lost_grid
import lost_inventory as source
import lost_replay
import profile_stage as store
import voice_design_bank as files

DRIVER = "845c57aeb24f7d184a4ee82d47dd5eaf56165657"
PLAN = "0c7b38b0cab3b524a159e080a5ed6685a14bfa7d61da9d397d84f3ccb17899e8"
INVENTORY = "b540b71cbefbe22f759d4d869f2048821da049cfe9d43193386474afb16438f8"
OVERLAP = "b9fe6092291e91e285f8cf3bc3602f45ba4b381ceefa542ba4bc99e48b0ee51b"
REPORT = "9d81d07cce0f3db27211308d0f63a728f1259a1d0568bad1290e71fd2be0dd0b"
MATRIX = "51e384d8b23f6bce0794729e4febe66f0ec7bc0679df901ee62ac0d572c77d6d"
COUNT = 131


def _doc(path, pin):
    source.digest(pin)
    raw = store.locked(path, pin)
    d = store.record(raw, "wk334_json")
    require(type(d) is dict and encode(d) == raw, "wk334_format")
    return d


def _guard(doc):
    require(
        all(doc[k] is v for k, v in source.SCOPE.items())
        and doc["origin"]["driver"] == DRIVER
        and doc["plan"] == source.PLAN,
        "wk334_scope",
    )


def _inventory(folder):
    before = files._snapshot(folder)
    d = _doc(folder / source.INDEX, INVENTORY)
    _guard(d)
    require(
        d["schema"] == "nexa-wk314-inventory-v1"
        and d["producer"] == source.WK300
        and d["acquisition"] == source.SEAL
        and d["coverage_complete_for_filter"] is d["counterfactuals_read"] is False
        and d["archive_sha256"] == source.ARCHIVE
        and d["ceiling"] == source.CEILING
        and d["sv1"] == source.HISTORICAL,
        "wk334_inventory",
    )
    keys = d["clips"]
    require(
        type(keys) is list
        and len(keys) == len(set(keys)) == COUNT
        and set(before[1]) == {source.INDEX, *(k + ".f32" for k in keys)},
        "wk334_clips",
    )
    pcm = {}
    for key in keys:
        source.digest(key)
        raw = store.locked(folder / (key + ".f32"), key)
        pcm[key] = np.frombuffer(raw, dtype="<f4")
    source._population(d["entries"], pcm)
    require(
        source._counts(d["entries"]) == d["summary"]
        and files._snapshot(folder) == before,
        "wk334_inventory_changed",
    )
    return d, pcm


def _match(root, case, e, pcm):
    goal = case["goal"] if case["cohort"] == "reference" else None
    cohort = (
        "control" if not case["request"] else "action" if case["action"] else "query"
    )
    require(
        e["key"] == case["id"]
        and e["split"] == case["split"]
        and e["wave"] == case["sha256"]
        and e["reference"] == case["text"]
        and e["cohort"] == cohort
        and e["goal"] == goal
        and e["missed"] is (goal is not None and e["origin"] != "ordinary")
        and e["eligible"]
        is (goal is not None and e["origin"] == "new" and e["outcome"] == "timely"),
        "wk334_position",
    )
    if e["clip"] is None:
        return
    wave = hybrid_run.sample(root / case["split"] / (case["id"] + ".wav"), case)
    start, end = e["start"], e["end"]
    require(
        0 <= start < end <= wave.size
        and wave[start:end].tobytes() == pcm[e["clip"]].tobytes(),
        "wk334_slice",
    )


def _column(root, report, pcm, order, arm):
    name = order + "-" + arm
    column = report["columns"][name]
    d = _doc(root / ("wk314-" + name + ".json"), column["sha256"])
    _guard(d)
    require(
        all(
            d[k] == report[k]
            for k in (
                "schema",
                "origin",
                "source",
                "overlap",
                "inventory",
                "unique_intervals",
            )
        )
        and d["order"] == order
        and d["arm"] == arm
        and d["model_sha256"] == report["source"]["binaries"][arm]
        and d["compute"] == "int8_float32"
        and type(d["threads"]) is int
        and d["threads"] == 4,
        "wk334_reader",
    )
    require(
        column
        == dict(
            sha256=sha(encode(d)),
            **{k: d[k] for k in ("all", "first", "rest")},
            **{k: d["payload"][k] for k in ("load_ns", "rss_kib")},
        ),
        "wk334_cost",
    )
    # Reconstruct the signed worker receipt, including order and row sizes.
    header = {
        k: v for k, v in d.items() if k not in ("payload", "all", "first", "rest")
    }
    import read_capacity

    require(
        read_capacity._receipt(header, pcm, d["payload"]) == encode(d), "wk334_receipt"
    )
    return {row["key"]: delivery_echo._read(row) for row in d["payload"]["rows"]}


def _readings(root, inventory, pcm):
    report = _doc(root / "wk314-report.json", REPORT)
    _guard(report)
    require(
        report["schema"] == lost_replay.FAMILY
        and report["inventory"] == INVENTORY
        and report["overlap"] == OVERLAP
        and report["origin"] == inventory["origin"]
        and report["functional_success_measured"]
        is report["queue_cost_measured"]
        is False
        and report["unique_intervals"] == COUNT
        and report["columns"].keys() == {"-".join(k) for k in lost_replay.GRID},
        "wk334_report",
    )
    coverage = _doc(root / "wk314-coverage.json", OVERLAP)
    require(
        coverage["inventory"] == INVENTORY
        and coverage["coverage"] == report["coverage"],
        "wk334_overlap",
    )
    reads = {o: {} for o in lost_grid.ORDERS}
    for order, arm in lost_replay.GRID:
        reads[order][arm] = _column(root, report, pcm, order, arm)
    texts = {
        o: {a: {k: r["text"] for k, r in batch.items()} for a, batch in arms.items()}
        for o, arms in reads.items()
    }
    result = lost_grid.report(inventory["entries"], texts)
    require(
        encode(report["results"]) == encode(result)
        and all(pair["veto"] for pair in result["pairs"].values()),
        "wk334_veto",
    )
    return reads, {arm: p["veto"] for arm, p in result["pairs"].items()}


def snapshot(root):
    store.private(root, folder=True)
    inputs = ["report", "coverage", *("-".join(k) for k in lost_replay.GRID)]
    mapped = {n: root / ("wk314-" + n + ".json") for n in inputs}
    for path in mapped.values():
        store.private(path)
    return files._snapshot(root / source.FOLDER), exp.stamps(mapped)


def load(root: Path):
    before = snapshot(root)
    meta, pcm = _inventory(root / source.FOLDER)
    cases = fj.bank(root)
    entries = meta["entries"]
    require(
        fj.MATRIX == MATRIX
        and len(cases) == 1204
        and {e["key"] for e in entries} == cases.keys(),
        "wk334_cases",
    )
    for e in entries:
        _match(root, cases[e["key"]], e, pcm)
    reads, vetoes = _readings(root, meta, pcm)
    require(before == snapshot(root), "wk334_change")
    return (cases, entries, pcm, reads), vetoes
