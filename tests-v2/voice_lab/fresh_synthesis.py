"""VD86-N. Two fixed VoiceDesign runs. Compare audio before downstream use."""

import os
from pathlib import Path
import resource
import time

import numpy as np

import experiment as exp
from experiment import require
import fresh_matrix as matrix
from hybrid_run import encode, sha
import profile_stage as store
import voice_design_run as vd

ROWS = 384
MATRIX = "3cdf0da931f64ba5b0c963d66a275d467eabb787218efb1d05a6765adb2d91eb"
PLAN = "e40538c2ad79c97be18a5bb518ea033e15ff2dce34e03e1d327a8fd14e994d29"
ENGINE = "2e71114afa938210e369c40c2d7c4b05c7e1ca2a0152e836958cdb8a0f4ef878"


def _setup(order):
    require(type(order) is str and order in vd.PASSES, "vd86_order")
    rows = matrix.cases()
    lab = exp.LAB
    recipe = vd.recipe(order)
    require(
        len(rows) == ROWS
        and sha(encode(rows)) == matrix.MATRIX_SHA256 == MATRIX
        and recipe["source"]["voice_design_run.py"] == ENGINE
        and exp.digest(lab / "FRESH_SYNTHESIS.md") == PLAN,
        "vd86_inputs",
    )
    # Reuse the CPU controls but replace the assignment and protocol. Keep
    # this reader independent of scoring modules and of any later Git merges.
    recipe.update(
        schema="nexa-synthetic-vd86-v1",
        matrix=MATRIX,
        plan=PLAN,
        source={
            name: exp.digest(lab / name)
            for name in (
                "fresh_synthesis.py",
                "fresh_matrix.py",
                "FRESH_MATRIX.md",
                "voice_design_run.py",
            )
        },
    )
    return recipe, rows if order == "forward" else rows[::-1]


def _path(root, order):
    store.private(root, folder=True)
    require(type(order) is str and order in vd.PASSES, "vd86_order")
    return root / ("vd86-native-" + order)


def _check(folder, order, pin):
    info = store.private(folder, folder=True)
    require(type(pin) is str and vd.PIN.fullmatch(pin), "vd86_seal")
    recipe, cases = _setup(order)
    data = store.locked(folder / "index.json", pin)
    doc = store.record(data, "vd86_json")
    require(
        type(doc) is dict
        and type(doc.get("rows")) is list
        and len(doc["rows"]) == ROWS
        and type(doc.get("load_ns")) is int
        and 0 < doc["load_ns"] < 2**53,
        "vd86_doc",
    )
    names = {"index.json"}
    rows, tape = [], []
    for c, row in zip(cases, doc["rows"], strict=True):
        require(
            type(row) is dict
            and row.get("id") == c["id"]
            and type(row.get("samples")) is int
            and row["samples"] >= 0
            and type(row.get("sha256")) is str
            and vd.PIN.fullmatch(row["sha256"]),
            "vd86_row",
        )
        raw = b""
        if row["samples"]:
            name = c["id"] + ".f32"
            names.add(name)
            raw = store.locked(folder / name, row["sha256"])
        checked = vd._row(c, raw, row.get("stop"), row.get("cost"))
        rows.append(checked)
        samples = np.frombuffer(raw, dtype="<f4") if checked["status"] == "ok" else None
        tape.append((c, samples))
    require(
        encode(dict(**recipe, load_ns=doc["load_ns"], rows=rows)) == data
        and {p.name for p in folder.iterdir()} == names
        and os.path.samestat(info, store.private(folder, folder=True))
        and store.locked(folder / "index.json", pin) == data,
        "vd86_inventory",
    )
    proof = [{k: v for k, v in row.items() if k != "cost"} for row in rows]
    if order == "reverse":
        tape.reverse()
        proof.reverse()
    return tape, sha(encode(proof))


def paired(root, first, second):
    """Canonical primary rows and signature. Never fill holes using the replica."""
    primary, a = _check(_path(root, "forward"), "forward", first)
    _, b = _check(_path(root, "reverse"), "reverse", second)
    require(a == b, "vd86_disagreement")
    return primary, a


def _take(c, synth):
    start, cpu = time.monotonic_ns(), time.process_time_ns()
    raw, stop = synth(c)
    cost = dict(
        wall_ns=time.monotonic_ns() - start,
        cpu_ns=time.process_time_ns() - cpu,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    return raw, vd._row(c, raw, stop, cost)


def create(root, order):
    out = _path(root, order)
    recipe, cases = _setup(order)
    store.locked(root / "qvd54-cpu.lock", vd.ENV)
    weights = vd.check_files(root)
    with store.pending(root, out) as tmp:
        start = time.monotonic_ns()
        synth = vd._model(weights)
        load_ns = time.monotonic_ns() - start
        rows = []
        for c in cases:
            raw, row = _take(c, synth)
            if raw:
                store.publish(tmp / (c["id"] + ".f32"), raw)
            rows.append(row)
            if len(rows) % 16 == 0:
                print("VD86", len(rows), flush=True)
        require(
            _setup(order) == (recipe, cases) and vd.check_files(root) == weights,
            "vd86_drift",
        )
        store.locked(root / "qvd54-cpu.lock", vd.ENV)
        body = encode(dict(**recipe, load_ns=load_ns, rows=rows))
        store.publish(tmp / "index.json", body)
        pin = sha(body)
        _check(tmp, order, pin)
    return pin


def main():
    p = exp.Parser(allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("--order", choices=vd.PASSES, required=True)
    p.add_argument("--verify")
    args = p.parse_args()
    os.umask(0o077)
    if args.verify is None:
        pin = create(args.root, args.order)
    else:
        pin = args.verify
        _check(_path(args.root, args.order), args.order, pin)
    print(pin)


if __name__ == "__main__":
    main()
