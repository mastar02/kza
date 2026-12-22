"""WK314. Compare all P12 closures with ordinary WT102 CPU reads.

Launch with WT102 ahead of this checkout. Authenticate the inventory
and exact-overlap audit before collecting any text. A report can be
reproduced from the six immutable columns without opening a model.
"""

import os
from pathlib import Path
import subprocess
import sys

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import lost_inventory as inventory
import profile_stage as storage

ARMS = ("base", "wla1", "wla2")
GRID = tuple(
    (order, arm)
    for order, arms in zip(inventory.PARTS, (ARMS, ARMS[::-1]), strict=True)
    for arm in arms
)
READER = "d11eea34dd5334bccfee16bcf56c516b2b338f49"
FAMILY = "nexa-lost-p12-v1"


def _source(root, binary):
    import decoder_budget as budget
    import ct2_catalog
    import ct2_reads
    import lost_grid
    import lost_overlap
    import lost_words
    import read_capacity

    require(
        inventory.revision(exp.ROOT) == READER
        and inventory.HERE == Path(__file__).parent
        and budget.ARMS == ARMS
        and budget.cap is read_capacity
        and read_capacity.cpu.ct.reads is ct2_reads
        and read_capacity.COMPUTE == "int8_float32"
        and budget.THREADS == 4
        and all(
            Path(m.__file__).parent == inventory.HERE
            for m in (budget, read_capacity, lost_grid, lost_overlap, lost_words)
        )
        and all(
            Path(m.__file__).parent == exp.LAB
            for m in (ct2_catalog, ct2_reads, storage)
        ),
        "wk314_reader",
    )
    state, spec = budget._source(root, binary)
    require(
        spec["reader"] == READER
        and spec["engine"]["cpu_threads"] == 4
        and spec["engine"]["compute_type"] == "int8_float32",
        "wk314_budget",
    )
    return state, spec


def _load(root, binary, pin):
    doc, pcm, stamp = inventory.opened(root, pin)
    state, spec = _source(root, binary)
    header = dict(
        **inventory.SCOPE,
        schema=FAMILY,
        inventory=pin,
        plan=inventory.PLAN,
        source=spec,
        origin=doc["origin"],
        functional_success_measured=False,
        queue_cost_measured=False,
        unique_intervals=len(pcm),
    )
    return doc["entries"], pcm, header, (state, stamp, encode(header))


def _path(root, label):
    require(label in {"coverage", "report", *("-".join(k) for k in GRID)}, "wk314_path")
    return root / ("wk314-" + label + ".json")


def _save(path, raw, verify):
    pin = sha(raw)
    if verify is None:
        storage.publish(path, raw)
    else:
        require(pin == verify, "wk314_result")
    require(storage.locked(path, pin) == raw, "wk314_write")
    return pin


def _prior(path, verify):
    if verify is None:
        require(not os.path.lexists(path), "wk314_exists")
    else:
        inventory.digest(verify)
        storage.locked(path, verify)


def audit(root, binary, pin, verify=None):
    import lost_overlap

    path = _path(root, "coverage")
    _prior(path, verify)
    entries, pcm, header, before = _load(root, binary, pin)
    coverage = lost_overlap.report(root, entries, pcm)
    raw = encode(
        dict(**header, coverage=coverage, matching_only=True, receipts_checked=False)
    )
    require(before == _load(root, binary, pin)[-1], "wk314_inputs_changed")
    return _save(path, raw, verify)


def _coverage(root, header, proof):
    inventory.digest(proof)
    raw = storage.locked(_path(root, "coverage"), proof)
    data = storage.record(raw, "wk314_coverage")
    require(
        raw
        == encode(
            dict(
                **header,
                coverage=data["coverage"],
                matching_only=True,
                receipts_checked=False,
            )
        ),
        "wk314_bound",
    )
    # If every closure was already present, do not authorize re-acquisition.
    require(
        type(data["coverage"]["groups"]["all"]["uncovered"]) is int
        and data["coverage"]["groups"]["all"]["uncovered"] > 0,
        "wk314_covered",
    )
    return data["coverage"]


def _measure(root, pcm, key):
    import read_capacity

    order, arm = key
    return read_capacity._measure(root, pcm, arm, 4, order)


def _receipt(header, proof, pcm, key, payload):
    import read_capacity

    order, arm = key
    return read_capacity._receipt(
        dict(
            **header,
            overlap=proof,
            model_sha256=header["source"]["binaries"][arm],
            arm=arm,
            order=order,
            threads=4,
            compute="int8_float32",
        ),
        pcm,
        payload,
    )


def _read(root, header, proof, pcm, key, seal):
    inventory.digest(seal)
    raw = storage.locked(_path(root, "-".join(key)), seal)
    doc = storage.record(raw, "wk314_read")
    require(raw == _receipt(header, proof, pcm, key, doc["payload"]), "wk314_receipt")
    return doc


def column(root, binary, pin, proof, key, verify=None):
    require(type(key) is tuple and key in GRID, "wk314_column")
    path = _path(root, "-".join(key))
    _prior(path, verify)
    _, pcm, header, before = _load(root, binary, pin)
    coverage = _coverage(root, header, proof)
    if verify is None:
        raw = _receipt(header, proof, pcm, key, _measure(root, pcm, key))
    else:
        raw = encode(_read(root, header, proof, pcm, key, verify))
    require(
        before == _load(root, binary, pin)[-1]
        and coverage == _coverage(root, header, proof),
        "wk314_inputs_changed",
    )
    return _save(path, raw, verify)


def summary(root, binary, pin, proof, seals, verify=None):
    import lost_grid

    path = _path(root, "report")
    _prior(path, verify)
    require(
        type(seals) in (list, tuple)
        and len(seals) == len(GRID)
        and len(set(seals)) == len(GRID),
        "wk314_grid",
    )
    for seal in seals:
        inventory.digest(seal)
    entries, pcm, header, before = _load(root, binary, pin)
    coverage = _coverage(root, header, proof)
    clocks = {}
    columns = {order: {} for order in inventory.PARTS}
    for key, seal in zip(GRID, seals, strict=True):
        doc = _read(root, header, proof, pcm, key, seal)
        payload = doc["payload"]
        order, arm = key
        columns[order][arm] = {x["key"]: x["text"] for x in payload["rows"]}
        clocks["-".join(key)] = dict(
            sha256=seal,
            load_ns=payload["load_ns"],
            rss_kib=payload["rss_kib"],
            **{k: doc[k] for k in ("all", "first", "rest")},
        )
    results = lost_grid.report(entries, columns)
    require(
        results["synthetic_only"] is True
        and results["production_authorized_by_report"] is False,
        "wk314_scope",
    )
    raw = encode(
        dict(
            **header,
            coverage=coverage,
            overlap=proof,
            columns=clocks,
            results=results,
            historical_readers_repeated=False,
        )
    )
    require(
        before == _load(root, binary, pin)[-1]
        and coverage == _coverage(root, header, proof),
        "wk314_inputs_changed",
    )
    for key, seal in zip(GRID, seals, strict=True):
        storage.locked(_path(root, "-".join(key)), seal)
    return _save(path, raw, verify)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("inventory")
    p.add_argument("--overlap")
    p.add_argument("--verify")
    sub = p.add_mutually_exclusive_group(required=True)
    sub.add_argument("--coverage", action="store_true")
    sub.add_argument("--column", choices=["-".join(k) for k in GRID])
    sub.add_argument(
        "--report",
        nargs=len(GRID),
        metavar="SHA256",
        help="forward base, wla1, wla2 then reverse wla2, wla1, base",
    )
    a = p.parse_args(argv)
    common = (a.root, a.binary, a.inventory)
    try:
        if a.coverage:
            require(a.overlap is None, "wk314_redundant")
            result = audit(*common, a.verify)
        else:
            inventory.digest(a.overlap)
            if a.column:
                result = column(
                    *common, a.overlap, tuple(a.column.split("-")), a.verify
                )
            else:
                result = summary(*common, a.overlap, a.report, a.verify)
        print(result)
        return 0
    except (
        exp.Invalid,
        TypeError,
        ValueError,
        LookupError,
        ArithmeticError,
        RuntimeError,
        OSError,
        subprocess.SubprocessError,
    ):
        print("wk314_read_invalid", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
