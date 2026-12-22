"""WT453: two independent CPU jobs on the exact synthetic WT307 cuts.

The caller supplies the SHA-256 from a verified verifier_source inventory.
The original WAV is reopened locally. Only the identified interval is sent
to each recognizer. Unreplayable deliveries cannot be submitted to Brain.
"""

from pathlib import Path
import sys

import numpy as np

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_crops as crops
import journey_inputs as inputs
import journey_run
import profile_stage as stage
import verifier_pass as reader
import verifier_source as source

NAMES = ("cohere", "nano")
FILE = "pass.json"
FLAGS = dict(
    synthetic_only=True,
    production_authorized_by_report=False,
    physical_actions_measured=False,
    queue_cost_measured=False,
    independent_validation=False,
)


def _read(folder, name, pin):
    require(inputs.provenance.digest(pin), "wt453_pin")
    stage.private(folder, folder=True)
    require({p.name for p in folder.iterdir()} == {name}, "wt453_files")
    return stage.locked(folder / name, pin)


def _slots(cases, doc):
    keys = [k for k, c in cases.items() if c["cohort"] in source.COHORTS]
    require(
        doc["schema"] == source.SCHEMA
        and doc["source"] == source.ORIGINAL
        and doc["plan"] == source.PLAN
        and doc["reports"] == source.REPORTS
        and doc["matrix"] == inputs.MATRIX
        and all(doc[k] is value for k, value in source.wt.score._SCOPES.items())
        and len(keys) == 222
        and [r["id"] for r in doc["positions"]] == keys,
        "wt453_header",
    )
    columns = {
        (a, e, o): {}
        for a in source.COHORTS
        for e in source.ENGINES
        for o in source.ORDERS
    }
    for pos in doc["positions"]:
        k = pos["id"]
        for engine in source.ENGINES:
            for order in source.ORDERS:
                columns[cases[k]["cohort"], engine, order][k] = pos["readings"][engine][
                    order
                ]
    rows, counts = source._positions(cases, columns)
    require(
        encode(rows) == encode(doc["positions"])
        and encode(counts) == encode(doc["counts"])
        and counts["absent"] == 90
        and counts["primary"] + counts["secondary"] == 132
        and counts["secondary"] > 0,
        "wt453_slots",
    )
    return {r["id"]: r for r in rows if r["kind"] == "secondary"}


def _pcm(root, cases, positions):
    pcm = {}
    for key, pos in positions.items():
        e = pos["readings"]["base"]["forward"]["clip"]["entry"]
        c = cases[key]
        lo, hi = e["begin"], e["end"]
        require(
            c["id"] == pos["id"] == key
            and c["room"] == "escritorio"
            and type(e["kind"]) is int
            and e["kind"] == 5
            and e["complete"] is True
            and type(lo) is type(hi) is int
            and 0 <= lo <= c["onset"] < c["end"] <= hi <= c["samples"]
            and lo % 1280 == hi % 1280 == 0
            and hi - lo <= 112000,
            "wt453_limits",
        )
        tracks = crops._tracks(root, c, "solo")
        raw = tracks["escritorio"][0][lo:hi].tobytes()
        require(sha(raw) == e["key"] and len(raw) == (hi - lo) * 4, "wt453_audio")
        prior = pcm.setdefault(e["key"], np.frombuffer(raw, dtype="<f4"))
        require(prior.tobytes() == raw, "wt453_alias")
    return pcm


def inventory(root, pin):
    stage.private(root, folder=True)
    raw = _read(root / source.OUT, source.FILE, pin)
    doc = stage.record(raw, "wt453_input")
    require(encode(doc) == raw, "wt453_normal")
    all_cases = inputs.bank(root)
    slots = _slots(all_cases, doc)
    cases = {k: all_cases[k] for k in slots}
    return cases, slots, _pcm(root, cases, slots), doc["counts"]


def _document(name, source_pin, payload, pcm):
    # Also usable in the separate FT63 process. Its caller has verified both
    # complete envelopes in the appropriate Sherpa runtimes before combining.
    rows = sha(encode([[k, x.size] for k, x in pcm.items()]))
    context = payload["context"]
    header = dict(
        schema="nexa-synthetic-wt453-verifier-v1",
        name=name,
        context=context,
        rows_sha256=rows,
    )
    require(
        type(name) is str
        and name in NAMES
        and sha(encode(context)) == reader.CONTEXT[name],
        "wt453_reader",
    )
    orders, metrics = reader._observations(name, pcm, payload, header)
    data = dict(
        schema="nexa-synthetic-wt453-audio-v1",
        **FLAGS,
        source_sha256=source_pin,
        protocol=source.PLAN,
        reader=exp.digest(Path(reader.__file__)),
        driver=exp.digest(Path(__file__)),
        payload=payload,
        metrics=metrics,
    )
    return encode(data), orders, metrics


def load(root, pin, name, pcm, receipt):
    require(type(name) is str and name in NAMES, "wt453_name")
    raw = _read(root / ("wt453-" + name), FILE, receipt)
    doc = stage.record(raw, "wt453_document")
    expect, orders, metrics = _document(name, pin, doc["payload"], pcm)
    require(raw == expect, "wt453_link")
    return orders, metrics


def run(root, pin, name, verify=None):
    with journey_run._evidence():
        require(type(name) is str and name in NAMES, "wt453_name")
        stage.private(root, folder=True)
        driver = exp.source()
        out = root / ("wt453-" + name)
        if verify is None:
            require(not out.exists() and not out.is_symlink(), "wt453_exists")
            prior = None
        else:
            prior = _read(out, FILE, verify)
        _, _, pcm, _ = inventory(root, pin)
        payload = (
            reader.acquire(root, name, pcm)
            if prior is None
            else stage.record(prior, "wt453_document")["payload"]
        )
        orders, metrics = reader.verify(root, name, pcm, payload)
        raw, again, stats = _document(name, pin, payload, pcm)
        require(
            encode([orders, metrics]) == encode([again, stats])
            and driver == exp.source()
            and exp.digest(exp.LAB / "VERIFIER_REPLAY.md") == source.PLAN,
            "wt453_drift",
        )
        _, _, check, _ = inventory(root, pin)
        require(
            list(pcm) == list(check)
            and all(a.tobytes() == check[k].tobytes() for k, a in pcm.items()),
            "wt453_changed",
        )
        if prior is None:
            stage.store_new(root, out, {FILE: raw})
            verify = sha(raw)
        require(_read(out, FILE, verify) == raw, "wt453_verify")
        return verify


def main(argv=None):
    p = exp.Parser()
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("name", choices=NAMES)
    p.add_argument("--verify", action="append")
    a = p.parse_args(argv)
    with journey_run._evidence():
        [seal] = a.verify or [None]
        print(run(a.root, a.pin, a.name, seal))


if __name__ == "__main__":
    try:
        main()
    except (exp.Invalid, OSError, RuntimeError, ValueError):
        sys.exit("WT453 CPU verification failed")
