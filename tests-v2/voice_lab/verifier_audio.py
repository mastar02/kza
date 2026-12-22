"""WT453: two independent CPU jobs on the exact synthetic WT307 cuts.

The caller supplies the SHA-256 from a verified verifier_source inventory.
The original WAV is reopened locally. Only the identified interval is sent
to each recognizer. Unreplayable deliveries cannot be submitted to Brain.
"""

from functools import wraps
from pathlib import Path
import subprocess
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
_PRIOR_DRIVER = "7375a4b55c5be698d68306faa50a18e13ace2de6f2dee224bc5164cc3f94e061"
_PRIOR_READER = "78241b37530b345aa3628dd0e6ebfe28fa000eb5e478308806dbb15410bfef07"
FLAGS = dict(
    synthetic_only=True,
    production_authorized_by_report=False,
    physical_actions_measured=False,
    queue_cost_measured=False,
    independent_validation=False,
)


def _closed(fn):
    # Do not retain a nested decoder error (which may own the entire input).
    @wraps(fn)
    def checked(*args, **kwargs):
        try:
            with journey_run._evidence():
                return fn(*args, **kwargs)
        except exp.Invalid as error:
            if error.__context__ is None and error.__cause__ is None:
                raise
        except subprocess.SubprocessError:
            pass
        del args, kwargs
        raise exp.Invalid("wt453_invalid") from None

    return checked


def _protocol(pin):
    require(inputs.provenance.digest(pin), "wt453_pin")
    plan = Path(__file__).with_name("VERIFIER_REPLAY.md")
    require(plan == plan.resolve() and exp.digest(plan) == source.PLAN, "wt453_plan")


def _read(folder, name, pin):
    require(inputs.provenance.digest(pin), "wt453_pin")
    stage.private(folder, folder=True)
    require({p.name for p in folder.iterdir()} == {name}, "wt453_files")
    return stage.locked(folder / name, pin)


def _reading(key, row):
    # _positions rebuilds the order and counts but passes each reading
    # through. Keep the sealed FT63 item and WT307 bits opaque here.
    require(
        row.keys() == {"bits", "condition", "clip"} and row["condition"]["id"] == key,
        "wt453_reading",
    )
    clip = row["clip"]
    if clip is not None:
        entry = clip["entry"]
        require(
            clip.keys() == {"entry", "item", "shadow_ms"}
            and type(clip["shadow_ms"]) is int
            and 0 <= clip["shadow_ms"] < 2**32
            and entry.keys()
            == {"key", "kind", "begin", "end", "complete", "leading_cut", "ambiguous"}
            and inputs.provenance.digest(entry["key"])
            and type(entry["leading_cut"]) is type(entry["ambiguous"]) is bool,
            "wt453_clip",
        )
    return row


@_closed
def _slots(cases, doc):
    keys = [k for k, c in cases.items() if c["cohort"] in source.COHORTS]
    require(
        type(doc) is dict
        and doc.keys()
        == {
            "schema",
            "source",
            "plan",
            "reports",
            "matrix",
            "driver",
            "positions",
            "counts",
            *source.wt.score._SCOPES,
        }
        and type(doc["driver"]) is dict
        and doc["driver"].keys() == {"verifier_source.py", "verifier_clip.py"}
        and all(inputs.provenance.digest(v) for v in doc["driver"].values())
        and type(doc["positions"]) is list
        and doc["schema"] == source.SCHEMA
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
                columns[cases[k]["cohort"], engine, order][k] = _reading(
                    k, pos["readings"][engine][order]
                )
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


@_closed
def inventory(root, pin):
    stage.private(root, folder=True)
    _protocol(pin)
    raw = _read(root / source.OUT, source.FILE, pin)
    doc = stage.record(raw, "wt453_input")
    require(encode(doc) == raw, "wt453_normal")
    all_cases = inputs.bank(root)
    slots = _slots(all_cases, doc)
    cases = {k: all_cases[k] for k in slots}
    return cases, slots, _pcm(root, cases, slots), doc["counts"]


def _rows(pcm):
    # Reproduce the CPU reader's signal contract without opening a runtime in
    # the FT63 process. The key and size alone do not authenticate the array.
    require(type(pcm) is dict and 1 <= len(pcm) <= 222, "wt453_pcm")
    rows = []
    for key, x in pcm.items():
        require(
            inputs.provenance.digest(key)
            and reader.readers._signal(x).hex() == key
            and x.dtype.metadata is None
            and x.size <= reader.vd.CAPTURE_LIMIT
            and x.size % 1280 == 0
            and x.max() < 1,
            "wt453_pcm",
        )
        s16 = (x * np.float32(32768)).astype("<i2")
        back = s16.astype("<f4") / np.float32(32768)
        require(back.tobytes() == x.tobytes(), "wt453_s16")
        rows.append([key, x.size])
    return sha(encode(rows))


@_closed
def _document(name, source_pin, payload, pcm):
    # Also usable in the separate FT63 process. Its caller has verified both
    # complete envelopes in the appropriate Sherpa runtimes before combining.
    require(inputs.provenance.digest(source_pin), "wt453_pin")
    rows = _rows(pcm)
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


def _reopen(raw, expected):
    # Only called on bytes already authenticated by _read with an external
    # receipt. Rebuild the old envelope by changing exactly one local digest.
    if raw != expected:
        current = stage.record(expected, "wt453_document")
        require(
            current["reader"] == _PRIOR_READER
            and raw == encode(dict(current, driver=_PRIOR_DRIVER)),
            "wt453_link",
        )
    return raw


@_closed
def load(root, pin, name, pcm, receipt):
    require(type(name) is str and name in NAMES, "wt453_name")
    stage.private(root, folder=True)
    _protocol(pin)
    raw = _read(root / ("wt453-" + name), FILE, receipt)
    doc = stage.record(raw, "wt453_document")
    expect, orders, metrics = _document(name, pin, doc["payload"], pcm)
    _reopen(raw, expect)
    return orders, metrics


@_closed
def run(root, pin, name, verify=None):
    require(type(name) is str and name in NAMES, "wt453_name")
    stage.private(root, folder=True)
    _protocol(pin)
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
    if prior is not None:
        raw = _reopen(prior, raw)
    _, _, check, _ = inventory(root, pin)
    require(
        encode([orders, metrics]) == encode([again, stats])
        and driver == exp.source()
        and exp.digest(exp.LAB / "VERIFIER_REPLAY.md") == source.PLAN,
        "wt453_drift",
    )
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


@_closed
def main(argv=None):
    p = exp.Parser()
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("name", choices=NAMES)
    p.add_argument("--verify", action="append")
    a = p.parse_args(argv)
    [seal] = a.verify or [None]
    print(run(a.root, a.pin, a.name, seal))


if __name__ == "__main__":
    try:
        main()
    except (exp.Invalid, OSError, RuntimeError, ValueError):
        sys.exit("WT453 CPU verification failed")
