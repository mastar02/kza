"""BA15-T. Bind one neutral Turbo pair to every distinct published interval.

Callers supply two pinned capture inventories and a separate process per
direction. All output paths refer exclusively to this synthetic experiment.
"""

from pathlib import Path
import os
import re

import addressed_consistency as receipts
import addressed_inputs as inputs
import bridge_admission_inputs as binding
import endpoint_reads as ep
import experiment as exp
import profile_stage as stage
import rebind_reads as binder
import speaker_reads as engine
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha
from live_admission import ARMS
from live_inputs import PASSES

PLAN = "fed0e15e72306fa7ace7af2143666e1d562925af5f4c3289c871d1d3b6aed832"
REPORT = "index.json"
FILES = {a: a + ".jsonl" for a in ARMS}
INVENTORY = {REPORT, *FILES.values()}


def _source():
    doc = exp.LAB / "ADDRESSED_READS.md"
    require(
        doc.is_file() and not doc.is_symlink() and exp.digest(doc) == PLAN, "ba15_plan"
    )
    return dict(**stage.tape.source(), reads_plan=PLAN, bank_plan=inputs.bank.PROTOCOL)


def _intervals(cases, runs):
    # TR1 columns carry a wave digest and a length but no offset. Commit
    # all absolute positions (even empty slots) beside the column seals.
    return {
        a: sha(
            encode(
                [
                    [
                        k,
                        case["sha256"],
                        [[c["start"], c["end"]] for c in runs[a][k]["clips"]],
                    ]
                    for k, case in cases.items()
                ]
            )
        )
        for a in ARMS
    }


def origin(root, native, replay):
    stage.private(root, folder=True)
    source = _source()
    stamps = ep.br.si.weights(root)
    cases, runs, capture = inputs.load(root, native, replay)
    require(
        len(cases) == inputs.CASES
        and tuple(runs) == ARMS
        and all(list(run) == list(cases) for run in runs.values()),
        "ba15_input_order",
    )
    identity = ep.context(
        "ba15",
        dict(
            capture_sha256=sha(encode(capture)),
            intervals=_intervals(cases, runs),
            seals=capture["seals"],
            checkout=source,
            independent_validation=False,
            physical_actions_measured=False,
        ),
    )
    identity["schema"] = "nexa-synthetic-addressed-reads-v1"
    require(
        source["git"] == identity["source"]["git"]
        and identity["production_authorized_by_report"] is False
        and identity["synthetic_only"] is True,
        "ba15_origin",
    )
    return (cases, runs, capture), identity, stamps


def _schedule(cases, runs, direction):
    require(direction in PASSES, "ba15_direction")
    keys = list(cases)
    arms = list(ARMS)
    if direction == "reverse":
        keys.reverse()
        arms.reverse()
    return (
        {k: cases[k] for k in keys},
        {a: [runs[a][k] for k in keys] for a in arms},
    )


def _infer(root, cases, runs, direction):
    ordered, sequence = _schedule(cases, runs, direction)
    cols, timing = engine._decode(root, root / inputs.BANK, ordered, sequence)
    require(tuple(cols) == tuple(sequence), "ba15_inference_order")
    for a, raw in cols.items():
        rows = receipts.proof.records(raw, canonical=True)
        expected = [x["id"] for x in sequence[a] for _ in x["clips"]]
        require([r["id"] for r in rows] == expected, "ba15_inference_rows")
    if direction == "reverse":
        # Record every column in the same file order for the TR1 consumer.
        cols = {a: b"".join(reversed(cols[a].splitlines(keepends=True))) for a in ARMS}
    return cols, timing


def _proof(identity, direction, cols, timing):
    return encode(
        dict(
            **identity,
            direction=direction,
            **timing,
            files={a: sha(cols[a]) for a in ARMS},
        )
    )


def _check(root, data, identity, direction, cols, body):
    cases, runs, _ = data
    require(_intervals(cases, runs) == identity["intervals"], "ba15_intervals")
    require(
        direction in PASSES
        and tuple(cols) == ARMS
        and type(body) is bytes
        and len(body) <= 2**20,
        "ba15_schedule",
    )
    rows = {}
    for a, raw in cols.items():
        events = runs[a]
        require(type(raw) is bytes and len(raw) <= stage.LIMIT, "ba15_column_limit")
        rows[a] = receipts._column(raw)
        slots = [(k, e, c) for k, e in events.items() for c in e["clips"]]
        require(len(rows[a]) == len(slots), "ba15_read_count")
        for row, (key, event, clip) in zip(rows[a], slots, strict=True):
            require(row["id"] == key == event["id"], "ba15_wave")
            binding._read(row, event, clip)
    # Reconstruct the full set of per-wave intervals from sealed WAVs and
    # independent capture evidence, including rows without any publication.
    ordered, sequence = _schedule(cases, runs, "forward")
    _, totals = ep.compare(ordered, sequence, root / inputs.BANK, inputs=cols)
    record = stage.record(body, "ba15_read_report")
    meters = record["samples"]
    require(
        type(record["load"]) is dict
        and record["load"].keys() == {"before", "load_ms", "ready"}
        and binder.timing(record["load"]["load_ms"])
        and type(meters) is list
        and all(type(m) is list and len(m) == 3 and type(m[0]) is int for m in meters)
        and encode(record) == body,
        "ba15_telemetry",
    )
    ep.validate(
        body,
        dict(**identity, direction=direction),
        totals,
        {a: sha(cols[a]) for a in ARMS},
    )
    return rows, record


def _folder(path):
    stat = stage.private(path, folder=True)
    return stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_mtime_ns


def _read(folder, pin):
    require(
        type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin),
        "ba15_read_pin",
    )
    before = _folder(folder)
    require({p.name for p in folder.iterdir()} == INVENTORY, "ba15_read_inventory")
    body = stage.locked(folder / REPORT, pin)
    files = stage.record(body, "ba15_read_report")["files"]
    require(
        files.keys() == set(ARMS)
        and all(
            type(v) is str and re.fullmatch("[0-9a-f]{64}", v) for v in files.values()
        ),
        "ba15_read_hashes",
    )
    cols = {a: stage.locked(folder / FILES[a], files[a]) for a in ARMS}
    require(
        _folder(folder) == before
        and {p.name for p in folder.iterdir()} == INVENTORY
        and stage.locked(folder / REPORT, pin) == body,
        "ba15_read_changed",
    )
    return cols, body


def _target(root, direction):
    require(direction in PASSES, "ba15_direction")
    return root / ("ba15-reads-" + direction)


def _unchanged(root, native, replay, identity, stamps):
    _, again, after = origin(root, native, replay)
    require(stamps == after and binder.same(identity, again), "ba15_drift")


def run(
    root: Path, native, replay, direction, *, preflight=False, verify=None, header=None
):
    """Preflight produces only a digest. Verify never creates files or loads ASR."""
    require(
        type(preflight) is bool and not (preflight and verify is not None), "ba15_mode"
    )
    dest = _target(root, direction)
    stage.private(root, folder=True)
    if verify is None:
        require(not os.path.lexists(dest), "ba15_existing")
    data, identity, stamps = origin(root, native, replay)
    if header is not None:
        require(not preflight and sha(encode(identity)) == header, "ba15_header")
    if preflight:
        _unchanged(root, native, replay, identity, stamps)
        return sha(encode(identity))
    if verify is not None:
        cols, body = _read(dest, verify)
    else:
        cols, timing = _infer(root, *data[:2], direction)
        body = _proof(identity, direction, cols, timing)
    _check(root, data, identity, direction, cols, body)
    _unchanged(root, native, replay, identity, stamps)
    pin = sha(body)
    if verify is None:
        with stage.pending(root, dest) as folder:
            for arm, col in cols.items():
                publish(folder / FILES[arm], col)
            publish(folder / REPORT, body)
            require(_read(folder, pin) == (cols, body), "ba15_staging")
    require(_read(dest, pin) == (cols, body), "ba15_reopen")
    return pin


def _semantic(row):
    # The shadow clock belongs to capture. Only exclude decoding telemetry.
    return encode(binding._content(row) | dict(shadow_ms=row["shadow_ms"]))


def paired(root: Path, native, replay, pins):
    """Reconstruct both passes in the pinned acquisition checkout, entirely offline."""
    require(
        type(pins) is dict
        and pins.keys() == set(PASSES)
        and len(set(pins.values())) == 2,
        "ba15_passes",
    )
    data, identity, stamps = origin(root, native, replay)
    cases, runs, capture = data
    tables, reports = {}, {}
    for direction in PASSES:
        cols, body = _read(_target(root, direction), pins[direction])
        rows, record = _check(root, data, identity, direction, cols, body)
        tables[direction] = rows
        reports[direction] = {
            key: record[key]
            for key in ("unique_pairs", "deliveries", "load", "samples", "files")
        }
    _unchanged(root, native, replay, identity, stamps)
    differences = {}
    for arm in ARMS:
        x, y = (tables[d][arm] for d in PASSES)
        differences[arm] = sum(
            _semantic(a) != _semantic(b) for a, b in zip(x, y, strict=True)
        )
    prior = set(capture["comparison"]["vetoes"])
    if any(v["different_waves"] for v in capture["native_observe"].values()):
        prior.add("native_observe")
    if any(differences.values()):
        prior.add("asr_repeat")
    metadata = dict(
        identity=identity, passes=pins, usage=reports, divergent=differences
    )
    return (cases, runs, tables["forward"]), capture, metadata, sorted(prior)
