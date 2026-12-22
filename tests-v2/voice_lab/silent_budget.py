"""CP289. Compare three shortened encoder windows against sealed RW286 controls."""

import os
from pathlib import Path
import sys

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import silent_cost as cost
import silent_reader as worker

ref = worker.reference
cap = ref.cap
cpu = cap.cpu
sealed = cap.bank.replay.ft97._sealed
PLAN = "e20b98226587109b4c1912c411e6fa0a112f628acf60f7e23dbb15134b87e520"
CONTROL = "847c53d138dfd461e873849c7546d64acf05cadf"
CONTROL_MODULE = "8a69a38b6145b8c00d2228f2da20496b36ed9381ba2a4a3898ef6efe855e49f1"
SCHEDULE = (
    (500, "forward"),
    (800, "forward"),
    (1500, "forward"),
    (1500, "reverse"),
    (800, "reverse"),
    (500, "reverse"),
)
FLAGS = dict(
    synthetic_only=True,
    independent_validation=False,
    physical_actions_measured=False,
    functional_success_measured=False,
    production_authorized_by_report=False,
    room_scored=False,
    eos_observed=False,
    changed_native_starts_only=True,
    native_closure_observed=False,
    length_matched_only=True,
    queue_cost_measured=False,
)


def _source(root, binary):
    modules = (
        worker,
        worker.encoder,
        worker.encoder.shared,
        cost,
        sys.modules[__name__],
    )
    files = {Path(m.__file__).name: Path(m.__file__) for m in modules}
    here = cap.bank.replay.LAB
    files["SILENT_PADDING.md"] = here / "SILENT_PADDING.md"
    require(
        len(files) == 6
        and all(f == f.resolve(strict=True) == here / k for k, f in files.items())
        and cost.cap is cap
        and worker.encoder.cpu is cpu.cpu
        and worker.cpu is cpu
        and (3000, *worker.encoder.WIDTHS) == cost.WIDTHS == (3000, 500, 800, 1500)
        and cap.ORDERS == cost.ORDERS == ("forward", "reverse")
        and cap.COMPUTE == "int8_float32"
        and ref.THREADS == 4
        and FLAGS.keys() == cap.FLAGS.keys()
        and all(cap.FLAGS[k] is v for k, v in FLAGS.items()),
        "cp289_scope",
    )
    frozen = exp.stamps(files)
    state, source = ref._source(root, binary)
    digests = {k: exp.digest(f) for k, f in files.items()}
    require(
        source["modules"]["decoder_budget.py"] == CONTROL_MODULE
        and source["runner"] == source["replay"]["driver"]
        and digests["SILENT_PADDING.md"] == PLAN
        and frozen == exp.stamps(files),
        "cp289_plan",
    )
    return (frozen, state), source, digests


def _baseline(root, arm, order, pin, source, pcm, grid):
    # Rebuild the exact reference record. Only the runner's revision changes.
    folder = root / f"rw286-{arm}-4-{order}"
    record = sealed(folder, cap.edge.reader.bank._pin(pin))
    payload = cpu._field(record[1], "payload")
    old = dict(source, runner=CONTROL, replay=dict(source["replay"], driver=CONTROL))
    header = dict(
        schema=ref.SCHEMA,
        **FLAGS,
        source=old,
        model_sha256=source["binaries"][arm],
        inventory=grid,
        grid_sha256=cap.edge.GRID,
        arm=arm,
        threads=4,
        order=order,
    )
    base = cpu.ct.store.record(cap._receipt(header, pcm, payload), "cp289_control")
    raw = encode(
        dict(**base, cold_ns=payload["load_ns"] + base["first"]["wall_ns"]["total"])
    )
    require(raw == record[1], "cp289_control")
    return payload, record[0]


def _references(root, arm, pins, source, pcm, grid):
    payloads = {}
    marks = []
    for order, pin in zip(cap.ORDERS, pins, strict=True):
        payload, mark = _baseline(root, arm, order, pin, source, pcm, grid)
        payloads[3000, order] = payload
        marks.append(mark)
    return payloads, marks


def _inventory(groups, pcm, grid):
    data = cap._eligible(groups, pcm, grid)
    require(len(data) == 22 and sha(encode(grid)) == cap.edge.GRID, "cp289_inventory")
    return data


def _code(width, order):
    return f"{width}-{order}"


def run(root, binary, arm, forward, reverse, verify=None):
    require(
        isinstance(root, Path)
        and root.is_absolute()
        and type(arm) is str
        and arm in ref.ARMS
        and forward != reverse,
        "cp289_args",
    )
    pins = tuple(cap.edge.reader.bank._pin(p) for p in (forward, reverse))
    folder = root / f"cp289-{arm}"
    if verify is None:
        require(not os.path.lexists(folder), "cp289_exists")
    else:
        prior = sealed(folder, cap.edge.reader.bank._pin(verify))
        saved = cpu._field(prior[1], "columns")
        require(
            type(saved) is dict and saved.keys() == {_code(*a) for a in SCHEDULE},
            "cp289_columns",
        )
    initial = _source(root, binary)
    _, source, modules = initial
    inventory = cap.bank.inventory(root)
    pcm = _inventory(*inventory)
    grid = inventory[2]
    payloads, marks = _references(root, arm, pins, source, pcm, grid)
    columns = {}
    for width, order in SCHEDULE:
        key = _code(width, order)
        if verify is None:
            payload = worker.acquire(root, pcm, arm, width, order)
        else:
            payload = saved[key]
        cpu._validate(payload, pcm, order)
        payloads[width, order] = columns[key] = payload
    fingerprint = sha(encode(columns))
    report = cost.report(pcm, payloads)
    require(
        report["synthetic_only"] is True
        and report["production_authorized_by_report"] is False
        and sha(encode(columns)) == fingerprint
        and list(_inventory(*inventory)) == list(pcm)
        and _references(root, arm, pins, source, pcm, grid)[1] == marks
        and _source(root, binary) == initial,
        "cp289_changed",
    )
    raw = encode(
        dict(
            schema="nexa-synthetic-cp289-v1",
            **FLAGS,
            source=source,
            modules=modules,
            protocol=PLAN,
            model_sha256=source["binaries"][arm],
            arm=arm,
            threads=4,
            schedule=SCHEDULE,
            controls=dict(zip(cap.ORDERS, pins, strict=True)),
            grid_sha256=cap.edge.GRID,
            inventory=grid,
            columns=columns,
            report=report,
        )
    )
    pin = sha(raw)
    if verify is None:
        cpu.ct.store.store_new(root, folder, {cap.bank.replay.SUMMARY: raw})
        require(sealed(folder, pin)[1] == raw, "cp289_written")
    else:
        require(
            pin == verify and prior[1] == raw and sealed(folder, pin) == prior,
            "cp289_replay",
        )
    return pin


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("arm", choices=ref.ARMS)
    p.add_argument("forward")
    p.add_argument("reverse")
    p.add_argument("--verify")
    args = p.parse_args(argv)
    try:
        result = run(**vars(args))
    except Exception as exc:
        codes = {
            "cp289_" + x
            for x in "control scope plan columns changed written args exists replay inventory read".split()
        }
        key = exc.args[0] if type(exc) is Invalid and len(exc.args) == 1 else None
        print(
            key if type(key) is str and key in codes else "cp289_invalid",
            file=sys.stderr,
        )
        return 2
    print(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
