"""FT63. Exercise isolated, scripted, synthetic FJ2 deliveries, or audit a sealed run."""

from collections import Counter
import os
from pathlib import Path
import re
import subprocess
import tempfile

import delivery_echo as inputs
import delivery_echo_receipts as receipts
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
from journey_inputs import git
import profile_stage as stage
import transfer_router as runner

INVENTORY = "788942b1d323a51682b714ae53a3ff8ad605641ce12bf3d3ca86ff4b925db635"
CASES = "2e0e02a2a1408209371418b5218aff7b9f6fb4e80e63237a35a022759605e3c4"
TEST = "echo63::synthetic_echo"
MODELS = ("silent", "turn_on", "turn_off")
ORDERS = ("forward", "reverse")
SCHEMA = "ft63-echo-v1"
INDEX = "index.json"
TABLE = "tables.json"
BATCH = 512
LINE = 128 * 1024
_PATH = re.compile(
    r"target/release/(?:deps|build/nexa-brain/[0-9a-f]{16}/out)/voice_lab-[0-9a-f]{16}"
)


def _target(binary, pin):
    wt = exp.ROOT
    require(
        type(pin) is str
        and re.fullmatch("[0-9a-f]{64}", pin)
        and isinstance(binary, Path)
        and binary.is_absolute()
        and wt.resolve(strict=True) == wt
        and binary.is_relative_to(wt)
        and _PATH.fullmatch(binary.relative_to(wt).as_posix()),
        "ft63_release",
    )
    stamp = runner._stamp(binary)
    head = git(wt, "rev-parse", "HEAD")
    require(
        re.fullmatch("[0-9a-f]{40}", head)
        and Path(git(wt, "rev-parse", "--show-toplevel")) == wt
        and not git(wt, "status", "--porcelain", "--untracked-files=all")
        and exp.digest(binary) == pin
        and runner._stamp(binary) == stamp,
        "ft63_target",
    )
    return dict(git=head, binary=pin, test=TEST), stamp


def _load(root):
    data = inputs.load(root)
    cases, ledger, baseline, items = data
    require(
        len(cases) == 1204
        and list(cases) == list(ledger) == list(baseline) == list(items)
        and sha(encode(cases)) == CASES
        and sha(encode(baseline)) == inputs.offline.BASELINE
        and sha(encode(ledger)) == inputs.replay.LEDGER
        and sha(encode(list(items.items()))) == INVENTORY,
        "ft63_inventory",
    )
    return data


def selected(cases, items, pilot):
    """The pilot is picked independently of ASR strings, labels and effects."""
    require(type(pilot) is bool and list(cases) == list(items), "ft63_selection")
    taken = Counter()
    keys = []
    for k, item in items.items():
        if item is None:
            continue
        trace = item["trace"]
        require(not trace["unrepresentable"], "ft63_incomplete")
        c = cases[k]
        if pilot:
            if c["split"] != "tune":
                continue
            group = (
                c["cohort"],
                item["kind"],
                item["leading_speech_cut"],
                trace["live_reread"],
            )
            taken[group] += 1
            if taken[group] > 2:
                continue
        keys.append(k)
    require(0 < len(keys) <= BATCH, "ft63_size")
    return keys


def payload(case, baseline, item, model):
    """Commit every input byte except LF. The script is never inferred from a label."""
    condition = baseline["condition"]
    require(
        condition["model"] == "silent"
        and model in MODELS
        and condition["id"] == case["id"]
        and not item["trace"]["unrepresentable"],
        "ft63_case",
    )
    source = {k: v for k, v in item.items() if k != "trace"}
    p = dict(schema=SCHEMA, initial=condition["initial"], model=model, **source)
    p["key"] = sha(encode([case["id"], p]))
    receipts._payload(case, p)
    return p


def _batch(payloads):
    require(
        0 < len(payloads) <= BATCH
        and len({p["key"] for p in payloads}) == len(payloads),
        "ft63_batch",
    )
    rows = [encode(p) for p in payloads]
    require(all(1 < len(r) <= LINE + 1 for r in rows), "ft63_line")
    body = b"".join(rows)
    require(len(body) <= stage.LIMIT, "ft63_input_size")
    return body


def execute(root, binary, stamp, body):
    """Run the ignored case in a clean environment with no production services."""
    stage.private(root, folder=True)
    with tempfile.TemporaryDirectory(prefix=".ft63-", dir=root) as tmp:
        node = Path(tmp)
        stage.private(node, folder=True)
        start = node / "in"
        finish = node / "out"
        stage.publish(start, body)
        require(
            stage.locked(start) == body and runner._stamp(binary) == stamp,
            "ft63_launch",
        )
        proc = subprocess.run(
            [str(binary), "--exact", TEST, "--ignored", "--quiet", "--test-threads=1"],
            stdin=subprocess.DEVNULL,
            cwd=exp.ROOT,
            capture_output=True,
            env={
                "PATH": "/usr/bin:/bin",
                "LC_ALL": "C",
                "CUDA_VISIBLE_DEVICES": "",
                "NEXA_LAB_ECHO63": str(start),
                "NEXA_LAB_ECHO63_OUT": str(finish),
            },
            check=False,
            timeout=900,
            start_new_session=True,
            umask=0o077,
        )
        require(
            proc.returncode == 0
            and proc.stderr == b""
            and sum(
                bool(runner._SUMMARY.fullmatch(x)) for x in proc.stdout.splitlines()
            )
            == 1
            and runner._stamp(binary) == stamp
            and stage.locked(start) == body
            and {p.name for p in node.iterdir()} == {"in", "out"},
            "ft63_runner",
        )
        return stage.locked(finish)


def evaluate(raw, cases, payloads):
    require(
        type(raw) is bytes
        and 0 < len(raw) <= stage.LIMIT
        and raw.endswith(b"\n")
        and b"\r" not in raw,
        "ft63_frame",
    )
    lines = raw[:-1].split(b"\n")
    require(0 < len(lines) == len(payloads) <= BATCH, "ft63_count")
    scored = {}
    for (key, payload), line in zip(payloads.items(), lines, strict=True):
        require(0 < len(line) <= LINE and cases[key]["id"] == key, "ft63_input")
        row = stage.record(line, "ft63_record")
        require(
            type(row) is dict
            and row.get("key") == payload["key"]
            and row.get("input_sha256") == sha(encode(payload)[:-1]),
            "ft63_row",
        )
        scored[key] = receipts.verify(cases[key], payload, row)
    return scored


def _summary(passes):
    by_order = passes["silent"]
    orders = {}
    for name, results in by_order.items():
        cell = Counter()
        for bits in results.values():
            cell.update({k: int(v) for k, v in bits.items()})
        orders[name] = dict(cell)
    a, b = by_order.values()
    require(list(a) == list(b), "ft63_pilot_keys")
    return dict(pilot=orders, discordant=sum(encode(a[k]) != encode(b[k]) for k in a))


def series(pilot):
    return [
        (model, order, model + "-" + order + ".jsonl")
        for model in (MODELS[:1] if pilot else MODELS)
        for order in ORDERS
    ]


def _saved(folder, pilot, seal, reference=None):
    names = {name for _, _, name in series(pilot)} | {TABLE, INDEX}
    first = stage.private(folder, folder=True)
    require(
        type(seal) is str
        and re.fullmatch("[0-9a-f]{64}", seal)
        and {p.name for p in folder.iterdir()} == names,
        "ft63_files",
    )
    entries = {name: folder / name for name in names}
    stamps = exp.stamps(entries)
    raw = stage.locked(folder / INDEX, seal)
    idx = stage.record(raw, "ft63_index")
    require(
        type(idx) is dict
        and idx.get("pilot") is pilot
        and encode(idx) == raw
        and type(idx.get("outputs")) is dict
        and idx["outputs"].keys() == names - {INDEX},
        "ft63_manifest",
    )
    files = {INDEX: raw}
    for name, pin in idx["outputs"].items():
        require(type(pin) is str and re.fullmatch("[0-9a-f]{64}", pin), "ft63_pin")
        files[name] = stage.locked(folder / name, pin)
    require(
        (reference is None or reference == files)
        and stamps == exp.stamps(entries)
        and os.path.samestat(first, stage.private(folder, folder=True))
        and {p.name for p in folder.iterdir()} == names,
        "ft63_modified",
    )
    return files


def _files(root, binary, pin, pilot, cached):
    source, stamp = _target(binary, pin)
    cases, ledger, baseline, items = _load(root)
    keys = selected(cases, items, pilot)
    require(pilot or len(keys) == 312, "ft63_total")
    outputs, passes, batches = {}, {}, {}
    for model, order, name in series(pilot):
        sequence = keys if order == "forward" else keys[::-1]
        rows = {k: payload(cases[k], baseline[k], items[k], model) for k in sequence}
        body = _batch(list(rows.values()))
        batches[name] = sha(body)
        raw = execute(root, binary, stamp, body) if cached is None else cached[name]
        results = evaluate(raw, cases, rows)
        passes.setdefault(model, {})[order] = {k: results[k] for k in keys}
        outputs[name] = raw
    if pilot:
        summary = _summary(passes)
    else:
        import delivery_echo_tables

        summary = delivery_echo_tables.report(cases, ledger, baseline, items, passes)
    outputs[TABLE] = encode(summary)
    after = _load(root)
    require(
        _target(binary, pin) == (source, stamp)
        and selected(after[0], after[3], pilot) == keys
        and all(0 < len(raw) <= stage.LIMIT for raw in outputs.values()),
        "ft63_drift",
    )
    outputs[INDEX] = encode(
        dict(
            schema="ft63-run-v1",
            pilot=pilot,
            source=source,
            cases=CASES,
            deliveries=INVENTORY,
            n=len(keys),
            order=sha(encode(keys)),
            inputs=batches,
            outputs={name: sha(body) for name, body in outputs.items()},
        )
    )
    return outputs


def run(root, binary, pin, *, pilot=False, verify=None):
    require(type(pilot) is bool, "ft63_mode")
    stage.private(root, folder=True)
    folder = root / ("ft63-pilot1" if pilot else "ft63-echo1")
    if verify is None:
        require(not os.path.lexists(folder), "ft63_new")
        stored = None
    else:
        stored = _saved(folder, pilot, verify)
    files = _files(root, binary, pin, pilot, stored)
    seal = sha(files[INDEX])
    if verify is None:
        stage.store_new(root, folder, files)
    else:
        require(verify == seal and stored == files, "ft63_recheck")
    _saved(folder, pilot, seal, files)
    return seal


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pin")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        print(run(**vars(args)))
        return 0
    except (Exception, KeyboardInterrupt):
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
