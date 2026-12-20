"""FT70. Run the synthetic household with two scripted ASR responses.

Every recording and call is synthetic. The full extractor and fresh end-of-
speech checks run in the native child. Neither arm measures a real recognizer.
A historical delivery never authorizes a new operation.
"""

import asyncio
import os
from pathlib import Path
import sys
import tempfile

import delivery_echo_run as echo
import delivery_script_inputs as inputs
import delivery_script_service as service
import delivery_script_table as table
import delivery_signal_runs as records
import delivery_tail_run as tails
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_identity as identity
import journey_inputs as acquisition
import journey_run as journey
import profile_stage as stage
from transfer_router import _stamp

INDEX = "index.json"
FILES = ("receipts.jsonl", "calls.json", "native.json")
TOTALS = ("totals.json", "panels.json")
SCHEMA = "ft70-scripted-journey-v1"
MODES = ("pilot", "main")
BATCH = 52
BOOKS = {
    "recorded": "88cf5e8675f5315ee264f00ae83b3ee1477e0a4078025448f7db849fb0ec84d7",
    "reference": "8ee28f2e9f72a38c01c4c74ff9c637aaa6a6f626ad4910e3671fa315fed129a8",
}


def _target(binary, pin):
    require(
        identity.digest(pin)
        and isinstance(binary, Path)
        and binary.is_absolute()
        and binary.is_relative_to(exp.ROOT)
        and exp.ROOT.resolve() == exp.ROOT
        and identity.RELEASE.fullmatch(binary.relative_to(exp.ROOT).as_posix()),
        "ft70_target",
    )
    stamp = _stamp(binary)
    source = journey.source()
    identity.source(source)
    require(exp.digest(binary) == pin and _stamp(binary) == stamp, "ft70_release")
    native = dict(
        git=source["git"],
        sha256=pin,
        path=binary.relative_to(exp.ROOT).as_posix(),
        test=acquisition.TEST,
    )
    identity.binary(native, acquisition.TEST)
    files = [
        Path(m.__file__).resolve()
        for m in (inputs, service, table, echo, records, tails, sys.modules[__name__])
    ]
    require(all(p.is_file() and p.parent == exp.LAB for p in files), "ft70_files")
    return stamp, dict(
        binary=native, source=source, code={p.name: exp.digest(p) for p in files}
    )


def _inputs(root):
    panel = inputs.load(root)
    cases, ledger, baseline, items, books = panel
    keys = echo.selected(cases, items, False)
    require(
        len(cases) == 1204
        and len(keys) == 312
        and list(cases) == list(ledger) == list(baseline) == list(items)
        and sha(encode(cases)) == echo.CASES
        and sha(encode(baseline)) == echo.inputs.offline.BASELINE
        and sha(encode(ledger)) == echo.inputs.replay.LEDGER
        and sha(encode(list(items.items()))) == echo.INVENTORY
        and tuple(books) == inputs.ARMS
        and all(list(book) == keys for book in books.values())
        and {k: sha(encode(v)) for k, v in books.items()} == BOOKS,
        "ft70_inputs",
    )
    return panel


def _schedule(panel, mode):
    cases, _, baseline, _, books = panel
    require(type(mode) is str and mode in MODES, "ft70_mode")
    keys = list(books[inputs.ARMS[0]])
    if mode == "pilot":
        keys = [keys[i] for i in tails.PILOT]
        require(all(cases[k]["split"] != "holdout" for k in keys), "ft70_pilot")
    require(
        len(set(keys)) == len(keys) == (16 if mode == "pilot" else 312), "ft70_keys"
    )
    blocks = []
    schedule = []
    for start in range(0, len(keys), BATCH):
        # Within each pair the second run takes the same complete cases in
        # reverse. Alternate the leading arm AB/BA across consecutive pairs.
        pair = start // BATCH
        group = keys[start : start + BATCH]
        for j, arm in enumerate(inputs.ARMS[:: 1 if pair % 2 == 0 else -1]):
            ids = group[::-1] if j else group
            body = tails._batch(baseline, ids)
            book = inputs.batch(books, arm, ids)
            blocks.append((arm, ids, body, book))
            schedule.append(
                dict(
                    arm=arm,
                    pair=pair,
                    n=len(ids),
                    conditions=sha(body),
                    book=sha(encode(book)),
                )
            )
    return (
        keys,
        blocks,
        dict(
            schema=SCHEMA,
            pilot=mode == "pilot",
            synthetic_only=True,
            production_authorized_by_report=False,
            physical_actions_measured=False,
            independent_validation=False,
            recognizer_measured=False,
            deliveries=echo.INVENTORY,
            cases=echo.CASES,
            model=service.MODEL,
            roster=sha(encode(keys)),
            books={k: sha(encode(v)) for k, v in books.items()},
            n=len(keys),
            batch=BATCH,
            schedule=schedule,
        ),
    )


def _check(root, binary, pin, node, stamp, plan):
    now, source = _target(binary, pin)
    require(
        os.path.samestat(node, stage.private(root, folder=True))
        and stamp == now
        and encode(source) == encode({k: plan[k] for k in source})
        and acquisition.native_assets(root) == plan["assets"],
        "ft70_drift",
    )


async def _capture(root, binary, body, book, n):
    with tempfile.TemporaryDirectory(prefix="fj1-", dir="/tmp") as temp:
        runtime = Path(temp).resolve()
        original = stage.private(runtime, folder=True)
        async with service.serve(runtime, book) as worker:
            stage.publish(runtime / "input.json", body)
            env = acquisition.environment(root, runtime, sha(body))
            perf = await journey.native(binary, runtime, env, n)
            async with asyncio.timeout(20):
                while worker.snapshot()["counts"]["pending"]:
                    await asyncio.sleep(0.05)
        calls = worker.snapshot()
        require(
            os.path.samestat(original, stage.private(runtime, folder=True))
            and stage.locked(runtime / "input.json") == body,
            "ft70_runtime",
        )
        raw = stage.locked(runtime / "receipts.jsonl")
        return dict(zip(FILES, (raw, encode(calls), encode(perf)), strict=True))


def _evaluate(root, panel, block, files):
    arm, keys, body, book = block
    order = [panel[2][k]["condition"] for k in keys]
    require(
        body == tails._batch(panel[2], keys)
        and book == inputs.batch(panel[4], arm, keys),
        "ft70_schedule",
    )
    rows = acquisition.rows(files[FILES[0]], order)
    calls, perf = (stage.record(files[k], "ft70_json") for k in FILES[1:])
    require(
        encode(calls) == files[FILES[1]] and encode(perf) == files[FILES[2]],
        "ft70_json",
    )
    identity.native(perf, journey.CLOCK)
    joins = service.join(rows, calls, book)
    result = table.evaluate(root, *panel[:4], keys, rows, joins)
    require(list(result) == keys, "ft70_rows")
    table._check(result, panel[2], arm)
    return result


def _packet(folder, header, files, seal):
    data = dict(files)
    data[INDEX] = encode(dict(header, outputs={k: sha(v) for k, v in files.items()}))
    pin = sha(data[INDEX])
    if seal is None:
        stage.store_new(folder.parent, folder, data)
    else:
        require(pin == seal, "ft70_seal")
    require(
        records._stored(folder, pin, header["pilot"], names=tuple(files)) == data,
        "ft70_stored",
    )
    return pin


def _panel(keys, raw):
    out = {}
    for arm in inputs.ARMS:
        require(set(raw[arm]) == set(keys), "ft70_incomplete")
        out[arm] = {k: raw[arm][k] for k in keys}
    return out


def _result(panel, keys, values, pilot):
    panels = _panel(keys, values)
    if pilot:
        result = dict(
            pilot=True,
            n=len(keys),
            counts={arm: table._summary(keys, group) for arm, group in panels.items()},
        )
    else:
        result = table.report(*panel[:4], panels)
    return {
        TOTALS[0]: encode(result),
        TOTALS[1]: encode({k: list(v.items()) for k, v in panels.items()}),
    }


async def run(root, binary, pin, mode, *, preflight=False, verify=None, prior=()):
    require(
        type(preflight) is bool
        and type(prior) in (list, tuple)
        and all(identity.digest(p) for p in prior)
        and (
            verify is None or (identity.digest(verify) and not prior and not preflight)
        )
        and not (preflight and prior),
        "ft70_run",
    )
    node = stage.private(root, folder=True)
    stamp, source = _target(binary, pin)
    assets = acquisition.native_assets(root)
    panel = _inputs(root)
    keys, blocks, header = _schedule(panel, mode)
    plan = dict(header, assets=assets, **source)
    digest = sha(encode(plan))
    pilot = plan["pilot"]
    require(len(prior) <= len(blocks), "ft70_resume")
    _check(root, binary, pin, node, stamp, plan)
    if preflight:
        return digest
    folder = root / ("ft70-script-" + mode)
    paths = [root / (folder.name + f"-{n:02d}") for n in range(len(blocks))]
    if verify is None:
        require(
            not any(os.path.lexists(p) for p in [folder, *paths[len(prior) :]]),
            "ft70_new",
        )
    else:
        previous = records._stored(folder, verify, pilot, names=TOTALS)
        index = stage.record(previous[INDEX], "ft70_index")
        prior = index.get("blocks")
        require(
            type(prior) is list
            and len(prior) == len(blocks)
            and all(identity.digest(p) for p in prior)
            and index == dict(plan, blocks=prior, outputs=index["outputs"]),
            "ft70_prior",
        )
    seals = []
    values = {arm: {} for arm in inputs.ARMS}
    for n, (block, path) in enumerate(zip(blocks, paths, strict=True)):
        arm, ids, body, book = block
        require(_stamp(binary) == stamp, "ft70_changed")
        saved = prior[n] if n < len(prior) else None
        if saved is None:
            files = await _capture(root, binary, body, book, len(ids))
        else:
            files = records._stored(path, saved, pilot, names=FILES)
            files.pop(INDEX)
        require(
            set(files) == set(FILES)
            and _stamp(binary) == stamp
            and values[arm].keys().isdisjoint(ids),
            "ft70_block",
        )
        result = _evaluate(root, panel, block, files)
        _check(root, binary, pin, node, stamp, plan)
        seal = _packet(path, dict(pilot=pilot, plan=digest, block=n), files, saved)
        seals.append(seal)
        values[arm].update(result)
        print("ft70", n, seal, file=sys.stderr, flush=True)
    outputs = _result(panel, keys, values, pilot)
    # Reconstruct the schedule against fresh inventory reads. The block
    # receipts are checked again before publishing the final external seal.
    require(
        encode(_schedule(_inputs(root), mode)[2]) == encode(header), "ft70_inventory"
    )
    _check(root, binary, pin, node, stamp, plan)
    for path, seal in zip(paths, seals, strict=True):
        records._stored(path, seal, pilot, names=FILES)
    return _packet(folder, dict(plan, blocks=seals), outputs, verify)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pin")
    parser.add_argument("mode", choices=MODES)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--verify")
    group.add_argument("--prior", action="append", default=[])
    args = parser.parse_args(argv)
    try:
        print(asyncio.run(run(**vars(args))))
        return 0
    except KeyboardInterrupt:
        return 130
    except TimeoutError:
        print("ft70_timeout", file=sys.stderr)
    except exp.Invalid:
        print("ft70_invalid", file=sys.stderr)
    except Exception:
        print("ft70_failed", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
