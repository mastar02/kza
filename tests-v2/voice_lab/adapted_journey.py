"""WT136/190. Compare pinned synthetic turns, including the CT2 service."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import re
import resource
import signal
import sys
import tempfile

import adapted_command as command
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_identity as origin
import journey_inputs as src
import journey_join as wire
import journey_run as run
import profile_stage as storage
import adapted_bracket

PLAN = "7ae29926438a4da7859e76255a6ea923a5ea102d88651a237da9601757bc8cfa"
REVISION = "609683445f465518d669a9d0d10b3ac6b3207590"
BINARY = "b276eaa4f207612f559ac4d62bebb73fc42f96082f9be05ff5cc07b5519cc6bd"
PJ68 = "8733d94b10ed843a4ac43f19be375b5f7f79bd44"
PJ68_BINARY = "afe6b9f2a79340251f8d2da9dbdeb855d4c2c825630d6aa4479c844218ba526d"
PJ68_PLAN = "f736e4b7385f92bbfc7901fe33e1c9e88902e65efec52c7507e3474fe3fe78e0"
PJ81 = "333d5f0a5717e9d6aa9ab5ec0d34d7139f698f3c"
PJ81_BINARY = "dda5bf0bdd80700de476bd4fd3ad0d0daac85ba5e889c94052c3b9e5baf90419"
PJ81_PLAN = "ba8c40f73a270c1418ca0ee4e785d21c7e0b01164605af5dc72f40c86348605b"
EXPORT = "3568e1b9891c79baa7642d98b76c02fa07eb054d5f5fca485c35961ade03be6f"
SCHEMA = "nexa-synthetic-wt136-acquisition-v1"
BATCHES = dict(reference=1, variant=2, control=13, wiring=1)
ENGINES = ("base", "wla1", "wla2")
RECEIPTS, ASR, INDEX = run.OUTPUTS


def _code():
    modules = (
        sys.modules[__name__],
        adapted_bracket,
        command,
        command.runs,
        command.ct2,
        command.ct2.export,
        command.ct2.reads,
        command.ct2.factor,
        command.ct2.bank,
        command.ct2.nbest,
        command.worker.si,
        exp,
        storage,
        command.ct2.hybrid_run,
    )
    files = [Path(m.__file__) for m in modules]
    require(
        all(p.parent == run.ROOT and p.resolve() == p and p.is_file() for p in files)
        and len({p.name for p in files}) == len(files)
        and exp.digest(run.ROOT / "ADAPTED_JOURNEY.md") == PLAN
        and ENGINES == command.ARMS == command.ct2.ARMS
        and EXPORT == command.EXPORT,
        "wt136_sources",
    )
    return {p.name: exp.digest(p) for p in files}


def _options(engine, arm, order, batch):
    require(
        type(engine) is str
        and engine in ENGINES
        and type(arm) is str
        and arm in BATCHES
        and type(order) is str
        and order in src.ORDERS
        and type(batch) is int
        and 0 <= batch < BATCHES[arm]
        and (arm != "wiring" or order == "forward"),
        "wt136_options",
    )
    return dict(src.DEFAULTS, arm=arm, order=order, batch=batch)


def _location(root, folder):
    require(
        isinstance(root, Path)
        and isinstance(folder, Path)
        and folder.parent == root
        and re.fullmatch(r"wt136-[a-z0-9-]{1,55}", folder.name)
        and not folder.name.startswith("wt136-score-"),
        "wt136_path",
    )
    storage.private(root, folder=True)


def _target(wt, binary):
    """Bind a single profile before starting the native client or any model."""
    require(
        isinstance(wt, Path)
        and wt.is_absolute()
        and wt.is_dir()
        and wt.resolve(strict=True) == wt,
        "wt190_checkout",
    )
    revision = src.git(wt, "rev-parse", "HEAD")
    if revision == PJ81:
        document = run.ROOT / "ADAPTED_CLOCK.md"
        require(
            document.is_file()
            and document == document.resolve(strict=True)
            and exp.digest(document) == PJ81_PLAN,
            "wt307_plan",
        )
        pin, plan = PJ81_BINARY, PJ81_PLAN
    elif revision == PJ68:
        document = run.ROOT / "ADAPTED_CAPTURE.md"
        require(
            document.is_file()
            and document == document.resolve(strict=True)
            and exp.digest(document) == PJ68_PLAN,
            "wt190_plan",
        )
        pin, plan = PJ68_BINARY, PJ68_PLAN
    else:
        require(revision == REVISION, "wt190_checkout")
        pin, plan = BINARY, PLAN
    target = src.target(wt, binary, revision, pin)
    require(
        target["test"] == src.TEST
        and target["git"] == revision
        and target["sha256"] == pin,
        "wt136_target",
    )
    return target, plan


def _stamps(plan, **files):
    files["protocol"] = run.ROOT / "ADAPTED_JOURNEY.md"
    if plan == PJ68_PLAN:
        files["capture"] = run.ROOT / "ADAPTED_CAPTURE.md"
    elif plan == PJ81_PLAN:
        files["capture"] = run.ROOT / "ADAPTED_CLOCK.md"
        files["clock"] = run.ROOT / "adapted_bracket.py"
    return exp.stamps(files)


def _freeze(root, wt, binary, engine, options):
    code = _code()
    source = run.source()
    cases = src.bank(root)
    order = src.schedule(cases, options)
    require(src.native_assets(root) == src.ASSETS, "wt136_assets")
    target, plan = _target(wt, binary)
    service, stamps = command.attest(root, engine)
    require(service["arm"] == engine and service["export"] == EXPORT, "wt136_service")
    fixed = dict(
        schema=SCHEMA,
        journey=src.identity(source, target, options, order),
        engine=engine,
        service=service,
        code=code,
        plan=plan,
    )
    return cases, order, fixed, (stamps, _stamps(plan, binary=binary))


def _check(rows, calls, identity):
    require(encode(calls["identity"]) == encode(identity), "wt136_identity")
    run.check_calls(calls)
    # join checks the complete server snapshot, including warm-up, and rejects
    # calls outside these rows. Unmatched attempts remain visible to the scorer.
    wire.join(rows, calls)


def _decode(fixed, order, body, raw, reads):
    require(
        all(
            type(b) is bytes and 0 < len(b) <= storage.LIMIT for b in (body, raw, reads)
        ),
        "wt136_size",
    )
    index = storage.record(body, "wt136_index")
    perf = index["native"]
    origin.native(perf, run.CLOCK)
    require(
        body == _index(fixed, perf, raw, reads)
        and sha(encode(order)) == fixed["journey"]["schedule"],
        "wt136_origin",
    )
    rows = src.rows(raw, order, test=src.TEST)
    calls = storage.record(reads, "wt136_calls")
    require(encode(calls) == reads, "wt136_encoding")
    _check(rows, calls, fixed["service"])
    if fixed["plan"] == PJ81_PLAN:
        require(
            fixed["journey"]["binary"]["git"] == PJ81
            and fixed["journey"]["binary"]["sha256"] == PJ81_BINARY,
            "wt307_target",
        )
        for row in rows:
            adapted_bracket.check(row)
    return rows, calls, index


def _index(fixed, perf, raw, reads):
    return encode(
        dict(
            fixed,
            native=perf,
            preflight=sha(encode(fixed)),
            files={RECEIPTS: sha(raw), ASR: sha(reads)},
        )
    )


def verified(root, folder, pin, wt, binary, engine, arm, order, batch):
    """Reconstruct expected provenance on CPU, never from an untrusted header."""
    with run._evidence():
        _location(root, folder)
        require(origin.digest(pin), "wt136_pin")
        options = _options(engine, arm, order, batch)
        return _replay(root, folder, pin, wt, binary, engine, options)


def _replay(root, folder, pin, wt, binary, engine, options):
    before = run._stamp(root, folder)
    body = storage.locked(folder / INDEX, pin)
    cases, schedule, fixed, _ = _freeze(root, wt, binary, engine, options)
    result = _decode(
        fixed,
        schedule,
        body,
        storage.locked(folder / RECEIPTS),
        storage.locked(folder / ASR),
    )
    require(run._stamp(root, folder) == before, "wt136_changed")
    return cases, *result


async def _measure(root, binary, order, engine, *, subordinate=False):
    require(type(subordinate) is bool, "wt136_mode")
    # The private UDS guard accepts only this runtime shape. Persistent
    # results have their own WT136 namespace and schema.
    with tempfile.TemporaryDirectory(prefix="fj1-", dir="/tmp") as tmp:
        runtime = Path(tmp).resolve()
        initial = storage.private(runtime, folder=True)
        data = encode(order)
        async with command.serve(root, runtime, engine) as service:
            storage.publish(runtime / "input.json", data)
            env = src.environment(root, runtime, sha(data))
            if subordinate:
                perf = await run.subordinate(binary, runtime, env, len(order))
            else:
                perf = await run.native(binary, runtime, env, len(order), test=src.TEST)
            async with asyncio.timeout(20):
                while True:
                    calls = service.snapshot()
                    if not calls["inflight"] and not calls["counts"]["pending"]:
                        drained = encode(calls)
                        break
                    await asyncio.sleep(0.05)
        require(encode(service.snapshot()) == drained, "wt136_late")
        require(
            os.path.samestat(initial, storage.private(runtime, folder=True))
            and storage.locked(runtime / "input.json") == data,
            "wt136_runtime",
        )
        return perf, storage.locked(runtime / RECEIPTS), drained


async def acquire(root, folder, wt, binary, engine, arm, order, batch, *, pin=None):
    """Without a plan pin stop before loading weights. Never overwrite a run."""
    with run._evidence():
        _location(root, folder)
        options = _options(engine, arm, order, batch)
        require(not os.path.lexists(folder), "wt136_new")
        args = root, wt, binary, engine, options
        _, schedule, fixed, before = _freeze(*args)
        original = encode(fixed)
        # A stop may have arrived during synchronous hashing.
        await asyncio.sleep(0)
        if pin is None:
            return sha(original)
        require(origin.digest(pin) and sha(original) == pin, "wt136_plan")
        perf, raw, reads = await _measure(root, binary, schedule, engine)
        _, after, repeated, stamps = _freeze(*args)
        require(
            original == encode(fixed) == encode(repeated)
            and before == stamps
            and encode(after) == encode(schedule),
            "wt136_changed",
        )
        body = _index(fixed, perf, raw, reads)
        _decode(fixed, schedule, body, raw, reads)
        # A corrupted readback must leave the public label available for a
        # retry. The private staging directory is cleaned up by pending().
        with storage.pending(root, folder) as staged:
            for name, data in ((RECEIPTS, raw), (ASR, reads), (INDEX, body)):
                storage.publish(staged / name, data)
            _replay(root, staged, sha(body), wt, binary, engine, options)
            await asyncio.sleep(0)
    return sha(body)


class _Stop:
    """Remember a stop through synchronous checks and the final rename."""

    def __init__(self):
        self.requested = False
        self.owner = None

    def signal(self, *_):
        self.requested = True
        if self.owner is not None:
            # The Python handler can run between bytecodes of a synchronous
            # write. Only deliver cancellation at a coroutine boundary.
            task = self.owner
            task.get_loop().call_soon_threadsafe(task.cancel)

    async def run(self, *args, pin):
        self.owner = asyncio.current_task()
        try:
            require(not self.requested, "wt136_stopped")
            return await acquire(*args, pin=pin)
        finally:
            self.owner = None


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("label")
    for key, kind, choices in (
        ("wt", Path, None),
        ("binary", Path, None),
        ("engine", str, ENGINES),
        ("arm", str, tuple(BATCHES)),
        ("order", str, src.ORDERS),
        ("batch", int, None),
    ):
        parser.add_argument(
            "--" + key, type=kind, choices=choices, action="append", required=True
        )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="count")
    mode.add_argument("--acquire", action="append")
    mode.add_argument("--verify", action="append")
    mask = os.umask(0o077)
    stop = _Stop()
    previous = None
    try:
        require(signal.getsignal(signal.SIGTERM) is not None, "wt136_signal")
        previous = signal.signal(signal.SIGTERM, stop.signal)
        a = parser.parse_args(argv)
        require(
            a.preflight in (None, 1) and re.fullmatch("[a-z0-9-]{1,55}", a.label),
            "wt136_cli",
        )
        selected = (a.wt, a.binary, a.engine, a.arm, a.order, a.batch)
        require(all(len(v) == 1 for v in selected), "wt136_cli")
        args = tuple(v[0] for v in selected)
        folder = a.root / ("wt136-" + a.label)
        require(not stop.requested, "wt136_stopped")
        if a.verify:
            [pin] = a.verify
            verified(a.root, folder, pin, *args)
        else:
            [plan] = a.acquire or [None]
            pin = asyncio.run(stop.run(a.root, folder, *args, pin=plan))
        # A committed, complete folder is recoverable via --verify. A stop
        # observed during commit must never report that acquisition as a pass.
        require(not stop.requested, "wt136_stopped")
        print(pin, flush=True)
    except (Exception, KeyboardInterrupt, asyncio.CancelledError):
        print("wt136_failure", file=sys.stderr)
        return 1
    finally:
        os.umask(mask)
        if previous is not None:
            signal.signal(signal.SIGTERM, previous)
    # A pipe can block during the write. The digest may already be visible
    # to its reader, so the launcher must require the exit status too.
    if stop.requested:
        print("wt136_failure", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    sys.exit(main())
