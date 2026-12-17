"""LP5-Q. Four isolated mock houses, one serial offline COMMAND slot."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
import os
from pathlib import Path
import re
import resource
import signal
import sys
import tempfile

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_gauge as gauge
import journey_identity as provenance
import journey_inputs as src
import journey_join
import journey_run as runner
import profile_stage as storage

NATIVE = "3a6093fedb40e308401b08ed462a601244026e51"
BINARY = "1df3aaf2caf5566b87c2f5dd45a286ecc58391e0c2336fa53b522d3d3790593f"
ENGINE = "93c7150e39ae15ac8d4160168c92c5a3fdf3ffdb79b12a30caed5351a3310a7d"
REPORT = "bundle.json"
DRAIN_SECONDS = 20
LANES = ("af", "bf", "br", "ar")
FIRST = {"variant": 0, "reference": 2, "control": 3, "wiring": 0}
REQUIRED = {"journey_pool.py", "journey_child.py", "journey_gauge.py"}


def _test(name):
    return src.TEST if name[0] == "a" else src.MARGIN_TEST


def _options(arm, batch, name):
    order = "forward" if name[1] == "f" else "reverse"
    return dict(src.DEFAULTS, arm=arm, order=order, batch=batch)


def _layout(arm, batch):
    require(
        type(arm) is str and arm in FIRST and type(batch) is int and 0 <= batch < 16,
        "lp5_batch",
    )
    n = (FIRST[arm] + batch) % len(LANES)
    return LANES[n:] + LANES[:n]


def _folder(root, out):
    storage.private(root, folder=True)
    require(
        isinstance(out, Path)
        and out.parent == root
        and re.fullmatch(r"lp5-[a-z0-9-]{1,48}", out.name),
        "lp5_path",
    )


def _plan(cases, arm, batch, source, target):
    provenance.source(source)
    require(
        REQUIRED <= source["journey"].keys() and source["git"] != provenance.PRODUCER,
        "lp5_source",
    )
    provenance.binary(target, src.TEST)
    require(target["git"] == NATIVE and target["sha256"] == BINARY, "lp5_binary")
    plan = {}
    for name in _layout(arm, batch):
        options = _options(arm, batch, name)
        order = src.schedule(cases, options)
        binary = dict(target, test=_test(name))
        plan[name] = src.identity(source, binary, options, order)
    return plan


def _bundle(arm, batch, plan, pins, samples):
    gauge.validate(samples)
    require(
        type(pins) is dict
        and pins.keys() == set(LANES)
        and all(provenance.digest(k) for k in pins.values())
        and len(set(pins.values())) == len(LANES),
        "lp5_pins",
    )
    return dict(
        schema="nexa-synthetic-journey-lp5-q1",
        arm=arm,
        batch=batch,
        launch=list(_layout(arm, batch)),
        plan=sha(encode(plan)),
        indices=pins,
        samples=samples,
        engine=ENGINE,
        slots=1,
        synthetic_only=True,
        physical_actions_measured=False,
        production_authorized_by_report=False,
    )


def _stamp(out):
    storage.private(out, folder=True)
    paths = {"fj1-" + k: out / ("fj1-" + k) for k in LANES}
    require({p.name for p in out.iterdir()} == {REPORT, *paths}, "lp5_files")
    storage.private(out / REPORT)
    return exp.stamps({"root": out, "report": out / REPORT}), {
        k: runner._stamp(out, p) for k, p in paths.items()
    }


def verified(root, out, pin, cases=None):
    """Validate one bundle from its independent seal. No model, device or Git."""
    with runner._evidence():
        _folder(root, out)
        return _check_tree(root, out, pin, cases)


def _check_tree(root, out, pin, cases):
    with runner._evidence():
        require(out.parent == root and provenance.digest(pin), "lp5_pin")
        before = _stamp(out)
        data = storage.locked(out / REPORT, pin)
        meta = storage.record(data, "lp5_bundle")
        if cases is None:
            cases = src.bank(root)
        arm, batch = meta["arm"], meta["batch"]
        pins = meta["indices"]
        lanes = {}
        plan = None
        for name in _layout(arm, batch):
            _, rows, calls, index = runner.verified(
                out, out / ("fj1-" + name), pins[name], cases
            )
            if plan is None:
                target = dict(index["binary"], test=src.TEST)
                plan = _plan(cases, arm, batch, index["source"], target)
                load_ns = calls["load_ns"]
            fixed = {k: v for k, v in index.items() if k not in ("native", "files")}
            require(
                encode(fixed) == encode(plan[name])
                and sha(encode(calls["identity"])) == ENGINE
                and calls["load_ns"] == load_ns,
                "lp5_mix",
            )
            journey_join.join(rows, calls)
            lanes[name] = (rows, calls, index)
        require(
            data == encode(_bundle(arm, batch, plan, pins, meta["samples"])),
            "lp5_bundle",
        )
        # A valid but truncated monitor log must not masquerade as coverage.
        require(
            meta["samples"][-1]["at_ns"] - meta["samples"][0]["elapsed_ns"]
            >= load_ns + max(i["native"]["wall_ns"] for _, _, i in lanes.values()),
            "lp5_span",
        )
        require(_stamp(out) == before, "lp5_changed")
        return meta, lanes


async def _clients(root, binary, orders):
    import journey_asr as asr
    import journey_child as child

    async with AsyncExitStack() as stack:
        model, identity, elapsed = await stack.enter_async_context(
            asr.worker.command(root)
        )
        require(sha(encode(identity)) == ENGINE, "lp5_engine")
        services = {}
        inputs = {}
        for name, order in orders.items():
            tmp = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="fj1-", dir="/tmp")
            )
            path = Path(tmp).resolve()
            fd = stack.enter_context(asr.directory(path))
            service = asr.Service(path / "asr.sock", model, identity, elapsed)
            await stack.enter_async_context(asr.endpoint(service, fd, model.config))
            await service._warm()
            data = encode(order)
            storage.publish(path / "input.json", data)
            services[name] = service
            inputs[name] = (path, fd, data)
        tasks = {}
        async with asyncio.TaskGroup() as group:
            for name, (path, _, data) in inputs.items():
                env = src.environment(root, path, sha(data))
                tasks[name] = group.create_task(
                    child.native(binary, path, env, len(orders[name]), test=_test(name))
                )
        try:
            async with asyncio.timeout(DRAIN_SECONDS):
                while True:
                    reads = {k: s.snapshot() for k, s in services.items()}
                    if all(
                        not c["inflight"] and not c["counts"]["pending"]
                        for c in reads.values()
                    ):
                        break
                    await asyncio.sleep(0.05)
        except TimeoutError:
            raise exp.Invalid("fj_drain") from None
        result = {}
        for name, (path, fd, data) in inputs.items():
            require(
                os.path.samestat(os.fstat(fd), path.lstat())
                and storage.locked(path / "input.json") == data,
                "lp5_changed",
            )
            raw = storage.locked(path / "receipts.jsonl")
            runner.check_calls(reads[name])
            result[name] = tasks[name].result(), raw, encode(reads[name])
        return result


def _publish(root, out, cases, arm, batch, plan, samples, result):
    pins = {}
    with storage.pending(root, out) as tmp:
        for name, index in plan.items():
            perf, raw, reads = result[name]
            files = dict(zip(runner.OUTPUTS[:2], (raw, reads), strict=True))
            data = encode(
                dict(index, native=perf, files={k: sha(b) for k, b in files.items()})
            )
            runner._decode(cases, data, raw, reads)
            pins[name] = sha(data)
            files[runner.OUTPUTS[-1]] = data
            storage.store_new(tmp, tmp / ("fj1-" + name), files)
        report = encode(_bundle(arm, batch, plan, pins, samples))
        storage.publish(tmp / REPORT, report)
        # Validate the staging tree before atomic installation.
        _check_tree(root, tmp, sha(report), cases)
    verified(root, out, sha(report), cases)
    return sha(report)


async def run(root, out, wt, binary, arm, batch, *, preflight=False):
    def attest():
        cases = src.bank(root)
        src.native_assets(root)
        target = src.target(wt, binary, NATIVE, BINARY)
        return cases, _plan(cases, arm, batch, runner.source(), target)

    _folder(root, out)
    require(not os.path.lexists(out), "lp5_new")
    cases, plan = attest()
    original = encode(plan)
    if preflight:
        return sha(original)
    orders = {k: src.schedule(cases, v["options"]) for k, v in plan.items()}
    async with gauge.watch() as samples:
        result = await _clients(root, binary, orders)
    require(original == encode(plan) == encode(attest()[1]), "lp5_changed")
    return _publish(root, out, cases, arm, batch, plan, samples, result)


async def _acquire(root, out, fields, preflight):
    # Deliver termination only at a cancellation point, never in the middle
    # of spawning a Popen or collecting its wait4 result.
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, asyncio.current_task().cancel)
    try:
        return await run(root, out, *fields, preflight=preflight)
    finally:
        loop.remove_signal_handler(signal.SIGTERM)


def main():
    p = exp.Parser(allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--wt", type=Path)
    p.add_argument("--binary", type=Path)
    p.add_argument("--arm", choices=src.ARMS)
    p.add_argument("--batch", type=int)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--verify")
    args = p.parse_args()
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        fields = (args.wt, args.binary, args.arm, args.batch)
        if args.verify is not None:
            require(not args.preflight and all(v is None for v in fields), "lp5_mode")
            verified(args.root, args.out, args.verify)
            print(args.verify)
        else:
            require(all(v is not None for v in fields), "lp5_mode")
            print(asyncio.run(_acquire(args.root, args.out, fields, args.preflight)))
    except (KeyboardInterrupt, asyncio.CancelledError) as exc:
        print("lp5_interrupted", file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 143
    except (Exception, SystemExit) as exc:
        diagnostic = "lp5_failure"
        if (
            type(exc) is exp.Invalid
            and len(exc.args) == 1
            and type(exc.args[0]) is str
            and exc.args[0]
            in runner.DIAGNOSTICS.union(
                {
                    "lp5_batch",
                    "lp5_source",
                    "lp5_binary",
                    "lp5_path",
                    "lp5_mode",
                    "lp5_engine",
                    "lp5_changed",
                    "lp5_pins",
                    "lp5_pin",
                    "lp5_bundle",
                    "lp5_new",
                    "lp5_files",
                    "lp5_mix",
                    "lp5_span",
                    "fj_gauge_budget",
                    "fj_gauge_changed",
                    "fj_gauge_time",
                    "fj_gauge_unavailable",
                    "fj_gauge_interrupted",
                }
            )
        ):
            diagnostic = exc.args[0]
        print(diagnostic, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
