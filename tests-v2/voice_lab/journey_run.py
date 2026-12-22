"""FJ1-R. Replay a verified block, or recheck its sealed receipts without running it."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import re
import resource
import signal
import struct
import sys
import tempfile
import time

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_identity as provenance
import journey_inputs as src
import journey_join as transport
import profile_stage as storage

OUTPUTS = ("receipts.jsonl", "asr.json", "index.json")
CLOCK = "monotonic"
SUBORDINATE_TEST = "journey::live_synthetic_p12"
ROOT = Path(__file__).resolve().parent


def source():
    result = exp.source()
    files = sorted(ROOT.glob("journey*.py"))
    require(
        all(
            provenance.JOURNEY.fullmatch(p.name) and p.resolve() == p and p.is_file()
            for p in files
        ),
        "fj_source",
    )
    result["journey"] = {p.name: exp.digest(p) for p in files}
    return result


@contextmanager
def _evidence():
    # Never forward an untrusted JSON value, file name or nested exception.
    try:
        yield
    except (
        LookupError,
        ValueError,
        TypeError,
        AttributeError,
        ArithmeticError,
        OSError,
        RuntimeError,
        struct.error,
    ):
        raise exp.Invalid("fj_invalid") from None


def check_calls(reads):
    """Drain checks only. _decode also verifies full typed RPCs and the worker."""
    require(
        type(reads) is dict
        and reads.get("schema") == "nexa-synthetic-journey-command-asr-v1"
        and type(reads.get("warmup")) is dict
        and type(reads["warmup"].get("index")) is int
        and reads["warmup"]["index"] == -1
        and reads["warmup"].get("status") == "OK"
        and type(reads.get("inflight")) is int
        and reads["inflight"] == 0
        and type(reads.get("counts")) is dict
        and all(type(n) is int for n in reads["counts"].values())
        and type(reads.get("calls")) is list,
        "fj_drain",
    )
    status = []
    for i, c in enumerate(reads["calls"]):
        require(
            type(c) is dict
            and type(c.get("index")) is int
            and c["index"] == i
            and c.get("status") in transport.CODES
            and type(c.get("elapsed_ns")) is int
            and c["elapsed_ns"] >= 0,
            "fj_rpc",
        )
        status.append(c["status"])
    ok = status.count("OK")
    cancelled = status.count("CANCELLED")
    require(
        reads["counts"]
        == dict(
            ok=ok, cancelled=cancelled, pending=0, error=len(status) - ok - cancelled
        ),
        "fj_rpc_counts",
    )


def _decode(cases, data, receipts, reads):
    """Same contract before publication and on replay, independent of Git availability."""
    require(
        all(
            type(raw) is bytes and 0 < len(raw) <= storage.LIMIT
            for raw in (data, receipts, reads)
        ),
        "fj_size",
    )
    index = storage.record(data, "fj_index")
    options = index.get("options")
    order = src.schedule(cases, options)
    fixed = src.identity(index.get("source"), index.get("binary"), options, order)
    perf = index.get("native")
    provenance.native(perf, CLOCK)
    # Rebuild the complete canonical index. In particular a JSON null is
    # never passed to locked() as its optional digest.
    pins = {OUTPUTS[0]: sha(receipts), OUTPUTS[1]: sha(reads)}
    require(data == encode(dict(fixed, native=perf, files=pins)), "fj_origin")
    observations = src.rows(receipts, order, test=fixed["binary"]["test"])
    calls = storage.record(reads, "fj_asr")
    require(reads == encode(calls), "fj_asr")
    check_calls(calls)
    transport._server(calls)
    provenance.asr(calls["identity"], index["source"])
    return cases, observations, calls, index


def _stamp(root, folder):
    parent = storage.private(root, folder=True)
    storage.private(folder, folder=True)
    require({p.name for p in folder.iterdir()} == set(OUTPUTS), "fj_files")
    files = {k: folder / k for k in OUTPUTS}
    for path in files.values():
        storage.private(path)
    return parent.st_dev, parent.st_ino, exp.stamps(dict(files, directory=folder))


def verified(root, folder, pin, cases=None):
    with _evidence():
        require(
            isinstance(root, Path)
            and isinstance(folder, Path)
            and folder.parent == root
            and re.fullmatch(r"fj1-[a-z0-9-]{1,55}", folder.name)
            and provenance.digest(pin),
            "fj_output",
        )
        before = _stamp(root, folder)
        data = storage.locked(folder / OUTPUTS[-1], pin)
        if cases is None:
            cases = src.bank(root)
        cases, rows, calls, index = _decode(
            cases, data, *(storage.locked(folder / k) for k in OUTPUTS[:2])
        )
        require(_stamp(root, folder) == before, "fj_changed")
        # Scorers accept r1 only. Keep the authenticated B bytes and its test
        # identity unchanged, adapting the in-memory view only after replay.
        if index["binary"]["test"] == src.MARGIN_TEST:
            rows = [dict(r, schema=src.SCHEMA) for r in rows]
        return cases, rows, calls, index


DONE = re.compile(
    rb"test result: ok\. 1 passed; 0 failed;"
    rb"(?: [0-9]+ ignored; [0-9]+ measured; [0-9]+ filtered out; finished in [0-9]+(?:\.[0-9]+)?s)?"
)


async def native(binary, runtime, env, count, *, test=src.TEST):
    require(type(count) is int and 1 <= count <= 80, "fj_batch")
    src.wire_schema(test)
    return await _launch(binary, runtime, env, count, test)


async def subordinate(binary, runtime, env, count):
    """WK475 uses r1 rows inside a separately attested acquisition index."""
    return await _launch(binary, runtime, env, count, SUBORDINATE_TEST)


async def _launch(binary, runtime, env, count, test):
    require(type(count) is int and 1 <= count <= 80, "fj_batch")
    require(
        type(test) is str and test in (src.TEST, src.MARGIN_TEST, SUBORDINATE_TEST),
        "fj_binary",
    )
    t = time.perf_counter_ns()
    start = resource.getrusage(resource.RUSAGE_CHILDREN)
    child = await asyncio.create_subprocess_exec(
        str(binary),
        "--ignored",
        "--exact",
        test,
        "--test-threads=1",
        "--nocapture",
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=env,
        cwd=runtime,
        start_new_session=True,
        limit=4096,
    )
    transcript = hashlib.sha256()
    lines = results = 0
    try:
        async with asyncio.timeout(120 + 60 * count):
            async for line in child.stdout:
                lines += 1
                require(lines <= 512 and len(line) <= 4096, "fj_stdout")
                transcript.update(line)
                token = line.rstrip(b"\r\n")
                if token.startswith(b"test result:"):
                    require(DONE.fullmatch(token), "fj_native")
                    results += 1
                progress = re.fullmatch(rb"FJ1 complete ([1-9][0-9]?)", token)
                if progress:
                    done = int(progress[1])
                    if done <= count and done % 8 == 0:
                        print("journey", done, file=sys.stderr, flush=True)
            rc = await child.wait()
    except (ValueError, asyncio.LimitOverrunError):
        raise exp.Invalid("fj_stdout") from None
    except TimeoutError:
        raise exp.Invalid("fj_timeout") from None
    finally:
        if child.returncode is None or not child.stdout.at_eof():
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            except PermissionError:
                # On Darwin a group with only exited members can yield EPERM.
                # If still running, stop our own child directly.
                if child.returncode is None:
                    try:
                        child.kill()
                    except ProcessLookupError:
                        pass
            # wait() alone may hang if the rejected stream filled its pipe.
            async with asyncio.timeout(5):
                while await child.stdout.read(65536):
                    pass
                await child.wait()
    end = resource.getrusage(resource.RUSAGE_CHILDREN)
    require(rc == 0 and results == 1, "fj_native")
    return dict(
        wall_ns=time.perf_counter_ns() - t,
        clock=CLOCK,
        cpu_user_s=end.ru_utime - start.ru_utime,
        cpu_sys_s=end.ru_stime - start.ru_stime,
        child_peak_rss_kib=(end.ru_maxrss + 1023) // 1024
        if sys.platform == "darwin"
        else end.ru_maxrss,
        stdout_sha256=transcript.hexdigest(),
    )


async def measure(root, binary, order, *, test=src.TEST):
    import journey_asr

    with tempfile.TemporaryDirectory(prefix="fj1-", dir="/tmp") as tmp:
        runtime = Path(tmp).resolve()
        original = runtime.stat()
        async with journey_asr.serve(root, runtime) as service:
            data = encode(order)
            storage.publish(runtime / "input.json", data)
            env = src.environment(root, runtime, sha(data))
            perf = await native(binary, runtime, env, len(order), test=test)
            async with asyncio.timeout(20):
                while True:
                    calls = service.snapshot()
                    if not calls["inflight"] and not calls["counts"]["pending"]:
                        break
                    await asyncio.sleep(0.05)
            check_calls(calls)
        require(
            os.path.samestat(original, runtime.stat())
            and storage.locked(runtime / "input.json") == data,
            "fj_runtime",
        )
        raw = storage.locked(runtime / "receipts.jsonl")
        src.rows(raw, order, test=test)
        return perf, raw, encode(calls)


async def run(
    root, out, wt, binary, revision, pin, options, *, preflight=False, late_prefix=False
):
    require(type(late_prefix) is bool, "fj_binary_args")
    test = src.MARGIN_TEST if late_prefix else src.TEST
    require(
        isinstance(root, Path)
        and isinstance(out, Path)
        and out.parent == root
        and re.fullmatch(r"fj1-[a-z0-9-]{1,55}", out.name)
        and not os.path.lexists(out),
        "fj_new",
    )

    def attest():
        cases = src.bank(root)
        order = src.schedule(cases, options)
        src.native_assets(root)
        target = src.target(wt, binary, revision, pin, test=test)
        require(target["test"] == test, "fj_binary")
        return cases, order, src.identity(source(), target, options, order)

    with _evidence():
        cases, order, index = attest()
        original = encode(index)
        if preflight:
            return sha(original)
        perf, raw, reads = await measure(root, binary, order, test=test)
        require(original == encode(index) == encode(attest()[2]), "fj_changed")
        require(sha(encode(order)) == index["schedule"], "fj_changed")
        files = {OUTPUTS[0]: raw, OUTPUTS[1]: reads}
        data = encode(
            dict(index, native=perf, files={k: sha(b) for k, b in files.items()})
        )
        _decode(cases, data, raw, reads)
    storage.store_new(root, out, dict(files, **{OUTPUTS[-1]: data}))
    verified(root, out, sha(data), cases)
    return sha(data)


# Only diagnostics the runner owns. Neither arbitrary Invalid arguments nor
# exception strings from a dependency are safe to print, even with an fj_ prefix.
DIAGNOSTICS = frozenset(
    """
    fj_alignment fj_asset fj_assets fj_asr fj_asr_identity fj_asr_packages
    fj_asr_producer fj_asr_sources fj_batch fj_binary fj_binary_args fj_binary_pin
    fj_cases fj_changed fj_checkout fj_drain fj_files fj_index fj_invalid fj_matrix
    fj_measurement fj_native fj_new fj_observation fj_options fj_origin fj_output
    fj_producer fj_release_test fj_rpc fj_rpc_counts fj_runtime fj_size fj_source
    fj_stdout fj_timeout fj_verify_mode fj_wiring
""".split()
)


def main():
    p = exp.Parser(allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--wt", type=Path)
    p.add_argument("--binary", type=Path)
    p.add_argument("--revision")
    p.add_argument("--pin")
    p.add_argument("--arm", choices=src.ARMS, default="reference")
    p.add_argument("--scene", choices=src.SCENES, default="solo")
    p.add_argument("--order", choices=src.ORDERS, default="forward")
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--initial", choices=src.INITIALS, default="primary")
    p.add_argument("--model", choices=src.MODELS, default="silent")
    p.add_argument("--fault", choices=src.FAULTS, default="none")
    p.add_argument("--preflight", action="store_true")
    p.add_argument(
        "--late-prefix",
        action="store_true",
        help="Usar sólo la prueba sintética B de LP5",
    )
    p.add_argument("--verify")
    args = p.parse_args()
    try:
        os.umask(0o077)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        options = {k: vars(args)[k] for k in src.DEFAULTS}
        if args.verify is not None:
            require(
                not args.preflight
                and not args.late_prefix
                and options == src.DEFAULTS
                and all(
                    x is None for x in (args.wt, args.binary, args.revision, args.pin)
                ),
                "fj_verify_mode",
            )
            verified(args.root, args.out, args.verify)
            print(args.verify)
        else:
            require(
                all((args.wt, args.binary, args.revision, args.pin)), "fj_binary_args"
            )
            print(
                asyncio.run(
                    run(
                        args.root,
                        args.out,
                        args.wt,
                        args.binary,
                        args.revision,
                        args.pin,
                        options,
                        preflight=args.preflight,
                        late_prefix=args.late_prefix,
                    )
                )
            )
    except (Exception, KeyboardInterrupt, SystemExit, asyncio.CancelledError) as exc:
        code = "fj_failure"
        if (
            type(exc) is exp.Invalid
            and len(exc.args) == 1
            and type(exc.args[0]) is str
            and exc.args[0] in DIAGNOSTICS
        ):
            code = exc.args[0]
        print(code, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
