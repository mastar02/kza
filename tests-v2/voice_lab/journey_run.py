"""FJ1-R. Replay a verified block, or recheck its sealed receipts without running it."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import re
import resource
import signal
import sys
import tempfile
import time

import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_inputs as src
import profile_stage as storage

OUTPUTS = ("receipts.jsonl", "asr.json", "index.json")
CLOCK = "monotonic"
ROOT = Path(__file__).resolve().parent


def source():
    result = exp.source()
    result["journey"] = {
        p.name: exp.digest(p) for p in sorted(ROOT.glob("journey*.py"))
    }
    return result


def check_calls(reads):
    require(
        reads["schema"] == "nexa-synthetic-journey-command-asr-v1"
        and reads["warmup"]["index"] == -1
        and reads["warmup"]["status"] == "OK"
        and reads["inflight"] == 0
        and reads["counts"]["pending"] == 0
        and type(reads["calls"]) is list,
        "fj_drain",
    )
    status = []
    for i, c in enumerate(reads["calls"]):
        require(
            type(c["index"]) is int
            and c["index"] == i
            and c["status"] != "PENDING"
            and type(c["elapsed_ns"]) is int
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


def verified(root, folder, pin, cases=None):
    require(
        folder.parent == root
        and re.fullmatch(r"fj1-[a-z0-9-]{1,55}", folder.name)
        and re.fullmatch("[a-f0-9]{64}", pin),
        "fj_output",
    )
    storage.private(root, folder=True)
    storage.private(folder, folder=True)
    require({p.name for p in folder.iterdir()} == set(OUTPUTS), "fj_files")
    index = storage.record(storage.locked(folder / OUTPUTS[-1], pin), "fj_index")
    if cases is None:
        cases = src.bank(root)
    options = index["options"]
    order = src.schedule(cases, options)
    fixed = src.identity(index["source"], index["binary"], options, order)
    require(
        encode({k: index[k] for k in fixed}) == encode(fixed)
        and index["binary"]["test"] == src.TEST
        and re.fullmatch("[a-f0-9]{40}", index["binary"]["git"])
        and re.fullmatch("[a-f0-9]{64}", index["binary"]["sha256"])
        and index["files"].keys() == set(OUTPUTS[:2]),
        "fj_origin",
    )
    bodies = [storage.locked(folder / k, index["files"][k]) for k in OUTPUTS[:2]]
    observations = src.rows(bodies[0], order)
    calls = storage.record(bodies[1], "fj_asr")
    check_calls(calls)
    return cases, observations, calls, index


async def native(binary, runtime, env, count):
    t = time.perf_counter_ns()
    start = resource.getrusage(resource.RUSAGE_CHILDREN)
    child = await asyncio.create_subprocess_exec(
        str(binary),
        "--ignored",
        "--exact",
        src.TEST,
        "--test-threads=1",
        "--nocapture",
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        env=env,
        cwd=runtime,
        start_new_session=True,
    )
    transcript = []
    try:
        async with asyncio.timeout(120 + 60 * count):
            async for line in child.stdout:
                require(len(transcript) < 512 and len(line) <= 4096, "fj_stdout")
                transcript.append(line)
                if line.startswith(b"FJ1 complete "):
                    token = line.split()
                    if (
                        len(token) == 3
                        and token[-1].isdigit()
                        and int(token[-1]) % 8 == 0
                    ):
                        print("journey", int(token[-1]), file=sys.stderr, flush=True)
            rc = await child.wait()
    finally:
        if child.returncode is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await child.wait()
    end = resource.getrusage(resource.RUSAGE_CHILDREN)
    require(
        rc == 0 and b"test result: ok. 1 passed; 0 failed;" in b"".join(transcript),
        "fj_native",
    )
    return dict(
        wall_ns=time.perf_counter_ns() - t,
        clock=CLOCK,
        cpu_user_s=end.ru_utime - start.ru_utime,
        cpu_sys_s=end.ru_stime - start.ru_stime,
        child_peak_rss_kib=end.ru_maxrss,
        stdout_sha256=sha(b"".join(transcript)),
    )


async def measure(root, binary, order):
    import journey_asr

    with tempfile.TemporaryDirectory(prefix="fj1-", dir="/tmp") as tmp:
        runtime = Path(tmp).resolve()
        original = runtime.stat()
        async with journey_asr.serve(root, runtime) as service:
            data = encode(order)
            storage.publish(runtime / "input.json", data)
            env = src.environment(root, runtime, sha(data))
            perf = await native(binary, runtime, env, len(order))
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
        src.rows(raw, order)
        return perf, raw, encode(calls)


async def run(root, out, wt, binary, revision, pin, options, *, preflight=False):
    require(
        out.parent == root
        and re.fullmatch(r"fj1-[a-z0-9-]{1,55}", out.name)
        and not os.path.lexists(out),
        "fj_new",
    )

    def attest():
        cases = src.bank(root)
        order = src.schedule(cases, options)
        src.native_assets(root)
        target = src.target(wt, binary, revision, pin)
        return cases, order, src.identity(source(), target, options, order)

    cases, order, index = attest()
    if preflight:
        return sha(encode(index))
    perf, raw, reads = await measure(root, binary, order)
    require(encode(attest()[2]) == encode(index), "fj_changed")
    files = {OUTPUTS[0]: raw, OUTPUTS[1]: reads}
    data = encode(dict(index, native=perf, files={k: sha(b) for k, b in files.items()}))
    storage.store_new(root, out, dict(files, **{OUTPUTS[-1]: data}))
    verified(root, out, sha(data), cases)
    return sha(data)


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
    p.add_argument("--verify")
    args = p.parse_args()
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    options = {k: vars(args)[k] for k in src.DEFAULTS}
    try:
        if args.verify is not None:
            require(
                not args.preflight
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
                    )
                )
            )
    except Exception as exc:
        # Fixed diagnostics only. Do not log RPC messages, paths or transcripts.
        marker = str(exc)
        code = (
            marker
            if isinstance(exc, exp.Invalid)
            and re.fullmatch("fj_[a-z0-9_]{1,40}", marker)
            else "fj_failure"
        )
        print(code, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exp.terminate)
    sys.exit(main())
