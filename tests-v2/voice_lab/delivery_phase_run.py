"""FT69. Compare fixed window offsets and the isolated offline verifier.

All 312 synthetic publications stay bound to their first delivery. No text
is used to choose the signal, recover a missing turn, or relax a veto.
"""

import asyncio
import logging
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time

import delivery_phase as phase
import delivery_phase_score as scoring
import delivery_signal_runs as source
import delivery_tail_run as child
import experiment as exp
from experiment import require
from hybrid_run import encode, sha
import journey_identity as identity
import journey_inputs as acquisition
import profile_stage as stage
import transfer_router as router
from voice_design_words import _valid_text

# This command operates only on externally sealed synthetic fixtures.


NATIVE = "6b7e33c4c1679bf895cce1661a12df0685a2a9aab936e83abfcaa343c9985b5e"
PHASE = "57baf3e549868c73c3b2baa6e4a435f71d90081deb9fe4fa0777d8101a42c524"
PADDED = "c1d7d519d08add2ea28478330f2573af760f44beaff36cc5618de9c934b8163b"
SIZE = 66_289_301
N = 312
TEST = "journey::synthetic_primary_verifier"
PAD = bytes(4 * 5120)
GPU = ("forward.json", "reverse.json", "metrics.json")
CPU = ("receipts.jsonl", "timing.json")
SCORE = ("totals.json", "router.json")
INDEX = "index.json"
ORDERS = source.PASSES
PREPROCESSOR = "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711"
EXTRACTOR = "e403966dbc592a53695eea2aea24fa60bab50ef6755e0076b311f907be7a397c"


def _geometry(root):
    # Pin both the 160-sample step in the local model and the implementation.
    local = root / "assets/models/whisper-v3-turbo/preprocessor_config.json"
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    impl = (
        root / "lab/lib" / version / "site-packages/faster_whisper/feature_extractor.py"
    )
    for path, digest in ((local, PREPROCESSOR), (impl, EXTRACTOR)):
        require(
            path.is_file() and path.resolve() == path and exp.digest(path) == digest,
            "ft69_extractor",
        )
    cfg = stage.record(local.read_bytes(), "ft69_config")
    require(
        (cfg["sampling_rate"], cfg["n_fft"], cfg["hop_length"]) == (16000, 400, 160),
        "ft69_stride",
    )
    return dict(preprocessor=PREPROCESSOR, extractor=EXTRACTOR)


def _layout(data):
    cases, ledger, base, items, views = data
    keys = source.echo.selected(cases, items, False)
    require(
        len(keys) == N
        and list(views) == keys
        and list(cases) == list(ledger) == list(base) == list(items)
        and all(tuple(views[k]) == phase.NAMES for k in keys),
        "ft69_keys",
    )
    jobs = []
    for i, k in enumerate(keys):
        p = i % 4
        jobs.extend(
            (k, name, views[k][name]) for name in phase.NAMES[p:] + phase.NAMES[:p]
        )
    phase._plan(jobs)
    inputs = bytearray()
    pairs = []
    waves = []
    for k, v in views.items():
        x = v["native"]
        name = k.encode("ascii")
        inputs += bytes([len(name)]) + name + struct.pack("<I", x.size) + x.base
        key = sha(x.base)
        require(key == ledger[k]["key"], "ft69_publication")
        pairs.append([k, key, x.size, sha(PAD + x.base + PAD)])
        waves.append([k, [(n, sha(pcm.base)) for n, pcm in v.items()]])
    require(
        len(inputs) == SIZE
        and sha(inputs) == NATIVE
        and sha(encode(waves)) == PHASE
        and sha(encode(pairs)) == PADDED,
        "ft69_waveforms",
    )
    return keys, jobs, bytes(inputs), pairs


def _verifier_target(binary, pin, revision):
    require(
        isinstance(binary, Path)
        and binary.is_absolute()
        and binary.is_relative_to(exp.ROOT)
        and exp.ROOT.resolve() == exp.ROOT
        and identity.digest(pin),
        "ft69_target",
    )
    record = dict(
        path=binary.relative_to(exp.ROOT).as_posix(),
        sha256=pin,
        test=TEST,
        git=revision,
    )
    identity.binary(record, TEST)
    stamp = router._stamp(binary)
    require(exp.digest(binary) == pin and router._stamp(binary) == stamp, "ft69_binary")
    return record, stamp


def _other(root, binary, body, stamp):
    with tempfile.TemporaryDirectory(prefix="fj1-", dir="/tmp") as tmp:
        runtime = Path(tmp).resolve()
        node = stage.private(runtime, folder=True)
        src = runtime / "input.bin"
        result = runtime / "receipts.jsonl"
        stage.publish(src, body)
        stage.private(src)
        before = exp.stamps({"input": src})
        require(
            router._stamp(binary) == stamp and exp.digest(src) == NATIVE, "ft69_before"
        )
        u = resource.getrusage(resource.RUSAGE_CHILDREN)
        t = time.monotonic_ns()
        proc = subprocess.run(
            [str(binary), "--ignored", "--exact", TEST, "--test-threads=1", "--quiet"],
            cwd=runtime,
            env=acquisition.environment(root, runtime, NATIVE),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=1200,
            check=False,
            start_new_session=True,
            umask=0o077,
        )
        elapsed = time.monotonic_ns() - t
        v = resource.getrusage(resource.RUSAGE_CHILDREN)
        summaries = [
            line
            for line in proc.stdout.splitlines()
            if line.startswith(b"test result:")
        ]
        require(
            proc.returncode == 0
            and proc.stderr == b""
            and len(proc.stdout) <= 65536
            and len(summaries) == 1
            and source.journey.DONE.fullmatch(summaries[0]),
            "ft69_process",
        )
        raw = stage.locked(result)
        stage.private(src)
        require(
            exp.stamps({"input": src}) == before
            and exp.digest(src) == NATIVE
            and os.path.samestat(node, stage.private(runtime, folder=True))
            and set(runtime.iterdir()) == {src, result}
            and router._stamp(binary) == stamp,
            "ft69_after",
        )
        rss = (v.ru_maxrss + 1023) // 1024 if sys.platform == "darwin" else v.ru_maxrss
        return raw, encode(
            dict(
                clock=source.journey.CLOCK,
                wall_ns=elapsed,
                cpu_user_s=v.ru_utime - u.ru_utime,
                cpu_sys_s=v.ru_stime - u.ru_stime,
                child_peak_rss_kib=rss,
                stdout_sha256=sha(proc.stdout),
            )
        )


def _cpu_readings(files, pairs):
    timing = source._load_pass(files[CPU[1]])
    identity.native(timing, source.journey.CLOCK)
    rows = child._read(files[CPU[0]], N * 2)
    text = {}
    duration = 0
    for i, direction in enumerate(ORDERS):
        setup = None
        current = {}
        for (k, key, n, padded), row in zip(
            pairs[::-1] if i else pairs, rows[i * N : (i + 1) * N], strict=True
        ):
            require(
                row.keys()
                == set(
                    "id reverse pcm_sha256 padded_sha256 samples text elapsed_ns load_ns warmup_ns".split()
                )
                and row["id"] == k
                and row["reverse"] is bool(i)
                and row["pcm_sha256"] == key
                and row["padded_sha256"] == padded
                and type(row["samples"]) is int
                and row["samples"] == n
                and _valid_text(row["text"])
                and all(
                    type(row[t]) is int and row[t] > 0
                    for t in ("elapsed_ns", "load_ns", "warmup_ns")
                ),
                "ft69_verifier",
            )
            observed = (row["load_ns"], row["warmup_ns"])
            if setup is None:
                setup = observed
                duration += sum(setup)
            require(setup == observed and k not in current, "ft69_load")
            duration += row["elapsed_ns"]
            current[k] = row["text"]
        text[direction] = current
    require(duration <= timing["wall_ns"], "ft69_time")
    # Empty transcripts, including a failed corpus, remain measured omissions.
    return text


async def _cuda(root, keys, jobs, service, cached):
    results, metrics, files = {}, {}, {}
    for i, direction in enumerate(ORDERS):
        schedule = jobs[::-1] if i else jobs[:]
        raw = (
            cached[GPU[i]]
            if cached is not None
            else encode(await phase.capture(root, schedule))
        )
        record = source._load_pass(raw)
        readings, metrics[direction] = phase.verify(schedule, record, service)
        require(
            readings.keys() == set(keys)
            and all(v.keys() == set(phase.NAMES) for v in readings.values()),
            "ft69_answers",
        )
        results[direction] = {
            k: {n: readings[k][n]["text"] for n in phase.NAMES} for k in keys
        }
        files[GPU[i]] = raw
    files[GPU[-1]] = encode(metrics)
    return files, results


def _metadata(root, verifier, pin):
    node = stage.private(root, folder=True)
    current, code = source._source()
    service, stamps = source._identity(root, current)
    native, stamp = _verifier_target(verifier, pin, current["git"])
    for mod in (phase, scoring, child, router, sys.modules[__name__]):
        p = Path(mod.__file__).resolve()
        require(p.parent == exp.LAB and p.is_file(), "ft69_module")
        code[p.name] = exp.digest(p)
    meta = dict(
        schema="ft69-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        pilot=False,
        source=current,
        code=code,
        binary=native,
        assets=acquisition.native_assets(root),
        identity=service,
        geometry=_geometry(root),
        inputs=NATIVE,
        paired=PADDED,
        phases=PHASE,
        n=N,
        views=list(phase.NAMES),
        orders=list(ORDERS),
    )
    return (node, stamps, stamp), meta


def _routing(binary, pin, reads):
    texts = {}
    for order in reads.values():
        for values in order.values():
            for value in values.values():
                require(
                    texts.setdefault(router.key(value), value) == value, "ft69_text"
                )
    target = router._target(binary, pin)
    outcomes = {}
    for sequence in sorted(texts), sorted(texts, reverse=True):
        for i in range(0, len(sequence), router._BATCH):
            for digest, receipt in router._run(
                binary, target[1], texts, sequence[i : i + router._BATCH]
            ):
                require(
                    encode(outcomes.setdefault(digest, receipt)) == encode(receipt),
                    "ft69_repeat",
                )
    require(
        outcomes.keys() == texts.keys() and router._target(binary, pin) == target,
        "ft69_routes",
    )
    return outcomes


def _folder(root, kind):
    require(type(kind) is str and kind in ("verifier", "turbo", "report"), "ft69_stage")
    return root / ("ft69-" + kind + "1")


def _read(root, kind, names, pin, plan):
    files = source._stored(_folder(root, kind), pin, False, names=names)
    meta = source._load_pass(files.pop(INDEX))
    meta.pop("outputs")
    require(encode(meta) == encode(dict(plan, stage=kind)), "ft69_plan")
    return files


def _store(root, kind, names, plan, files, verify):
    require(
        files.keys() == set(names)
        and all(type(b) is bytes and 0 < len(b) <= stage.LIMIT for b in files.values()),
        "ft69_outputs",
    )
    index = encode(
        dict(plan, stage=kind, outputs={k: sha(v) for k, v in files.items()})
    )
    pin = sha(index)
    if verify is None:
        stage.store_new(root, _folder(root, kind), {**files, INDEX: index})
    else:
        require(pin == verify, "ft69_verify")
    require(_read(root, kind, names, pin, plan) == files, "ft69_stored")
    return pin


def _report(root, plan, keys, jobs, pairs, data, join):
    binary, pin, cpu, gpu = join
    a = _cpu_readings(_read(root, "verifier", CPU, cpu, plan), pairs)
    stored = _read(root, "turbo", GPU, gpu, plan)
    rebuilt, b = asyncio.run(_cuda(root, keys, jobs, plan["identity"], stored))
    require(stored == rebuilt, "ft69_replay")
    reads = {o: {k: dict(b[o][k], parakeet=a[o][k]) for k in keys} for o in ORDERS}
    outcomes = _routing(binary, pin, reads)
    table = scoring.report(*data[:4], reads, outcomes)
    return {SCORE[0]: encode(table), SCORE[1]: encode(outcomes)}


def run(root, binary, pin, kind, *, preflight=False, verify=None, join=None):
    folder = _folder(root, kind)
    require(
        type(preflight) is bool
        and (verify is None or (not preflight and identity.digest(verify)))
        and (
            join is None
            if kind != "report"
            else type(join) is tuple
            and len(join) == 4
            and isinstance(join[0], Path)
            and all(identity.digest(v) for v in join[1:])
        ),
        "ft69_mode",
    )
    if verify is None and not preflight:
        require(not os.path.lexists(folder), "ft69_new")
    (node, weights, stamp), plan = _metadata(root, binary, pin)
    data = phase.load(root)
    keys, jobs, body, pairs = _layout(data)
    plan["schedule"] = sha(encode([(k, v) for k, v, _ in jobs]))
    header = plan
    if join is not None:
        router._target(*join[:2])
        header = dict(plan, router=join[1], verifier=join[2], turbo=join[3])
    names = dict(verifier=CPU, turbo=GPU, report=SCORE)[kind]
    cached = None if verify is None else _read(root, kind, names, verify, header)
    if not preflight:
        if kind == "verifier":
            files = (
                dict(zip(CPU, _other(root, binary, body, stamp), strict=True))
                if cached is None
                else cached
            )
            _cpu_readings(files, pairs)
        elif kind == "turbo":
            files, _ = asyncio.run(_cuda(root, keys, jobs, plan["identity"], cached))
        else:
            files = _report(root, plan, keys, jobs, pairs, data, join)
    (after, new_weights, final), current = _metadata(root, binary, pin)
    # FT64 reconstructed the sealed corpus before the series. Check all
    # backing bytes, timestamps, the observed schedule and loaded files again.
    later, done, _, _ = _layout(data)
    current["schedule"] = sha(encode([(k, v) for k, v, _ in done]))
    require(
        later == keys
        and os.path.samestat(node, after)
        and new_weights == weights
        and final == stamp
        and encode(plan) == encode(current),
        "ft69_changed",
    )
    if preflight:
        return sha(encode(dict(header, stage=kind)))
    require(cached is None or cached == files, "ft69_result")
    return _store(root, kind, names, header, files, verify)


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("binary", type=Path)
    parser.add_argument("pin")
    parser.add_argument("kind", choices=("verifier", "turbo", "report"))
    parser.add_argument(
        "--join", nargs=4, metavar=("ROUTER", "BINARY_SHA", "CPU_SHA", "GPU_SHA")
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--verify")
    args = parser.parse_args(argv)
    previous = logging.root.manager.disable
    try:
        logging.disable(max(previous, logging.CRITICAL))
        join = None if not args.join else (Path(args.join[0]), *args.join[1:])
        print(
            run(
                args.root,
                args.binary,
                args.pin,
                args.kind,
                preflight=args.preflight,
                verify=args.verify,
                join=join,
            )
        )
        return 0
    except KeyboardInterrupt:
        return 130
    except subprocess.TimeoutExpired:
        print("ft69_timeout", file=sys.stderr)
    except exp.Invalid:
        print("ft69_invalid", file=sys.stderr)
    except Exception:
        print("ft69_failed", file=sys.stderr)
    finally:
        logging.disable(previous)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
