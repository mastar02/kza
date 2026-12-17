"""AC8: offline comparison of two fixed transformations on held synthetic cuts."""

from __future__ import annotations

import fcntl
import os
import re
import resource
import sys
import threading
import time
from contextlib import ExitStack, redirect_stderr, redirect_stdout, suppress
from pathlib import Path

import activity_pcm as pcm
import activity_record as counters
import activity_run as ac5
import experiment as exp
import factor_reads as fa
import q17_tape as tape
import spanish_adapter_inputs as inputs
import tempo_record as rec
from experiment import Invalid, require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

PLAN = "2cb1ff067e2bc898ab298685844197cd161becb364c90f3371b12b58c50f0790"
TARGET = r"ac8-synthetic-[a-z0-9]{1,24}\.json"
THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS")


def source(root):
    plan = exp.LAB / "TEMPO_AND_REVERB.md"
    require(not plan.is_symlink() and exp.digest(plan) == PLAN, "ac8_protocol")
    require(all(os.getenv(k) == "1" for k in THREADS), "ac8_blas")
    return dict(ac8=PLAN, **ac5.source(root))


def decoder(root):
    fa._environment()
    model, _ = fa._model(root)
    slot = fa._worker()
    return lambda x: fa._invoke(model, slot, x, "000")[0]["text"]


def acquire(data, indices, recognize, progress):
    calls, samples, passes = 0, [], {}
    for name in tape.PASSES:
        passes[name] = rows = []
        for i, profile in rec.schedule(indices, name):
            if calls % counters.EVERY == 0:
                samples.append(ac5.sample(calls))
            if calls % 150 == 0:
                print(name, calls, file=progress, flush=True)
            cpu = time.process_time_ns()
            start = time.perf_counter_ns()
            y, limited = rec.render(data.pcm[i], profile)
            transform = time.perf_counter_ns() - start
            digest = sha(y)
            start = time.perf_counter_ns()
            text = recognize(y)
            inference = time.perf_counter_ns() - start
            used = time.process_time_ns() - cpu
            require(sha(y) == digest, "ac8_mutation")
            require(profile != "neutral" or text == indices[i], "ac8_identity")
            rows.append(
                [i, profile, y.size, limited, digest, text, transform, inference, used]
            )
            calls += 1
    samples.append(ac5.sample(calls))
    return passes, samples


def _single_native_task():
    try:
        return sys.platform == "linux" and len(os.listdir("/proc/self/task")) == 1
    except OSError:
        return False


def _writer(stream, original, fd):
    try:
        return (
            stream is not None
            and stream is original
            and stream.fileno() == fd
            and stream.writable()
            and (fcntl.fcntl(fd, fcntl.F_GETFL) & os.O_ACCMODE)
            in (os.O_WRONLY, os.O_RDWR)
        )
    except (AttributeError, OSError, ValueError):
        return False


def _exclusive():
    return (
        __name__ == "__main__"
        and threading.current_thread() is threading.main_thread()
        and threading.active_count() == 1
        and _single_native_task()
        and _writer(sys.stdout, sys.__stdout__, 1)
        and _writer(sys.stderr, sys.__stderr__, 2)
    )


def _save(stack, fd):
    saved = os.dup(fd)
    try:
        writer = os.fdopen(saved, "w", encoding="utf-8")
    except (OSError, ValueError):
        with suppress(OSError):
            os.close(saved)
        raise
    return stack.enter_context(writer)


def _private_console(stack):
    """Claim standard descriptors only for this dedicated CLI process.

    The saved handles are non-inheritable and carry only the final digest,
    closed diagnostics and schedule counters. Never restore 1 or 2: native
    libraries can still have workers or flush output at interpreter exit.
    """
    require(_exclusive(), "ac8_process")
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        output = _save(stack, 1)
        progress = _save(stack, 2)
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
    except (OSError, ValueError):
        raise Invalid("ac8_process") from None
    return output, progress


def _isolated():
    if not _exclusive():
        return False
    try:
        null = os.stat(os.devnull)
        return all(os.path.samestat(os.fstat(fd), null) for fd in (1, 2))
    except OSError:
        return False


def collect(root, data, indices, progress=None):
    require(_isolated(), "ac8_process")
    start = time.perf_counter_ns()
    cpu = time.process_time_ns()
    if progress is None:
        progress = sys.stderr
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        recognize = decoder(root)
        loading = time.perf_counter_ns() - start
        passes, samples = acquire(data, indices, recognize, progress)
    return (
        passes,
        samples,
        dict(
            load_ns=loading,
            wall_ns=time.perf_counter_ns() - start,
            process_ns=time.process_time_ns() - cpu,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        ),
    )


def comparison(rows, readings):
    import tempo_score

    return tempo_score.summarize(rows, readings)


def report(origin, data, indices, pin, observations, samples, usage):
    readings, stats = rec.validate(data, indices, pin, observations, samples, usage)
    summary = comparison(data.rows, readings)
    require(
        type(summary) is dict
        and summary.get("production_authorized_by_report") is False
        and summary.get("synthetic_only") is True
        and summary.get("independent_validation") is False,
        "ac8_verdict",
    )
    return encode(
        dict(
            schema="nexa-ac8-synthetic-v1",
            source=origin,
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            input_inventory=pcm.META,
            signals_sha256=pin,
            configuration=dict(
                profiles=list(rec.PROFILES),
                model=fa.nbest.MODEL,
                cell="000",
                language="es",
                beam=5,
                device="cuda:0",
                precision="float16",
                cpu_threads=2,
                blas_threads=1,
            ),
            observations=observations,
            samples=samples,
            usage=usage,
            measurements=stats,
            comparison=summary,
        )
    )


def run(root, label, *, signals=None, verify=None, preflight=False, progress=None):
    require(type(label) is str and re.fullmatch(TARGET, label + ".json"), "ac8_target")
    out = root / (label + ".json")
    require(
        (preflight and signals is None and verify is None)
        or (not preflight and type(signals) is str and tape.PIN.fullmatch(signals)),
        "ac8_mode",
    )
    prior = tape.location(root, out, TARGET, verify)
    origin = source(root)
    stamps = fa.si.weights(root)
    data = inputs.evaluation(root)
    indices = pcm.inventory(data)

    def unchanged():
        closing = inputs.evaluation(root)
        require(
            source(root) == origin
            and fa.si.weights(root) == stamps
            and data.keys == closing.keys
            and encode(data.rows) == encode(closing.rows)
            # inventory rebuilds the PCM digests and checks them against keys.
            and pcm.inventory(data) == indices == pcm.inventory(closing),
            "ac8_drift",
        )

    # Check the signed schedule before spending GPU time, then require
    # the actual inferences to cover precisely those signals.
    pin = rec.fingerprint(data, indices)
    if preflight:
        unchanged()
        return pin
    require(pin == signals, "ac8_signals")

    if prior is None:
        records = collect(root, data, indices, progress)
    else:
        saved = parse(prior)
        keys = ("observations", "samples", "usage")
        require(all(k in saved for k in keys), "ac8_records")
        records = tuple(saved[k] for k in keys)
    raw = report(origin, data, indices, signals, *records)
    require(len(raw) <= tape.LIMIT, "ac8_size")
    unchanged()
    if prior is None:
        publish(out, raw)
    else:
        require(raw == prior, "ac8_recompute")
    pin = sha(raw)
    require(tape.location(root, out, TARGET, pin) == raw, "ac8_published")
    return pin


PUBLIC = frozenset(
    """
ac8_protocol ac8_blas ac8_mode ac8_target ac8_signals ac8_passes ac8_schedule ac8_pcm ac8_profile ac8_process
ac8_identity ac8_repeat ac8_digest ac8_text ac8_length ac8_row ac8_usage ac8_size
ac8_mutation ac8_drift ac8_recompute ac8_verdict ac8_copy ac8_records ac8_published ac8_score
ac5_samples ac5_measurement ac5_inventory ac5_pcm ac5_protocol
q17_pin q17_existing q17_location q17_private fa1_gpu_budget fa1_environment
fa1_preflight fa1_telemetry fa1_version fa1_model
""".split()
)


def main(argv=None):
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("label")
    p.add_argument("--signals")
    p.add_argument("--verify")
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args(argv)
    with ExitStack() as stack:
        output, progress = sys.stdout, sys.stderr
        # print(file=None) falls back to stdout. Never send a diagnostic
        # to the digest stream when stderr was absent or is unusable.
        if progress is None or (
            __name__ == "__main__" and not _writer(progress, sys.__stderr__, 2)
        ):
            return 1
        try:
            require(
                output is not None
                and (__name__ != "__main__" or _writer(output, sys.__stdout__, 1)),
                "ac8_process",
            )
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            if __name__ == "__main__" and not args.preflight and args.verify is None:
                output, progress = _private_console(stack)
            print(run(**vars(args), progress=progress), file=output, flush=True)
        except (Exception, SystemExit) as error:
            code = (
                error.args[0]
                if isinstance(error, Invalid) and len(error.args) == 1
                else None
            )
            with suppress(OSError, ValueError):
                print(
                    code if type(code) is str and code in PUBLIC else "ac8_failed",
                    file=progress,
                    flush=True,
                )
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
