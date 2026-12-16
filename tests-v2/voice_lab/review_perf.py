"""RW6. Sequential CPU review benchmark over a sealed synthetic tune subset."""

from __future__ import annotations

import os
import re
import resource
import stat
import subprocess
import sys
import time
from pathlib import Path

import experiment as exp
import recognize
import review_perf_inputs as inp
import review_perf_score as score
from experiment import Invalid, require
from fresh_bank import publish
from phase_repeat_inputs import parse
from verifier_io import encode, sha


def threads(process):
    hz = os.sysconf("SC_CLK_TCK")
    return {r.id: round(hz * (r.user_time + r.system_time)) for r in process.threads()}


def measure(process, action):
    before = process.memory_info().rss
    first = threads(process)
    wall = time.perf_counter_ns()
    cpu = time.process_time_ns()
    caller = time.thread_time_ns()
    value = action()
    caller = time.thread_time_ns() - caller
    cpu = time.process_time_ns() - cpu
    wall = time.perf_counter_ns() - wall
    last = threads(process)
    common = first.keys() & last.keys()
    ticks = [last[i] - first[i] for i in common if last[i] != first[i]]
    return value, dict(
        wall_ns=wall,
        cpu_ns=cpu,
        caller_ns=caller,
        before_bytes=before,
        after_bytes=process.memory_info().rss,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        threads_before=len(first),
        threads_after=len(last),
        common=len(common),
        thread_ticks=sorted(ticks, reverse=True),
    )


def decode(process, signals, n, transcribe):
    def call(index):
        pcm = signals[index]
        digest = recognize.pcm_digest(pcm)
        result, usage = measure(process, lambda: transcribe(pcm))
        require(
            result.model_id == "whisper-large-v3-int8-cpu"
            and digest == recognize.pcm_digest(pcm),
            "rw6_decode",
        )
        scores = [result.compression_ratio, result.avg_logprob, result.no_speech_prob]
        return dict(
            index=index,
            pcm_sha256=digest,
            text_sha256=sha(result.text.encode("utf8")),
            scores=scores,
            worker_ms=result.latency_ms,
            **score.fingerprints(scores),
            **usage,
        )

    return call(inp.WARM), [call(i) for i in inp.indices(n)]


def worker():
    """Child entry. Accept no audio, model names or arbitrary decoder options."""
    root, n, pin = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    require(
        sys.platform == "linux"
        and 0 <= n < len(inp.RUNS)
        and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "rw6_platform",
    )
    os.nice(max(0, 10 - os.nice(0)))
    plan, signals, _, known = inp.bind(root)
    require(known == pin, "rw6_plan")
    from nexa_ml import offline, review, whisper_slot

    for mod in (offline, review, whisper_slot):
        require(
            Path(mod.__file__).resolve()
            == inp.WORKER / "nexa_ml" / (mod.__name__.split(".")[-1] + ".py"),
            "rw6_import",
        )
    offline.assert_offline_effective()
    import psutil
    from faster_whisper import WhisperModel

    offline.assert_offline_effective()
    process = psutil.Process()
    nice = process.nice()
    affinity = len(os.sched_getaffinity(0))
    count = inp.RUNS[n]
    opts = review.ReviewWhisper.options(
        language="es", beam_size=1, initial_prompt="", hotwords=""
    )
    require(
        opts == whisper_slot.TranscribeOptions("es", 1, False, None, None),
        "rw6_options",
    )

    def load():
        models = root / "assets/models"
        if count == 4:
            return review.review_loader(str(models), offline=True)()
        return WhisperModel(
            str(models / inp.MODEL),
            device="cpu",
            compute_type="int8",
            cpu_threads=count,
            num_workers=1,
            local_files_only=True,
        )

    model, usage = measure(process, load)
    try:
        backend = model.model.compute_type
        require(
            model.model.device == "cpu" and backend in ("int8", "int8_float32"),
            "rw6_backend",
        )
        warm, calls = decode(
            process,
            signals,
            n,
            lambda pcm: whisper_slot.transcribe_blocking(
                model, pcm, opts, review.REVIEW_MODEL_ID
            ),
        )
        require(
            process.nice() == nice and len(os.sched_getaffinity(0)) == affinity,
            "rw6_runtime",
        )
        block = dict(
            ordinal=n,
            threads=count,
            nice=nice,
            affinity=affinity,
            backend=backend,
            load=usage,
            warmup=warm,
            calls=calls,
        )
        score.validate(block, n, plan["grid"])
    finally:
        model.model.unload_model()
    sys.stdout.buffer.write(encode(block))


def run_child(root, n, pin):
    env = exp.environment()
    env.update(
        OPENBLAS_NUM_THREADS="1",
        BLIS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONNOUSERSITE="1",
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "from review_perf import worker; worker()",
            str(root),
            str(n),
            pin,
        ],
        cwd=exp.LAB,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=1200,
        check=True,
    )
    block = parse(proc.stdout)
    require(encode(block) == proc.stdout, "rw6_native_output")
    return block


def report(plan, pin, blocks):
    return dict(
        schema="nexa-synthetic-review-perf-v1",
        production_authorized_by_report=False,
        plan=plan,
        plan_sha256=pin,
        blocks=blocks,
        summary=score.summarize(blocks, plan["grid"]),
    )


def run(root, output, *, verify=None, preflight=False):
    require(
        output.parent == root
        and output == exp.outside(output)
        and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}\.json", output.name)
        and (verify is not None or not output.exists()),
        "rw6_output",
    )
    plan, _, recheck, pin = inp.bind(root)
    if verify is not None:
        require(
            re.fullmatch("[0-9a-f]{64}", verify)
            and stat.S_IMODE(output.lstat().st_mode) == 0o600,
            "rw6_receipt",
        )
        files = inp.sm._Files()
        raw = files.read(output, verify)
        require(raw == encode(report(plan, pin, parse(raw)["blocks"])), "rw6_summary")
        recheck()
        files.verify()
        return verify
    if preflight:
        recheck()
        return pin
    print("RW6_PLAN", pin, flush=True)
    blocks = []
    for n in range(len(inp.RUNS)):
        block = run_child(root, n, pin)
        score.validate(block, n, plan["grid"])
        blocks.append(block)
        print("RW6_DONE", n + 1, flush=True)
    raw = encode(report(plan, pin, blocks))
    recheck()
    publish(output, raw)
    return sha(raw)


def main():
    p = exp.Parser(description=__doc__, allow_abbrev=False)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify")
    mode.add_argument("--preflight", action="store_true")
    args = p.parse_args()
    try:
        pin = run(**vars(args))
    except Invalid as error:
        print("RW6", str(error), file=sys.stderr)
        return 1
    except Exception:
        print("RW6: ensayo incompleto o insumos inválidos", file=sys.stderr)
        return 1
    print(pin)
    return 0


if __name__ == "__main__":
    sys.exit(main())
