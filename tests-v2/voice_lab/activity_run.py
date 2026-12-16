"""AC5. Compare observed VAD gains with word errors, using synthetic cuts only."""

from __future__ import annotations

import importlib
import resource
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import activity_pcm as pcm
import activity_record as rec
import activity_score as score
import experiment as exp
import factor_reads as fa
import q17_tape as tape
import spanish_adapter_inputs as inputs
import trial_voice_parity_inputs as vad
import trial_voice_parity_score as check
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

PLAN = "a6da974364912c01ca4e67c19f70bd313fcd4b15f9c39edfc4635be23c7ef6d8"
VIEWS = "40b11839c6a3e91830d6335942445a23e68db112a8a5fa6fe23ad96be86d8b31"
VAD = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
TARGET = r"ac5-synthetic-[a-z0-9]{1,24}\.json"


def source(root):
    plan = exp.LAB / "ACTIVITY_READS.md"
    require(not plan.is_symlink() and exp.digest(plan) == PLAN, "ac5_protocol")
    require((pcm.LEVELS, pcm.PROFILES) == (rec.LEVELS, rec.PROFILES), "ac5_profiles")
    vad_path = root / "assets" / "models" / vad.MODEL
    require(sha(read(vad_path, 4 << 20)) == VAD, "ac5_model")
    worker = exp.ROOT / "workers/nexa-ml/src/nexa_ml"
    return dict(
        tape.source(),
        ac5=PLAN,
        worker={
            name: exp.digest(worker / name)
            for name in ("trial_voice.py", "whisper_slot.py", "offline.py")
        },
        versions=fa._packages(),
        silero=VAD,
        turbo=fa.si.TURBO,
    )


def engines(root):
    fa._environment()
    model, _ = fa._model(root)
    slot = fa._worker()
    module = importlib.import_module("nexa_ml.trial_voice")
    require(
        Path(module.__file__).resolve() == vad.WORKER / "nexa_ml/trial_voice.py",
        "ac5_worker",
    )
    engine = module.TrialVoice(root / "assets" / "models")
    import onnxruntime as ort

    def activity(x):
        result = check.counts(engine.evaluate(x, stop=lambda: False))
        vad.session(engine, ort)
        return list(result)

    def recognize(x):
        return fa._invoke(model, slot, x, "000")[0]["text"]

    return activity, recognize


def sample(calls):
    _, temp, _busy = values = fa._sample()
    result = [calls, *values, fa.recognize.gpu_mib()]
    rec.integer(result[-1], 1, 2**24)
    if temp >= 74:
        time.sleep(0.65)
    return result


def acquire(data, indices, activity, recognize):
    observed = {}
    samples = []
    calls = 0
    for name in rec.PASSES:
        observed[name] = rows = []
        for i, level, profile in rec.schedule(indices, name):
            if calls % rec.EVERY == 0:
                samples.append(sample(calls))
            if calls % 300 == 0:
                print(name, calls, file=sys.stderr, flush=True)
            x = pcm.variant(data.pcm[i], level, profile)
            digest = sha(x)
            cpu = time.process_time_ns()
            start = time.perf_counter_ns()
            counts = activity(x)
            split = time.perf_counter_ns()
            text = recognize(x)
            stop = time.perf_counter_ns()
            used = time.process_time_ns() - cpu
            require(digest == sha(x), "ac5_changed_pcm")
            if level == "native" and profile == "neutral":
                require(text == indices[i], "ac5_identity")
            rows.append(
                [
                    i,
                    level,
                    profile,
                    digest,
                    counts,
                    text,
                    split - start,
                    stop - split,
                    used,
                ]
            )
            calls += 1
    samples.append(sample(calls))
    return observed, samples


def close_inputs(root, data, origin, stamps):
    closing = inputs.evaluation(root)
    require(
        source(root) == origin
        and fa.si.weights(root) == stamps
        and closing.keys == data.keys
        and encode(closing.rows) == encode(data.rows)
        and pcm.inventory(data) == pcm.inventory(closing),
        "ac5_drift",
    )


def assemble(origin, data, indices, rows, samples, usage):
    frames = {i: data.pcm[i].size // 1280 for i in indices}
    digests, activity, readings, resources = rec.analyze(indices, frames, rows, samples)
    schedule = rec.schedule(indices, "forward")
    ordered = [digests[i][level][profile] for i, level, profile in schedule]
    require(
        sha(encode(ordered)) == VIEWS and len(set(ordered)) == len(ordered),
        "ac5_variants",
    )
    require(
        type(usage) is dict
        and set(usage) == {"total_ns", "load_ns", "peak_rss_kib", "process_ns"},
        "ac5_usage",
    )
    for v in usage.values():
        rec.integer(v)
    require(
        usage["total_ns"]
        >= usage["load_ns"]
        + sum(
            row[k]["total_ns"]
            for row in resources["latency"].values()
            for k in ("activity", "decoder")
        )
        and usage["process_ns"]
        >= sum(row["process_ns"] for row in resources["latency"].values()),
        "ac5_usage",
    )
    report = score.summarize(data.rows, readings, activity)
    require(report["production_authorized_by_report"] is False, "ac5_verdict")
    return dict(
        schema="nexa-ac5-synthetic-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        source=origin,
        inventory=pcm.META,
        views=VIEWS,
        configuration=dict(
            model=fa.nbest.MODEL,
            vad="cpu:1",
            device="cuda:0",
            precision="float16",
            language="es",
            beam=5,
            cell="000",
        ),
        usage=usage,
        observations=rows,
        samples=samples,
        measurements=resources,
        comparison=report,
    )


def run(root, out, verify=None):
    prior = tape.location(root, out, TARGET, verify)
    origin = source(root)
    stamps = fa.si.weights(root)
    data = inputs.evaluation(root)
    indices = pcm.inventory(data)
    if prior is None:
        start = time.perf_counter_ns()
        cpu = time.process_time_ns()
        with redirect_stdout(sys.stderr):
            functions = engines(root)
            loading = time.perf_counter_ns() - start
            rows, samples = acquire(data, indices, *functions)
        usage = dict(
            total_ns=time.perf_counter_ns() - start,
            load_ns=loading,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            process_ns=time.process_time_ns() - cpu,
        )
    else:
        saved = parse(prior)
        fields = ("observations", "samples", "usage")
        require(all(k in saved for k in fields), "ac5_records")
        rows, samples, usage = (saved[k] for k in fields)
    raw = encode(assemble(origin, data, indices, rows, samples, usage))
    require(len(raw) <= tape.LIMIT, "ac5_size")
    close_inputs(root, data, origin, stamps)
    if prior is None:
        publish(out, raw)
        pin = sha(raw)
    else:
        require(prior == raw, "ac5_recompute")
        pin = verify
    require(tape.location(root, out, TARGET, pin) == raw, "ac5_published")
    return pin


def main(argv=None):
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", type=Path)
    parser.add_argument("label")
    parser.add_argument("--verify")
    args = parser.parse_args(argv)
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        print(run(args.root, args.root / (args.label + ".json"), args.verify))
        return 0
    except Exception as e:
        public = {
            "ac5_model",
            "ac5_variants",
            "ac5_order_drift",
            "ac5_size",
            "ac5_identity",
            "ac5_drift",
            "ac5_counts",
            "ac5_usage",
            "ac5_recompute",
            "ac5_protocol",
            "ac5_worker",
            "ac5_measurement",
            "ac5_published",
            "fa1_environment",
            "fa1_telemetry",
            "fa1_preflight",
            "fa1_gpu_budget",
            "fa1_version",
            "ac4_empty",
            "ac4_session",
            "ac4_threading",
        }
        code = str(e) if type(e) is exp.Invalid and str(e) in public else "ac5_invalid"
        print(code, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
