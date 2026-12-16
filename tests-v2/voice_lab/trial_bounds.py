"""AC6. Compare synthetic endpoint evidence against a pinned double read of AC5."""

from contextlib import redirect_stdout
from importlib import metadata
from pathlib import Path
import resource
import sys
import time

import activity_run as ac5
import experiment as exp
import q17_tape as tape
import trial_bounds_score as score
import trial_bounds_signal as signal
from boundary_audit import read
from experiment import require
from fresh_bank import publish
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

TARGET = r"ac6-edges-[a-z0-9]{1,24}\.json"
PLAN = "c49fdcbc902be64a3eff3121e31ad77f86239e47e955fd8f4e2e91b801ff3b23"
WORKER = {
    "trial_voice.py": "c4294b1d432157280c0e4cea720da4d1235c17b2a5dcefd5c8a8e248860a24ec",
    "offline.py": "629455a51970a1bc5007c07771526085688883fd15f8afc3ea5ab8c10a8efb8e",
}
AC5_FILE = "ac5-synthetic-rc48ac5r1.json"
AC5_GIT = "0cc619599076b4803f55667f553b28762c6036a5"
AC5_PIN = "8b9284f956876e6a9c0f56022f3bc868c2351ea7721d8e95110ce252b4dccb50"
VERSIONS = {"numpy": "2.5.5", "onnxruntime": "1.32.0"}


def origin(root):
    plan = exp.LAB / "TRIAL_BOUNDS.md"
    require(not plan.is_symlink() and exp.digest(plan) == PLAN, "ac6_plan")
    worker = signal.vad.WORKER / "nexa_ml"
    for key, pin in WORKER.items():
        path = worker / key
        require(
            path == path.resolve(strict=True) and exp.digest(path) == pin, "ac6_worker"
        )
    require({k: metadata.version(k) for k in VERSIONS} == VERSIONS, "ac6_packages")
    path = root / "assets" / "models" / signal.vad.MODEL
    model = read(path, 4 << 20)
    require(sha(model) == ac5.VAD, "ac6_model")
    source = dict(
        tape.source(),
        ac6=PLAN,
        ac5_seal=AC5_PIN,
        ac5_git=AC5_GIT,
        worker=WORKER,
        versions=VERSIONS,
        silero=ac5.VAD,
        inventory=ac5.pcm.META,
        variants=ac5.VIEWS,
    )
    return source, model


def evidence(root):
    raw = tape.location(root, root / AC5_FILE, ac5.TARGET, AC5_PIN)
    old = parse(raw)
    require(
        old["source"]["git"] == AC5_GIT
        and old["source"]["silero"] == ac5.VAD
        and old["synthetic_only"] is True
        and old["production_authorized_by_report"] is False,
        "ac6_predecessor",
    )
    data = ac5.inputs.evaluation(root)
    indices = ac5.pcm.inventory(data)
    args = [old[k] for k in ("observations", "samples", "usage")]
    require(raw == encode(ac5.assemble(old["source"], data, indices, *args)), "ac6_ac5")
    frames = {i: data.pcm[i].size // 1280 for i in indices}
    hashes, counts, readings, _ = ac5.rec.analyze(indices, frames, *args[:2])
    return data, indices, hashes, counts, readings


def close(root, source, data, indices):
    other = ac5.inputs.evaluation(root)
    require(
        origin(root)[0] == source
        and data.keys == other.keys
        and encode(data.rows) == encode(other.rows)
        and indices == ac5.pcm.inventory(other) == ac5.pcm.inventory(data),
        "ac6_drift",
    )
    tape.location(root, root / AC5_FILE, ac5.TARGET, AC5_PIN)


def assemble(source, dataset, runs, usage):
    data, indices, hashes, counts, readings = dataset
    bounds, costs = score.analyze(indices, hashes, counts, runs)
    require(
        type(usage) is dict
        and set(usage) == {"process_ns", "elapsed_ns", "peak_rss_kib"},
        "ac6_usage",
    )
    for value in usage.values():
        ac5.rec.integer(value)
    require(
        usage["elapsed_ns"]
        >= sum(t["total"] for row in costs.values() for t in row.values()),
        "ac6_time",
    )
    return dict(
        schema="nexa-ac6-edges-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        source=source,
        configuration=dict(
            cpu_threads=1,
            device="cpu",
            window=512,
            context=64,
            frame=1280,
            rate=16000,
            gate=0.5,
            strong_gate=0.006,
            decoder_calls=0,
        ),
        observations=runs,
        measurements=costs,
        usage=usage,
        parity=dict(views=len(bounds), checks=len(bounds) * len(runs), drift=0),
        levels=score.summarize(data.rows, readings, counts, bounds),
    )


def run(root, out, verify=None):
    prior = tape.location(root, out, TARGET, verify)
    source, model = origin(root)
    dataset = evidence(root)
    data, indices = dataset[:2]
    if prior is None:
        begin = time.perf_counter_ns()
        cpu = time.process_time_ns()
        with redirect_stdout(sys.stderr):
            runs = signal.acquire(root, data, indices, model)
        usage = dict(
            elapsed_ns=time.perf_counter_ns() - begin,
            process_ns=time.process_time_ns() - cpu,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
    else:
        saved = parse(prior)
        runs, usage = saved["observations"], saved["usage"]
    raw = encode(assemble(source, dataset, runs, usage))
    require(len(raw) <= tape.LIMIT, "ac6_size")
    close(root, source, data, indices)
    if prior is None:
        publish(out, raw)
    else:
        require(raw == prior, "ac6_recompute")
    pin = sha(raw)
    require(tape.location(root, out, TARGET, pin) == raw, "ac6_publication")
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
            "ac6_plan",
            "ac6_worker",
            "ac6_packages",
            "ac6_model",
            "ac6_predecessor",
            "ac6_ac5",
            "ac6_oracle",
            "ac6_summary",
            "ac6_binding",
            "ac6_usage",
            "ac6_time",
            "ac6_reordering",
            "ac6_size",
            "ac6_recompute",
            "ac6_publication",
            "ac6_drift",
            "ac4_cpu_environment",
            "ac4_worker",
            "ac4_empty",
            "ac4_session",
            "q17_pin",
            "q17_existing",
        }
        reason = (
            str(e) if type(e) is exp.Invalid and str(e) in public else "ac6_invalid"
        )
        print(reason, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
