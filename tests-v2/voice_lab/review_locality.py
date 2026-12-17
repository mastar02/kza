"""RW13. Sequential, offline locality trial over the locked RW6 synthetic cuts."""

import os
import re
import stat
import subprocess
import sys
from pathlib import Path

import experiment as exp
import review_locality_boot as boot
import review_locality_inputs as inp
import review_locality_score as score
import review_perf as rw6
from experiment import require
from fresh_bank import publish
from phase_repeat_inputs import parse
from verifier_io import encode, sha


class Audit:
    """RW6 samples threads on both sides of each timer. Check only our own."""

    def __init__(self, process, cpus):
        require(process.pid == os.getpid(), "rw13_process")
        self.process = process
        self.allowed = set(cpus)
        self.checks = []

    def memory_info(self):
        return self.process.memory_info()

    def threads(self):
        rows = self.process.threads()
        tids = {row.id for row in rows}
        require(len(tids) == len(rows) and self.process.pid in tids, "rw13_threads")
        for tid in tids:
            require(
                os.getpriority(os.PRIO_PROCESS, tid) == 13
                and os.sched_getaffinity(tid) == self.allowed,
                "rw13_thread_policy",
            )
        self.checks.append(len(rows))
        return rows


def child(directory, n, pin):
    """Only review_locality_boot invokes this in the already restricted child."""
    root = Path(directory)
    spec = boot.job(n)
    mask = sorted(os.sched_getaffinity(0))
    require(
        sys.platform == "linux"
        and mask == spec["cpus"]
        and os.getpriority(os.PRIO_PROCESS, 0) == 13
        and boot.FIXED.items() <= os.environ.items()
        and not any(k.startswith(boot.STRIP) for k in os.environ),
        "rw13_child",
    )
    plan, signals, recheck, known = inp.bind(root)
    require(pin == known, "rw13_plan")

    from nexa_ml import offline, review, whisper_slot

    for mod in (offline, review, whisper_slot):
        name = mod.__name__.split(".")[-1] + ".py"
        require(
            Path(mod.__file__).resolve() == inp.rw6.WORKER / "nexa_ml" / name,
            "rw13_import",
        )
    offline.assert_offline_effective()
    import psutil
    import faster_whisper  # noqa: F401 - same pre-load boundary as RW6

    offline.assert_offline_effective()
    opts = review.ReviewWhisper.options(
        language="es", beam_size=1, initial_prompt="", hotwords=""
    )
    require(
        opts == whisper_slot.TranscribeOptions("es", 1, False, None, None),
        "rw13_options",
    )
    meter = Audit(psutil.Process(), mask)
    models = root / "assets/models"
    model, usage = rw6.measure(
        meter, lambda: review.review_loader(str(models), offline=True)()
    )
    try:
        backend = model.model.compute_type
        require(
            model.model.device == "cpu" and backend in ("int8", "int8_float32"),
            "rw13_backend",
        )
        warm, calls = rw6.decode(
            meter,
            signals,
            spec["rw6_ordinal"],
            lambda pcm: whisper_slot.transcribe_blocking(
                model, pcm, opts, review.REVIEW_MODEL_ID
            ),
        )
        perf = dict(
            ordinal=spec["rw6_ordinal"],
            threads=4,
            nice=meter.process.nice(),
            affinity=len(os.sched_getaffinity(0)),
            backend=backend,
            load=usage,
            warmup=warm,
            calls=calls,
        )
        record = score.receipt(n, pin, perf, mask, meter.checks)
        score.validate(record, n, plan["rw6"]["grid"], pin)
    finally:
        model.model.unload_model()
    recheck()
    sys.stdout.buffer.write(encode(record))


def launch(root, n, pin):
    env = {k: v for k, v in exp.environment().items() if not k.startswith(boot.STRIP)}
    env.update(boot.FIXED)
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-S",
            str(exp.LAB / "review_locality_boot.py"),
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
    record = parse(proc.stdout)
    require(encode(record) == proc.stdout, "rw13_output")
    return record


def report(plan, pin, records):
    return dict(
        schema="nexa-synthetic-review-locality-v1",
        production_authorized_by_report=False,
        plan=plan,
        plan_sha256=pin,
        records=records,
        summary=score.summarize(records, plan["rw6"]["grid"], pin),
    )


def parent():
    require(
        sys.platform == "linux"
        and os.sched_getaffinity(0) == set(boot.FREE)
        and os.getpriority(os.PRIO_PROCESS, 0) <= 13,
        "rw13_parent",
    )


def run(root, output, *, verify=None, preflight=False):
    require(
        output.parent == root
        and output == exp.outside(output)
        and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}\.json", output.name)
        and (verify is not None or not os.path.lexists(output)),
        "rw13_location",
    )
    parent()
    plan, _, recheck, pin = inp.bind(root)
    if verify is not None:
        require(
            re.fullmatch("[0-9a-f]{64}", verify)
            and stat.S_IMODE(output.lstat().st_mode) == 0o600,
            "rw13_seal",
        )
        files = inp.rw6.sm._Files()
        raw = files.read(output, verify)
        expected = report(plan, pin, parse(raw)["records"])
        require(raw == encode(expected), "rw13_replay")
        recheck()
        files.verify()
        return verify
    if preflight:
        recheck()
        return pin
    print("RW13_PLAN", pin, file=sys.stderr, flush=True)
    records = []
    for n in range(len(boot.SCHEDULE)):
        record = launch(root, n, pin)
        score.validate(record, n, plan["rw6"]["grid"], pin)
        records.append(record)
        print("RW13_DONE", n + 1, file=sys.stderr, flush=True)
    raw = encode(report(plan, pin, records))
    recheck()
    parent()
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
    except exp.Invalid as error:
        print("RW13", str(error), file=sys.stderr)
        return 1
    except Exception:
        print("RW13 unavailable", file=sys.stderr)
        return 1
    print(pin)
    return 0


if __name__ == "__main__":
    sys.exit(main())
