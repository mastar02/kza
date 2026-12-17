"""RC3. Replay a frozen synthetic corpus through the offline CPU review loader."""

import os
import re
import resource
import sys
import time
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from pathlib import Path

import experiment as exp
import recognize
import review_locality_boot as boot
from experiment import require

ERRORS = set(boot.FAILURES.values()) | set(
    """
    rc3_startup rc3_policy rc3_root rc3_private rc3_location rc3_mode
    rc3_reference rc3_revision rc3_plan_parity rc3_free rc3_free_parity
    rc3_protocol rc3_condition rc3_label rc3_grid rc3_views rc3_pcm rc3_length
    rc3_drift rc3_import rc3_options rc3_backend rc3_model rc3_quality
    rc3_order rc3_read rc3_anchor rc3_ledger rc3_usage rc3_threads
    rc3_cases rc3_replay rc3_output rw13_seal rw13_parent
""".split()
)


def policy():
    import pwd

    require(
        sys.platform == "linux"
        and pwd.getpwuid(os.getuid()).pw_name == "yo"
        and os.geteuid() == os.getuid()
        and os.sched_getaffinity(0) == set(boot.FREE)
        and os.getpriority(os.PRIO_PROCESS, 0) == 13
        and boot.FIXED.items() <= os.environ.items()
        and not any(k.startswith(boot.STRIP) for k in os.environ),
        "rc3_policy",
    )


def startup():
    # Restart this interpreter without site hooks before importing numeric
    # libraries. Match the RW13 free mask, never change another process.
    require(
        __name__ == "__main__"
        and sys.platform == "linux"
        and os.sched_getaffinity(0) == set(boot.FREE),
        "rc3_startup",
    )
    if not sys.flags.no_site:
        for k in list(os.environ):
            if k.startswith(boot.STRIP):
                del os.environ[k]
        os.environ.update(boot.FIXED)
        os.execv(sys.executable, [sys.executable, "-B", "-S", *sys.argv])
    require(
        sys.flags.no_site
        and sys.flags.dont_write_bytecode
        and len(os.listdir("/proc/self/task")) == 1
        and not {"numpy", "ctranslate2", "faster_whisper", "nexa_ml"}
        & sys.modules.keys(),
        "rc3_startup",
    )
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    nice = os.getpriority(os.PRIO_PROCESS, 0)
    if nice < 13:
        os.nice(13 - nice)
    policy()
    import site

    site.main()
    policy()
    # Check the package origin in preflight too, without importing its loader.
    from importlib.util import find_spec

    package = find_spec("nexa_ml")
    require(
        package is not None
        and package.origin
        and Path(package.origin).resolve()
        == exp.ROOT / "workers/nexa-ml/src/nexa_ml/__init__.py",
        "rc3_import",
    )


@contextmanager
def quiet():
    """No worker text, native diagnostics or paths in the report channel."""
    with open(os.devnull, "w", encoding="utf-8") as sink:
        sys.stdout.flush()
        sys.stderr.flush()
        out, err = os.dup(1), os.dup(2)
        try:
            os.dup2(sink.fileno(), 1)
            os.dup2(sink.fileno(), 2)
            with redirect_stdout(sink), redirect_stderr(sink):
                yield
        finally:
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            finally:
                os.dup2(out, 1)
                os.dup2(err, 2)
                os.close(out)
                os.close(err)


def read(job, signals, plan, meter, transcribe):
    import review_peak_inputs as inp
    import review_peak_score as score
    import review_perf as perf
    from verifier_io import sha

    run, index, level, arm = job
    start, cpu = time.perf_counter_ns(), time.process_time_ns()
    pcm, gain = inp.prepare(signals[index], level, arm)
    prep_cpu = time.process_time_ns() - cpu
    prep_wall = time.perf_counter_ns() - start
    expected = plan["views"][index][level][arm]
    require(inp.signal.levels(pcm, gain) == expected, "rc3_pcm")
    result, usage = perf.measure(meter, lambda: transcribe(pcm))
    require(result.model_id == "whisper-large-v3-int8-cpu", "rc3_model")
    scores = [result.compression_ratio, result.avg_logprob, result.no_speech_prob]
    row = dict(
        run=run,
        index=index,
        level=level,
        arm=arm,
        pcm_sha256=recognize.pcm_digest(pcm),
        text=result.text,
        text_sha256=sha(result.text.encode()),
        scores=scores,
        worker_ms=result.latency_ms,
        prep_wall_ns=prep_wall,
        prep_cpu_ns=prep_cpu,
        **score.perf.fingerprints(scores),
        **usage,
    )
    score.validate_call(row, job, plan)
    return row


def measure(plan, signals, meter, loader, decode):
    import review_peak_inputs as inp
    import review_peak_score as score
    import review_perf as perf

    loaded = None

    def load():
        # Retain ownership if the final thread audit fails inside measure().
        nonlocal loaded
        loaded = loader()
        return loaded

    valid = False
    try:
        model, usage = perf.measure(meter, load)
        backend = model.model.compute_type
        require(
            model.model.device == "cpu"
            and backend in ("int8", "int8_float32")
            and backend == plan["reference"]["backend"],
            "rc3_backend",
        )
        calls = [
            read(job, signals, plan, meter, lambda pcm: decode(model, pcm))
            for job in inp.SCHEDULE
        ]
        block = dict(
            backend=backend,
            load=usage,
            calls=calls,
            checked_threads=meter.checks,
            cpus=sorted(os.sched_getaffinity(0)),
            nice=meter.process.nice(),
        )
        score.validate(plan, block)
        valid = True
        return block
    finally:
        if loaded is not None:
            try:
                loaded.model.unload_model()
            except (Exception, SystemExit):
                if valid:
                    raise


def worker(root, plan, signals):
    import review_locality as rw13
    import review_perf_inputs as rw6
    from nexa_ml import offline, review, whisper_slot

    for mod in (offline, review, whisper_slot):
        filename = mod.__name__.split(".")[-1] + ".py"
        require(
            Path(mod.__file__).resolve() == rw6.WORKER / "nexa_ml" / filename,
            "rc3_import",
        )
    offline.assert_offline_effective()
    import psutil
    import faster_whisper  # noqa: F401 - match the RW13 model load boundary

    offline.assert_offline_effective()
    opts = review.ReviewWhisper.options(
        language="es", beam_size=1, initial_prompt="", hotwords=""
    )
    require(
        opts == whisper_slot.TranscribeOptions("es", 1, False, None, None),
        "rc3_options",
    )
    meter = rw13.Audit(psutil.Process(), boot.FREE, psutil.Error)
    loader = review.review_loader(str(root / "assets/models"), offline=True)

    def decode(model, pcm):
        return whisper_slot.transcribe_blocking(
            model, pcm, opts, review.REVIEW_MODEL_ID
        )

    try:
        block = measure(plan, signals, meter, loader, decode)
    except review._UnsupportedBackend:
        raise exp.Invalid("rc3_backend") from None
    offline.assert_offline_effective()
    return block


def report(plan, cases, block):
    import review_peak_score as score
    from verifier_io import encode, sha

    return dict(
        schema="nexa-synthetic-review-peak-v1",
        production_authorized_by_report=False,
        independent_validation=False,
        plan=plan,
        plan_sha256=sha(encode(plan)),
        block=block,
        summary=score.summarize(plan, cases, block),
    )


def run(root, prior, output, *, preflight=False, verify=None):
    import review_peak_inputs as inp
    import review_locality as rw13
    from fresh_bank import publish
    from verifier_io import encode, sha

    require(not preflight or verify is None, "rc3_mode")
    require(
        output.parent == root
        and output != prior
        and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}\.json", output.name)
        and output == exp.outside(output)
        and (verify is not None or not os.path.lexists(output)),
        "rc3_location",
    )
    policy()
    plan, signals, cases, recheck = inp.bind(root, prior)
    pin = sha(encode(plan))
    if preflight:
        recheck()
        policy()
        return pin
    if verify is not None:
        files, raw = rw13._sealed(output, verify)
        document = rw13._object(raw, "rc3_replay")
        require(
            type(document) is dict
            and "block" in document
            and raw == encode(report(plan, cases, document["block"])),
            "rc3_replay",
        )
        recheck()
        files.verify()
        policy()
        return verify
    print("RC3_PLAN", pin, file=sys.stderr, flush=True)
    with quiet():
        block = worker(root, plan, signals)
    raw = encode(report(plan, cases, block))
    require(len(raw) <= 32 * 2**20, "rc3_output")
    recheck()
    policy()
    publish(output, raw)
    return sha(raw)


def main():
    parser = exp.Parser(description=__doc__, allow_abbrev=False)
    for field in ("root", "prior", "output"):
        parser.add_argument(field, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--verify")
    args = parser.parse_args()
    try:
        startup()
        pin = run(**vars(args))
    except exp.Invalid as error:
        code = error.args[0] if len(error.args) == 1 else None
        print(
            "RC3",
            code if type(code) is str and code in ERRORS else "unavailable",
            file=sys.stderr,
        )
        return 1
    except (Exception, SystemExit):
        print("RC3 unavailable", file=sys.stderr)
        return 1
    print(pin)
    return 0


if __name__ == "__main__":
    sys.exit(main())
