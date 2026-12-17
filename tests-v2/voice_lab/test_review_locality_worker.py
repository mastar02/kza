"""Exercise Linux-only contracts on doubles. Never change test-process policy."""

import io
import subprocess
import sys
from itertools import count
from types import SimpleNamespace as Obj

import pytest

import review_locality as app
import review_locality_boot as boot
import review_locality_inputs as inp
import review_locality_score as score
import test_review_perf as prior
from experiment import Invalid
from verifier_io import encode, sha


class ProcessError(Exception):
    """Stand-in for psutil.Error without importing a process inspector."""


def system(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    values = {root / "online": "0-47", root / "present": "0-47"}
    for i in range(48):
        cpu = root / f"cpu{i}"
        base = i % 24
        topo = cpu / "topology"
        values[topo / "physical_package_id"] = "0"
        values[topo / "core_id"] = str(base)
        values[topo / "thread_siblings_list"] = f"{base},{base + 24}"
        cache = cpu / "cache" / "index3"
        cache.mkdir(parents=True)
        first = 6 * (base // 6)
        values[cache / "level"] = "3"
        values[cache / "type"] = "Unified"
        values[cache / "shared_cpu_list"] = f"{first}-{first+5},{first+24}-{first+29}"
    monkeypatch.setattr(inp, "SYSFS", root)
    monkeypatch.setattr(inp, "sys", Obj(platform="linux"))
    monkeypatch.setattr(inp, "platform", Obj(machine=lambda: "x86_64"))
    monkeypatch.setattr(inp, "read", values.__getitem__)
    return values


@pytest.fixture
def historical_review(monkeypatch):
    # RW13 measures the pre-WN10 worker (review.py at ea1c8c80). Give
    # the simulated Linux host that one historical fingerprint. Neither
    # the real runner nor any other dependency may accept a substitute.
    worker = inp.rw6.WORKER / "nexa_ml" / "review.py"
    old = "74fa81af96339a9d5b71d01aed36dc28b66fe888882d07c5dafe36ab9845c8b3"
    assert inp.FROZEN["review.py"] == old
    digest = inp.exp.digest
    monkeypatch.setattr(
        inp.exp, "digest", lambda path: old if path == worker else digest(path)
    )
    return worker


def test_new_review_worker_cannot_reuse_the_prior_locality_experiment(monkeypatch):
    worker = inp.rw6.WORKER / "nexa_ml" / "review.py"
    assert inp.exp.digest(worker) != inp.FROZEN["review.py"]
    monkeypatch.setattr(
        inp, "topology", lambda: pytest.fail("worker must be checked first")
    )
    with pytest.raises(Invalid, match="^rw13_reference$"):
        inp.provenance()


def test_linux_topology_checked_on_every_logical_cpu_and_at_close(
    monkeypatch, tmp_path, historical_review
):
    values = system(monkeypatch, tmp_path)
    layout = inp.topology()
    assert layout["cores"] == list(range(24)) and layout["siblings"][23] == [23, 47]
    assert layout["l3"][0] == [0, 1, 2, 3, 4, 5, 24, 25, 26, 27, 28, 29]
    monkeypatch.setattr(
        inp.rw6, "bind", lambda _: (prior.PLAN, [], lambda: None, prior.PIN)
    )
    plan, _, recheck, pin = inp.bind(tmp_path)
    assert pin == sha(encode(plan))
    assert (
        plan["protocol_sha256"] == inp.PROTOCOL and plan["rw6_plan_sha256"] == prior.PIN
    )
    assert len(plan["jobs"]) == 12
    recheck()
    with monkeypatch.context() as drift:
        digest = inp.exp.digest
        drift.setattr(
            inp.exp,
            "digest",
            lambda path: "x" if path == historical_review else digest(path),
        )
        with pytest.raises(Invalid, match="^rw13_reference$"):
            recheck()
    for suffix, bad in (
        ("online", "0-46"),
        ("cpu47/topology/thread_siblings_list", "23,46"),
        ("cpu31/topology/physical_package_id", "1"),
        ("cpu27/topology/core_id", "17"),
        ("cpu5/cache/index3/type", "Data"),
        ("cpu8/cache/index3/level", "2"),
        ("cpu40/cache/index3/shared_cpu_list", "0-5,24-29"),
    ):
        key = inp.SYSFS / suffix
        original = values[key]
        values[key] = bad
        with pytest.raises(Invalid):
            recheck()
        values[key] = original
    for i in (0, 24):
        values[inp.SYSFS / f"cpu{i}/topology/core_id"] = "42"
    with pytest.raises(Invalid, match="rw13_drift"):
        recheck()


@pytest.mark.parametrize("value", ["", "0-3,3", "1-0", "-1", "0-48", "0,x", "3,0"])
def test_invalid_cpu_lists(value):
    with pytest.raises(Invalid):
        inp.cpulist(value)


@pytest.mark.parametrize(
    "value,expected",
    [
        ("0-x", "rw13_cpulist"),
        ("0-48", "rw13_cpu_range"),
        ("1,1", "rw13_duplicate_cpu"),
    ],
)
def test_sysfs_keeps_distinct_cpulist_failures(tmp_path, monkeypatch, value, expected):
    values = system(monkeypatch, tmp_path)
    values[inp.SYSFS / "online"] = value
    with pytest.raises(Invalid, match=f"^{expected}$"):
        inp.topology()


@pytest.mark.parametrize("name", ["REVIEW_LOCALITY.md", *inp.FROZEN])
def test_protocol_and_worker_hashes_are_checked_before_any_loader(
    monkeypatch, historical_review, name
):
    digest = inp.exp.digest
    monkeypatch.setattr(
        inp.exp, "digest", lambda path: "x" if path.name == name else digest(path)
    )
    reason = "protocol" if name == "REVIEW_LOCALITY.md" else "reference"
    with pytest.raises(Invalid, match=f"^rw13_{reason}$"):
        inp.provenance()


def startup(monkeypatch, n, nice):
    events = []
    fake = Obj(
        environ=dict(boot.FIXED),
        PRIO_PROCESS=0,
        allowed=set(boot.FREE),
        priority=nice,
        listdir=lambda path: [42],
    )

    def lower(increment):
        assert increment > 0
        events.append(("nice", increment))
        fake.priority += increment

    def restrict(pid, mask):
        assert pid == 0 and mask < fake.allowed
        events.append(("affinity", sorted(mask)))
        fake.allowed = mask

    fake.sched_getaffinity = lambda pid: fake.allowed
    fake.getpriority = lambda what, pid: fake.priority
    fake.sched_setaffinity = restrict
    fake.nice = lower
    monkeypatch.setattr(boot, "__name__", "__main__")
    monkeypatch.setattr(boot, "os", fake)
    monkeypatch.setattr(
        boot,
        "sys",
        Obj(
            platform="linux",
            flags=Obj(no_site=True),
            modules={},
            argv=["boot", "root", str(n), prior.PIN],
        ),
    )
    monkeypatch.setitem(sys.modules, "site", Obj(main=lambda: events.append("site")))
    monkeypatch.setattr(app, "child", lambda *args: events.append(args))
    return events


@pytest.mark.parametrize("n,nice", [(0, 13), (1, 0), (2, 13), (6, 10), (9, 5)])
def test_only_child_is_restricted_before_site_and_heavy_imports(monkeypatch, n, nice):
    events = startup(monkeypatch, n, nice)
    boot.main()
    expected = [] if nice == 13 else [("nice", 13 - nice)]
    if n:
        expected.append(("affinity", boot.job(n)["cpus"]))
    assert events == [*expected, "site", ("root", n, prior.PIN)]


def test_refuse_to_raise_priority_or_start_from_wrong_state(monkeypatch):
    for case in ("nice", "affinity", "thread", "import", "omp", "cuda", "parent"):
        events = startup(monkeypatch, 2, 14 if case == "nice" else 13)
        if case == "affinity":
            boot.os.allowed.remove(47)
        if case == "thread":
            boot.os.listdir = lambda _: [42, 43]
        if case == "import":
            boot.sys.modules["numpy"] = None
        if case == "omp":
            boot.os.environ["OMP_PROC_BIND"] = "true"
        if case == "cuda":
            boot.os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        if case == "parent":
            boot.sys.flags.no_site = False
        with pytest.raises(RuntimeError):
            boot.main()
        assert not events


@pytest.mark.parametrize(
    "call", ["listdir", "sched_getaffinity", "getpriority", "nice", "sched_setaffinity"]
)
def test_failed_startup_syscall_stops_before_site_without_diagnostics(
    monkeypatch, capsys, call
):
    events = startup(monkeypatch, 1, 12)

    def fail(*args, **kwargs):
        events.append(call)
        raise PermissionError(prior.SECRET)

    monkeypatch.setattr(boot.os, call, fail)
    assert boot.entry() == 1
    # A closed startup failure alone cannot prove we reached this syscall.
    assert events == ([("nice", 1), call] if call == "sched_setaffinity" else [call])
    assert capsys.readouterr() == ("", "")


def test_parent_uses_fresh_offline_interpreter_and_filters_openmp(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("OMP_PROC_BIND", "true")
    monkeypatch.setenv("GOMP_CPU_AFFINITY", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    def fake(args, *, env, cwd, stdout, stderr, stdin, timeout, check):
        assert args[1:3] == ["-B", "-S"]
        assert args[3:] == [
            str(inp.exp.LAB / "review_locality_boot.py"),
            str(tmp_path),
            "2",
            prior.PIN,
        ]
        assert cwd == inp.exp.LAB
        assert boot.FIXED.items() <= env.items()
        assert env["PYTHONPATH"] == str(inp.rw6.WORKER)
        assert not any(k.startswith(boot.STRIP) for k in env)
        assert stdin == stderr == app.subprocess.DEVNULL
        assert stdout == app.subprocess.PIPE and timeout == 1200 and check
        return Obj(stdout=encode({"x": 1}))

    monkeypatch.setattr(app.subprocess, "run", fake)
    assert app.launch(tmp_path, 2, prior.PIN) == {"x": 1}


def process(monkeypatch, mask):
    proc = Obj(
        pid=41,
        threads=lambda: [Obj(id=i, user_time=0, system_time=0) for i in (41, 42)],
        nice=lambda: 13,
        memory_info=lambda: Obj(rss=1234),
    )
    monkeypatch.setattr(
        app,
        "os",
        Obj(
            PRIO_PROCESS=0,
            getpid=lambda: proc.pid,
            getpriority=lambda _, tid: 13,
            sched_getaffinity=lambda tid: set(mask),
            environ=dict(boot.FIXED),
        ),
    )
    return proc


def test_check_every_thread_not_just_the_leader_or_cpu_count(monkeypatch):
    proc = process(monkeypatch, [1, 2, 3, 4])
    audit = app.Audit(proc, [1, 2, 3, 4])
    assert len(audit.threads()) == 2
    app.os.getpriority = lambda _, tid: 12 if tid == 42 else 13
    with pytest.raises(Invalid):
        audit.threads()
    app.os.getpriority = lambda _, tid: 13
    app.os.sched_getaffinity = lambda tid: {1, 2, 3, 5 if tid == 42 else 4}
    with pytest.raises(Invalid):
        audit.threads()
    assert audit.checks == [2]


@pytest.mark.parametrize("n", [1, 4])
def test_both_rw6_ordinals_must_match_loader_configuration(monkeypatch, tmp_path, n):
    spec = boot.job(n)
    process(monkeypatch, spec["cpus"])
    monkeypatch.setattr(app, "sys", Obj(platform="linux"))
    monkeypatch.setattr(inp, "bind", lambda _: ({}, [], lambda: None, prior.PIN))
    runs = list(inp.rw6.RUNS)
    runs[spec["rw6_ordinal"]] = 3
    monkeypatch.setattr(inp.rw6, "RUNS", tuple(runs))
    monkeypatch.setitem(sys.modules, "nexa_ml", None)
    with pytest.raises(Invalid, match="^rw13_settings$"):
        app.child(str(tmp_path), n, prior.PIN)


@pytest.mark.parametrize("error", [OSError, ProcessError])
def test_failed_thread_enumeration_never_records_a_scan(monkeypatch, error):
    proc = process(monkeypatch, [1, 2, 3, 4])
    audit = app.Audit(proc, [1, 2, 3, 4], ProcessError)

    def fail():
        raise error(prior.SECRET)

    proc.threads = fail
    with pytest.raises(Invalid, match="^rw13_threads$"):
        audit.threads()
    assert not audit.checks


@pytest.mark.parametrize(
    "n,fault",
    [
        (0, None),
        (4, None),
        (6, None),
        (9, None),
        (1, "backend"),
        (1, "post_load"),
        (1, "post_load_and_unload"),
        (1, "post_load_and_exit"),
        (1, "unload"),
        (1, "unload_exit"),
        (1, "unload_exit_detail"),
        (1, "memory"),
        (1, "nice"),
        (1, "warmup"),
        (1, "decode"),
    ],
)
def test_real_loader_measure_and_decoder_contract_without_model(
    monkeypatch, tmp_path, capsys, n, fault
):
    monkeypatch.syspath_prepend(str(inp.rw6.WORKER))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    from nexa_ml import whisper_slot

    model = tmp_path / "assets/models" / inp.rw6.MODEL
    model.mkdir(parents=True)
    for name in inp.rw6.MEMBERS:
        (model / name).touch()
    log = []
    mask = boot.job(n)["cpus"]
    proc = process(monkeypatch, mask)
    observed = {0: 49, 9: 1}.get(n, 2)
    proc.threads = lambda: [
        Obj(id=i, user_time=0, system_time=0)
        for i in range(proc.pid, proc.pid + observed)
    ]
    plan = {"rw6": prior.PLAN}
    pin = sha(encode(plan))

    injected = {
        "memory": ProcessError(prior.SECRET),
        "nice": ProcessError(prior.SECRET),
        "unload_exit": SystemExit(0),
        "unload_exit_detail": SystemExit(prior.SECRET),
    }

    def fail_measurement():
        log.append(fault)
        raise injected[fault]

    def unload():
        log.append("unload")
        if fault in ("unload", "post_load_and_unload"):
            raise RuntimeError(prior.SECRET)
        if fault == "post_load_and_exit":
            raise SystemExit(0)
        if fault in ("unload_exit", "unload_exit_detail"):
            raise injected[fault]

    validate = score.validate

    def validated(*args, **kwargs):
        result = validate(*args, **kwargs)
        log.append("validated")
        return result

    monkeypatch.setattr(score, "validate", validated)

    def fake_model(path, **opts):
        assert path == str(model)
        assert opts == dict(
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            num_workers=1,
            local_files_only=True,
        )
        log.append("load")
        if fault == "memory":
            proc.memory_info = fail_measurement
        if fault == "nice":
            proc.nice = fail_measurement
        return Obj(
            model=Obj(
                device="cpu",
                compute_type="float32" if fault == "backend" else "int8",
                unload_model=unload,
            )
        )

    if fault in ("post_load", "post_load_and_unload", "post_load_and_exit"):
        # The final thread read in RW6.measure happens after construction
        # and before that helper returns the model to its caller.
        def reject_loaded_thread(_, tid):
            if log:
                log.append("thread_policy")
                return 12
            return 13

        app.os.getpriority = reject_loaded_thread

    def transcribe(model, pcm, opts, name):
        assert opts == whisper_slot.TranscribeOptions("es", 1, False, None, None)
        log.append(int(pcm[0] * 32))
        if fault == "warmup":
            raise RuntimeError(prior.SECRET)
        if fault == "decode" and log[-1] == 7:
            name = "wrong"
        return Obj(
            model_id=name,
            text=prior.SECRET,
            latency_ms=4,
            compression_ratio=1.0,
            avg_logprob=-0.4,
            no_speech_prob=0.1,
        )

    monkeypatch.setattr(
        inp, "bind", lambda _: (plan, prior.SIGNALS, lambda: log.append("seal"), pin)
    )
    monkeypatch.setitem(sys.modules, "faster_whisper", Obj(WhisperModel=fake_model))
    monkeypatch.setitem(
        sys.modules, "psutil", Obj(Process=lambda: proc, Error=ProcessError)
    )
    monkeypatch.setattr(whisper_slot, "transcribe_blocking", transcribe)
    stream = io.BytesIO()
    monkeypatch.setattr(app, "sys", Obj(platform="linux", stdout=Obj(buffer=stream)))
    monkeypatch.setattr(
        app.rw6,
        "time",
        Obj(
            perf_counter_ns=count(step=5_000_000).__next__,
            process_time_ns=count(step=15_000_000).__next__,
            thread_time_ns=count(step=2_000_000).__next__,
        ),
    )
    decodes = [16, *(reversed(range(16)) if n in (4, 9) else range(16))]
    if fault is not None:
        if fault in injected:
            # The launcher deliberately returns 1 for unrelated failures too.
            # Capture the exception which actually leaves the child.
            child = app.child
            propagated = []

            def observe_failure(*args):
                try:
                    child(*args)
                except (ProcessError, SystemExit) as error:
                    propagated.append(error)
                    raise

            startup(monkeypatch, n, 13)
            assert boot.sys is not sys and boot.os is not app.os
            monkeypatch.setattr(app, "child", observe_failure)
            monkeypatch.setattr(boot.sys, "argv", ["boot", str(tmp_path), str(n), pin])
            assert boot.entry() == 1
            assert propagated == [injected[fault]]
        else:
            expected = {
                "backend": "rw13_backend",
                "post_load": "rw13_thread_policy",
                "post_load_and_unload": "rw13_thread_policy",
                "post_load_and_exit": "rw13_thread_policy",
                "unload": prior.SECRET,
                "decode": "rw6_decode",
                "warmup": prior.SECRET,
            }[fault]
            with pytest.raises(
                RuntimeError if fault in ("warmup", "unload") else Invalid,
                match=f"^{expected}$",
            ):
                app.child(str(tmp_path), n, pin)
        if fault.startswith("post_load"):
            expected_steps = ["thread_policy"]
        elif fault.startswith("unload"):
            expected_steps = [*decodes, "validated"]
        else:
            expected_steps = {
                "backend": [],
                "memory": ["memory"],
                "nice": [*decodes, "nice"],
                "warmup": [16],
                "decode": [16, *range(8)],
            }[fault]
        assert log == ["load", *expected_steps, "unload"]
        assert not stream.getvalue()
        assert capsys.readouterr() == ("", "")
        return
    app.child(str(tmp_path), n, pin)
    raw = stream.getvalue()
    record = app.parse(raw)
    assert prior.SECRET.encode() not in raw
    validate(record, n, prior.GRID, pin)
    # The process samples count every observed task, not the configured
    # four CT2 inference threads checked separately in fake_model above.
    assert record["rw6_block"]["threads"] == 4
    assert record["checked_threads"] == [observed] * 36
    assert record["rw6_block"]["warmup"]["text_sha256"] == sha(prior.SECRET.encode())
    assert record["allowed"] == mask
    assert log == ["load", *decodes, "validated", "unload", "seal"]


@pytest.mark.parametrize(
    "case", ["good", "nice", "restricted", "other_cpu", "mac", "gone"]
)
def test_parent_requires_the_exact_cpu_set_and_never_raises_priority(monkeypatch, case):
    def cpus(pid):
        assert pid == 0
        if case == "gone":
            raise ProcessLookupError(prior.SECRET)
        if case == "other_cpu":
            return set(range(1, 49))
        return set(range(47 if case == "restricted" else 48))

    monkeypatch.setattr(
        app,
        "os",
        Obj(
            sched_getaffinity=cpus,
            PRIO_PROCESS=0,
            getpriority=lambda *_: 14 if case == "nice" else 13,
        ),
    )
    monkeypatch.setattr(
        app, "sys", Obj(platform="darwin" if case == "mac" else "linux")
    )
    if case == "good":
        assert app.parent() is None
        return
    with pytest.raises(Invalid, match="^rw13_parent$"):
        app.parent()


def test_observed_thread_disappearing_aborts_instead_of_skipping_it(monkeypatch):
    proc = process(monkeypatch, [1, 2, 3, 4])
    audit = app.Audit(proc, [1, 2, 3, 4])

    def policy(tid):
        if tid == 42:
            raise ProcessLookupError(prior.SECRET)
        return {1, 2, 3, 4}

    app.os.sched_getaffinity = policy
    with pytest.raises(Invalid, match="^rw13_thread_policy$"):
        audit.threads()
    assert not audit.checks


@pytest.mark.parametrize(
    "reason",
    [
        "rw13_startup",
        "rw13_priority",
        "rw13_mask",
        "rw13_backend",
        "rw13_options",
        "rw13_import",
        "rw13_plan",
        "rw13_thread_policy",
        "rw6_decode",
        prior.SECRET,
    ],
)
def test_worker_returns_only_a_closed_exit_code_to_launcher(
    monkeypatch, tmp_path, capsys, reason
):
    startup(monkeypatch, 1, 14 if reason == "rw13_priority" else 13)
    if reason == "rw13_startup":
        boot.os.allowed.remove(47)
    if reason == "rw13_mask":
        boot.os.sched_setaffinity = lambda *_: None

    calls = []

    def failure(*args):
        calls.append(args)
        raise Invalid(reason)

    monkeypatch.setattr(app, "child", failure)
    status = boot.entry()
    early = reason in ("rw13_startup", "rw13_priority", "rw13_mask")
    assert calls == ([] if early else [("root", 1, prior.PIN)])
    assert type(status) is int and 0 < status < 126

    def died(cmd, **kwargs):
        assert kwargs["check"] and kwargs["stderr"] == subprocess.DEVNULL
        raise subprocess.CalledProcessError(
            status, cmd, output=prior.SECRET.encode(), stderr=prior.SECRET.encode()
        )

    monkeypatch.setattr(app.subprocess, "run", died)
    with pytest.raises(Invalid) as err:
        app.launch(tmp_path, 1, prior.PIN)
    assert err.value.args == (
        ("rw13_child_exit" if reason == prior.SECRET else reason),
    )
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("rw13_backend"),
        KeyError("rw13_plan"),
        SystemExit(0),
        SystemExit(64),
        SystemExit(max(boot.FAILURES)),
        SystemExit(prior.SECRET),
        Invalid("rw13_plan", prior.SECRET),
        Invalid("rw13_backend " + prior.SECRET),
    ],
)
def test_child_cannot_borrow_a_reserved_exit_status(monkeypatch, capsys, error):
    startup(monkeypatch, 1, 13)

    calls = []

    def fail(*args):
        calls.append(args)
        raise error

    monkeypatch.setattr(app, "child", fail)
    assert boot.entry() == 1
    assert calls == [("root", 1, prior.PIN)]
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("timeout", "rw13_timeout"),
        ("missing", "rw13_spawn"),
        ("garbage", "rw13_output"),
        ("nonobject", "rw13_output"),
    ],
)
def test_launcher_discards_untrusted_diagnostics(
    monkeypatch, tmp_path, capsys, fault, reason
):
    def fail(cmd, **kw):
        if fault == "timeout":
            raise subprocess.TimeoutExpired(
                cmd, kw["timeout"], output=prior.SECRET.encode()
            )
        if fault == "missing":
            raise FileNotFoundError(prior.SECRET)
        return Obj(stdout=encode([]) if fault == "nonobject" else prior.SECRET.encode())

    monkeypatch.setattr(app.subprocess, "run", fail)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        app.launch(tmp_path, 1, prior.PIN)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("problem", ["missing", "not_number"])
def test_topology_fails_closed_on_unreadable_or_nonnumeric_id(
    monkeypatch, tmp_path, problem
):
    values = system(monkeypatch, tmp_path)

    def read(path):
        if path.name == "core_id":
            if problem == "missing":
                raise FileNotFoundError(prior.SECRET)
            return prior.SECRET
        return values[path]

    monkeypatch.setattr(inp, "read", read)
    with pytest.raises(Invalid, match="^rw13_sysfs$"):
        inp.topology()
