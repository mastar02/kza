"""Exercise Linux-only contracts on doubles. Never change test-process policy."""

import io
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


def test_linux_topology_checked_on_every_logical_cpu_and_at_close(
    monkeypatch, tmp_path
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


def test_protocol_and_worker_hashes_are_checked_before_any_loader(monkeypatch):
    digest = inp.exp.digest
    for name in ["REVIEW_LOCALITY.md", "review_perf_score.py", "review.py"]:
        monkeypatch.setattr(
            inp.exp, "digest", lambda path: "x" if path.name == name else digest(path)
        )
        with pytest.raises(Invalid, match="rw13_(protocol|reference)"):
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


@pytest.mark.parametrize("n", [0, 4, 6, 9])
def test_real_loader_measure_and_decoder_contract_without_model(
    monkeypatch, tmp_path, n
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
    plan = {"rw6": prior.PLAN}
    pin = sha(encode(plan))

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
        return Obj(
            model=Obj(
                device="cpu",
                compute_type="int8",
                unload_model=lambda: log.append("unload"),
            )
        )

    def transcribe(model, pcm, opts, name):
        assert opts == whisper_slot.TranscribeOptions("es", 1, False, None, None)
        log.append(int(pcm[0] * 32))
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
    monkeypatch.setitem(sys.modules, "psutil", Obj(Process=lambda: proc))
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
    app.child(str(tmp_path), n, pin)
    raw = stream.getvalue()
    record = app.parse(raw)
    assert prior.SECRET.encode() not in raw
    score.validate(record, n, prior.GRID, pin)
    assert record["checked_threads"] == [2] * 36
    assert record["allowed"] == mask
    indices = list(range(16))
    assert log == [
        "load",
        16,
        *(reversed(indices) if n in (4, 9) else indices),
        "unload",
        "seal",
    ]
