"""WT136-U. Fake worker + tiny libtest process, no device or GPU."""

from contextlib import asynccontextmanager
from copy import deepcopy
import os
from types import SimpleNamespace

import pytest

import adapted_journey as driver
from experiment import Invalid
from hybrid_run import encode, sha
import journey_run as run
import test_adapted_command as worker
import test_journey_join as rpc
import test_journey_run as inputs

_fake = inputs.fake
trial = worker.trial
_service = worker.setup


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", driver.ENGINES)
async def test_live_private_endpoint_and_native_receipt(_service, engine, monkeypatch):
    h = _service
    order = driver.src.schedule(inputs.bank(1), driver.src.DEFAULTS)
    paths = []

    async def native(binary, runtime, env, count, *, test):
        paths.append(runtime)
        assert test == driver.src.TEST and count == 1
        path = runtime / "asr.sock"
        assert path.is_socket()
        assert env == driver.src.environment(h.root, runtime, sha(encode(order)))
        request = worker.rpc.request(h)
        async with worker.rpc.client(SimpleNamespace(path=path)) as client:
            answer = await h.stub(client).Transcribe(request, timeout=2)
        begin = rpc.begin()
        begin["body"].update(samples=3, pcm_sha256=sha(request.pcm_f32le))
        finish = rpc.answer(text=answer.text, ms=answer.latency_ms)
        finish["body"].update(
            {key: getattr(answer, key) for key in driver.command.asr.QUALITY}
        )
        row = inputs.row(order[0])
        row["events"] = [begin, finish]
        driver.storage.publish(runtime / driver.RECEIPTS, encode(row))
        return {"clock": run.CLOCK}

    monkeypatch.setattr(run, "native", native)
    _, raw, snapshot = await driver._measure(h.root, None, order, engine)
    assert len(paths) == 1 and not paths[0].exists()
    calls = driver.storage.record(snapshot, "test")
    rows = driver.src.rows(raw, order)
    driver._check(rows, calls, worker._expected(h, engine))
    assert driver.wire.join(rows, calls)[0][0]["paired"] is True
    assert worker.rpc.SECRET.encode() not in snapshot
    assert [tag for tag, _ in h.events] == ["load", "warm", "decode", "unload"]


@pytest.fixture
def bench(_fake, monkeypatch):
    root, _, wt, binary, git, pin, _ = _fake
    folder = root / "wt136-probe"
    monkeypatch.setattr(driver, "REVISION", git)
    monkeypatch.setattr(driver, "BINARY", pin)
    readings = []

    def attest(check, engine):
        assert check == root
        service = inputs.registry()["identity"]
        service.update(arm=engine, export=driver.EXPORT)
        service["weights"]["model.bin"] = sha(engine.encode())
        return service, (7, 8)

    @asynccontextmanager
    async def serve(check, runtime, engine):
        assert not list(runtime.iterdir())
        assert driver.storage.private(runtime, folder=True)
        calls = rpc.server()
        calls["identity"] = attest(check, engine)[0]
        readings.append(calls)
        yield SimpleNamespace(snapshot=lambda: calls)

    monkeypatch.setattr(driver.command, "serve", serve)
    monkeypatch.setattr(driver.command, "attest", attest)
    return SimpleNamespace(
        root=root,
        folder=folder,
        wt=wt,
        binary=binary,
        reads=readings,
        args=(wt, binary, "wla2", "reference", "forward", 0),
        cli=[
            str(root),
            "probe",
            "--wt",
            str(wt),
            "--binary",
            str(binary),
            "--engine",
            "wla2",
            "--arm",
            "reference",
            "--order",
            "forward",
            "--batch",
            "0",
        ],
    )


async def record(b):
    plan = await driver.acquire(b.root, b.folder, *b.args)
    assert not b.reads and not b.folder.exists()
    seal = await driver.acquire(b.root, b.folder, *b.args, pin=plan)
    assert len(b.reads) == 1
    assert driver.storage.locked(b.folder / driver.INDEX, seal)
    return seal, plan


@pytest.mark.asyncio
async def test_wt190_revalidates_binary_and_protocol_before_serving(bench, monkeypatch):
    b = bench
    # The tiny executable has its own digest and a closed Git stub. Bind
    # these to the second profile without replacing src.target.
    legacy = await driver.acquire(b.root, b.folder, *b.args)
    monkeypatch.setattr(driver, "PJ68", driver.REVISION)
    monkeypatch.setattr(driver, "REVISION", "e" * 40)
    with pytest.raises(Invalid, match="^fj_binary$"):
        await driver.acquire(b.root, b.folder, *b.args, pin=legacy)
    monkeypatch.setattr(driver, "PJ68_BINARY", driver.BINARY)
    with monkeypatch.context() as m:
        m.setattr(driver, "PJ68_PLAN", driver.PLAN)
        with pytest.raises(Invalid, match="^wt190_plan$"):
            await driver.acquire(b.root, b.folder, *b.args, pin=legacy)
    with pytest.raises(Invalid, match="^wt136_plan$"):
        await driver.acquire(b.root, b.folder, *b.args, pin=legacy)
    assert not b.reads and not b.folder.exists()
    seal, plan = await record(b)
    assert legacy != plan
    *_, index = driver.verified(b.root, b.folder, seal, *b.args)
    assert index["journey"]["binary"]["git"] == driver.PJ68
    assert index["plan"] == driver.PJ68_PLAN
    monkeypatch.setattr(driver, "PJ68_PLAN", driver.PLAN)
    with pytest.raises(Invalid, match="^wt190_plan$"):
        driver.verified(b.root, b.folder, seal, *b.args)
    assert len(b.reads) == 1


def test_wt191_rejects_missing_indirect_or_invalid_sources(bench, monkeypatch):
    b = bench
    folder = b.root / "protocol"
    folder.mkdir()
    link = folder / "indirect"
    link.symlink_to(b.wt, target_is_directory=True)
    for wt in (folder / "missing", b.binary, link, folder.relative_to(b.root)):
        with pytest.raises(Invalid, match="^wt190_checkout$"):
            driver._target(wt, b.binary)
    source = run.ROOT / "ADAPTED_CAPTURE.md"
    monkeypatch.setattr(driver, "PJ68", driver.REVISION)
    monkeypatch.setattr(run, "ROOT", folder)
    doc = folder / source.name
    with pytest.raises(Invalid, match="^wt190_plan$"):
        driver._target(b.wt, b.binary)
    doc.symlink_to(source)
    with pytest.raises(Invalid, match="^wt190_plan$"):
        driver._target(b.wt, b.binary)
    doc.unlink()
    doc.mkdir()
    with pytest.raises(Invalid, match="^wt190_plan$"):
        driver._target(b.wt, b.binary)
    doc.rmdir()
    doc.write_bytes(source.read_bytes())
    monkeypatch.setattr(
        driver.src,
        "target",
        lambda *args: dict(test=driver.src.TEST, git=driver.PJ68, sha256="e" * 64),
    )
    with pytest.raises(Invalid, match="^wt136_target$"):
        driver._target(b.wt, b.binary)
    assert not b.reads and not b.folder.exists()


@pytest.mark.asyncio
async def test_full_run_distinguishes_wire_id_from_real_bundle(bench, monkeypatch):
    b = bench
    seal, plan = await record(b)
    # Replay cannot delegate to either libtest or the GPU lane.
    monkeypatch.setattr(driver.command, "serve", None)
    monkeypatch.setattr(run, "native", None)
    cases, rows, calls, index = driver.verified(b.root, b.folder, seal, *b.args)
    assert [r["case"]["id"] for r in rows] == list(cases)
    assert index["preflight"] == plan
    assert index["schema"] == "nexa-synthetic-wt136-acquisition-v1"
    assert index["plan"] == driver.PLAN and index["engine"] == "wla2"
    assert index["journey"]["binary"]["test"] == driver.src.TEST
    assert (
        set(("adapted_command.py", "adapted_journey.py", "ct2_reads.py"))
        <= index["code"].keys()
    )
    assert calls["identity"] == index["service"]
    assert calls["identity"]["model_id"] == "whisper-v3-turbo"
    assert calls["identity"]["weights"]["model.bin"] == sha(b"wla2")
    assert not any(
        index["journey"][k]
        for k in (
            "physical_actions_measured",
            "production_authorized_by_report",
            "independent_validation",
        )
    )
    with pytest.raises(Invalid):
        await driver.acquire(b.root, b.folder, *b.args, pin=plan)
    with pytest.raises(Invalid):
        run._decode(
            cases,
            (b.folder / driver.INDEX).read_bytes(),
            *((b.folder / k).read_bytes() for k in run.OUTPUTS[:2]),
        )
    with pytest.raises(Invalid):
        driver.verified(
            b.root, b.folder, seal, b.wt, b.binary, "base", "reference", "forward", 0
        )
    with pytest.raises(Invalid):
        driver.verified(
            b.root, b.folder, seal, b.wt, b.binary, "wla2", "reference", "reverse", 0
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", driver.ENGINES)
async def test_engine_plan_is_bound_before_loading(bench, engine):
    b = bench
    pins = set()
    for e in driver.ENGINES:
        pins.add(await driver.acquire(b.root, b.folder, b.wt, b.binary, e, *b.args[3:]))
    assert len(pins) == 3
    for wrong in ("", True, "z" * 64, "0" * 64):
        with pytest.raises(Invalid):
            await driver.acquire(
                b.root, b.folder, b.wt, b.binary, engine, *b.args[3:], pin=wrong
            )
    assert not b.reads and not b.folder.exists()


@pytest.mark.parametrize(
    "field,bad",
    (
        (0, "original"),
        (0, False),
        (1, "custom"),
        (2, "desc"),
        (3, True),
        (3, -1),
        (3, 1),
        (3, 0.0),
    ),
)
def test_closed_options(field, bad):
    args = ["wla2", "reference", "forward", 0]
    args[field] = bad
    with pytest.raises(Invalid):
        driver._options(*args)


@pytest.mark.parametrize(
    "arm,n", [("reference", 1), ("variant", 2), ("control", 13), ("wiring", 1)]
)
def test_only_complete_known_blocks_and_fixed_conditions(arm, n):
    for i in range(n):
        assert driver._options("base", arm, "forward", i) == dict(
            driver.src.DEFAULTS, arm=arm, batch=i
        )
    with pytest.raises(Invalid):
        driver._options("base", arm, "forward", n)
    if arm == "wiring":
        with pytest.raises(Invalid):
            driver._options("base", arm, "reverse", 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad", ["wt136-", "wt136-score-a", "fj1-name", "wt136-a.b", "child/wt136-a"]
)
async def test_location(bench, bad):
    with pytest.raises(Invalid):
        await driver.acquire(bench.root, bench.root / bad, *bench.args)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault",
    [
        "bundle",
        "perms",
        "call",
        "order",
        "clock",
        "changed",
        "worker",
        "binary",
        "legacy",
    ],
)
async def test_reject_wrong_or_changed_acquisition_before_publication(
    bench, monkeypatch, fault
):
    b = bench
    plan = await driver.acquire(b.root, b.folder, *b.args)
    normal = driver._measure

    async def corrupt(*args):
        perf, raw, reads = await normal(*args)
        calls = driver.storage.record(reads, "test")
        if fault == "bundle":
            calls["identity"]["weights"]["model.bin"] = sha(b"other")
        if fault == "perms":
            b.root.chmod(0o750)
        if fault == "call":
            calls.update(dict(rpc.server(rpc.call()), identity=calls["identity"]))
        if fault == "order":
            raw = b"".join(reversed(raw.splitlines(keepends=True)))
        if fault == "clock":
            perf["clock"] = "wrong"
        if fault == "changed":
            attest = driver.command.attest
            monkeypatch.setattr(
                driver.command, "attest", lambda *a: (attest(*a)[0], (8, 9))
            )
        if fault == "worker":
            calls.update(inflight=1)
        if fault == "binary":
            path = b.binary
            body = path.read_bytes()
            path.unlink()
            path.write_bytes(body)
            path.chmod(0o700)
        if fault == "legacy":
            calls["identity"] = inputs.registry()["identity"]
        return perf, raw, encode(calls)

    monkeypatch.setattr(driver, "_measure", corrupt)
    with pytest.raises(Invalid):
        await driver.acquire(b.root, b.folder, *b.args, pin=plan)
    assert not b.folder.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field",
    [
        "preflight",
        "code",
        "plan",
        "engine",
        "service",
        "binary",
        "schema",
        "consent",
        "order",
        "files",
        "duplicate",
        "extra",
        "mode",
        "alias",
        "link",
        "syntax",
        "warm",
        "untrusted",
        "null",
        "identity",
    ],
)
async def test_resealed_corruption_fails_reconstruction(bench, field):
    b = bench
    seal, _ = await record(b)
    target = b.folder / driver.INDEX
    asr = b.folder / driver.ASR
    index = driver.storage.record(driver.storage.locked(target, seal), "test")
    if field in ("preflight", "plan"):
        index[field] = "0" * 64
    elif field == "code":
        index[field].pop("ct2_run.py")
    elif field == "service":
        index[field]["weights"]["model.bin"] = "0" * 64
    elif field == "binary":
        index["journey"][field]["sha256"] = "f" * 64
    elif field == "schema":
        index[field] = index["journey"][field]
    elif field == "consent":
        index["journey"]["production_authorized_by_report"] = 0
    elif field == "order":
        index["journey"]["options"]["batch"] = False
    elif field == "files":
        index[field][driver.ASR] = None
    elif field == "engine":
        index[field] = "wla1"
    elif field == "extra":
        (b.folder / "temp").touch()
    elif field == "mode":
        asr.chmod(0o644)
    elif field == "alias":
        os.link(asr, b.root / "second")
    elif field == "link":
        asr.rename(b.root / "real")
        asr.symlink_to(b.root / "real")
    elif field in ("syntax", "identity", "warm", "untrusted"):
        calls = deepcopy(b.reads[0])
        if field == "identity":
            calls["identity"]["arm"] = "base"
        elif field == "warm":
            calls["warmup"]["pcm_bytes"] = 0
        elif field == "untrusted":
            calls["calls"].append(rpc.call())
        new = encode(calls) + (b" " if field == "syntax" else b"")
        index["files"][driver.ASR] = sha(new)
        asr.write_bytes(new)
    new = encode(index)
    if field == "duplicate":
        new = b'{"code":{},' + new[1:]
    elif field == "null":
        new = b"null"
    target.write_bytes(new)
    with pytest.raises(Invalid):
        driver.verified(b.root, b.folder, sha(new), *b.args)


def test_cli(bench, capsys):
    b = bench
    assert driver.main(b.cli + ["--preflight"]) == 0
    plan = capsys.readouterr().out.strip()
    assert driver.origin.digest(plan) and not b.reads
    assert driver.main(b.cli + ["--acquire", plan]) == 0
    seal = capsys.readouterr().out.strip()
    assert driver.main(b.cli + ["--verify", seal]) == 0
    assert capsys.readouterr().out.strip() == seal
    assert len(b.reads) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mutates", [False, True])
async def test_reject_calls_arriving_while_the_endpoint_closes(
    bench, monkeypatch, mutates
):
    b = bench
    original = driver.command.serve

    @asynccontextmanager
    async def late(*args):
        async with original(*args) as service:
            snapshot = service.snapshot
            yield (
                service
                if mutates
                else SimpleNamespace(snapshot=lambda: deepcopy(snapshot()))
            )
            # Even a mutable double cannot retroactively change the frozen snapshot.
            s = b.reads[0]
            s.update(dict(rpc.server(rpc.call()), identity=s["identity"]))

    monkeypatch.setattr(driver.command, "serve", late)
    with pytest.raises(Invalid, match="wt136_late"):
        await record(b)
    assert not b.folder.exists()


@pytest.mark.asyncio
async def test_staging_replays_before_publishing(bench, monkeypatch):
    b = bench
    original = driver._freeze

    def changed(*args):
        v = original(*args)
        if b.reads and any(p.name.startswith(".ac7-") for p in b.root.iterdir()):
            raise Invalid("changed_on_disk")
        return v

    monkeypatch.setattr(driver, "_freeze", changed)
    with pytest.raises(Invalid, match="changed_on_disk"):
        await record(b)
    assert not b.folder.exists()
    assert not list(b.root.glob(".ac7-*"))


@pytest.mark.parametrize("missing", ["native", "identity"])
@pytest.mark.asyncio
async def test_malformed_snapshots_always_fail_closed(bench, missing):
    b = bench
    seal, _ = await record(b)
    path = b.folder / driver.INDEX
    index = driver.storage.record(path.read_bytes(), "test")
    if missing == "identity":
        target = b.folder / driver.ASR
        reads = driver.storage.record(target.read_bytes(), "test")
        del reads[missing]
        target.write_bytes(encode(reads))
        index["files"][driver.ASR] = sha(target.read_bytes())
    else:
        del index[missing]
    path.write_bytes(encode(index))
    altered = sha(path.read_bytes())
    assert altered != seal
    with pytest.raises(Invalid):
        driver.verified(b.root, b.folder, altered, *b.args)


def test_main_term_uses_task_cancellation_and_unwinds_before_return(
    bench, monkeypatch, capsys
):
    import signal
    import asyncio

    b = bench
    initial = signal.getsignal(signal.SIGTERM)
    events = []

    async def interrupt(*args, **kwargs):
        handler = signal.getsignal(signal.SIGTERM)
        events.append("entered")
        try:
            if callable(handler) and handler is not initial:
                handler(signal.SIGTERM, None)
            await asyncio.sleep(0)
            events.append("continued")
        except asyncio.CancelledError:
            events.append("cancel")
            raise
        finally:
            events.append("drained")

    monkeypatch.setattr(driver, "acquire", interrupt)
    assert driver.main(b.cli + ["--acquire", "f" * 64]) == 1
    assert not capsys.readouterr().out
    assert events == ["entered", "cancel", "drained"]
    assert signal.getsignal(signal.SIGTERM) is initial
    assert not b.folder.exists()


@pytest.mark.parametrize("where", ["verify", "staged", "installed"])
def test_cli_term_at_synchronous_boundaries(bench, monkeypatch, capsys, where):
    import asyncio
    import signal
    from contextlib import contextmanager

    b = bench
    initial = signal.getsignal(signal.SIGTERM)
    calls = []

    def interrupt():
        calls.append(where)
        handler = signal.getsignal(signal.SIGTERM)
        if callable(handler) and handler is not initial:
            handler(signal.SIGTERM, None)

    original = driver.storage.pending

    @contextmanager
    def during_commit(root, out):
        with original(root, out) as temp:
            yield temp
        interrupt()

    if where == "verify":
        pin, _ = asyncio.run(record(b))
        check = driver.verified

        def verify(*args):
            items = check(*args)
            interrupt()
            return items

        monkeypatch.setattr(driver, "verified", verify)
        cli = ["--verify", pin]
    else:
        plan = asyncio.run(driver.acquire(b.root, b.folder, *b.args))
        if where == "installed":
            monkeypatch.setattr(driver.storage, "pending", during_commit)
        else:
            replay = driver._replay

            def staged(*args):
                items = replay(*args)
                interrupt()
                return items

            monkeypatch.setattr(driver, "_replay", staged)
        cli = ["--acquire", plan]
    assert driver.main(b.cli + cli) == 1
    captured = capsys.readouterr()
    assert not captured.out and captured.err.strip() == "wt136_failure"
    assert signal.getsignal(signal.SIGTERM) is initial
    assert calls == [where]
    if where == "staged":
        assert not b.folder.exists()
    else:
        # An already installed, complete report must not be deleted.
        seal = sha((b.folder / driver.INDEX).read_bytes())
        assert driver.verified(b.root, b.folder, seal, *b.args)


def test_cli_os_term_during_executor_work_is_confined_to_a_child(bench):
    import sys
    import subprocess
    from pathlib import Path

    script = """
import asyncio,signal,sys,threading
import adapted_journey as driver
initial=signal.getsignal(signal.SIGTERM)
events=[]
async def work(*args, **kwargs):
    gate=threading.Event()
    active=threading.Event()
    def load():
        active.set()
        if not gate.wait(3):
            raise TimeoutError
        events.append("done")
    job=asyncio.create_task(asyncio.to_thread(load))
    while not active.is_set():
        await asyncio.sleep(0.001)
    try:
        signal.raise_signal(signal.SIGTERM)
        await asyncio.sleep(0.1)
    except asyncio.CancelledError:
        events.append("cancelled")
        raise
    finally:
        gate.set()
        await driver.command._drain(job)
        events.append("closed")
    return "unexpected"
driver.acquire=work
assert driver.main()==1
assert events==["cancelled","done","closed"]
assert signal.getsignal(signal.SIGTERM) is initial
"""
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(str(Path(p).absolute()) for p in sys.path if p),
    )
    result = subprocess.run(
        [sys.executable, "-BsuP", "-c", script, *bench.cli, "--acquire", "a" * 64],
        env=env,
        capture_output=True,
        timeout=25,
        check=False,
    )
    assert result.returncode == 0
    assert not result.stdout and result.stderr.strip() == b"wt136_failure"
    assert not bench.folder.exists()


@pytest.mark.parametrize("before", [True, False])
def test_stop_while_parsing_or_writing_cannot_exit_zero(
    bench, capsys, monkeypatch, before
):
    import signal

    initial = signal.getsignal(signal.SIGTERM)
    progress = []
    parse = driver.exp.Parser.parse_args

    def stop():
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler) and handler is not initial
        handler(signal.SIGTERM, None)

    def parse_args(*args):
        parsed = parse(*args)
        progress.append("parsed")
        if before:
            stop()
        return parsed

    def output(value, **kw):
        if kw.get("file") is None:
            progress.append("written")
            stop()
        print(value, **kw)

    monkeypatch.setattr(driver.exp.Parser, "parse_args", parse_args)
    monkeypatch.setattr(driver, "print", output, raising=False)
    assert driver.main(bench.cli + ["--preflight"]) == 1
    captured = capsys.readouterr()
    assert signal.getsignal(signal.SIGTERM) is initial
    assert progress == (["parsed"] if before else ["parsed", "written"])
    assert captured.err.strip() == "wt136_failure"
    assert (not captured.out) if before else driver.origin.digest(captured.out.strip())
    assert not bench.reads and not bench.folder.exists()


@pytest.mark.parametrize(
    "bad",
    [
        ["--preflight", "--preflight"],
        ["--preflight", "--engine", "base"],
        ["--acquire", "secret", "--acquire", "outside"],
        ["--verify", "secret", "--verify", "outside"],
        ["--preflight", "--batch", "0"],
        ["--preflight", "--wt", "/outside"],
        ["--verify", "secret"],
        ["--verify", "secret", "--preflight"],
        ["--fault", "outside"],
        ["--acquire", "secret", "--pref"],
        [],
    ],
)
def test_cli_never_replaces_inputs_or_echoes_unknown_values(bench, bad, capsys):
    try:
        assert driver.main(bench.cli + bad) == 1
    except SystemExit as exc:
        assert exc.code == 2
    out = capsys.readouterr()
    assert (
        not out.out and out.err and "secret" not in out.err and "outside" not in out.err
    )
    assert not bench.reads
