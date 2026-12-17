"""LP5-Q tests with a stub model, closed mock schedules and no devices."""

import asyncio
from builtins import ExceptionGroup
from contextlib import asynccontextmanager
from copy import deepcopy
import json
import os
from types import SimpleNamespace
import sys

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import journey_asr
import journey_child
import journey_inputs as src
import journey_pool as q
import profile_stage as storage
import test_journey_join as rpc
import test_journey_run as f


def _producer():
    value = f.source()
    value["journey"].update(f.manifest(q.REQUIRED))
    return value


@pytest.fixture
def rig(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    out = root / "lp5-realization"
    cases = f.bank(3)
    target = dict(
        git=q.NATIVE,
        sha256=q.BINARY,
        path="target/release/deps/voice_lab-" + "1" * 16,
        test=src.TEST,
    )
    identity = deepcopy(f.registry()["identity"])
    monkeypatch.setattr(q, "ENGINE", sha(encode(identity)))
    monkeypatch.setattr(src, "native_assets", lambda r: src.ASSETS)
    monkeypatch.setattr(src, "bank", lambda r: cases)
    monkeypatch.setattr(src, "target", lambda *a: target)
    monkeypatch.setattr(q.runner, "source", _producer)
    warm = []
    model = SimpleNamespace(config=object())
    paths = []
    opened = []
    running = []
    close = []
    barrier = asyncio.Event()

    @asynccontextmanager
    async def watch():
        yield [dict(elapsed_ns=50), dict(at_ns=252)]

    def validate(samples):
        if samples != [dict(elapsed_ns=50), dict(at_ns=252)]:
            raise Invalid("invalid")

    @asynccontextmanager
    async def command(r):
        assert r == root
        opened.append(model)
        try:
            yield model, identity, 100
        finally:
            close.append(model)

    class Service:
        def __init__(self, path, runtime, meta, elapsed):
            assert runtime is model and meta is identity and elapsed == 100
            self.path = path
            self.active = True
            self.polls = 0

        def snapshot(self):
            self.polls += 1
            return dict(rpc.server(), identity=identity, inflight=int(self.polls == 1))

        async def _warm(self):
            assert not running
            warm.append(self.path)

    @asynccontextmanager
    async def endpoint(s, fd, config):
        assert (
            os.path.samestat(s.path.parent.stat(), os.fstat(fd))
            and config is model.config
        )
        paths.append(s.path.parent)
        try:
            yield
        finally:
            s.active = False

    async def native(binary, runtime, env, count, *, test):
        assert len(warm) == 4 and runtime in paths and binary == root / "test"
        original = storage.locked(runtime / "input.json")
        assert env == src.environment(root, runtime, sha(original))
        rows = json.loads(original)
        assert len(rows) == count
        running.append(runtime)
        if len(running) == 4:
            barrier.set()
        await asyncio.wait_for(barrier.wait(), 1)
        raw = b"".join(
            encode(dict(f.row(r), schema=src.wire_schema(test))) for r in rows
        )
        storage.publish(runtime / "receipts.jsonl", raw)
        return dict(
            clock="monotonic",
            wall_ns=102,
            cpu_user_s=0.1,
            cpu_sys_s=0.001,
            child_peak_rss_kib=201,
            stdout_sha256=sha(raw),
        )

    monkeypatch.setattr(q.gauge, "watch", watch)
    monkeypatch.setattr(q.gauge, "validate", validate)
    monkeypatch.setattr(journey_asr.worker, "command", command)
    monkeypatch.setattr(journey_asr, "Service", Service)
    monkeypatch.setattr(journey_asr, "endpoint", endpoint)
    monkeypatch.setattr(journey_child, "native", native)
    args = (root, out, root / "wt", root / "test", "reference", 0)
    return SimpleNamespace(**locals())


def test_full_reversal_before_batch_and_rotation():
    cases = {k: dict(c, cohort="variant") for k, c in f.bank(142).items()}

    def args(batch, lane):
        return src.schedule(cases, q._options("variant", batch, lane))

    assert args(0, "af") + args(1, "af") == list(
        reversed(args(0, "br") + args(1, "br"))
    )
    assert len(args(1, "br")) == 62
    assert [
        q._layout(a, n)[0]
        for a, n in (("variant", 0), ("variant", 1), ("reference", 0), ("control", 0))
    ] == list(q.LANES)


@pytest.mark.asyncio
async def test_shared_slot_distinct_houses_exact_bytes_and_cold_replay(rig):
    pre = await q.run(*rig.args, preflight=True)
    assert not rig.opened and not rig.out.exists()
    pin = await q.run(*rig.args)
    assert rig.opened == rig.close == [rig.model]
    assert len(set(rig.paths)) == 4 and not any(p.exists() for p in rig.paths)
    assert rig.running == rig.paths
    meta, lanes = q.verified(rig.root, rig.out, pin)
    assert list(lanes) == ["br", "ar", "af", "bf"] and meta["plan"] == pre
    for k, (rows, server, idx) in lanes.items():
        assert server["inflight"] == 0
        expected = src.MARGIN_TEST if k.startswith("b") else src.TEST
        assert idx["binary"]["test"] == expected
        raw = (rig.out / ("fj1-" + k) / "receipts.jsonl").read_bytes()
        assert raw.count(src.wire_schema(expected).encode()) == len(rows) == 3
        assert all(r["schema"] == src.SCHEMA for r in rows)
        assert rows[0]["case"]["id"] == ("x-0" if k.endswith("f") else "x-2")
    with pytest.raises(Invalid):
        await q.run(*rig.args)
    assert len(rig.opened) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        "swap",
        "arm",
        "batch",
        "load",
        "asr",
        "old",
        "sibling",
        "side",
        "gauge",
        "extra",
        "file",
        "plan",
        "native",
        "server",
        "launch",
        "same",
        "span",
    ],
)
async def test_even_a_resealed_cross_lane_mismatch_fails(rig, bad):
    pin = await q.run(*rig.args)
    doc = rig.out / q.REPORT
    meta = storage.record(doc.read_bytes(), "test")
    base = rig.out / "fj1-af"
    index = base / "index.json"
    body = storage.record(index.read_bytes(), "test")
    if bad in ("arm", "batch", "gauge", "extra", "plan", "launch"):
        key = "samples" if bad == "gauge" else bad
        meta[key] = dict(
            arm="control",
            batch=False,
            gauge=["unsafe"],
            extra=3,
            plan="a" * 64,
            launch=list(q.LANES),
        )[bad]
    elif bad == "swap":
        a = rig.out / "fj1-ar"
        a.rename(rig.out / "temp")
        base.rename(a)
        (rig.out / "temp").rename(base)
        p = meta["indices"]
        p["ar"], p["af"] = p["af"], p["ar"]
    elif bad == "same":
        meta["indices"]["bf"] = meta["indices"]["af"]
    elif bad == "file":
        (rig.out / "extra").touch()
    else:
        if bad in ("load", "asr", "server"):
            path = base / "asr.json"
            obs = storage.record(path.read_bytes(), "test")
            if bad == "server":
                obs = dict(rpc.server(rpc.call()), identity=rig.identity)
            elif bad == "asr":
                obs["identity"]["max_pending"] += 1
            else:
                obs["load_ns"] += 1
            path.write_bytes(encode(obs))
            body["files"]["asr.json"] = sha(path.read_bytes())
        elif bad == "old":
            body["source"]["git"] = q.provenance.PRODUCER
        elif bad == "sibling":
            body["source"]["git"] = "e" * 40
        elif bad == "side":
            body["binary"]["test"] = src.MARGIN_TEST
        elif bad == "native":
            body["binary"]["sha256"] = "d" * 64
        elif bad == "span":
            body["native"]["wall_ns"] += 1
        index.write_bytes(encode(body))
        meta["indices"]["af"] = sha(index.read_bytes())
    doc.write_bytes(encode(meta))
    for digest in {pin, sha(doc.read_bytes())}:
        with pytest.raises(Invalid):
            q.verified(rig.root, rig.out, digest)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        "changed",
        "bad_input",
        "wrong_schema",
        "asr",
        "missing",
        "bad_native",
        "changed_plan",
        "gauge",
    ],
)
async def test_failure_never_publishes_a_subset(rig, monkeypatch, bad):
    if bad == "changed":
        first = _producer()
        it = iter((first, dict(first, git="c" * 40)))
        monkeypatch.setattr(q.runner, "source", lambda: next(it))
    if bad == "asr":
        rig.identity["default_beam"] = 2
    if bad == "missing":
        del rig.target["path"]
    if bad == "bad_native":
        rig.target["sha256"] = "e" * 64
    if bad == "gauge":
        monkeypatch.setattr(
            q.gauge, "validate", lambda s: (_ for _ in ()).throw(Invalid("gauge"))
        )
    if bad == "changed_plan":
        rig.args = (*rig.args[:-1], True)
    if bad in ("bad_input", "wrong_schema"):

        async def tamper(*args, test):
            ret = await rig.native(*args, test=src.TEST)
            if bad == "bad_input":
                (args[1] / "input.json").write_bytes(b"[]")
            return ret

        monkeypatch.setattr(journey_child, "native", tamper)
    with pytest.raises(Invalid):
        await q.run(*rig.args)
    assert not rig.out.exists() and not list(rig.root.iterdir())
    assert rig.close == rig.opened and not any(p.exists() for p in rig.paths)


@pytest.mark.asyncio
async def test_failure_cancels_all_other_consumers(rig, monkeypatch):
    cancelled = []

    async def fail(_bin, path, *args, **kwargs):
        if path == rig.paths[0]:
            await asyncio.sleep(0)
            raise Invalid("bad")
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.append(path)

    monkeypatch.setattr(journey_child, "native", fail)
    with pytest.raises(ExceptionGroup):
        await asyncio.wait_for(q.run(*rig.args), 2)
    assert set(cancelled) == set(rig.paths[1:]) and len(cancelled) == 3
    assert rig.opened == rig.close and not rig.out.exists()
    assert not any(p.exists() for p in rig.paths)


@pytest.mark.asyncio
async def test_drain_timeout_cleans_the_whole_batch(rig, monkeypatch):
    monkeypatch.setattr(q, "DRAIN_SECONDS", 0.001)
    with pytest.raises(Invalid, match="^fj_drain$"):
        await q.run(*rig.args)
    assert rig.opened == rig.close and not rig.out.exists()
    assert len(rig.running) == 4 and not any(p.exists() for p in rig.paths)


def test_shutdown_cancels_at_an_await_without_losing_ownership(
    rig, monkeypatch, capsys
):
    argv = [
        "pool",
        str(rig.root),
        str(rig.out),
        "--wt",
        "x",
        "--binary",
        "y",
        "--batch",
        "0",
        "--arm",
        "reference",
    ]
    monkeypatch.setattr(q.resource, "setrlimit", lambda *_: None)
    monkeypatch.setattr(sys, "argv", argv)
    called = []

    def remember(loop, sig, handler):
        assert sig == q.signal.SIGTERM
        called.append(handler)

    monkeypatch.setattr(asyncio.SelectorEventLoop, "add_signal_handler", remember)
    monkeypatch.setattr(
        asyncio.SelectorEventLoop, "remove_signal_handler", lambda *_: True
    )

    async def cancel(*args, **kwargs):
        called[0]()
        await asyncio.sleep(0)

    monkeypatch.setattr(q, "run", cancel)
    assert q.main() == 143 and capsys.readouterr().err == "lp5_interrupted\n"


def test_verify_never_executes_and_rejects_options(rig, monkeypatch, capsys):
    pin = asyncio.run(q.run(*rig.args))
    argv = ["pool", str(rig.root), str(rig.out), "--verify", pin]
    monkeypatch.setattr(q.resource, "setrlimit", lambda *_: None)
    monkeypatch.setattr(sys, "argv", argv)
    assert q.main() == 0
    assert capsys.readouterr().out == pin + "\n"
    for extra in (["--batch", "0"], ["--preflight"], ["--binary", "canary"]):
        monkeypatch.setattr(sys, "argv", argv + extra)
        assert q.main() == 1
        assert capsys.readouterr().err == "lp5_mode\n"
    assert len(rig.opened) == 1
