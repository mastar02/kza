"""WK475. Exercise both exact test names, synthetic UDS doubles, and closed replay."""

from __future__ import annotations

import asyncio
import json
import os
import signal
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import native_p12 as wk
import test_adapted_bracket as bracket
import test_adapted_journey as fixtures

_fake = fixtures._fake
bench = fixtures.bench


@pytest.fixture(params=wk.POLICIES)
def rig(bench, request, monkeypatch):
    x = bench
    policy = request.param
    # The shell stub accepts only the assigned test. Its r1 rows include
    # WT307 brackets and contain no command, publication or caller data.
    test = wk.src.TEST if policy == "ordinary" else wk.run.SUBORDINATE_TEST
    template = x.binary.read_bytes()
    start, rest = template.split(b"journey::live_synthetic_house)\n", 1)
    marker, payload = rest.split(b"\n", 1)
    raw, _ = payload.split(b"\nOBS\n", 1)
    tail = template[template.index(b"\n*) exit") :]
    rows = [dict(json.loads(line), **bracket._row()) for line in raw.splitlines()]
    x.binary.write_bytes(
        start
        + test.encode("ascii")
        + b")\n"
        + marker
        + b"\n"
        + b"".join(encode(row) for row in rows)
        + b"OBS\n;;"
        + tail
    )
    monkeypatch.setattr(wk, "REVISION", wk.driver.REVISION)
    monkeypatch.setattr(wk, "BINARY", sha(x.binary.read_bytes()))
    head = x.root / "assets/models/wakeword/probe-12.onnx"
    head.parent.mkdir(parents=True)
    head.write_bytes(b"P12")
    head.chmod(0o600)
    monkeypatch.setattr(wk, "HEAD", sha(b"P12"))
    monkeypatch.setattr(wk, "HEAD_SIZE", 3)
    return SimpleNamespace(
        head=head,
        test=test,
        wt=x.wt,
        binary=x.binary,
        reads=x.reads,
        root=x.root,
        folder=x.root / "wk475-test",
        policy=policy,
        other="probe" if policy == "ordinary" else "ordinary",
        args=(x.wt, x.binary, policy, "reference", "forward", 0),
        cli=[
            str(x.root),
            "test",
            "--wt",
            str(x.wt),
            "--binary",
            str(x.binary),
            "--policy",
            policy,
            "--arm",
            "reference",
            "--order",
            "forward",
            "--batch",
            "0",
        ],
    )


async def record(r):
    pin = await wk.acquire(r.root, r.folder, *r.args)
    assert not r.reads and not r.folder.exists()
    out = await wk.acquire(r.root, r.folder, *r.args, pin=pin)
    assert len(r.reads) == 1 and wk.origin.digest(out)
    return out


@pytest.mark.asyncio
async def test_same_format_different_native_entry_points_and_sealed_replay(
    rig, monkeypatch
):
    r = rig
    seal = await record(r)
    monkeypatch.setattr(wk.driver, "_measure", None)
    cases, rows, calls, index = wk.verified(r.root, r.folder, seal, *r.args)
    assert len(cases) == len(rows) == 2
    assert index["policy"] == r.policy
    assert index["schema"] == wk.SCHEMA and index["plan"] == wk.PLAN
    assert index["clock"] == wk.driver.PJ81_PLAN and index["probe"] == wk.HEAD
    assert calls["identity"]["arm"] == index["engine"] == "wla1"
    assert index["journey"]["binary"]["test"] == r.test
    assert len(r.reads) == 1
    for args in (
        (*r.args[:2], r.other, *r.args[3:]),
        (*r.args[:4], "reverse", 0),
    ):
        with pytest.raises(Invalid):
            wk.verified(r.root, r.folder, seal, *args)
    with pytest.raises(Invalid, match="wk475_new"):
        await wk.acquire(r.root, r.folder, *r.args)
    with pytest.raises(Invalid):
        wk.verified(r.root, r.folder, "0" * 64, *r.args)
    r.head.write_bytes(b"P13")
    with pytest.raises(Invalid, match="wk475_assets"):
        wk.verified(r.root, r.folder, seal, *r.args)
    assert len(r.reads) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "damage",
    [
        "prefix",
        "policy",
        "folder",
        "directory",
        "head",
        "link",
        "mode",
        "binary",
        "plan",
        "clock",
        "wrong_arm",
        "wrong_pin",
    ],
)
async def test_refuse_before_model_load(rig, damage, monkeypatch):
    r = rig
    pin = await wk.acquire(r.root, r.folder, *r.args)
    if damage == "prefix":
        r.folder = r.root / "wt136-test"
    elif damage == "folder":
        r.folder = r.root / "wk475-score-test"
    elif damage == "directory":
        r.folder = r.root / "nest" / r.folder.name
    elif damage == "policy":
        r.args = (*r.args[:2], True, *r.args[3:])
    elif damage == "head":
        r.head.write_bytes(b"P13")
    elif damage == "link":
        other = r.head.rename(r.head.with_name("other"))
        r.head.symlink_to(other)
    elif damage == "mode":
        r.head.chmod(0o644)
    elif damage == "binary":
        r.binary.write_bytes(r.binary.read_bytes() + b"\n")
    elif damage == "plan":
        monkeypatch.setattr(wk, "PLAN", "0" * 64)
    elif damage == "clock":
        monkeypatch.setattr(wk.driver, "PJ81_PLAN", "0" * 64)
    elif damage == "wrong_arm":
        r.args = (*r.args[:2], r.other, *r.args[3:])
    elif damage == "wrong_pin":
        pin = "0" * 64
    with pytest.raises(Invalid):
        await wk.acquire(r.root, r.folder, *r.args, pin=pin)
    assert not r.reads and not r.folder.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("damage", ["clock", "head", "schedule", "policy", "source"])
async def test_no_publication_on_mid_run_drift_or_incomplete_bracket(
    rig, monkeypatch, damage
):
    r = rig
    plan = await wk.acquire(r.root, r.folder, *r.args)
    measure = wk.driver._measure

    async def corrupt(root, binary, order, engine, *, subordinate):
        assert subordinate is (r.policy == "probe")
        perf, raw, reads = await measure(
            root, binary, order, engine, subordinate=subordinate
        )
        if damage == "head":
            clone = r.head.with_name("replacement")
            clone.write_bytes(r.head.read_bytes())
            clone.chmod(0o600)
            os.replace(clone, r.head)
        elif damage == "schedule":
            order.reverse()
        elif damage == "clock":
            rows = [json.loads(row) for row in raw.splitlines()]
            rows[-1]["events"] = []
            raw = b"".join(encode(row) for row in rows)
        elif damage == "policy":
            monkeypatch.setattr(wk.run, "SUBORDINATE_TEST", wk.src.TEST)
        else:
            original = wk.run.source()
            monkeypatch.setattr(wk.run, "source", lambda: dict(original, git="1" * 40))
        return perf, raw, reads

    monkeypatch.setattr(wk.driver, "_measure", corrupt)
    with pytest.raises(Invalid):
        await wk.acquire(r.root, r.folder, *r.args, pin=plan)
    assert len(r.reads) == 1 and not r.folder.exists()


def test_cli_seals_each_mode_and_keeps_errors_closed(rig, capsys):
    r = rig
    old = signal.getsignal(signal.SIGTERM)

    def invoke(*args):
        rc = wk.main(r.cli + list(args))
        io = capsys.readouterr()
        assert signal.getsignal(signal.SIGTERM) == old
        if rc == 0:
            assert io.err == "" and wk.origin.digest(io.out.strip())
            return io.out.strip()
        assert rc == 1 and io.out == "" and io.err == "wk475_failure\n"
        return None

    assert not invoke("--preflight", "--preflight")
    assert not invoke("--policy", r.other, "--preflight")
    pin = invoke("--preflight")
    assert pin and not invoke("--acquire", "private-marker") and not r.reads
    seal = invoke("--acquire", pin)
    assert seal and invoke("--verify", seal) == seal
    assert not invoke("--verify", seal, "--verify", seal)
    assert len(r.reads) == 1


@pytest.mark.asyncio
async def test_stop_before_work_and_historical_registry_stays_closed(rig):
    r = rig
    stop = wk._Stop()
    stop.signal()
    with pytest.raises(Invalid, match="wk475_stopped"):
        await stop.run(r.root, r.folder, *r.args, pin=None)
    with pytest.raises(Invalid, match="fj_binary"):
        await wk.run.native(None, None, None, 1, test=wk.run.SUBORDINATE_TEST)
    with pytest.raises(Invalid, match="fj_batch"):
        await wk.run.native(None, None, None, False, test=None)
    with pytest.raises(Invalid, match="fj_batch"):
        await wk.run.subordinate(None, None, None, True)
    with pytest.raises(Invalid, match="wt136_mode"):
        await wk.driver._measure(None, None, None, None, subordinate=1)
    stopped = wk._Stop()
    stopped.owner = asyncio.create_task(asyncio.sleep(2))
    stopped.signal()
    with pytest.raises(asyncio.CancelledError):
        await stopped.owner
    assert not r.reads


def test_control_never_reversed_or_out_of_schedule():
    for cohort, order, batch in (
        ("control", "reverse", 0),
        ("control", "forward", 13),
        ("wiring", "reverse", 0),
        ("variant", "forward", True),
        ("reference", "forward", 1),
    ):
        with pytest.raises(Invalid):
            wk._options("probe", cohort, order, batch)
