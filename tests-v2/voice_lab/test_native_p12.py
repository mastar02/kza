"""WK475. Exercise both exact test names, synthetic UDS doubles, and closed replay."""

from __future__ import annotations

import asyncio
from copy import deepcopy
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
        with pytest.raises(Invalid, match="^wt136_origin$"):
            wk.verified(r.root, r.folder, seal, *args)
    with pytest.raises(Invalid, match="wk475_new"):
        await wk.acquire(r.root, r.folder, *r.args)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        wk.verified(r.root, r.folder, "0" * 64, *r.args)
    r.head.write_bytes(b"P13")
    with pytest.raises(Invalid, match="wk475_assets"):
        wk.verified(r.root, r.folder, seal, *r.args)
    assert len(r.reads) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "damage,reason",
    [
        ("prefix", "wk475_folder"),
        ("policy", "wk475_policy"),
        ("folder", "wk475_folder"),
        ("directory", "wk475_folder"),
        ("head", "wk475_assets"),
        ("size", "wk475_assets"),
        ("link", "wk475_files"),
        ("dangling", "wk475_files"),
        ("destination", "wk475_new"),
        ("mode", "ac7_private"),
        ("binary", "fj_binary"),
        ("plan", "wk475_assets"),
        ("clock", "wk475_assets"),
        ("wrong_policy", "wk475_plan"),
        ("wrong_pin", "wk475_plan"),
    ],
)
async def test_refuse_before_model_load(rig, damage, reason, monkeypatch):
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
    elif damage == "size":
        # Both bytes and digest still match. Only the declared size differs.
        assert sha(r.head.read_bytes()) == wk.HEAD
        monkeypatch.setattr(wk, "HEAD_SIZE", wk.HEAD_SIZE + 1)
    elif damage == "dangling":
        r.head.unlink()
        r.head.symlink_to(r.root / "missing")
    elif damage == "destination":
        r.folder.symlink_to(r.root / "missing", target_is_directory=True)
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
    elif damage == "wrong_policy":
        r.args = (*r.args[:2], r.other, *r.args[3:])
    elif damage == "wrong_pin":
        pin = "0" * 64
    with pytest.raises(Invalid, match=f"^{reason}$"):
        await wk.acquire(r.root, r.folder, *r.args, pin=pin)
    assert not r.reads and not r.folder.exists()
    assert r.folder.is_symlink() is (damage == "destination")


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
    reason = {"clock": "wt307_subscription", "policy": "wk475_target"}.get(
        damage, "wk475_drift"
    )
    with pytest.raises(Invalid, match=f"^{reason}$"):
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
    for flag, value in zip(r.cli[2::2], r.cli[3::2], strict=True):
        assert not invoke(flag, value, "--preflight")
    assert not invoke("--policy", r.other, "--preflight")
    assert not invoke("--binary", "private-marker", "--preflight")
    invalid = r.cli.copy()
    invalid[invalid.index("--binary") + 1] = str(r.root / "absent-binary")
    assert wk.main(invalid + ["--preflight"]) == 1
    assert capsys.readouterr() == ("", "wk475_failure\n")
    assert signal.getsignal(signal.SIGTERM) == old
    pin = invoke("--preflight")
    assert pin and not invoke("--acquire", "private-marker") and not r.reads
    assert not invoke("--acquire", pin, "--acquire", pin)
    assert not r.reads and not r.folder.exists()
    seal = invoke("--acquire", pin)
    assert seal and invoke("--verify", seal) == seal
    assert not invoke("--verify", seal, "--verify", seal)
    assert not invoke("--verify", "private-marker")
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


@pytest.mark.asyncio
async def test_binary_must_be_a_path_at_both_entry_points(rig):
    r = rig
    seal = await record(r)
    args = (r.wt, str(r.binary), *r.args[2:])
    folder = r.root / "wk475-next"
    plan = await wk.acquire(r.root, folder, *r.args)
    for pin in (None, plan):
        with pytest.raises(Invalid, match="^wk475_files$"):
            await wk.acquire(r.root, folder, *args, pin=pin)
    assert not folder.exists()
    with pytest.raises(Invalid, match="^wk475_files$"):
        wk.verified(r.root, r.folder, seal, *args)
    assert len(r.reads) == 1


@pytest.mark.asyncio
async def test_pins_distinguish_valid_cohorts_and_batches_before_measurement(
    rig, monkeypatch
):
    r = rig
    cases = fixtures.inputs.bank(80)
    for arm, n in (("variant", 142), ("control", 982)):
        cases.update(
            {f"{arm}-{i}": dict(cohort=arm, initial="on_off") for i in range(n)}
        )
    monkeypatch.setattr(wk.src, "bank", lambda _: cases)
    pins = {}
    for arm, batch, size in (
        ("reference", 0, 80),
        ("variant", 0, 80),
        ("variant", 1, 62),
        ("control", 0, 80),
        ("control", 12, 22),
    ):
        args = (*r.args[:3], arm, "forward", batch)
        scheduled = wk.src.schedule(cases, wk._options(*args[2:]))
        assert len(scheduled) == size
        assert all(cases[item["id"]]["cohort"] == arm for item in scheduled)
        pins[arm, batch] = await wk.acquire(r.root, r.folder, *args)
        if arm != "reference":
            previous = (arm, 0) if batch else ("reference", 0)
            with pytest.raises(Invalid, match="^wk475_plan$"):
                await wk.acquire(r.root, r.folder, *args, pin=pins[previous])
    assert len(set(pins.values())) == 5
    assert not r.reads and not r.folder.exists()


@pytest.mark.asyncio
async def test_control_follows_the_same_sealed_forward_route(rig, monkeypatch):
    r = rig
    # Keep the two fixture ids for controls and provide a real second schedule.
    # Each read gets its own copy, independent of the fixture bank's lifetime.
    original = wk.src.bank(r.root)
    cases = {key: dict(c, cohort="control") for key, c in original.items()}
    cases.update(
        {f"v-{i}": dict(c, cohort="variant") for i, c in enumerate(original.values())}
    )
    monkeypatch.setattr(wk.src, "bank", lambda _: deepcopy(cases))
    r.args = (*r.args[:3], "control", "forward", 0)
    seal = await record(r)
    _, rows, _, index = wk.verified(r.root, r.folder, seal, *r.args)
    assert index["journey"]["options"] == wk._options(*r.args[2:])
    assert [row["case"]["id"] for row in rows] == list(original)
    with pytest.raises(Invalid, match="^wt136_origin$"):
        wk.verified(r.root, r.folder, seal, *r.args[:3], "variant", "forward", 0)
    assert len(r.reads) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name,reason",
    [
        (wk.ASR, "wt136_identity"),
        (wk.ASR, "fj_drain"),
        (wk.RECEIPTS, "wt307_body"),
        (wk.RECEIPTS, "wt307_feed"),
    ],
)
async def test_replay_rejects_corruption_even_after_resealing(
    rig, name, reason, monkeypatch
):
    r = rig
    seal = await record(r)
    monkeypatch.setattr(wk.driver, "_measure", None)
    index_path = r.folder / wk.INDEX
    index = json.loads(wk.storage.locked(index_path, seal))
    path = r.folder / name
    if name == wk.ASR:
        calls = json.loads(path.read_bytes())
        if reason == "wt136_identity":
            calls["identity"]["arm"] = "base"
        else:
            calls["inflight"] = 1
        data = encode(calls)
    else:
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        marker = rows[-1]["events"][-1]
        assert marker["event"] == "feed_end"
        if reason == "wt307_body":
            marker["body"] = None  # Valid r1, missing the mandatory WT307 bracket.
        else:
            rows[-1]["events"].pop()
        data = b"".join(encode(row) for row in rows)
    assert sha(data) != index["files"][name]
    path.write_bytes(data)
    with pytest.raises(Invalid, match="^wt136_origin$"):
        wk.verified(r.root, r.folder, seal, *r.args)
    index["files"][name] = sha(data)
    body = encode(index)
    index_path.write_bytes(body)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        wk.verified(r.root, r.folder, sha(body), *r.args)
    assert len(r.reads) == 1


def _external_pins(r, plan, patch):
    # Model a caller that kept the synthetic inputs before installation.
    # Reuse the plan and measurement but compute the expected index here.
    # Neither the installed directory nor a failed command's stdout is trusted.
    _, _, fixed, _ = wk._freeze(r.root, *r.args[:3], wk._options(*r.args[2:]))
    assert sha(encode(fixed)) == plan
    external = []
    measure = wk.driver._measure

    async def witnessed(*args, **kwargs):
        result = await measure(*args, **kwargs)
        assert not r.folder.exists()
        perf, raw, reads = result
        index = dict(
            fixed,
            native=perf,
            preflight=plan,
            files={"receipts.jsonl": sha(raw), "asr.json": sha(reads)},
        )
        external.append(sha(encode(index)))
        return result

    patch.setattr(wk.driver, "_measure", witnessed)
    return external


@pytest.mark.parametrize("when", ("measure", "staged", "installed", "printed"))
def test_synthetic_stop_cancels_work_or_leaves_an_uncertified_folder(
    rig, when, monkeypatch, capsys
):
    """Call the Python handler directly. No OS signal or service shutdown."""
    r = rig
    plan = asyncio.run(wk.acquire(r.root, r.folder, *r.args))
    previous = signal.getsignal(signal.SIGTERM)
    seen = []

    def stop():
        handler = signal.getsignal(signal.SIGTERM)
        assert callable(handler) and handler is not previous
        seen.append(when)
        handler(signal.SIGTERM, None)

    async def interrupt_native(binary, runtime, env, count, **kwargs):
        assert (runtime / "input.json").is_file()
        stop()
        try:
            await asyncio.sleep(0)
            pytest.fail("native call continued")
        except asyncio.CancelledError:
            seen.append("cancelled")
            raise
        finally:
            seen.append(runtime)

    replay = wk._replay

    def staged(*args, **kwargs):
        result = replay(*args, **kwargs)
        assert not r.folder.exists()
        stop()
        return result

    install = wk.storage.ks._install

    def installed(*args, **kwargs):
        install(*args, **kwargs)
        assert r.folder.is_dir()
        stop()

    def printed(value, **kw):
        # Simulate a stop after the full write, not a partial write or I/O error.
        print(value, **kw)
        if "file" not in kw:
            stop()

    with monkeypatch.context() as patch:
        if when == "measure":
            entry = "subordinate" if r.policy == "probe" else "native"
            patch.setattr(wk.run, entry, interrupt_native)
        elif when == "staged":
            patch.setattr(wk, "_replay", staged)
        else:
            external = _external_pins(r, plan, patch)
            if when == "installed":
                patch.setattr(wk.storage.ks, "_install", installed)
            else:
                patch.setattr(wk, "print", printed, raising=False)
        assert wk.main(r.cli + ["--acquire", plan]) == 1
    io = capsys.readouterr()
    assert signal.getsignal(signal.SIGTERM) is previous
    assert io.err == "wk475_failure\n" and len(r.reads) == 1
    assert not list(r.root.glob(".ac7-*"))
    if when == "measure":
        assert len(seen) == 3 and seen[:2] == ["measure", "cancelled"]
        assert not seen[2].exists()
        assert not io.out and not r.folder.exists()
    elif when == "staged":
        assert seen == [when]
        assert not io.out and not r.folder.exists()
    else:
        assert seen == [when]
        [seal] = external
        assert seal != plan
        assert io.out == (seal + "\n" if when == "printed" else "")
        before = wk.run._stamp(r.root, r.folder)
        wrong = ("1" if seal[0] == "0" else "0") + seal[1:]
        for flag, pin in (("--verify", plan), ("--verify", wrong), ("--acquire", plan)):
            assert wk.main(r.cli + [flag, pin]) == 1
            assert capsys.readouterr() == ("", "wk475_failure\n")
            assert wk.run._stamp(r.root, r.folder) == before
        for pin in (plan, wrong):
            with pytest.raises(Invalid, match="^ac7_seal$"):
                wk.verified(r.root, r.folder, pin, *r.args)
        with pytest.raises(Invalid, match="^wk475_new$"):
            asyncio.run(wk.acquire(r.root, r.folder, *r.args, pin=plan))
        # Even when output matched, the prior command failed. Use the saved pin.
        assert wk.main(r.cli + ["--verify", seal]) == 0
        assert capsys.readouterr() == (seal + "\n", "")
        assert len(r.reads) == 1
