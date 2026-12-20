"""FT70 script order, fresh boundaries, and external sealing on fake fixtures."""

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

import delivery_script_run as run
from experiment import Invalid
from hybrid_run import encode, sha


@pytest.fixture
def panel(monkeypatch):
    cases, base = {}, {}
    for i in range(1204):
        key = f"test-{i:04}"
        cases[key] = dict(split="holdout" if i >= 310 else "tune")
        base[key] = dict(
            condition=dict(
                id=key, scene="solo", model="silent", fault="none", initial="on_off"
            )
        )

    def batch(books, arm, ids):
        return {k: books[arm][k] for k in ids}

    monkeypatch.setattr(run.inputs, "batch", batch)
    books = {arm: {k: arm for k in list(cases)[:312]} for arm in run.inputs.ARMS}
    return cases, {}, base, {}, books


def test_arms_and_positions_are_prescribed(panel):
    keys, batches, plan = run._schedule(panel, "main")
    assert keys == list(panel[0])[:312]
    assert len(batches) == len(plan["schedule"]) == 12
    for i, b in enumerate(batches):
        arm, ids, body, book = b
        assert plan["schedule"][i] == dict(
            arm=arm, pair=i // 2, n=52, conditions=sha(body), book=sha(encode(book))
        )
        assert ids == keys[52 * (i // 2) : 52 * (i // 2 + 1)][:: -1 if i % 2 else 1]
        assert arm == run.inputs.ARMS[(i // 2 + i) % 2] and ids == list(book)
        assert body == encode([panel[2][k]["condition"] for k in ids])
    selected, first, _ = run._schedule(panel, "pilot")
    assert selected == [keys[i] for i in run.tails.PILOT]
    assert first[0][1] == first[1][1][::-1] == selected
    panel[0][selected[2]]["split"] = "holdout"
    with pytest.raises(Invalid, match="ft70_pilot"):
        run._schedule(panel, "pilot")


@pytest.mark.parametrize("k", ["scene", "model", "fault", "id"])
def test_never_changes_the_fj2_conditions(panel, k):
    panel[2]["test-0000"]["condition"][k] = "wrong"
    with pytest.raises(Invalid):
        run._schedule(panel, "main")


@pytest.fixture
def lab(panel, tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    target, tmp = tmp_path / "binary", tmp_path
    active = SimpleNamespace(
        calls=[], fail=None, drift=False, paths=[], stamp=0, output=True
    )
    monkeypatch.setattr(run, "_target", lambda *a: (active.stamp, dict(binary="fake")))
    monkeypatch.setattr(run, "_stamp", lambda _: active.stamp)
    monkeypatch.setattr(run.acquisition, "native_assets", lambda _: {"assets": 1})
    monkeypatch.setattr(run, "_inputs", lambda _: panel)

    @asynccontextmanager
    async def serve(runtime, book):
        assert not list(runtime.iterdir())
        active.paths.append(runtime)
        active.book = book
        yield SimpleNamespace(
            snapshot=lambda: dict(counts={"pending": 0}, book=sha(encode(book)))
        )

    monkeypatch.setattr(run.service, "serve", serve)

    async def child(binary, runtime, env, count):
        assert binary == target and runtime == active.paths[-1]
        data = (runtime / "input.json").read_bytes()
        assert env == run.acquisition.environment(tmp, runtime, sha(data))
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert count == len(active.book)
        active.calls.append((tuple(active.book), sha(encode(active.book))))
        if active.fail == len(active.calls):
            raise TimeoutError
        run.stage.publish(runtime / "receipts.jsonl", data)
        if active.drift:
            active.stamp += 1
        return dict(
            clock="monotonic",
            wall_ns=8,
            child_peak_rss_kib=1,
            cpu_user_s=0.0,
            cpu_sys_s=0.0,
            stdout_sha256="1" * 64,
        )

    monkeypatch.setattr(run.journey, "native", child)

    def rows(raw, order):
        assert raw == encode(order)
        return order

    monkeypatch.setattr(run.acquisition, "rows", rows)

    def join(rows, calls, book):
        assert [x["id"] for x in rows] == list(book)
        assert calls["book"] == sha(encode(book))
        return list(book)

    monkeypatch.setattr(run.service, "join", join)

    def evaluate(root, cases, ledger, base, items, ids, rows, joins):
        assert root == tmp and cases is panel[0] and base is panel[2]
        assert joins == ids == [r["id"] for r in rows]
        return {k: k for k in (ids if active.output else ids[::-1])}

    monkeypatch.setattr(run.table, "evaluate", evaluate)
    monkeypatch.setattr(run.table, "_summary", lambda keys, group: len(group))

    def report(cases, ledger, base, items, panels):
        assert all(list(g) == list(cases)[:312] for g in panels.values())
        return dict(main=True)

    monkeypatch.setattr(run.table, "report", report)
    active.root = tmp
    active.run = lambda mode="pilot", **kw: run.run(tmp, target, "2" * 64, mode, **kw)
    active.checked = []

    # QA: the caller must bind the arm even for the short pilot.
    monkeypatch.setattr(
        run.table, "_check", lambda result, base, arm: active.checked.append(arm)
    )
    return active


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,n", [("main", 12), ("pilot", 2)])
async def test_rebuild_has_no_child_or_socket_and_input_order_is_preserved(
    lab, mode, n
):
    digest = await lab.run(mode, preflight=True)
    assert not lab.calls and run.identity.digest(digest)
    seal = await lab.run(mode)
    assert len(lab.calls) == n and not any(p.exists() for p in lab.paths)
    assert lab.checked[:2] == list(run.inputs.ARMS)
    assert await lab.run(mode, verify=seal) == seal
    assert len(lab.calls) == n and lab.checked[:n] == lab.checked[n:]
    with pytest.raises(Invalid):
        await lab.run(mode)
    with pytest.raises(Invalid):
        await lab.run(mode, verify="0" * 64)
    assert len(lab.calls) == n


@pytest.mark.asyncio
async def test_only_sealed_prefix_survives_an_interruption(lab):
    lab.fail = 2
    with pytest.raises(TimeoutError):
        await lab.run()
    out = lab.root / "ft70-script-pilot"
    path = lab.root / "ft70-script-pilot-00"
    pin = sha((path / run.INDEX).read_bytes())
    assert not out.exists() and not any(p.exists() for p in lab.paths)
    with pytest.raises(Invalid):
        await lab.run(prior=["7" * 64])
    with pytest.raises(Invalid):
        await lab.run()
    assert len(lab.calls) == 2
    seal = await lab.run(prior=[pin])
    assert len(lab.calls) == 3 and lab.calls[1] == lab.calls[2]
    assert await lab.run(verify=seal) == seal
    assert len(lab.calls) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("part", (*run.FILES, *run.TOTALS, run.INDEX, "extra"))
async def test_all_parts_checked_without_native_retry(lab, part):
    seal = await lab.run()
    d = lab.root / (
        "ft70-script-pilot" if part in run.TOTALS else "ft70-script-pilot-01"
    )
    (d / part).write_bytes(b"{}")
    with pytest.raises(Invalid):
        await lab.run(verify=seal)
    assert len(lab.calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("reason", ["output", "binary"])
async def test_unchecked_receipts_are_never_sealed(lab, reason):
    lab.output = reason != "output"
    lab.drift = reason == "binary"
    with pytest.raises(Invalid):
        await lab.run()
    assert len(lab.calls) == 1 and not list(lab.root.glob("ft70*"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(prior=["invalid"]),
        dict(prior=["0" * 64] * 3),
        dict(verify="7" * 64, preflight=True),
        dict(prior=["0" * 64], preflight=True),
    ],
)
async def test_mode_rejection_before_capture(lab, kwargs):
    with pytest.raises(Invalid):
        await lab.run(**kwargs)
    assert not lab.calls
