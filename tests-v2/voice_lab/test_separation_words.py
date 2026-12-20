"""SS120-W. Synthetic PCM only. Real local socket and two irregular schedules."""

import asyncio
from pathlib import Path

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha, encode
import separation_words as lab
import test_delivery_signal_runs as transport

book = transport.book
setup = transport.setup
harness = transport.harness
lab_fixture = transport.lab


@pytest.fixture(name="lab")
def socket_lab(lab_fixture):
    return lab_fixture


def _pcm(n=1280, value=0.25):
    return np.frombuffer(np.full(n, value, dtype="<f4").tobytes(), dtype="<f4")


def _data(sizes):
    cases = {f"tune-{i//1000}-{i%1000:03}-0": dict(i=i) for i in range(1204)}
    keys = list(cases)
    clips = {
        arm: {key: dict(start=0, end=1280 * (i + 1)) for key in keys[i : i + n]}
        for i, (arm, n) in enumerate(zip(lab.ARMS, sizes, strict=True))
    }
    extra = {a: [] for a in lab.ARMS}
    extra["noisy"] = [keys[1]]
    wave = {a: _pcm(1280 * (i + 1)) for i, a in enumerate(lab.ARMS)}
    jobs = [(k, a, wave[a]) for k in cases for a in lab.ARMS if k in clips[a]]
    inventory = lab.src._inventory(cases, clips, extra, jobs)
    return (137, cases, clips, extra, jobs, inventory)


def _set(h, patch, sizes):
    data = h.samples = _data(sizes)
    patch.setattr(lab.src, "load", lambda root: data)
    patch.setattr(lab.src, "_stamps", lambda root: h.samples[0])
    if sizes != lab.src.SIZES:
        patch.setattr(lab.src, "SIZES", sizes)
        patch.setattr(lab, "WIDTH", sum(sizes) // 2)
    patch.setattr(lab, "GRID", sha(encode(data[-1])))
    return h


@pytest.fixture
def small(setup, monkeypatch):
    return _set(setup, monkeypatch, (2, 3, 3, 2))


def test_sockets_bind_irregular_clips_and_replay_without_gpu(small, capfd):
    h = small
    plan = lab.run(h.root)
    assert not h.decodes and not (h.root / lab.src.OUT).exists()
    assert lab.main([str(h.root), "--preflight"]) == 0
    assert capfd.readouterr().out.strip() == plan
    with pytest.raises(Invalid, match="ss120w_preflight"):
        lab.run(h.root, acquire=sha(b"wrong"))
    assert h.loads == 0
    assert lab.main([str(h.root), "--acquire", plan]) == 0
    seal = capfd.readouterr().out.strip()
    assert lab.main([str(h.root), "--verify", seal]) == 0
    assert capfd.readouterr().out.strip() == seal
    assert lab.run(h.root, verify=seal) == seal
    assert lab.main([str(h.root), "--verify", plan]) == 1
    assert capfd.readouterr().err == "ss120w_failed\n"
    assert h.loads == h.unloads == 4
    assert all(options["beam_size"] == 5 for _, options in h.decodes)
    assert len(h.decodes) == 24
    folder = h.root / lab.src.OUT
    files = lab._stored(folder, seal)
    assert set(files) == {*lab.FILES, lab.INDEX}
    index = lab.runs._load_pass(files[lab.INDEX])
    assert index.pop("outputs") == {n: sha(files[n]) for n in lab.FILES}
    assert sha(encode(index)) == plan
    assert index["synthetic_only"] is index["diagnostic_only"] is True
    for name in (
        "pilot",
        "independent_validation",
        "initial_trial_eligible",
        "production_authorized_by_report",
    ):
        assert index[name] is False
    wire = [
        (r["id"], r["view"], r["samples"])
        for n in lab.FILES[:-1]
        for r in lab.runs._load_pass(files[n])["client"]
    ]
    wanted = [(k, a, p.size) for k, a, p in h.samples[4]]
    assert wire == wanted + wanted[::-1]
    before = {p.name: p.stat() for p in folder.iterdir()}
    cases, clips, passes = lab.load(h.root, seal)
    assert tuple(passes) == lab.ORDERS
    assert cases == h.samples[1] and clips == h.samples[2]
    for byarm in passes.values():
        assert tuple(byarm) == lab.ARMS
        for a in lab.ARMS:
            assert list(byarm[a]) == list(clips[a])
    assert {p.name: p.stat() for p in folder.iterdir()} == before
    assert h.loads == h.unloads == 4
    with pytest.raises(Invalid, match="ss120w_new"):
        lab.run(h.root, acquire=plan)


def test_whole_matrix_two_passes_every_reply_is_in_its_original_arm(setup, monkeypatch):
    h = _set(setup, monkeypatch, lab.src.SIZES)
    records = []

    async def capture(root, chunk, plan):
        assert len(plan(chunk)) == 703
        fake = transport._mock(chunk, lab.runs._identity(h.root, h.source[0])[0])
        records.extend(fake["client"])
        return fake

    monkeypatch.setattr(lab.runs.probe, "_capture_jobs", capture)
    plan = lab.run(h.root)
    seal = lab.run(h.root, acquire=plan)
    _, _, passes = lab.load(h.root, seal)
    assert len(records) == 2 * 1406
    for order, rows in zip(lab.ORDERS, (records[:1406], records[1406:]), strict=True):
        for row in rows:
            assert passes[order][row["view"]][row["id"]] == row["read"]
    assert not h.decodes


@pytest.mark.parametrize(
    "fault",
    [
        "empty",
        "nan",
        "over",
        "dtype",
        "meta",
        "slice",
        "contiguous",
        "unfrozen",
        "grid",
        "long",
        "byte",
        "shape",
        "id",
        "arm",
        "dup",
        "job",
    ],
)
def test_plan_rejects_ambiguous_slots_before_capture(fault):
    key, arm = "guard-0-123-3", "noisy"
    pcm = _pcm()
    if fault == "empty":
        pcm = _pcm(0)
    if fault == "over":
        pcm = _pcm(value=1.01)
    if fault == "nan":
        pcm = _pcm(value=float("nan"))
    if fault == "dtype":
        pcm = np.frombuffer(pcm.base, dtype="<i4")
    if fault == "meta":
        pcm = np.frombuffer(pcm.base, dtype=np.dtype("<f4", metadata={"k": 1}))
    if fault == "slice":
        pcm = _pcm(2560)[::2]
    if fault == "contiguous":
        pcm = _pcm(2560)[:1280]
    if fault == "byte":
        pcm = np.frombuffer(memoryview(pcm.base), dtype="<f4")
    if fault == "shape":
        pcm = pcm.reshape(-1, 1)
    if fault == "unfrozen":
        pcm = pcm.copy()
    if fault == "grid":
        pcm = _pcm(1279)
    if fault == "long":
        pcm = _pcm(1280 * 88)
    if fault == "id":
        key = "guard-0-123-3x"
    if fault == "arm":
        arm = "other"
    jobs = [(key, arm, pcm)]
    if fault == "dup":
        jobs *= 2
    if fault == "job":
        jobs = [list(jobs[0])]
    with pytest.raises(Invalid, match="ss120w_(wave|position|job)"):
        lab._jobs(jobs, len(jobs))


@pytest.mark.parametrize(
    "fault", ["manifest", "read", "timing", "duplicate", "missing", "other", "metric"]
)
def test_resigned_files_still_have_to_join_the_verified_shards(small, fault):
    h = small
    seal = lab.run(h.root, acquire=lab.run(h.root))
    folder = h.root / lab.src.OUT
    old = lab._stored(folder, seal)
    manifest = lab.runs._load_pass(old[lab.INDEX])
    name = lab.FILES[1]
    body = lab.runs._load_pass(old[name])
    if fault == "manifest":
        manifest["production_authorized_by_report"] = True
    if fault == "read":
        body["client"][2]["read"]["text"] = "Synthetic"
    if fault == "timing":
        body["client"][1]["wall_ns"] = True
    if fault == "duplicate":
        body = lab.runs._load_pass(old[lab.FILES[0]])
    if fault == "missing":
        body["client"].pop()
    if fault == "other":
        (folder / "extra").write_bytes(b"x")
    if fault == "metric":
        name = "metrics.json"
        body = {"calls": 7}
    manifest["outputs"][name] = sha(encode(body))
    (folder / name).write_bytes(encode(body))
    (folder / lab.INDEX).write_bytes(encode(manifest))
    why = {
        "other": "ft64_files",
        "manifest": "ss120w_manifest",
        "read": "ft64v_result",
        "timing": "ft64v_result",
        "duplicate": "ft64v_request",
        "missing": "ft64v_schedule",
        "metric": "ss120w_replay",
    }
    with pytest.raises(Invalid, match=why[fault]):
        lab.load(h.root, sha(encode(manifest)))
    assert h.loads == 4


@pytest.mark.parametrize(
    "fault",
    [
        "stamps",
        "cases",
        "wave",
        "cross_shard_duplicate",
        "head",
        "identity",
        "order",
    ],
)
def test_fail_closed_on_changed_inputs(small, monkeypatch, fault):
    h = small
    plan = lab.run(h.root)
    jobs = h.samples[4]
    turns = []

    async def change(root, chunk, planner):
        turns.append(1)
        if len(turns) == 3:
            if fault == "head":
                h.source[0]["git"] = "b" * 40
            if fault == "identity":
                h.fail = "drift"
            if fault == "wave":
                jobs[-1] = (*jobs[-1][:2], _pcm(1280, 0.1))
            if fault == "stamps":
                monkeypatch.setattr(lab.src, "_stamps", lambda root: 138)
            if fault == "cases":
                h.samples[1][jobs[0][0]]["i"] = 10001
            if fault == "order":
                chunk.reverse()
        planner(chunk)
        return transport._mock(chunk, lab.runs._identity(root, h.source[0])[0])

    if fault == "cross_shard_duplicate":
        jobs[-1] = jobs[0]
    monkeypatch.setattr(lab.runs.probe, "_capture_jobs", change)
    why = {
        "stamps": "ss120w_changed",
        "head": "ss120w_changed",
        "identity": "ss120w_changed",
        "wave": "ss120w_grid",
        "cases": "ss120w_grid",
        "order": "ss120w_plan",
        "cross_shard_duplicate": "ss120w_position",
    }
    with pytest.raises(Invalid, match=why[fault]):
        lab.run(h.root, acquire=plan)
    assert len(turns) == 0 if fault == "cross_shard_duplicate" else len(turns) >= 3
    assert not (h.root / lab.src.OUT).exists()


def test_modes_never_switch_to_acquire_on_invalid_pin(tmp_path):
    for value in [None, True, 0, "", "a" * 63, Path("sample")]:
        with pytest.raises(Invalid, match="ss120w_pin"):
            lab.load(tmp_path, value)
    with pytest.raises(Invalid, match="ss120w_mode"):
        lab.run(tmp_path, verify="0" * 64, acquire="0" * 64)
    for name in ("verify", "acquire"):
        with pytest.raises(Invalid, match="ss120w_mode"):
            lab.run(tmp_path, **{name: True})
    for root in (str(tmp_path), Path("relative")):
        with pytest.raises(Invalid, match="ss120w_root"):
            lab.run(root)
    with pytest.raises(Invalid, match="ss120w_jobs"):
        lab._jobs([], 1)


@pytest.mark.parametrize(
    "error", [KeyboardInterrupt, asyncio.CancelledError, RuntimeError]
)
def test_interrupt_discloses_no_context_or_partial_results(
    small, monkeypatch, error, capsys
):
    h = small
    plan = lab.run(h.root)
    calls = []

    async def stop(root, chunk, planner):
        calls.append(1)
        if len(calls) == 3:
            raise error("sensitive context")
        planner(chunk)
        return transport._mock(chunk, lab.runs._identity(root, h.source[0])[0])

    monkeypatch.setattr(lab.runs.probe, "_capture_jobs", stop)
    assert lab.main([str(h.root), "--acquire", plan]) == (
        1 if error is RuntimeError else 130
    )
    out, err = capsys.readouterr()
    assert not out and err == ("ss120w_failed\n" if error is RuntimeError else "")
    assert len(calls) == 3 and not (h.root / lab.src.OUT).exists()


@pytest.mark.parametrize("fault", ["duplicate", "absent"])
def test_checked_replies_are_joined_across_shards_exactly_once(
    small, monkeypatch, fault
):
    h = small
    seen = []
    verify = lab.runs.judge._verify

    def alter(*args):
        reads, metrics = verify(*args)
        if not seen:
            seen.append(reads)
        elif fault == "duplicate":
            reads = seen[0]
        else:
            reads = {}
        return reads, metrics

    monkeypatch.setattr(lab.runs.judge, "_verify", alter)
    with pytest.raises(
        Invalid, match="ss120w_repeat" if fault == "duplicate" else "ss120w_reads"
    ):
        lab.run(h.root, acquire=lab.run(h.root))
    assert h.loads == 2 and not (h.root / lab.src.OUT).exists()


def test_unpinned_inventory_does_not_start_a_service():
    assert lab.WIDTH == 703
    with pytest.raises(Invalid, match="ss120w_grid"):
        lab._inventory(_data(lab.src.SIZES))
