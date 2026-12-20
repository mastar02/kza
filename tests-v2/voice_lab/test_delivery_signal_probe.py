"""FT64-R. Real temporary UDS, the FJ1 test worker and fake GPU telemetry."""

import asyncio
from pathlib import Path
import stat
import struct
from types import SimpleNamespace as Obj

import grpc
import numpy as np
import pytest

import delivery_signal_probe as probe
import delivery_signals as signals
from experiment import Invalid
import test_journey_asr as source
from verifier_io import encode, sha

harness = source.harness


def _pcm(n=1280, level=0.0):
    return np.frombuffer(struct.pack("<f", level) * n, dtype="<f4")


def _jobs(n):
    jobs = []
    for i in range(n):
        samples = np.zeros(1280, dtype="<f4")
        if i:
            samples[0], samples[-1] = -1.0, i / 32768
        for view, pcm in signals._views(
            np.frombuffer(samples.tobytes(), "<f4")
        ).items():
            jobs.append((f"tune-0-{i:03}-0", view, pcm))
    return jobs


@pytest.fixture
def lab(harness, monkeypatch):
    h = harness
    h.channels, h.checks, h.memory = [], [], []
    h.after = lambda n: None
    h.gpu = lambda n: "4096, 76, 29" if n == -1 else "1350, 78, 100"

    def device(args, **kwargs):
        assert args[:2] == ["nvidia-smi", "--id=0"]
        n = len(h.decodes) - 1
        h.checks.append(n)
        return h.gpu(n)

    def memory():
        n = len(h.decodes) - 1
        h.memory.append(n)
        h.after(n)
        return 1400 + n if n else None

    def channel(target, *, options):
        assert target.startswith("unix:/")
        path = Path(target.removeprefix("unix:"))
        assert stat.S_ISSOCK(path.stat().st_mode)
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert dict(options)["grpc.enable_retries"] == 0
        h.channels.append(path)
        return grpc.aio.insecure_channel(target, options=options)

    # Keep factor_reads' actual parsing and budgets. No nvidia-smi or GPU.
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    monkeypatch.setattr(probe.factor_reads, "sys", Obj(platform="linux"))
    monkeypatch.setattr(
        probe.factor_reads, "subprocess", Obj(check_output=device, DEVNULL=-3)
    )
    monkeypatch.setattr(probe.recognize, "gpu_mib", memory)
    monkeypatch.setattr(probe, "grpc", Obj(aio=Obj(insecure_channel=channel)))
    return h


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
async def test_pilot_one_channel_one_decode_per_job_even_for_equal_views(
    lab, reverse, capsys
):
    jobs = _jobs(11)
    if reverse:
        jobs.reverse()
    record = await probe.capture(lab.root, jobs)
    assert record.keys() == {"server", "client", "resources"}
    server, client, cost = record["server"], record["client"], record["resources"]
    assert len(lab.channels) == 1 and not lab.channels[0].parent.exists()
    assert lab.loads == lab.unloads == 1 and lab.weights == 2
    assert len(lab.decodes) == 122 and len(set(lab.lane)) == 1
    assert len(client) == len(server["calls"]) == cost["calls"] == 121
    assert server["warmup"]["index"] == -1
    assert server["warmup"]["pcm_sha256"] == lab.decodes[0][0] == sha(bytes(64000))
    assert server["counts"] == dict(ok=121, error=0, cancelled=0, pending=0)
    assert server["inflight"] == 0
    assert source.SECRET.encode() not in encode(server)
    quality = dict(
        zip(
            probe.journey_asr.QUALITY,
            struct.unpack("<fff", struct.pack("<fff", *source.SCORES)),
            strict=True,
        )
    )
    for job, row, call, (digest, opts) in zip(
        jobs, client, server["calls"], lab.decodes[1:], strict=True
    ):
        key, view, pcm = job
        assert row.keys() == set(
            "id view pcm_sha256 samples read worker_ms wall_ns cpu_ns".split()
        )
        assert (row["id"], row["view"]) == (key, view)
        assert row["pcm_sha256"] == sha(pcm) == digest == call["pcm_sha256"]
        assert row["samples"] == pcm.size == call["pcm_bytes"] // 4
        assert row["worker_ms"] == call["worker_ms"]
        assert row["wall_ns"] >= call["elapsed_ns"] > 0 and row["cpu_ns"] >= 0
        assert call["mode"] == lab.pb.STT_MODE_COMMAND
        assert (
            call["sample_rate"] == 16000
            and call["language"] == opts["language"] == "es"
        )
        assert call["beam_size"] == opts["beam_size"] == 5
        assert not call["include_wake_rates"] and not call["include_trial_voice"]
        assert opts["initial_prompt"] is None and not opts.get("hotwords")
        assert not opts["vad_filter"] and not opts["condition_on_previous_text"]
        expected = (
            dict(text=source.SECRET, **quality)
            if pcm.any()
            else dict(
                text="", avg_logprob=0.0, compression_ratio=0.0, no_speech_prob=1.0
            )
        )
        assert (
            row["read"] == expected
            and sha(expected["text"].encode()) == call["text_sha256"]
        )

    assert cost.keys() == set(
        "calls before_load gpu_samples process_gpu_mib elapsed_ns cpu_ns peak_rss_kib".split()
    )
    assert lab.checks == [-1, 0, 32, 64, 96, 121] and lab.memory == lab.checks[1:]
    assert cost["before_load"] == [4096, 76, 29]
    assert cost["gpu_samples"] == [[1350, 78, 100]] * 5
    assert cost["process_gpu_mib"] == [None, 1432, 1464, 1496, 1521]
    assert cost["elapsed_ns"] >= server["load_ns"] + server["warmup"][
        "elapsed_ns"
    ] + sum(r["wall_ns"] for r in client)
    assert cost["cpu_ns"] >= sum(r["cpu_ns"] for r in client)
    assert cost["peak_rss_kib"] > 0
    assert capsys.readouterr() == ("", "")


@pytest.mark.asyncio
async def test_sampling_is_outside_rpc_clocks_and_no_duplicate_at_exact_multiple(
    lab, monkeypatch
):
    wall = cpu = 0

    def sample(n):
        nonlocal wall, cpu
        wall += 100_000_000_000
        cpu += 50_000_000_000

    def wall_time():
        nonlocal wall
        wall += 1_000_000_000
        return wall

    def cpu_time():
        nonlocal cpu
        cpu += 10_000_000
        return cpu

    lab.after = sample
    monkeypatch.setattr(
        probe, "time", Obj(perf_counter_ns=wall_time, process_time_ns=cpu_time)
    )
    record = await probe.capture(lab.root, _jobs(3)[:32])
    assert lab.checks == [-1, 0, 32] and lab.memory == [0, 32]
    assert record["resources"]["elapsed_ns"] > 200_000_000_000
    assert record["resources"]["cpu_ns"] > 100_000_000_000
    assert {(c["wall_ns"], c["cpu_ns"]) for c in record["client"]} == {
        (1_000_000_000, 10_000_000)
    }


@pytest.mark.asyncio
async def test_schedule_snapshot_and_largest_aligned_padded_signal(lab):
    x = _pcm(87 * 1280, -1.0).copy()
    x[-1] = 32767 / 32768
    pcm = signals._views(np.frombuffer(x.tobytes(), "<f4"))["both320"]
    jobs = [("holdout-1-034-3", "both320", pcm)]
    lab.after = lambda n: jobs.clear()
    result = await probe.capture(lab.root, jobs)
    assert lab.checks == [-1, 0, 1] and not jobs
    assert result["client"][0]["samples"] == 121600
    assert result["client"][0]["pcm_sha256"] == lab.decodes[1][0] == sha(pcm)


def test_maximum_inventory_preserves_all_equal_bytes_and_positions():
    # Small reusable clips, real dimensions, unique IDs per occurrence.
    raw = _jobs(1)
    jobs = [
        (f"guard-0-{i:03}-0", view, pcm) for i in range(312) for _, view, pcm in raw
    ]
    assert len(probe._plan(jobs)) == 3432
    with pytest.raises(Invalid, match="ft64r_jobs"):
        probe._plan([*jobs, jobs[0]])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        [],
        (),
        [None],
        [("tune-0-000-0", "native")],
        [("tune-0-000-0", "native", _pcm())] * 2,
        [("tune-0-000-0", "native", _pcm()), ("tune-0-000-0", "hp100", _pcm(2560))],
        [(source.SECRET, "native", _pcm())],
        [("guard-0-031-3", "other", _pcm())],
        [("guard-0-031-3", "left320", _pcm(5120))],
        [("guard-0-031-3", "both320", _pcm(122880))],
    ],
)
async def test_invalid_plan_never_loads_or_opens_a_socket(lab, bad):
    with pytest.raises(Invalid) as error:
        await probe.capture(lab.root, bad)
    assert source.SECRET not in str(error.value)
    assert not lab.checks and not lab.channels and lab.loads == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        _pcm(0),
        _pcm(1279),
        _pcm(112640),
        _pcm(level=np.nan),
        _pcm(level=-np.inf),
        _pcm(level=1.01),
        _pcm(level=-1.01),
        _pcm().reshape(1, -1),
        _pcm(2560)[::2],
        _pcm().copy(),
        np.frombuffer(bytes(1280 * 8), dtype="<f8"),
        np.frombuffer(bytes(1280 * 4), dtype=">f4"),
        np.frombuffer(memoryview(bytearray(1280 * 4)).toreadonly(), dtype="<f4"),
    ],
)
async def test_invalid_last_pcm_rejects_whole_schedule_before_warmup(lab, bad):
    with pytest.raises(Invalid):
        await probe.capture(lab.root, _jobs(1) + [("guard-0-011-0", "native", bad)])
    assert not lab.checks and not lab.channels and lab.loads == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "when,values",
    [
        (-1, "4095, 76, 29"),
        (-1, "4096, 77, 29"),
        (-1, "4096, 76, 30"),
        (0, "1350, 79, 100"),
        (32, "1349, 78, 100"),
        (33, "1350, 78, 101"),
        (33, "unavailable"),
    ],
)
async def test_gpu_limits_apply_at_preflight_warmup_blocks_and_partial_end(
    lab, when, values
):
    healthy = lab.gpu
    lab.gpu = lambda n: values if n == when else healthy(n)
    with pytest.raises(Invalid, match="fa1_"):
        await probe.capture(lab.root, _jobs(3))
    assert lab.checks[-1] == when and len(lab.decodes) == when + 1
    assert lab.loads == lab.unloads == int(when >= 0)
    assert all(not path.parent.exists() for path in lab.channels)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["decode", "unload", "drift"])
async def test_fail_after_32_no_retry_no_partial_results_or_leaks(
    lab, failure, capsys, caplog
):
    def after(n):
        if n == 32:
            lab.fail = failure

    lab.after = after
    with pytest.raises(Invalid) as error:
        await probe.capture(lab.root, _jobs(4))
    assert lab.loads == lab.unloads == 1 and len(lab.channels) == 1
    assert not lab.channels[0].parent.exists()
    assert len(lab.decodes) == (34 if failure == "decode" else 45)
    assert source.SECRET not in str(error.value) + caplog.text + "".join(
        capsys.readouterr()
    )


@pytest.mark.asyncio
async def test_cancellation_drains_native_call_before_removing_socket(lab):
    lab.after = lambda n: setattr(lab, "fail", "block")
    job = asyncio.create_task(probe.capture(lab.root, _jobs(1)))
    try:
        assert await asyncio.to_thread(lab.started.wait, 3)
        job.cancel()
        await asyncio.sleep(0)
        assert lab.unloads == 0
    finally:
        lab.release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(job, timeout=5)
    assert len(lab.decodes) == 2 and lab.unloads == 1
    assert not lab.channels[0].parent.exists()
