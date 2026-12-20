"""FT64-V. Fabricated RPCs and immutable synthetic PCM, entirely in memory."""

from copy import deepcopy
import math

import numpy as np
import pytest

import delivery_signal_verify as v
import delivery_signals
from experiment import Invalid
from hybrid_run import encode, sha
import journey_identity as provenance
from test_journey_join import call, server

MS = 1_000_000


def _record(n=4):
    worker = provenance.worker
    identity = dict(
        model_id=v.rpc.MODEL,
        device="cuda:0",
        compute_type="float16",
        weights=dict(worker.si.TURBO),
        environment=dict(worker.ENV),
        packages={
            **worker.nbest.PINS,
            **dict.fromkeys(("grpcio", "protobuf", "numpy", "tokenizers"), "1.0.0"),
        },
        sources=dict.fromkeys(provenance.SOURCES, "c" * 64),
        slot="stt-command",
        max_pending=8,
        vad_filter=False,
        language="es",
        default_beam=1,
        max_audio_seconds=120.0,
    )
    identity["sources"][worker.nbest.WORKER] = worker.si.RUNNERS[worker.nbest.WORKER]
    same = np.frombuffer(bytes(4 * 1280), dtype="<f4")
    other = np.frombuffer(np.full(1280, 0.25, dtype="<f4").tobytes(), dtype="<f4")
    # Use the four interleaved calls for adversarial mutations. Larger
    # batches traverse a complete fixture's eleven views in reverse order.
    plan = [
        (1, "hp100", same),
        (0, "native", other),
        (1, "native", same),
        (0, "level", other),
    ]
    if n > 4:
        plan = [
            (0, name, pcm)
            for name, pcm in reversed(delivery_signals._views(same).items())
        ]
    jobs, client, calls = [], [], []
    for i in range(n):
        group, index = divmod(i, len(plan))
        which, view, pcm = plan[index]
        key = f"case-private-{group}-{which}"
        jobs.append((key, view, pcm))
        text = "" if i == 2 else f"¡Sintético {i}!"
        ms = i + 2
        raw = call(text=text, ms=ms)
        raw.update(
            pcm_sha256=sha(pcm),
            pcm_bytes=pcm.nbytes,
            elapsed_ns=(ms + 1) * MS,
            avg_logprob=-0.0,
        )
        calls.append(raw)
        read = dict(text=text, **{k: raw[k] for k in v.rpc.SCORES})
        client.append(
            dict(
                id=key,
                view=view,
                pcm_sha256=sha(pcm),
                samples=pcm.size,
                read=read,
                worker_ms=ms,
                wall_ns=(ms + 2) * MS,
                cpu_ns=2 * (ms + 2) * MS if i else 0,
            )
        )
    snapshot = server(*calls)
    snapshot["identity"] = deepcopy(identity)
    checks = 1 + (n + 31) // 32
    resources = dict(
        calls=n,
        before_load=[4096, 76, 29],
        gpu_samples=[[1350, 78, 100]] + [[6000, 49, 17] for _ in range(checks - 1)],
        process_gpu_mib=[None] + [1000 + i for i in range(checks - 1)],
        elapsed_ns=snapshot["load_ns"]
        + snapshot["warmup"]["elapsed_ns"]
        + sum(r["wall_ns"] for r in client),
        cpu_ns=sum(r["cpu_ns"] for r in client),
        peak_rss_kib=10001,
    )
    return jobs, dict(server=snapshot, client=client, resources=resources), identity


def test_repeated_waveforms_remain_distinct_and_results_are_in_execution_order():
    jobs, record, identity = _record()
    before = encode(record)
    result, cost = v.verify(jobs, record, identity)
    assert before == encode(record)
    assert [k for k in result] == [jobs[0][0], jobs[1][0]]
    assert list(result[jobs[0][0]]) == ["hp100", "native"]
    assert list(result[jobs[1][0]]) == ["native", "level"]
    assert jobs[0][2] is jobs[2][2]
    assert result[jobs[0][0]]["native"]["text"] == ""
    for (key, view, _), row in zip(jobs, record["client"], strict=True):
        assert encode(result[key][view]) == encode(row["read"])
        assert result[key][view] is not row["read"]
        assert math.copysign(1, result[key][view]["avg_logprob"]) == -1
    assert set(cost) == set(
        "all by_view elapsed_ns cpu_ns load_ns warmup_ns peak_rss_kib gpu".split()
    )
    assert cost["load_ns"] == 100 and cost["warmup_ns"] == 3 * MS
    assert cost["elapsed_ns"] == 25 * MS + 100 and cost["cpu_ns"] == 36 * MS
    assert cost["peak_rss_kib"] == 10001
    assert cost["gpu"] == dict(
        checks=2,
        preflight_free_mib=4096,
        min_free_mib=1350,
        max_temp_c=78,
        max_busy_pct=100,
        process_samples=1,
        process_peak_mib=1000,
    )
    total = cost["all"]
    assert (total["n"], total["empty"], total["samples"]) == (4, 1, 5120)
    for key, expected in (
        ("wall_ns", [4 * MS, 5 * MS, 6 * MS, 7 * MS]),
        ("service_ns", [3 * MS, 4 * MS, 5 * MS, 6 * MS]),
        ("worker_ms", [2, 3, 4, 5]),
        ("cpu_ns", [0, 10 * MS, 12 * MS, 14 * MS]),
    ):
        assert total[key] == dict(
            sum=sum(expected),
            max=expected[-1],
            p50=expected[1],
            p95=expected[-1],
            p99=expected[-1],
        )
    assert list(cost["by_view"]) == ["hp100", "native", "level"]
    native = cost["by_view"]["native"]
    assert (native["n"], native["empty"]) == (2, 1)
    assert native["wall_ns"]["p50"] == 5 * MS and native["wall_ns"]["p99"] == 6 * MS
    serialized = encode(cost)
    for token in ("case-private", "Sint", "text", "identity", sha(jobs[0][2])):
        assert token.encode() not in serialized


@pytest.mark.parametrize(
    "n,checks",
    [(1, 2), (31, 2), (32, 2), (33, 3), (64, 3), (65, 4), (121, 5), (3432, 109)],
)
def test_sampling_boundaries_and_nearest_rank(n, checks):
    jobs, record, identity = _record(n)
    record["resources"]["process_gpu_mib"] = [None] * checks
    readings, cost = v.verify(jobs, record, identity)
    if n == 3432:
        assert len(readings) == 312
        assert all(group["n"] == 312 for group in cost["by_view"].values())
    assert cost["gpu"]["checks"] == checks
    assert cost["gpu"]["process_samples"] == 0
    assert cost["gpu"]["process_peak_mib"] is None
    for p in (50, 95, 99):
        assert cost["all"]["worker_ms"][f"p{p}"] == math.ceil(n * p / 100) + 1


@pytest.mark.parametrize(
    "mode",
    [
        "job_order",
        "client_order",
        "server_order",
        "same_pcm",
        "wrong_view",
        "view_leak",
        "duplicate",
        "missing",
        "empty",
        "too_many",
        "jobs_tuple",
        "job_list",
        "job_id",
        "writable",
        "mutable_base",
        "matrix",
        "wrong_dtype",
        "nonfinite",
        "too_loud",
        "wrong_pcm",
    ],
)
def test_no_permutations_aliases_or_invalid_signal(mode):
    jobs, r, identity = _record()
    client = r["client"]
    calls = r["server"]["calls"]
    key, view, pcm = jobs[0]
    if mode == "job_order":
        jobs.reverse()
    elif mode == "client_order":
        client.reverse()
    elif mode == "server_order":
        calls[0], calls[1] = calls[1], calls[0]
        calls[0]["index"], calls[1]["index"] = 0, 1
    elif mode == "same_pcm":
        # The request digests coincide. Only the arrival index disambiguates the responses.
        calls[0], calls[2] = calls[2], calls[0]
        calls[0]["index"], calls[2]["index"] = 0, 2
    elif mode == "wrong_view":
        client[0]["view"] = "left160"
    elif mode == "view_leak":
        jobs[0] = (key, key, pcm)
        client[0]["view"] = key
    elif mode == "duplicate":
        jobs[2] = jobs[0]
        client[2]["view"] = view
    elif mode == "missing":
        client.pop()
    elif mode == "empty":
        jobs.clear()
        client.clear()
    elif mode == "too_many":
        jobs *= 859
        client *= 859
    elif mode == "jobs_tuple":
        jobs = tuple(jobs)
    elif mode == "job_list":
        jobs[0] = list(jobs[0])
    elif mode == "job_id":
        jobs[0] = ("", view, pcm)
        client[0]["id"] = ""
    elif mode == "wrong_pcm":
        jobs[0] = (key, view, jobs[1][2])
    else:
        bad = pcm.copy()
        if mode == "mutable_base":
            bad.flags.writeable = False
        elif mode == "matrix":
            bad = pcm.reshape(1, -1)
        elif mode == "wrong_dtype":
            bad = pcm.view(">f4")
        elif mode in ("nonfinite", "too_loud"):
            bad[0] = float("nan") if mode == "nonfinite" else 1.5
            bad = np.frombuffer(bad.tobytes(), dtype="<f4")
        jobs[0] = (key, view, bad)
        client[0]["pcm_sha256"] = calls[0]["pcm_sha256"] = sha(bad)
    with pytest.raises(Invalid):
        v.verify(jobs, r, identity)


@pytest.mark.parametrize(
    ("where", "field", "value"),
    [
        ("record", "extra", "private"),
        ("server", "load_ns", 0),
        ("server", "inflight", 1),
        ("server", "calls", []),
        ("counts", "ok", True),
        ("counts", "pending", 1),
        ("identity", "max_pending", 8.0),
        ("identity", "default_beam", True),
        ("identity", "weights", {}),
        ("warmup", "index", 0),
        ("warmup", "pcm_sha256", "1" * 64),
        ("warmup", "no_speech_prob", 1.25),
        ("rpc", "pcm_bytes", 4),
        ("rpc", "language", "en"),
        ("rpc", "sample_rate", 24000),
        ("rpc", "beam_size", 1),
        ("rpc", "hotwords_sha256", "0" * 64),
        ("rpc", "include_wake_rates", True),
        ("rpc", "include_trial_voice", True),
        ("rpc", "mode", 2),
        ("rpc", "model_id", "other"),
        ("rpc", "text_sha256", "1" * 64),
        ("rpc", "avg_logprob", 0.0),
        ("rpc", "worker_ms", 0),
        ("rpc", "elapsed_ns", 2 * MS - 1),
        ("rpc", "elapsed_ns", 4 * MS + 1),
        ("client", "samples", 1280.0),
        ("client", "pcm_sha256", "0" * 64),
        ("client", "worker_ms", True),
        ("client", "worker_ms", 1),
        ("client", "wall_ns", 3 * MS - 1),
        ("client", "cpu_ns", False),
        ("client", "wall_ns", 4 * MS + 1),
        ("read", "text", "un cambio"),
        ("read", "avg_logprob", 0.0),
        ("read", "compression_ratio", 1),
        ("read", "no_speech_prob", 0.2),
        ("read", "extra", 0),
        ("resources", "calls", 2),
        ("resources", "elapsed_ns", 7 * MS + 99),
        ("resources", "cpu_ns", -1),
        ("resources", "peak_rss_kib", 0),
        ("resources", "before_load", [4095, 76, 29]),
        ("resources", "before_load", [4096, 77, 29]),
        ("resources", "before_load", [4096, 76, 30]),
        ("resources", "gpu_samples", [[1350, 78, 100]]),
        ("resources", "gpu_samples", [[1350, 78, 100], [1349, 50, 0]]),
        ("resources", "gpu_samples", [[1350, 79, 0], [1350, 78, 100]]),
        ("resources", "gpu_samples", [[1350, 78, 101], [1350, 78, 100]]),
        ("resources", "process_gpu_mib", [0]),
        ("resources", "process_gpu_mib", [0, True]),
        ("resources", "process_gpu_mib", [None, -1]),
    ],
)
def test_reject_one_sided_tampering(where, field, value):
    jobs, r, identity = _record(1)
    snapshot = r["server"]
    rows = dict(
        record=r,
        server=snapshot,
        counts=snapshot["counts"],
        identity=snapshot["identity"],
        warmup=snapshot["warmup"],
        rpc=snapshot["calls"][0],
        client=r["client"][0],
        read=r["client"][0]["read"],
        resources=r["resources"],
    )
    rows[where][field] = value
    with pytest.raises(Invalid):
        v.verify(jobs, r, identity)


@pytest.mark.parametrize(
    "score,value",
    [
        ("avg_logprob", 0.25),
        ("no_speech_prob", -0.5),
        ("no_speech_prob", 1.125),
        ("compression_ratio", -0.25),
        ("compression_ratio", float("nan")),
        ("no_speech_prob", 0.2),
    ],
)
def test_matching_wire_still_requires_valid_exact_f32(score, value):
    jobs, r, identity = _record(1)
    r["client"][0]["read"][score] = r["server"]["calls"][0][score] = value
    with pytest.raises(Invalid):
        v.verify(jobs, r, identity)


@pytest.mark.parametrize(
    "status", ["PENDING", "CANCELLED", "INTERNAL", "DEADLINE_EXCEEDED"]
)
def test_an_accounted_for_failure_is_not_an_empty_transcript(status):
    jobs, r, identity = _record(1)
    failed = call(status=status)
    failed.update(pcm_sha256=sha(jobs[0][2]), pcm_bytes=jobs[0][2].nbytes)
    r["server"] = dict(server(failed), identity=identity)
    v.rpc._server(r["server"])
    with pytest.raises(Invalid):
        v.verify(jobs, r, identity)


def test_missing_cpu_cost_or_gpu_check_invalidates_a_complete_pass():
    jobs, r, identity = _record(32)
    resource = r["resources"]
    resource["cpu_ns"] -= 1
    with pytest.raises(Invalid):
        v.verify(jobs, r, identity)
    resource["cpu_ns"] += 1
    for k in ("gpu_samples", "process_gpu_mib"):
        resource[k].append(resource[k][-1])
    with pytest.raises(Invalid):
        v.verify(jobs, r, identity)


def test_all_eleven_producer_views_keep_their_own_length_in_reverse_order():
    jobs, record, identity = _record(11)
    readings, metrics = v.verify(jobs, record, identity)
    key = jobs[0][0]
    assert (
        list(readings[key])
        == list(metrics["by_view"])
        == list(reversed(delivery_signals.NAMES))
    )
    assert metrics["all"]["n"] == 11
    for _, name, pcm in jobs:
        assert metrics["by_view"][name]["samples"] == pcm.size
