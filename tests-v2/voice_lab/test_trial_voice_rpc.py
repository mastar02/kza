"""Generated f32 frames and an in-memory protobuf stub. No models or listeners."""

from __future__ import annotations

import asyncio
import importlib
import itertools
import logging
from dataclasses import asdict
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock, MagicMock, Mock

import numpy as np
import pytest

pytest.importorskip("grpc")
sr = importlib.import_module("signal_rpc")
bench = importlib.import_module("trial_voice_rpc")
inputs = bench.inputs
score = bench.score
Invalid = bench.Invalid
TEXT = "synthetic marker must never appear"
PEAKS = sr.wake_replay.Peaks(0.25, 0.5, 2, 10)
VOICE = inputs.trial_voice.Activity(2, 1, 1, 1)
READ = dict(
    text=TEXT,
    compression_ratio=1.0,
    avg_logprob=-0.5,
    no_speech_prob=0.125,
    model_id=sr.nbest.MODEL,
)


def reply(include, review=False):
    data = sr.pb.TranscribeResponse(
        **READ, wake_replay=asdict(PEAKS), latency_ms=7 + int(include)
    )
    if review:
        data.model_id = sr.REVIEW_MODEL_ID
    if include:
        data.wake_replay.trial_voice.CopyFrom(
            sr.pb.TrialVoice(recipe="silero80-v1", **asdict(VOICE))
        )
    return data


class Stub:
    def __init__(self):
        self.calls = []
        self.damage = None

    async def Transcribe(self, request, *, timeout):
        review = request.mode == sr.pb.STT_MODE_REVIEW
        include = request.include_trial_voice
        assert (not review or not include) and request.sample_rate == 16000
        assert request.language == "es" and not request.include_wake_rates
        assert request.beam_size == (1 if review else 5)
        assert not request.initial_prompt and not request.hotwords
        assert timeout == (120 if review else 2)
        assert review or request.mode == sr.pb.STT_MODE_SIGNAL_TRIAL
        self.calls.append(
            ("R" if review else "B" if include else "A", bench.sha(request.pcm_f32le))
        )
        response = reply(include, review)
        if self.damage is not None:
            self.damage(len(self.calls), response)
        return response


def signals():
    for row in range(28):
        units = np.full(2560, row + 5, np.float32)
        units[0] = -1
        units[1] = 5
        for name, pcm, _ in sr.signals(units / 32768):
            yield name, pcm, None if name == "half" else READ


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    d = NS(
        root=root,
        output=root / "trial.json",
        selection=list(signals()),
        direct=PEAKS,
        voice=VOICE,
        stub=Stub(),
        gpu=[],
        diag=226,
        version="fake",
        loads=0,
        readings=0,
    )
    for name in ("tune", "h90-native-tune", "rc25signal-tune", "assets/models/vad"):
        (root / name).mkdir(parents=True)
    d.vad = root / "assets/models/vad/silero_vad.onnx"
    d.vad.write_bytes(b"fake-silero")
    monkeypatch.setattr(inputs, "SILERO", bench.sha(d.vad.read_bytes()))
    d.views = root / "rc25signal-tune/views.jsonl"
    for path in [
        d.views,
        root / "h90-native-tune/run.json",
        root / "rc25signal-tune/run.json",
    ]:
        path.write_bytes(b"fixture")

    def validate(args, source, options):
        d.readings += 1
        assert args.bank == root / "tune" and options.assets == root / "assets"
        assert args.native[1] == sr.NATIVE and args.signal[1] == sr.SIGNAL
        return d.selection, dict(model="fixture"), d.views

    class Detector:
        def __init__(self, models):
            assert models == root / "assets/models"

        def evaluate(self, pcm):
            assert inputs.trial_voice._canonical(pcm)
            return d.direct

    class Voice(Detector):
        def evaluate(self, pcm, *, stop):
            assert stop() is False and inputs.trial_voice._canonical(pcm)
            return d.voice

    async def worker(refs, models):
        d.loads += 1
        assert models == root / "assets/models"
        observed = await bench.exercise(d.stub, refs, d.gpu.append)
        return dict(
            **observed,
            load_ns=300,
            gpu_mib=dict(before=0, loaded=1700, warm=2100, end=None),
            diagnostics=dict(statuses={"ok": d.diag}, times_ms=[10] * d.diag),
        )

    monkeypatch.setattr(inputs, "source", lambda: dict(git="e" * 40))
    monkeypatch.setattr(inputs, "versions", lambda: dict(package=d.version))
    monkeypatch.setattr(sr, "inputs", validate)
    monkeypatch.setattr(sr, "weights", lambda options, model: ({}, {"models": model}))
    monkeypatch.setattr(sr.wake_replay, "WakeReplay", Detector)
    monkeypatch.setattr(inputs.trial_voice, "TrialVoice", Voice)
    monkeypatch.setattr(bench, "worker", worker)
    return d


def run(d):
    pin = bench.run(d.root, d.output)
    raw = d.output.read_bytes()
    assert pin == bench.sha(raw) and d.output.stat().st_mode & 0o777 == 0o600
    return pin, bench.parse(raw)


def test_schedule_and_signal_adjustment_are_frozen():
    assert bench.exp.digest(bench.exp.LAB / "TRIAL_VOICE_RPC.md") == inputs.PROTOCOL
    assert (
        tuple(sr.INDICES) == tuple(range(0, 112, 4)) and sr.PROFILES == inputs.PROFILES
    )
    data = list(signals())
    restored, plan = inputs.prepare(data)
    assert (
        plan["half_negative_zero_samples"] == plan["half_negative_zero_windows"] == 28
    )
    for (name, a, _), (_, b, _) in zip(data, restored, strict=True):
        assert np.array_equal(a, b) and inputs.trial_voice._canonical(b)
        assert (a.tobytes() == b.tobytes()) == (name != "half")
        if name == "half":
            assert a.view("<u4")[0] == 0x80000000 and b.view("<u4")[0] == 0
            assert a[1:].tobytes() == b[1:].tobytes()
    for i in range(4):
        assert [inputs.order(j) for j in range(i, 112, 4)].count("AB") == 14


def test_local_config_is_shared_offline_and_never_loads_more_lanes(tmp_path):
    cfg = bench.config(tmp_path)
    assert cfg.offline and cfg.ambient_stt_workers == 1
    assert cfg.command_stt_device == cfg.ambient_stt_device == "cuda:0"
    assert cfg.command_stt_compute_type == cfg.ambient_stt_compute_type == "float16"
    assert (
        cfg.command_stt_model == cfg.ambient_stt_model == str(tmp_path / sr.nbest.MODEL)
    )


def test_full_order_and_deterministic_verification_never_starts_another_worker(
    lab, monkeypatch
):
    d = lab
    pin, result = run(d)
    assert result["schema"] == "nexa-synthetic-trial-voice-rpc-v2"
    assert result["synthetic_only"] is True
    assert result["production_authorized_by_report"] is False
    settings = result["settings"]
    assert settings == dict(
        profiles=["neutral", "peak", "hp100", "half"],
        indices=list(range(0, 112, 4)),
        epsilon=1e-4,
        voice_recipe="silero80-v1",
        review_s=120,
        trial_s=2,
        replay_s=0.350,
        voice_s=0.080,
        margin_s=0.100,
        warm_order="AB",
        beam=5,
        order=dict(
            ordinal_base=0,
            by="selected_crop_ordinal_plus_profile_ordinal",
            even_sum="AB",
            odd_sum="BA",
        ),
    )
    summary = result["summary"]
    assert summary["parity"] and summary["warm_pair_valid"]
    assert summary["worker"]["complete"] and summary["worker"]["observed"] == 226
    assert summary["sampled_gpu_max_mib"] == 2100
    assert d.gpu == ["warm", "end"] and d.readings == 2
    assert len(d.stub.calls) == 227
    assert [r[0] for r in d.stub.calls[:5]] == list("RABAB")
    assert len({r[1] for r in d.stub.calls[:5]}) == 1
    for i, ((arm_a, pcm_a), (arm_b, pcm_b)) in enumerate(
        itertools.batched(d.stub.calls[3:], 2)
    ):
        # Reconstruct from the report, independently of the scheduling helper.
        crop, profile = divmod(i, len(settings["profiles"]))
        key = "even_sum" if (crop + profile) % 2 == 0 else "odd_sum"
        row = result["observations"]["pairs"][i]
        assert arm_a + arm_b == settings["order"][key] == row["order"]
        assert row["profile"] == settings["profiles"][profile] and row["index"] == i
        assert pcm_a == pcm_b
    hot = summary["hot"]
    assert hot["n"] == hot["matched"] == hot["same_base"] == 112
    assert hot["A"]["activity"] == {"absent": 112}
    assert hot["B"]["activity"] == {"match": 112}
    for branch in "AB":
        assert hot[branch]["base"] == {"match": 112}
        assert hot[branch]["archive"] == {"match": 84, "not_archived": 28}
    assert hot["B_minus_A"]["stt_ms"]["p99"] == 1
    assert all(v["matched"] == 56 for v in summary["by_order"].values())
    assert all(v["matched"] == 28 for v in summary["by_profile"].values())
    raw = d.output.read_bytes()
    for word in (TEXT, "pcm_f32le", "primary_peak", "probe_frame"):
        assert word.encode() not in raw
    monkeypatch.setattr(sr, "direct", lambda *args: pytest.fail("re-timed"))
    monkeypatch.setattr(bench, "worker", lambda *args: pytest.fail("replayed GPU"))
    assert bench.run(d.root, d.output, pin) == pin
    assert d.loads == 1 and d.readings == 4 and d.output.read_bytes() == raw
    with pytest.raises(Invalid):
        bench.run(d.root, d.output)


@pytest.mark.parametrize(
    "fault,expected",
    [
        ("missing", "absent"),
        ("recipe", "malformed"),
        ("unset", "malformed"),
        ("unknown", "malformed"),
        ("frames", "malformed"),
        ("impossible", "malformed"),
        ("different", "different"),
        ("leak", "match"),
    ],
)
def test_invalid_activity_never_gets_credit_even_if_base_is_intact(
    lab, fault, expected
):
    def damage(n, response):
        if n != (4 if fault == "leak" else 5):
            return
        replay = response.wake_replay
        activity = replay.trial_voice
        if fault == "missing":
            replay.ClearField("trial_voice")
        elif fault == "recipe":
            activity.recipe = TEXT
        elif fault == "unknown":
            activity.MergeFromString(bytes([0xF8, 0x07, 0x01]))
        elif fault == "unset":
            activity.ClearField("longest")
        elif fault == "frames":
            activity.frames = 3
        elif fault == "impossible":
            activity.longest = 0
        elif fault == "different":
            activity.voiced = 2
        else:
            activity.CopyFrom(reply(True).wake_replay.trial_voice)

    lab.stub.damage = damage
    pin, result = run(lab)
    summary = result["summary"]
    hot = summary["hot"]
    assert hot["n"] == hot["same_base"] == 112 and hot["lost_base"] == 0
    assert hot["matched"] == 111 and not summary["parity"]
    assert hot["A" if fault == "leak" else "B"]["activity"][expected] == 1
    assert TEXT.encode() not in lab.output.read_bytes()
    assert bench.run(lab.root, lab.output, pin) == pin


def test_zero_counts_must_be_present_and_feasible():
    pcm = next(signals())[1]
    ref = inputs.Reference(
        "neutral", pcm, READ, PEAKS, inputs.trial_voice.Activity(2, 0, 0, 0)
    )
    data = reply(True)
    for key in ("voiced", "strong", "longest"):
        setattr(data.wake_replay.trial_voice, key, 0)
    assert score.activity(ref, data) == "match"
    data.wake_replay.trial_voice.ClearField("voiced")
    assert score.activity(ref, data) == "malformed"
    assert not inputs.valid((10, 10, 8, 2), 10)
    assert inputs.valid((10, 10, 8, 3), 10)
    assert not inputs.valid((1, True, 1, 1), 1)
    assert not inputs.valid((88, 1, 1, 1), 88)


@pytest.mark.parametrize(
    "fault,lost",
    [
        ("text", 1),
        ("half_text", 0),
        ("tiny", 0),
        ("scores", 1),
        ("model", 1),
        ("nan", 1),
        ("peak", 1),
        ("frame", 1),
        ("missing", 1),
        ("rates", 1),
        ("base_malformed", 1),
    ],
)
def test_exact_paired_identity_is_stricter_than_individual_parity(lab, fault, lost):
    def damage(n, response):
        if n != (10 if fault == "half_text" else 5):
            return
        w = response.wake_replay
        if fault in ("text", "half_text"):
            response.text += " x"
        elif fault == "tiny":
            response.avg_logprob += 1e-5
        elif fault == "scores":
            response.avg_logprob -= 0.01
        elif fault == "model":
            response.model_id = TEXT
        elif fault == "nan":
            response.no_speech_prob = float("nan")
        elif fault == "peak":
            w.probe_peak += 0.001
        elif fault == "frame":
            w.primary_frame -= 1
        elif fault == "missing":
            response.ClearField("wake_replay")
        elif fault == "rates":
            w.rates.recipe = TEXT
        elif fault == "base_malformed":
            w.ClearField("primary_peak")

    lab.stub.damage = damage
    _, result = run(lab)
    hot = result["summary"]["hot"]
    assert not result["summary"]["parity"]
    assert hot["changed_base"] == 1 and hot["matched"] == 111
    assert hot["lost_base"] == lost
    assert hot["B"]["valid_base"] == 112 - lost
    assert TEXT.encode() not in lab.output.read_bytes()


@pytest.mark.parametrize(
    "code,label", [("DEADLINE_EXCEEDED", "timeout"), ("UNAVAILABLE", "rpc_error")]
)
def test_timeouts_and_transport_errors_stay_in_the_rpc_denominator(lab, code, label):
    def damage(n, response):
        if n == 5:
            raise sr.grpc.aio.AioRpcError(
                getattr(sr.grpc.StatusCode, code), (), (), TEXT
            )

    lab.stub.damage = damage
    _, result = run(lab)
    hot = result["summary"]["hot"]
    assert hot["n"] == hot["B_minus_A"]["rpc_ns"]["n"] == hot["B"]["rpc_ns"]["n"] == 112
    assert (
        hot["matched"]
        == hot["B_minus_A"]["stt_ms"]["n"]
        == hot["B"]["stt_ms"]["n"]
        == 111
    )
    assert hot["unpaired"] == hot["lost_base"] == hot["B"]["rpc"][label] == 1
    assert not result["summary"]["parity"]
    assert TEXT.encode() not in lab.output.read_bytes()


@pytest.mark.parametrize(
    "key,reference,label",
    [
        ("voice", None, "missing"),
        ("voice", inputs.trial_voice.Activity(2, 1, 1, 0), "malformed"),
        ("direct", None, "missing"),
        ("direct", sr.wake_replay.Peaks(0.25, 0.5, 0, 1), "malformed"),
    ],
)
def test_direct_reference_is_required_even_if_both_arms_agree(
    lab, key, reference, label
):
    setattr(lab, key, reference)
    _, result = run(lab)
    hot = result["summary"]["hot"]
    assert not result["summary"]["parity"] and hot["matched"] == 0
    kind = "wake" if key == "direct" else "voice"
    assert hot["direct"][kind] == {label: 112}
    assert hot["B"]["base" if key == "direct" else "activity"] == {"no_direct": 112}


@pytest.mark.parametrize("fault", ["review", "cold", "missing_log", "extra_log"])
def test_hot_parity_is_insufficient(lab, fault):
    def damage(n, response):
        if fault == "review" and n == 1:
            response.model_id = sr.nbest.MODEL
        if fault == "cold" and n == 3:
            response.wake_replay.ClearField("trial_voice")

    lab.stub.damage = damage
    lab.diag += {"missing_log": -1, "extra_log": 1}.get(fault, 0)
    _, result = run(lab)
    summary = result["summary"]
    assert summary["hot"]["parity"] and not summary["parity"]
    assert summary["warm_pair_valid"] == (fault != "cold")
    assert result["observations"]["review"]["valid"] == (fault != "review")
    assert summary["worker"]["complete"] == (lab.diag == 226)


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "index",
        "profile",
        "row",
        "field",
        "label",
        "unknown",
        "boolean",
        "diagnostics",
        "direct",
        "delta",
        "summary",
        "reference",
        "origin",
        "failed_rpc",
        "warm",
        "cpu",
        "mode",
        "digest",
        "pkg",
    ],
)
def test_verification_rejects_changes_even_if_resealed(lab, fault):
    pin, result = run(lab)
    observed = result["observations"]
    row = observed["pairs"][0]
    if fault == "order":
        row["order"] = "BA"
    elif fault == "index":
        row["index"] = False
    elif fault == "profile":
        row["profile"] = "hp100"
    elif fault == "row":
        observed["pairs"].pop()
    elif fault == "field":
        row["A"]["unexpected"] = TEXT
    elif fault == "label":
        row["B"]["activity"] = TEXT
    elif fault == "unknown":
        observed["diagnostics"]["statuses"][TEXT] = 0
    elif fault == "boolean":
        row["A"]["rpc_ns"] = True
    elif fault == "diagnostics":
        observed["diagnostics"]["times_ms"][0] = -1
    elif fault == "direct":
        observed["direct_ns"].pop()
    elif fault == "delta":
        row["A"]["peak_delta"] = 1
    elif fault == "summary":
        result["summary"]["hot"]["A"]["rpc_ns"]["p50"] += 1
    elif fault == "reference":
        result["reference_sha256"] = "f" * 64
    elif fault == "origin":
        result["origin"]["views_sha256"] = "e" * 64
    elif fault == "failed_rpc":
        row["B"]["rpc"] = "timeout"
    elif fault == "warm":
        observed["warm"]["order"] = "BA"
    elif fault == "cpu":
        lab.voice = inputs.trial_voice.Activity(2, 2, 1, 1)
    elif fault == "mode":
        lab.output.chmod(0o644)
    elif fault == "pkg":
        lab.version = "new"
    elif fault == "digest":
        observed["direct_ns"][0]["wake_ns"] += 10
    raw = bench.encode(result)
    lab.output.write_bytes(raw)
    with pytest.raises(Invalid):
        bench.run(lab.root, lab.output, pin if fault == "digest" else bench.sha(raw))
    assert lab.loads == 1


@pytest.mark.parametrize(
    "change",
    [
        "negative_zero",
        "fractional",
        "unknown",
        "archive",
        "short",
        "vad",
        "reordered",
        "mutated",
    ],
)
def test_invalid_input_cannot_reach_the_worker(lab, change, monkeypatch):
    data = lab.selection
    if change == "negative_zero":
        data[0][1][0] = -0.0
    elif change == "fractional":
        data[3][1][0] = 0.5 / 32768
    elif change == "unknown":
        data[1] = ("unexpected", *data[1][1:])
    elif change == "archive":
        data[3] = (*data[3][:2], READ)
    elif change == "short":
        data[0] = ("neutral", data[0][1][:1279], READ)
    elif change == "vad":
        lab.vad.write_bytes(b"changed")
    else:
        original = sr.direct

        def bad_reference(selected, models):
            if change == "reordered":
                selected = list(reversed(selected))
            yield from original(selected, models)
            if change == "mutated":
                selected[3][1][0] = -0.0

        monkeypatch.setattr(sr, "direct", bad_reference)
    with pytest.raises(Invalid):
        bench.run(lab.root, lab.output)
    assert lab.loads == 0 and not lab.output.exists()


def test_changed_inputs_on_final_pair_abort_publication(lab):
    def damage(n, response):
        if n == 227:
            lab.views.write_bytes(b"changed")

    lab.stub.damage = damage
    with pytest.raises(Invalid):
        bench.run(lab.root, lab.output)
    assert lab.loads == 1 and lab.readings == 2 and not lab.output.exists()


@pytest.mark.parametrize(
    "failure", [None, "wrong_mode", "during_rpc", "gpu", "shared", "dir", "closing"]
)
def test_private_worker_lifecycle_without_a_listener(tmp_path, monkeypatch, failure):
    # Isolate the whole transport from gRPC, the filesystem and device APIs.
    root = MagicMock()
    root.stat.return_value.st_mode = 0o750 if failure == "dir" else 0o700
    sock = root.__truediv__.return_value
    sock.exists.return_value = False
    sock.is_socket.return_value = True
    sock.stat.return_value.st_mode = 0o660 if failure == "wrong_mode" else 0o600
    slot = NS(load=AsyncMock())
    rt = NS(
        command=NS(slot=slot),
        ambient=NS(slot=object() if failure == "shared" else slot),
        close=Mock(side_effect=Invalid("closing") if failure == "closing" else None),
        review=NS(wait_closed=AsyncMock()),
    )
    service = NS(stop=AsyncMock())
    log = logging.getLogger("synthetic-test-ac4d")
    previous = log.level, log.propagate, list(log.handlers)
    fake = NS(
        nbest=sr.nbest,
        MlConfig=sr.MlConfig,
        Diagnostics=sr.Diagnostics,
        runtime=NS(MlRuntime=Mock(return_value=rt), real_loaders=Mock()),
        server=NS(logger=log, start_server=AsyncMock(return_value=service)),
        grpc=NS(aio=NS(insecure_channel=MagicMock())),
        rpc=NS(MlServiceStub=Mock()),
    )
    exercise = AsyncMock(return_value={})
    if failure == "during_rpc":
        exercise.side_effect = Invalid("simulated")
    monkeypatch.setattr(bench, "sr", fake)
    monkeypatch.setattr(bench, "exercise", exercise)
    monkeypatch.setattr(bench, "recognize", NS(gpu_mib=lambda: None))
    monkeypatch.setattr(bench, "tempfile", NS(TemporaryDirectory=MagicMock()))
    monkeypatch.setattr(bench, "Path", lambda _: root)
    monkeypatch.setattr(bench, "sys", NS(platform="linux"))
    monkeypatch.setattr(
        bench,
        "os",
        NS(environ={"CUDA_VISIBLE_DEVICES": "1" if failure == "gpu" else "0"}),
    )
    job = bench.worker([], tmp_path)
    if failure:
        code = {
            "wrong_mode": "ac4d_socket",
            "during_rpc": "simulated",
            "closing": "closing",
        }.get(failure, f"ac4d_{failure}")
        with pytest.raises(Invalid, match=f"^{code}$"):
            asyncio.run(job)
    else:
        asyncio.run(job)
    assert (log.level, log.propagate, log.handlers) == previous
    channel = fake.grpc.aio.insecure_channel
    if failure in ("gpu", "shared", "dir", "wrong_mode"):
        channel.assert_not_called()
        exercise.assert_not_awaited()
    else:
        channel.assert_called_once_with(
            f"unix:{sock}", options=(("grpc.enable_http_proxy", 0),)
        )
        exercise.assert_awaited_once()
    if failure in ("gpu", "shared", "dir"):
        fake.server.start_server.assert_not_awaited()
        service.stop.assert_not_awaited()
    else:
        fake.server.start_server.assert_awaited_once_with(rt, sock)
        service.stop.assert_awaited_once_with(0)
    if failure in ("gpu", "shared"):
        slot.load.assert_not_awaited()
    else:
        slot.load.assert_awaited_once_with()
    if failure == "gpu":
        fake.runtime.MlRuntime.assert_not_called()
    else:
        rt.close.assert_called_once_with()
        rt.review.wait_closed.assert_awaited_once_with()


@pytest.mark.parametrize("index", [1, 2, 3, 4])
def test_missing_review_warm_or_hot_control_is_observed(lab, index):
    def damage(n, response):
        if n == index:
            raise sr.grpc.aio.AioRpcError(sr.grpc.StatusCode.UNAVAILABLE, (), (), TEXT)

    lab.stub.damage = damage
    pin, result = run(lab)
    assert not result["summary"]["parity"]
    assert len(lab.stub.calls) == 227
    obs = result["observations"]
    missing = [obs["review"], obs["warm"]["A"], obs["warm"]["B"], obs["pairs"][0]["A"]]
    assert [v["rpc"] for v in missing].count("rpc_error") == 1
    assert missing[index - 1]["rpc"] == "rpc_error"
    hot = result["summary"]["hot"]
    assert hot["unpaired"] == int(index == 4) and hot["lost_base"] == 0
    assert (
        hot["B_minus_A"]["stt_ms"]["n"]
        == hot["matched"]
        == (111 if index == 4 else 112)
    )
    assert bench.run(lab.root, lab.output, pin) == pin


def test_negative_paired_differences_and_epsilon_are_valid():
    ref = inputs.Reference("neutral", next(signals())[1], READ, PEAKS, VOICE)
    a, b = reply(False), reply(True)
    a.latency_ms, b.latency_ms = 10, 1
    pair = score.pair(ref, 0, "AB", dict(A=("ok", a, 100.0), B=("ok", b, 50.0)))
    score.check_pair(pair, ref, 0, "AB")
    delta = score.grouped([pair])["B_minus_A"]
    assert delta["rpc_ns"]["p99"] == -50_000_000 and delta["stt_ms"]["p50"] == -9
    score.delta(1e-4, True, False)
    with pytest.raises(Invalid):
        score.delta(1e-4, True, True)


@pytest.mark.parametrize(
    "path",
    [
        "schema",
        "origin",
        "summary",
        "reference_sha256",
        "settings",
        "settings.order",
        "synthetic_only",
        "production_authorized_by_report",
        "observations",
        "observations.review",
        "observations.warm",
        "observations.warm.A",
        "observations.warm.B",
        "observations.pairs",
        "observations.pairs.0",
        "observations.pairs.0.direct",
        "observations.pairs.0.A",
        "observations.pairs.0.B",
        "observations.diagnostics",
        "observations.diagnostics.statuses",
        "observations.diagnostics.times_ms",
        "observations.gpu_mib",
        "observations.direct_ns",
        "observations.direct_ns.0",
    ],
)
def test_corrupt_report_containers_are_invalid_without_retry(lab, path):
    _, report = run(lab)
    field = report
    *steps, last = path.split(".")
    for k in steps:
        field = field[int(k) if k.isdigit() else k]
    key = int(last) if last.isdigit() else last
    if type(field[key]) is bool:
        field[key] = int(field[key])
    else:
        field[key] = None
    raw = bench.encode(report)
    lab.output.write_bytes(raw)
    with pytest.raises(Invalid):
        bench.run(lab.root, lab.output, bench.sha(raw))
    assert lab.loads == 1


@pytest.mark.parametrize("flag", ["synthetic_only", "production_authorized_by_report"])
def test_report_cannot_reclassify_the_inputs_or_authorize_production(lab, flag):
    pin, report = run(lab)
    assert report["synthetic_only"] is True
    assert report["production_authorized_by_report"] is False
    assert bench.run(lab.root, lab.output, pin) == pin
    readings = lab.readings
    expected = report.pop(flag)
    # First omit the flag. Then reseal a single substitution, including
    # integers that compare equal to a bool but have different JSON types.
    substitutions = ({flag: v} for v in (not expected, 0, 1, "true", "false", None))
    for change in ({}, *substitutions):
        raw = bench.encode(report | change)
        lab.output.write_bytes(raw)
        with pytest.raises(Invalid, match="^ac4d_json$"):
            bench.run(lab.root, lab.output, bench.sha(raw))
        assert lab.readings == readings and lab.loads == 1


def test_malformed_observations_are_rejected_as_a_record_even_when_resealed(lab):
    _, report = run(lab)
    report["observations"]["load_ns"] = False
    raw = bench.encode(report)
    lab.output.write_bytes(raw)
    with pytest.raises(Invalid, match="^ac4d_record$"):
        bench.run(lab.root, lab.output, bench.sha(raw))
    assert lab.loads == 1


def test_delta_allows_only_the_zero_integer_from_max():
    score.delta(0, True, False)
    score.delta(1.0, True, True)
    for bad, mismatch in (
        (False, False),
        (True, True),
        (0, True),
        (-1, False),
        (1, True),
        (42, True),
        (2**63, True),
        (float("inf"), True),
        (float("nan"), False),
    ):
        with pytest.raises(Invalid, match="^ac4d_delta$"):
            score.delta(bad, True, mismatch)


def test_peak_delta_zero_requires_an_actual_comparison():
    ref = inputs.Reference("neutral", next(signals())[1], READ, PEAKS, VOICE)
    answer = reply(False)
    arm = score.arm(ref, "ok", answer, 1.0)
    assert arm["base"] == "match"
    assert type(arm["peak_delta"]) is int and arm["peak_delta"] == 0
    score.check_arm(arm, ref.profile, ref.status())

    answer.ClearField("wake_replay")
    missing = score.arm(ref, "ok", answer, 1.0)
    assert missing["base"] == "absent" and missing["peak_delta"] is None
    score.check_arm(missing, ref.profile, ref.status())
    with pytest.raises(Invalid, match="^ac4d_spurious_delta$"):
        score.check_arm(dict(missing, peak_delta=0), ref.profile, ref.status())


def test_wrong_types_cannot_pass_as_numbers_or_sized_collections(lab):
    _, result = run(lab)
    obs = result["observations"]
    refs, _, _ = inputs.references(inputs.load(lab.root), timed=False)
    first = obs["pairs"][0]
    for obj, key, bad in (
        (obs, "pairs", {str(i): v for i, v in enumerate(obs["pairs"])}),
        (obs, "direct_ns", tuple(obs["direct_ns"])),
        (obs["direct_ns"][0], "wake_ns", False),
        (obs["diagnostics"], "times_ms", tuple(obs["diagnostics"]["times_ms"])),
        (obs["gpu_mib"], "warm", True),
        (first, "same_base", 1),
        (first["A"], "stt_ms", 2**32),
        (first["B"], "rpc_ns", 2**64),
        (first["B"], "peak_delta", 10**600),
        (first["A"], "score_delta", False),
    ):
        original = obj[key]
        obj[key] = bad
        with pytest.raises(Invalid):
            score.summarize(obs, refs)
        obj[key] = original
    assert score.summarize(obs, refs) == result["summary"]


def test_verification_rejects_ambiguous_order_and_partial_records(lab):
    _, result = run(lab)
    for key in result:
        with pytest.raises(Invalid):
            bench._decode(bench.encode({k: v for k, v in result.items() if k != key}))
    settings = result["settings"]
    settings.pop("order")
    settings.update(even_order="AB", odd_order="BA")
    with pytest.raises(Invalid):
        bench._decode(bench.encode(result))
