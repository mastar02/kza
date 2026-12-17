"""In-process synthetic doubles and schema checks for WN10-J."""

import asyncio
import importlib
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import private_literal_rpc_inputs as data

pytest.importorskip("grpc")
pytest.importorskip("google.protobuf")
rpc = importlib.import_module("private_literal_rpc")
score = rpc.score
sr = rpc.sr

TEXT = "Synthetic transcript, never a receipt field."
SAMPLE = data.Sample("ba15", 0, bytes(4 * 5120), (0, 0))


def test_four_cold_starts_change_only_the_first_pair():
    assert data.exp.digest(data.exp.LAB / "PRIVATE_LITERAL_START.md") == data.START
    assert data.exp.digest(data.exp.LAB / "PRIVATE_LITERAL_PREPARE.md") == data.PREPARE
    samples = [SAMPLE] * data.COUNT
    long = data.Sample("ba15", 1, bytes(4 * 104960), (0, 0))
    samples[5] = long
    samples[6] = data.Sample("fj1", 1, long.audio, (0, 0))
    a, b, c, d = [score.agenda(samples, i) for i in (1, 2, 3, 4)]
    assert a == b and a[1:] == c[1:] == d[1:]
    assert a[0] == (SAMPLE, "AB") and c[0] == (long, "AB")
    assert d[0] == (long, "BA")
    assert [v[0] for v in d[1:]] == samples
    assert [order for _, order in d[1:]] == ["AB", "BA"] * 14
    for i, first in enumerate((a, b, c, d), 1):
        assert rpc.receipt(i) == f"wn10-rpc-j{i}.json"
        doc = score.report({}, samples, complete(), i)
        assert doc["startup_order"] == first[0][1]
        assert doc["startup_samples"] == first[0][0].samples and doc["all_equal"]
        assert doc["overall"]["n"] == doc["overall"]["parity"] == 29
        assert doc["budget_ms"] == dict(
            rpc=18000, prepare=1600, literal=900, replay=2000, reply_margin=100
        )
    assert rpc.review._PREPARE_MAX_S == 1.6 and rpc.review._LITERAL_MAX_S == 0.9
    for bad in (0, 5, True, 1.0, "3"):
        with pytest.raises(Invalid):
            rpc.receipt(bad)
        with pytest.raises(Invalid):
            score.agenda(samples, bad)


def response(literal=True):
    msg = sr.pb.TranscribeResponse(
        text=TEXT,
        model_id=sr.REVIEW_MODEL_ID,
        compression_ratio=1,
        avg_logprob=-0.2,
        no_speech_prob=0.05,
        latency_ms=100,
    )
    msg.wake_replay.CopyFrom(
        sr.pb.WakeReplay(
            recipe="oww-p12-v1",
            primary_peak=0,
            probe_peak=0.95,
            primary_frame=14,
            probe_frame=1,
            rates=sr.pb.WakeRates(
                recipe="oww-tempo-v1", peak_11=0.1, frame_11=15, peak_12=0, frame_12=16
            ),
        )
    )
    if literal:
        msg.wake_replay.literal_probe.CopyFrom(
            sr.pb.LiteralProbe(
                recipe="char-es-wn9-v1", samples=SAMPLE.samples, label=0, band=0
            )
        )
    return msg


def pair(msg=None, base=None, sample=SAMPLE):
    row = score.reduce_pair(
        sample,
        {
            "A": ("ok", 150_000_000, response(False) if base is None else base),
            "B": ("ok", 300_000_000, response() if msg is None else msg),
        },
    )
    row["A"]["replay"] = dict(status="ok", ms=40)
    row["B"]["replay"] = dict(status="ok", ms=190)
    row["B"]["native"] = dict(
        ns=145_000_000,
        offset_ns=150_000_000,
        warm=True,
        loaded=True,
        returned=True,
        late=False,
    )
    return row


def complete():
    rows = [pair() for _ in range(data.COUNT + 1)]
    b = rows[0]["B"]
    b["prepare"] = dict(
        offset_ns=10_000_000,
        ns=1_150_000_000,
        warm=False,
        loaded=True,
        returned=True,
        late=False,
    )
    b["native"]["offset_ns"] += 1_160_000_000
    b["rpc_ns"] += 1_160_000_000
    return rows


def test_limits_are_strict_and_both_phases_count_against_the_client():
    row = complete()[0]
    b = row["B"]
    b["rpc_ns"] = 3_000_000_000
    b["prepare"]["ns"] = score.PREPARE_NS - 1
    b["native"].update(offset_ns=1_800_000_000, ns=score.NATIVE_NS - 1)
    b["replay"]["ms"] = 1_100
    assert score._parity(row, startup=True)
    for phase in ("prepare", "native"):
        b[phase]["ns"] += 1
        assert not score._parity(row, startup=True)
        b[phase]["ns"] -= 1
    b["native"]["offset_ns"] = 1_609_999_998  # overlaps preparation
    assert not score._parity(row, startup=True)
    b["native"]["offset_ns"] = 1_800_000_000
    b["rpc_ns"] = 2_700_000_000  # fits native end, but not preparation + model + replay
    assert not score._parity(row, startup=True)
    b["rpc_ns"] = 3_000_000_000
    b["replay"]["ms"] = 898  # rounded replay cannot enclose the native clock
    assert not score._parity(row, startup=True)


@pytest.mark.parametrize(
    "change", ["missing", "series", "twice", "baseline", "warm", "failed"]
)
def test_only_a_single_successful_first_b_preparation_can_qualify(change):
    rows = complete()
    cold = rows[0]["B"]
    if change == "missing":
        cold["prepare"] = None
    elif change == "series":
        rows[0], rows[1] = rows[1], rows[0]
    elif change == "twice":
        rows[1] = complete()[0]
    elif change == "baseline":
        rows[0]["A"]["prepare"] = dict(cold["prepare"], ns=1)
    elif change == "warm":
        cold["prepare"]["warm"] = True
    else:
        cold["prepare"]["returned"] = False
    doc = score.report({}, [SAMPLE] * data.COUNT, rows, 4)
    assert not doc["all_equal"]
    assert doc["overall"]["parity"] == (27 if change == "series" else 28)
    assert doc["overall"]["B"]["preparations"] == {"missing": 0, "twice": 2}.get(
        change, 1
    )


@pytest.mark.parametrize(
    "key,value",
    [
        ("ns", True),
        ("offset_ns", -1),
        ("late", True),
        ("loaded", False),
        ("extra", TEXT),
    ],
)
def test_malformed_or_inconsistent_preparation_clock_is_rejected(key, value):
    row = complete()[0]
    row["B"]["prepare"][key] = value
    with pytest.raises(Invalid):
        score._parity(row, startup=True)


def test_busy_after_cold_failure_is_counted_without_retries_or_partial_credit():
    rows = complete()
    first = rows[0]["B"]
    first["payload"]["literal"] = "missing"
    first["replay"]["ms"] = 2008
    first["native"].update(ns=1_816_050_000, late=True, returned=False)
    for i in range(1, len(rows)):
        rows[i] = score.reduce_pair(SAMPLE, {arm: ("busy", 100, None) for arm in "AB"})
    doc = score.report({}, [SAMPLE] * data.COUNT, rows, 3)
    assert not doc["all_equal"] and doc["overall"]["parity"] == 0
    assert doc["startup"]["B"]["native_late"] == doc["startup"]["B"]["replay_over"] == 1
    for arm in "AB":
        assert doc["series"][arm]["rpc"] == {"busy": 28}
        assert doc["overall"]["costs_ms"]["rpc"][arm]["n"] == 29


def test_exact_abstention_and_paired_costs_never_write_text_or_digest():
    rows = complete()
    doc = score.report({}, [SAMPLE] * data.COUNT, rows)
    assert doc["all_equal"] and doc["startup"]["n"] == 1
    assert doc["startup"]["B"]["native_cold_ms"]["n"] == 0
    assert doc["overall"]["B"]["native_warm_ms"]["n"] == 29
    assert doc["startup"]["B"]["prepare_ms"]["p95"] == 1150
    assert doc["startup"]["costs_ms"]["rpc"]["B"]["p95"] == 1460
    assert doc["overall"]["B"]["preparations"] == 1
    assert (
        doc["series"]["B"]["preparations"] == doc["overall"]["A"]["preparations"] == 0
    )
    assert doc["series"]["B"]["native_warm_ms"]["n"] == 28
    assert doc["by"]["AB"]["n"] == doc["by"]["BA"]["n"] == 14
    assert doc["by"]["abstain"]["parity"] == 28
    assert doc["series"]["costs_ms"]["rpc"]["delta"]["p95"] == 150
    raw = encode(doc)
    for key in (
        TEXT.encode(),
        sha(TEXT.encode()).encode(),
        b'"label"',
        b'"band"',
        b"pcm_f32le",
        b"primary_peak",
    ):
        assert key not in raw


@pytest.mark.parametrize("field", ["label", "band", "recipe", "samples"])
def test_absent_zero_or_recipe_is_never_abstention(field):
    msg = response()
    msg.wake_replay.literal_probe.ClearField(field)
    row = pair(msg)
    assert row["B"]["payload"]["literal"] == "invalid"
    assert not score._parity(row)


@pytest.mark.parametrize(
    ("label", "band", "expected"),
    [
        (0, 0, "changed_label"),
        (0, 1, "invalid"),
        (2, 0, "invalid"),
        (2, 1, "changed_band"),
        (2, 3, "match"),
        (3, 3, "changed_label"),
        (2, 4, "invalid"),
        (5, 1, "invalid"),
    ],
)
def test_checks_exact_class_and_band_not_just_activity(label, band, expected):
    off = data.Sample("wn4v", 0, SAMPLE.audio, (2, 3))
    msg = response()
    msg.wake_replay.literal_probe.label = label
    msg.wake_replay.literal_probe.band = band
    row = pair(msg, sample=off)
    assert row["B"]["payload"]["literal"] == expected
    assert score._parity(row) is (expected == "match")


@pytest.mark.parametrize(
    ("part", "field", "value"),
    [
        ("text", "text", TEXT.rstrip(".")),
        ("text", "text", "  "),
        ("metadata", "avg_logprob", -0.20001),
        ("metadata", "model_id", "other"),
        ("metadata", "compression_ratio", float("nan")),
        ("metadata", "no_speech_prob", 1.2),
        ("base", "primary_peak", None),
        ("base", "primary_frame", 15),
        ("base", "probe_frame", 3),
        ("base", "probe_peak", float("inf")),
        ("rates", "peak_11", 0.110),
        ("rates", "peak_12", None),
        ("rates", "frame_12", 17),
        ("rates", "frame_11", 14),
        ("rates", "recipe", "other"),
    ],
)
def test_no_equivalence_on_missing_invalid_or_different_metadata(part, field, value):
    msg = response()
    obj = {"base": msg.wake_replay, "rates": msg.wake_replay.rates}.get(part, msg)
    if value is None:
        obj.ClearField(field)
    else:
        setattr(obj, field, value)
    row = pair(msg)
    assert not score._parity(row)
    assert row["same"][part] is not True


def test_missing_does_not_pass_on_both_sides_or_when_baseline_leaks():
    assert not score._parity(pair(base=response()))
    assert not score._parity(pair(response(False)))
    for field in ("rates", "wake_replay"):
        msg = response()
        target = msg if field == "wake_replay" else msg.wake_replay
        target.ClearField(field)
        assert not score._parity(pair(msg, msg))
    msg = response()
    msg.latency_ms = 105
    assert score._parity(pair(msg))
    msg.wake_replay.trial_voice.frames = 1
    assert not score._parity(pair(msg))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rpc_ns", score.RPC_NS),
        ("native", None),
        ("replay", None),
        ("replay", dict(status="ok", ms=2000)),
        ("replay", dict(status="deadline", ms=1800)),
    ],
)
def test_no_credit_without_a_timed_rpc_and_its_native_result(field, value):
    row = pair()
    row["B"][field] = value
    assert not score._parity(row)
    for change in (
        dict(warm=False),
        dict(late=True, offset_ns=200_000_000),
        dict(returned=False),
    ):
        row = pair()
        row["B"]["native"].update(change)
        assert not score._parity(row)


@pytest.mark.parametrize(
    "attack", ["unknown", "status", "nan", "bool", "claim", "clock", "incomplete"]
)
def test_closed_observation_schema(attack):
    row = pair()
    b = row["B"]
    if attack == "unknown":
        b["payload"]["unverified"] = TEXT
    elif attack == "status":
        b["status"] = TEXT
    elif attack == "nan":
        b["rpc_ns"] = float("nan")
    elif attack == "bool":
        b["native"]["ns"] = True
    elif attack == "clock":
        b["replay"]["status"] = TEXT
    elif attack == "claim":
        b["payload"]["text"] = False
    else:
        del row["same"]["base"]
    with pytest.raises(Invalid):
        score._parity(row)


def test_preparation_started_on_first_b_cannot_spill_into_a():
    row = score.reduce_pair(
        SAMPLE, {"A": ("busy", 20, None), "B": ("deadline", 20, None)}
    )
    calls = [(10, 30, False, True, False)]
    windows = [(5, 25, 0, "B"), (26, 46, 0, "A")]
    rpc.attach(windows, [row], [], [], calls)
    assert row["A"]["prepare"] is None
    assert row["B"]["prepare"] == dict(
        offset_ns=5, ns=20, warm=False, loaded=True, returned=False, late=True
    )
    assert not score._parity(row, startup=True)
    with pytest.raises(Invalid, match="rpc_duplicate_probe"):
        rpc.attach(windows, [row], [], [], calls)


def test_clock_attributes_a_late_native_call_to_original_window_only():
    rows = [
        score.reduce_pair(
            SAMPLE, {"A": ("ok", 20, response(False)), "B": ("ok", 20, response())}
        )
    ]
    windows = [(5, 25, 0, "B"), (26, 46, 0, "A")]
    events = [(10, 30, False, True, True)]
    rpc.attach(windows, rows, events, [(15, 0, "ok", 0), (39, 0, "ok", 0)])
    assert rows[0]["A"]["native"] is None and rows[0]["B"]["native"]["late"]
    assert not score._parity(rows[0])
    for calls in (events, [(47, 49, True, True, True)]):
        with pytest.raises(Invalid):
            rpc.attach(windows, rows, calls, [])


@pytest.mark.parametrize("replica", [1, 4])
def test_requests_are_identical_except_opt_in_no_retries_even_on_deadline(replica):
    sent = []

    class Stub:
        async def Transcribe(self, request, *, timeout):
            assert timeout == 18 and request.mode == sr.pb.STT_MODE_REVIEW
            assert request.include_wake_rates and request.beam_size == 1
            assert (
                request.language == "es"
                and not request.initial_prompt
                and not request.hotwords
            )
            sent.append(request)
            if len(sent) == 4:
                raise sr.grpc.aio.AioRpcError(
                    sr.grpc.StatusCode.DEADLINE_EXCEEDED, (), (), details=TEXT
                )
            return response(request.include_literal_probe)

    windows, rows = asyncio.run(rpc.exercise(Stub(), [SAMPLE] * data.COUNT, replica))
    assert len(windows) == len(sent) == 58
    first = [True, False] if replica == 4 else [False, True]
    assert [m.include_literal_probe for m in sent] == first + [
        False,
        True,
        True,
        False,
    ] * 14
    for msg in sent:
        msg.ClearField("include_literal_probe")
    assert all(m == sent[0] and m.pcm_f32le == SAMPLE.audio for m in sent)
    report = score.report({}, [SAMPLE] * data.COUNT, rows, replica)
    assert report["series"]["n"] == 28 and not report["all_equal"]
    assert report["series"]["costs_ms"]["rpc"]["delta"]["n"] == 28
    assert report["series"]["complete_costs_ms"]["rpc"]["delta"]["n"] == 0
    assert report["series"]["B"]["rpc"]["deadline"] == 1
    assert report["series"]["B"]["coverage_pct"]["rates"] == 96.43
    assert report["series"]["B"]["literal_match_pct"] == 96.43
    assert report["series"]["parity_pct"] == 0
    assert report["series"]["same"]["text"]["unknown"] == 1
    assert TEXT.encode() not in encode(report)


def test_real_unix_transport_with_only_a_synthetic_review_double(monkeypatch, tmp_path):
    calls = []

    class Review:
        options = staticmethod(rpc.review.ReviewWhisper.options)

        async def transcribe(self, audio, opts, *, timing, replay):
            assert opts.beam_size == 1 and replay.include_rates
            assert audio.tobytes() == SAMPLE.audio
            calls.append(1)
            replay.result = sr.wake_replay.Peaks(0.2, 0.9, 1, 2)
            replay.rates = sr.wake_replay.RatePeaks(0.3, 3, 0.4, 4)
            replay.status, replay.elapsed_ms = "ok", 0
            return sr.whisper_slot.Transcription(
                TEXT, 1, -0.1, 0.1, 0, sr.REVIEW_MODEL_ID
            )

        async def wait_closed(self):
            calls.append("closed")

    runtime = SimpleNamespace(
        config=sr.MlConfig(offline=True), review=Review(), close=lambda: None
    )
    monkeypatch.setattr(rpc, "_runtime", lambda *_: runtime)
    monkeypatch.setattr(score, "COUNT", 1)
    rows = asyncio.run(rpc.worker(tmp_path, [SAMPLE]))
    assert calls == [1] * 4 + ["closed"]
    assert len(rows) == 2 and TEXT.encode() not in encode(rows)
    for row in rows:
        assert all(row["same"].values()) and not score._parity(row)
        for arm in "AB":
            assert row[arm]["replay"] == dict(status="ok", ms=0)
            assert row[arm]["payload"]["literal"] == "missing"


def test_first_b_includes_cold_preparation_before_decode_on_real_review_lane(
    tmp_path, monkeypatch
):
    literal = importlib.import_module("nexa_ml.literal_probe")
    order = []

    def load():
        order.append("large")
        return SimpleNamespace(model=SimpleNamespace(unload_model=lambda: None))

    def open_weights(path, stop):
        assert path == tmp_path / "assets" / "char" and not stop()
        order.append("prepare")
        return object()

    def measure(_session, pcm, stop):
        assert not stop()
        order.append("literal")
        return literal.LiteralReading(len(pcm), 0, 0)

    def decode(*args):
        order.append("decode")
        return sr.whisper_slot.Transcription(TEXT, 1, -0.1, 0.1, 0, sr.REVIEW_MODEL_ID)

    def runtime(_root, probe):
        wake = SimpleNamespace(
            evaluate=lambda _pcm, stop: sr.wake_replay.Peaks(0.2, 0.9, 1, 2),
            evaluate_rate=lambda _pcm, rate, stop: (0.3, 1),
        )
        lane = rpc.review.ReviewWhisper(load, wake, literal=probe)
        return SimpleNamespace(
            config=sr.MlConfig(offline=True), review=lane, close=lane.close
        )

    monkeypatch.setattr(literal, "_open", open_weights)
    monkeypatch.setattr(literal, "_measure", measure)
    monkeypatch.setattr(rpc.review, "transcribe_blocking", decode)
    monkeypatch.setattr(rpc, "_runtime", runtime)
    monkeypatch.setattr(score, "COUNT", 1)
    rows = asyncio.run(rpc.worker(tmp_path, [SAMPLE], 4))
    assert order == [
        "large",
        "prepare",
        "decode",
        "literal",
        "decode",
        "decode",
        "decode",
        "literal",
    ]
    assert score.report({}, [SAMPLE], rows, 4)["all_equal"]
    first = rows[0]["B"]
    assert (
        first["prepare"]["offset_ns"] + first["prepare"]["ns"]
        <= first["native"]["offset_ns"]
    )
    assert first["native"]["offset_ns"] + first["native"]["ns"] <= first["rpc_ns"]
    assert TEXT.encode() not in encode(rows)


def test_runtime_only_injects_offline_review_cpu_without_loading_other_slots(
    tmp_path, monkeypatch
):
    injected = []
    loader = object()

    def inject(*args, literal):
        injected.append((*args, literal))
        return SimpleNamespace(close=lambda: None)

    def factory(models, *, offline):
        assert models == str(tmp_path / "assets/models") and offline is True
        return loader

    for name in rpc.offline.OFFLINE_ENV:
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(rpc.review, "review_loader", factory)
    monkeypatch.setattr(rpc.review, "ReviewWhisper", inject)
    probe = object()
    runtime = rpc._runtime(tmp_path, probe)
    try:
        assert len(injected) == 1 and injected[0][0] is loader
        assert isinstance(injected[0][1], sr.wake_replay.WakeReplay)
        assert injected[0][2:] == (None, probe)
        assert runtime.config.offline
        assert all(s.device == "cpu" for s in runtime.snapshots())
    finally:
        runtime.close()
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    with pytest.raises(rpc.offline.OfflineViolationError):
        rpc._runtime(tmp_path, probe)


def test_probe_measures_real_cache_transition_and_never_remembers_input(
    tmp_path, monkeypatch
):
    seen = []

    def evaluate(self, pcm, *, stop):
        seen.append(1)
        self._session = object()
        return None if stop() else TEXT

    literal = importlib.import_module("nexa_ml.literal_probe")
    monkeypatch.setattr(literal.LiteralProbe, "evaluate", evaluate)
    monkeypatch.setattr(literal, "_open", lambda path, stop: object())
    probe = rpc.ClockedProbe(tmp_path)
    assert not probe.ready
    assert probe.evaluate(SAMPLE.audio, stop=lambda: False) is None
    assert not probe.prepare(stop=lambda: True)
    assert not probe.ready and probe.prepare(stop=lambda: False)
    assert probe.ready and probe.prepare(stop=lambda: False)
    for stop in (True, False):
        probe.evaluate(SAMPLE.audio, stop=lambda: stop)
    assert len(seen) == len(probe.preparations) == 2
    assert [entry[2:] for entry in probe.preparations] == [
        (False, False, False),
        (False, True, True),
    ]
    assert [entry[2:] for entry in probe.times] == [
        (False, False, False),
        (True, True, False),
        (True, True, True),
    ]
    assert all(
        type(x) in (bool, int)
        for entry in probe.times + probe.preparations
        for x in entry
    )


def test_receipt_rebuild_no_model_or_listener_and_refuses_replacement(
    tmp_path, monkeypatch
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    args = (root, "c" * 64, ["a" * 64, "b" * 64])
    ids = dict(bound=True)
    checks = []

    def snapshot(*args):
        checks.append(1)
        return dict(checked=True), {"fake": 1}

    def refs(*args):
        return [SAMPLE] * 28, ids

    async def fake(*args):
        return complete()

    monkeypatch.setattr(data, "snapshot", snapshot)
    monkeypatch.setattr(data, "references", refs)
    monkeypatch.setattr(rpc, "worker", fake)
    seal = rpc.run(*args)
    out = root / rpc.receipt(1)
    body = out.read_bytes()
    assert seal == sha(body) and TEXT.encode() not in body
    assert out.stat().st_mode & 0o777 == 0o600
    monkeypatch.setattr(rpc, "worker", lambda *_: pytest.fail("worker on verify"))
    assert rpc.run(*args, seal) == seal
    assert len(checks) == 4
    other = root / rpc.receipt(2)
    other.write_bytes(body)
    other.chmod(0o600)
    with pytest.raises(Invalid, match="rpc_provenance"):
        rpc.run(*args, seal, replica=2)
    with pytest.raises(Invalid):
        rpc.run(*args)
    with pytest.raises(Invalid):
        rpc.run(*args, "0" * 64)
    ids["bound"] = False
    with pytest.raises(Invalid):
        rpc.run(*args, seal)
    ids["bound"] = True
    for attack in (
        "observations",
        "startup",
        "inject",
        "extra",
        "bad_clock",
        "prepare",
    ):
        altered = rpc.store.record(body, "synthetic")
        if attack == "observations":
            altered["observations"].pop()
        elif attack == "startup":
            altered["startup"]["parity"] = 0
        elif attack == "inject":
            altered["observations"][0]["A"]["payload"]["text"] = TEXT
        elif attack == "extra":
            altered["extra"] = True
        elif attack == "prepare":
            altered["observations"][0]["B"]["prepare"]["ns"] = 1
        else:
            altered["observations"][0]["A"]["rpc_ns"] = -1
        raw = encode(altered)
        out.write_bytes(raw)
        with pytest.raises(Invalid):
            rpc.run(*args, sha(raw))
    out.write_bytes(body)
    out.chmod(0o644)
    with pytest.raises(Invalid):
        rpc.run(*args, seal)


def test_changed_assets_cannot_publish(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)

    async def fake(*args):
        return complete()

    ids = iter([1, 2])
    monkeypatch.setattr(data, "snapshot", lambda *_: ({}, next(ids)))
    monkeypatch.setattr(data, "references", lambda *_: ([SAMPLE] * 28, {}))
    monkeypatch.setattr(rpc, "worker", fake)
    with pytest.raises(Invalid, match="rpc_changed"):
        rpc.run(root, "c" * 64, ["a" * 64, "b" * 64])
    assert not (root / rpc.receipt(1)).exists()


def test_checks_only_local_review_assets_and_rejects_changed_or_linked_weights(
    tmp_path, monkeypatch
):
    root = tmp_path.resolve()
    assets = root / "assets"
    large = {}
    for name in (
        "model.bin",
        "config.json",
        "preprocessor_config.json",
        "tokenizer.json",
        "vocabulary.json",
    ):
        path = assets / "models/whisper-large-v3" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        large["whisper-large-v3/" + name] = path
    monkeypatch.setattr(sr, "LARGE", data.exp.fingerprint(large)["whisper-large-v3"])
    for module, name, mapping in [
        (
            sr.wake_replay,
            "_PINS",
            {"probe-12.onnx": "review-models", "nexa.onnx": "models/wakeword"},
        ),
        (
            data.data.prior.front,
            "PINS",
            {"vocab.json": "char", "model_int8.onnx": "char"},
        ),
    ]:
        pins = {}
        for filename, folder in mapping.items():
            path = assets / folder / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(filename.encode())
            pins[filename] = sha(path.read_bytes())
        monkeypatch.setattr(module, name, pins)
    expected, _ = data._weights(root)
    assert expected["whisper-large-v3"] == sr.LARGE
    assert len(expected) == 5
    path.write_bytes(b"changed")
    with pytest.raises(Invalid):
        data._weights(root)
    path.unlink()
    other = root / "other"
    other.write_bytes(path.name.encode())
    path.symlink_to(other)
    with pytest.raises(Invalid):
        data._weights(root)
