"""RT55-U. Synthetic protobuf mutations and a local UDS with model doubles."""

import asyncio
import importlib
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha

pytest.importorskip("grpc")
pytest.importorskip("google.protobuf")
uds = importlib.import_module("private_spanish_uds")
sr, spanish = uds.sr, uds.spanish
TEXT = "Synthetic marker for in-memory comparison."


def sample(i=0, n=5120):
    pcm = np.zeros(n, dtype="<f4")
    pcm[0], pcm[-1] = -1, (i + 1) / 32768
    audio = pcm.tobytes()
    return SimpleNamespace(
        slot=11 + 2 * i,
        key=sha(audio),
        group="synthetic",
        request=False,
        audio=audio,
        samples=n,
    )


def bank():
    return [sample(i, 64000 if i == 23 else 5120) for i in range(24)]


@pytest.mark.parametrize("tight", [False, True])
def test_real_review_uds_both_orders_cold_and_drained(monkeypatch, tmp_path, tight):
    prior = uds.prior
    for name in prior.offline.OFFLINE_ENV:
        monkeypatch.setenv(name, "1")
    events, runs, sockets = [], [], []
    samples = bank()
    orders = ["AB", "BA"] * 12
    # Advance only the review replay clock. Keep real UDS and observation
    # timings. With 875 ms left the cold reader has to wait for the next
    # request. Exactly 1 s permits setup. A warm pair fits in 875 ms.
    if tight:
        replay_clock = SimpleNamespace(now=0.0)
        monkeypatch.setattr(
            prior.review, "time", SimpleNamespace(monotonic=lambda: replay_clock.now)
        )
        ages = iter(
            1.0 if i == 1 else 1.125
            for _replica in (1, 2)
            for i, order in enumerate(orders)
            for _arm in order
        )

    def record(stage, pcm=None):
        key = None if pcm is None else sha(pcm)
        events.append((threading.get_ident(), stage, key))

    original = sr.server.start_server
    models = tmp_path / "assets" / "models"

    async def start(runtime, sock):
        sockets.append(sock)
        return await original(runtime, sock)

    def loader(folder, *, offline):
        assert folder == str(models) and offline

        def load():
            record("load")
            return SimpleNamespace(
                model=SimpleNamespace(unload_model=lambda: record("unload"))
            )

        return load

    def decode(model, audio, opts, model_id):
        record("whisper", audio)
        return sr.whisper_slot.Transcription(
            TEXT, 1.0, -0.1, 0.2, len(events), model_id
        )

    def literal(probe, *, stop):
        record(probe._root)
        probe._session = object()
        return True

    def wake(probe, pcm, rate=10, *, stop):
        record(rate, pcm)
        if rate == 10:
            if tight:
                replay_clock.now += next(ages)
            return sr.wake_replay.Peaks(0.2, 0.0, 1, 1)
        return 0.0, rate

    def wn9(probe, pcm, *, stop):
        record("wn9", pcm)
        return prior.review.LiteralReading(len(pcm), 0, 0)

    def reader(path, stop):
        record(path)

        def read(pcm, lead, stop):
            record(("rnnt", lead), pcm)
            return ""

        return SimpleNamespace(decode=read)

    monkeypatch.setattr(sr.server, "start_server", start)
    monkeypatch.setattr(prior.review, "review_loader", loader)
    monkeypatch.setattr(prior.review, "transcribe_blocking", decode)
    monkeypatch.setattr(prior.ReviewLiteralProbe, "prepare", literal)
    monkeypatch.setattr(prior.ReviewLiteralProbe, "evaluate", wn9)
    monkeypatch.setattr(sr.wake_replay.WakeReplay, "evaluate", wake)
    monkeypatch.setattr(sr.wake_replay.WakeReplay, "evaluate_rate", wake)
    monkeypatch.setattr(spanish, "_open", reader)
    log = sr.server.logger
    before = log.level, log.propagate, list(log.handlers)

    async def run():
        results = []
        for replica in (1, 2):
            events.clear()
            results.append(await uds.worker(tmp_path, samples, replica))
            runs.append(events.copy())
        return results

    forward, reverse = asyncio.run(run())
    assert before == (log.level, log.propagate, log.handlers)
    assert len(sockets) == 2 and all(not path.parent.exists() for path in sockets)
    first = int(tight)
    for rows, calls, ordered in zip(
        (forward, reverse), runs, (samples, samples[::-1]), strict=True
    ):
        threads = {tid for tid, _, _ in calls}
        assert len(threads) == 1 and threading.get_ident() not in threads
        expected = [("load", None), (models.parent / "char", None)]
        for i, (item, order) in enumerate(zip(ordered, orders, strict=True)):
            for arm in order:
                expected.extend(
                    (step, item.key) for step in ("whisper", 10, 11, 12, "wn9")
                )
                if arm == "B" and i >= first:
                    if i == first:
                        expected.append((models.parent / "asr37" / "rnnte", None))
                    expected.extend((("rnnt", lead), item.key) for lead in (0, 2560))
        expected.append(("unload", None))
        assert [(step, key) for _, step, key in calls] == expected
        assert [r["slot"] for r in rows] == [s.slot for s in ordered]
        assert [r["order"] for r in rows] == orders
        raw = encode(rows)
        assert TEXT.encode() not in raw and all(
            s.key.encode() not in raw for s in samples
        )
        for i, row in enumerate(rows):
            assert set(row) == {"slot", "order", "A", "B", "equal"}
            assert row["equal"] is True
            a, b = row["A"], row["B"]
            assert a["prepare"] is a["native"] is a["pair"] is None
            assert b["pair"] == ([0] * 8 if i >= first else None)
            assert (b["prepare"] is not None) == (i == first)
            assert (b["native"] is not None) == (i >= first)
            for call in (a, b):
                assert set(call) == set(
                    "status ns base rates literal pair invalid prepare native replay_ms".split()
                )
                assert call["status"] == "ok" and call["ns"] > 0
                assert call["base"] and call["rates"] and call["literal"]
                assert not call["invalid"] and call["replay_ms"] >= 0
                if tight:
                    assert call["replay_ms"] == (1000 if i == 1 else 1125)
            previous_end = 0
            for field in ("prepare", "native"):
                if b[field] is None:
                    continue
                clock = b[field]
                assert set(clock) == set(
                    "offset_ns ns warm loaded returned late".split()
                )
                assert clock["warm"] == (field == "native")
                assert clock["loaded"] and clock["returned"] and not clock["late"]
                assert previous_end <= clock["offset_ns"]
                previous_end = clock["offset_ns"] + clock["ns"]
                assert 0 < clock["offset_ns"] < previous_end <= b["ns"]


def reply(pair=True):
    msg = sr.pb.TranscribeResponse(
        text=TEXT,
        compression_ratio=1,
        avg_logprob=-0.25,
        no_speech_prob=0.2,
        model_id=sr.REVIEW_MODEL_ID,
        latency_ms=200 if pair else 100,
    )
    wake = msg.wake_replay
    wake.CopyFrom(
        sr.pb.WakeReplay(
            recipe="oww-p12-v1",
            primary_peak=0,
            probe_peak=1,
            primary_frame=14,
            probe_frame=1,
            rates=sr.pb.WakeRates(
                recipe="oww-tempo-v1",
                peak_11=0.1,
                frame_11=15,
                peak_12=0.2,
                frame_12=16,
            ),
            literal_probe=sr.pb.LiteralProbe(
                recipe="char-es-wn9-v1", samples=5120, label=1, band=2
            ),
        )
    )
    if pair:
        wake.spanish_pair.CopyFrom(
            sr.pb.SpanishPair(
                recipe=1,
                samples=5120,
                plain=sr.pb.SpanishMarks(address=2, caution=0, target=1, action=2),
                lead160=sr.pb.SpanishMarks(address=0, caution=0, target=0, action=0),
            )
        )
    return msg


def exercise(a, b):
    clip = sample()

    async def transcribe(request, timeout):
        assert timeout == 18.0
        enabled = request.spanish_pair_recipe
        assert request == sr.pb.TranscribeRequest(
            pcm_f32le=clip.audio,
            sample_rate=16000,
            language="es",
            beam_size=1,
            mode=sr.pb.STT_MODE_REVIEW,
            include_wake_rates=True,
            include_literal_probe=True,
            spanish_pair_recipe=enabled,
        )
        result = (a, b)[enabled]
        if isinstance(result, Exception):
            raise result
        return result

    _, rows = asyncio.run(
        uds._exercise(SimpleNamespace(Transcribe=transcribe), [(clip, "BA")])
    )
    return rows[0]


def test_wire_equality_includes_previous_diagnostics_and_optional_presence():
    a, b = reply(False), reply()
    original = b.SerializeToString()
    row = exercise(a, b)
    assert row["equal"] is True
    assert row["B"]["pair"] == [2, 0, 1, 2, 0, 0, 0, 0]
    assert b.SerializeToString() == original
    for field, value in (
        ("text", TEXT + " "),
        ("avg_logprob", -0.26),
        ("no_speech_prob", 0.21),
        ("compression_ratio", 2),
    ):
        changed = reply()
        setattr(changed, field, value)
        assert exercise(a, changed)["equal"] is False
    for mutate in (
        lambda w: setattr(w, "primary_peak", 0.1),
        lambda w: setattr(w.rates, "frame_12", 15),
        lambda w: setattr(w.literal_probe, "band", 1),
        lambda w: setattr(w.literal_probe, "label", 2),
        lambda w: w.ClearField("literal_probe"),
    ):
        changed = reply()
        mutate(changed.wake_replay)
        assert exercise(a, changed)["equal"] is False
    b.text = " "
    row = exercise(a, b)
    assert row["equal"] is None and not row["B"]["invalid"]


def test_absent_optional_results_are_comparable_and_independent():
    a, b = reply(False), reply()
    for msg in (a, b):
        msg.wake_replay.ClearField("literal_probe")
    row = exercise(a, b)
    assert row["equal"] is True and row["B"]["pair"] and not row["B"]["literal"]
    b.wake_replay.ClearField("spanish_pair")
    for msg in (a, b):
        msg.wake_replay.ClearField("rates")
    row = exercise(a, b)
    assert row["equal"] is True and row["A"]["base"] and not row["B"]["rates"]
    assert row["B"]["pair"] is None and not row["B"]["invalid"]
    a.ClearField("wake_replay")
    assert exercise(a, b)["equal"] is False
    b.ClearField("wake_replay")
    assert exercise(a, b)["equal"] is True


def unknown(msg):
    msg.MergeFromString(b"\xf8\x07\x01")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.ClearField("samples"),
        lambda p: setattr(p, "samples", 5121),
        lambda p: setattr(p, "recipe", 0),
        lambda p: setattr(p, "recipe", 99),
        lambda p: p.ClearField("lead160"),
        lambda p: p.ClearField("plain"),
        lambda p: p.lead160.ClearField("target"),
        lambda p: p.plain.ClearField("caution"),
        lambda p: setattr(p.lead160, "address", 3),
        lambda p: setattr(p.plain, "action", 5),
        lambda p: setattr(p.lead160, "caution", 1),
        lambda p: setattr(p.plain, "target", 0),
        lambda p: setattr(p.plain, "address", 1),
        lambda p: setattr(p.plain, "caution", 1),
        unknown,
        lambda p: unknown(p.plain),
        lambda p: unknown(p.lead160),
    ],
)
def test_partial_unknown_or_impossible_pair_is_invalid(mutate):
    b = reply()
    mutate(b.wake_replay.spanish_pair)
    row = exercise(reply(False), b)
    assert row["equal"] is None and row["B"]["invalid"]
    assert row["B"]["literal"] and row["B"]["pair"] is None


def test_unsolicited_or_oversized_pair():
    row = exercise(reply(), reply())
    assert row["equal"] is None and row["A"]["invalid"] and row["A"]["pair"] is None
    for size in (5119, 64001):
        pair = reply().wake_replay.spanish_pair
        pair.samples = size
        assert uds._pair(pair, size) is None


@pytest.mark.parametrize(
    "mutate",
    [
        lambda m: setattr(m, "model_id", "unexpected"),
        lambda m: setattr(m, "avg_logprob", float("nan")),
        lambda m: setattr(m, "no_speech_prob", 1.1),
        lambda m: m.wake_replay.trial_voice.SetInParent(),
        lambda m: m.wake_replay.ClearField("rates"),
        lambda m: setattr(m.wake_replay, "primary_frame", 15),
        lambda m: setattr(m.wake_replay.rates, "frame_11", 16),
        lambda m: m.wake_replay.literal_probe.ClearField("band"),
        unknown,
        lambda m: unknown(m.wake_replay),
        lambda m: unknown(m.wake_replay.rates),
        lambda m: unknown(m.wake_replay.literal_probe),
    ],
)
def test_invalid_prior_contract_blocks_equality(mutate):
    b = reply()
    mutate(b)
    row = exercise(reply(False), b)
    assert row["equal"] is None and row["B"]["invalid"]


@pytest.mark.parametrize(
    "status,code",
    [
        ("DEADLINE_EXCEEDED", "deadline"),
        ("CANCELLED", "cancelled"),
        ("RESOURCE_EXHAUSTED", "busy"),
        ("INTERNAL", "failed"),
    ],
)
def test_grpc_failure_is_preserved_without_details(status, code):
    failure = sr.grpc.aio.AioRpcError(
        getattr(sr.grpc.StatusCode, status),
        sr.grpc.aio.Metadata(),
        sr.grpc.aio.Metadata(),
        TEXT,
    )
    row = exercise(reply(False), failure)
    b = row["B"]
    assert b["status"] == code and row["equal"] is None and not b["invalid"]
    assert not b["base"] and not b["rates"] and not b["literal"] and b["pair"] is None
    assert TEXT.encode() not in encode(row)


def test_validate_all_samples_before_starting_the_service():
    for bad in (True, 1.0, 3):
        with pytest.raises(Invalid, match="uds_replica"):
            uds._agenda(bank(), bad)
    with pytest.raises(Invalid, match="uds_count"):
        uds._agenda(bank()[1:], 1)
    for bad in (sample(0), sample(23, 5119), sample(23, 64001)):
        with pytest.raises(Invalid, match="uds_sample"):
            uds._agenda(bank()[:-1] + [bad], 1)
    for value in (-0.0, 1.0, 0.001, float("nan")):
        clips = bank()
        clips[-1].audio = clips[-1].audio[:-4] + np.float32(value).tobytes()
        clips[-1].key = sha(clips[-1].audio)
        with pytest.raises(Invalid, match="uds_sample"):
            uds._agenda(clips, 2)
    clips = bank()
    clips[0].key = clips[1].key
    with pytest.raises(Invalid, match="uds_sample"):
        uds._agenda(clips, 1)


def attach(msg, reads, prep=(), status="ok"):
    windows = [(10, 50, 0, "B"), (50, 100, 0, "A")]
    probe = SimpleNamespace(reads=reads, preparations=prep)
    logs = [(45, 0, status, 0)]
    rows = [exercise(reply(False), msg)]
    return uds._attach([(sample(), "BA")], windows, rows, probe, logs)[0]


def test_attribute_by_start_and_keep_late_or_failed_native_observations():
    row = attach(
        reply(False),
        [((30, 88, True, True, False), None)],
        [(12, 22, False, True, True)],
    )
    assert row["equal"] is True and row["B"]["pair"] is None
    assert row["A"]["native"] is row["A"]["prepare"] is row["A"]["replay_ms"] is None
    assert row["B"]["replay_ms"] == 0 and row["B"]["prepare"]["offset_ns"] == 2
    assert row["B"]["native"] == dict(
        offset_ns=20,
        ns=58,
        warm=True,
        loaded=True,
        returned=False,
        late=True,
    )
    row = attach(reply(False), [], [(11, 63, False, False, False)])
    assert row["B"]["prepare"]["late"] and row["B"]["native"] is None
    assert row["equal"] is True and not row["B"]["invalid"]
    row = attach(reply(False), [], status="invalid_output")
    assert row["B"]["invalid"] and row["equal"] is None
    row = attach(reply(False), [], [(50, 70, False, True, True)])
    assert row["A"]["invalid"] and row["equal"] is None
    with pytest.raises(Invalid, match="rpc_unattributed_probe"):
        attach(reply(False), [((100, 111, True, True, False), None)])
    with pytest.raises(Invalid, match="rpc_duplicate_probe"):
        attach(reply(False), [((k, k + 1, True, True, False), None) for k in (20, 30)])


def test_same_window_native_result_must_support_the_wire_pair():
    zeros = spanish.Marks(0, 0, 0, 0)
    pair = spanish.Pair(5120, spanish.Marks(2, 0, 1, 2), zeros)
    clock = (21, 40, True, True, True)
    assert attach(reply(), [(clock, pair)])["equal"] is True
    for reads in (
        [],
        [(clock, spanish.Pair(5120, zeros, zeros))],
        [(clock, spanish.Pair(5121, pair.plain, zeros))],
        [((21, 51, True, True, True), pair)],
        [((21, 40, True, True, False), None)],
    ):
        row = attach(reply(), reads)
        assert row["equal"] is None and row["B"]["invalid"] and row["B"]["pair"] is None


def test_valid_sibling_preserved_only_with_complete_base_and_rates():
    zeros = spanish.Marks(0, 0, 0, 0)
    pair = spanish.Pair(5120, spanish.Marks(2, 0, 1, 2), zeros)
    clock = (21, 40, True, True, True)
    msg = reply()
    msg.wake_replay.literal_probe.ClearField("band")
    row = attach(msg, [(clock, pair)])
    assert row["equal"] is None and row["B"]["invalid"] and not row["B"]["literal"]
    assert row["B"]["pair"] == list(pair.plain + pair.lead160)
    for field in ("primary_peak", "rates"):
        msg = reply()
        msg.wake_replay.ClearField(field)
        row = attach(msg, [(clock, pair)])
        assert row["equal"] is None and row["B"]["invalid"] and row["B"]["pair"] is None
    row = attach(reply(False), [(clock, False)])
    assert row["equal"] is None and row["B"]["invalid"] and row["B"]["pair"] is None


def test_cancel_worker_releases_socket_and_logger(monkeypatch, tmp_path):
    for name in uds.prior.offline.OFFLINE_ENV:
        monkeypatch.setenv(name, "1")
    log = sr.server.logger
    before = log.level, log.propagate, list(log.handlers)
    original = sr.server.start_server
    services = []

    async def start(runtime, path):
        service = await original(runtime, path)
        services.append((runtime, service))
        return service

    async def cancel(stub, agenda):
        raise asyncio.CancelledError

    monkeypatch.setattr(sr.server, "start_server", start)
    monkeypatch.setattr(uds, "_exercise", cancel)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(uds.worker(tmp_path, bank(), 1))
    assert before == (log.level, log.propagate, log.handlers)
    ((runtime, service),) = services
    assert (
        service.lock is None
        and not service.path.parent.exists()
        and runtime.review._closed
    )
