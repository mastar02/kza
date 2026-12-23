"""FT70-S. In-memory FJ2 clients on a real private socket, without models."""

from copy import deepcopy
import stat
from types import SimpleNamespace

import grpc
import numpy as np
import pytest

import delivery_script_service as service
from experiment import Invalid
from hybrid_run import encode, sha
import test_journey_asr as uds
import test_journey_join as trace
import test_journey_signal as signal

runtime = uds.runtime
probe = signal.probe
CASE = "tune-0-001-0"
OTHER = "guard-2-031-1"
TEXT = "Nexa, apagá la luz"
SCORES = dict(avg_logprob=-0.0, compression_ratio=1.25, no_speech_prob=0.125)


@pytest.fixture
def wire(monkeypatch):
    monkeypatch.syspath_prepend(str(service.uds.worker.WORKER.parent))
    from nexa_ml.pb import ml_pb2, ml_pb2_grpc

    return SimpleNamespace(pb=ml_pb2, stub=ml_pb2_grpc.MlServiceStub)


def _data(ids=(CASE,), size=2560):
    book, waves = {}, []
    for i, key in enumerate(ids):
        native = (
            (np.arange(size, dtype="<i2") + i).astype("<f4") / np.float32(32768)
        ).tobytes()
        for n, profile in zip(
            (0, 2560, 5120), ("native", "left160", "left320"), strict=True
        ):
            wave = bytes(4 * n) + native
            waves.append(wave)
            text = TEXT if not n else f"Sintético {profile}"
            book[sha(wave)] = dict(
                id=key,
                samples=len(wave) // 4,
                profile=profile,
                read=dict(text=text, **SCORES),
            )
    return book, waves


def _begin(raw, us=1):
    item = trace.begin()
    item["us"] = us
    item["body"].update(pcm_sha256=sha(raw), samples=len(raw) // 4)
    return item


def _end(raw, book, index=0, us=2):
    item = trace.answer(index, ms=0)
    item["us"] = us
    item["body"].update(book[sha(raw)]["read"], model="ft70-script")
    return item


def _row(*events, key=CASE):
    return trace.trace(*events) | {"case": dict(id=key, scene="solo")}


def _snapshot(book, *raws):
    calls = []
    for i, raw in enumerate(raws):
        item = book.get(sha(raw))
        call = trace.call(ms=0, status="OK" if item else "NOT_FOUND")
        call.update(
            index=i,
            pcm_sha256=sha(raw),
            pcm_bytes=len(raw),
            include_literal_probe=False,
            spanish_pair_recipe=0,
        )
        if item:
            call.update(
                model_id="ft70-script",
                text_sha256=sha(item["read"]["text"].encode()),
                **SCORES,
            )
        calls.append(call)
    return dict(
        schema="nexa-ft70-script-v1",
        model_id="ft70-script",
        book_sha256=sha(encode(book)),
        calls=calls,
        counts=service._counts(calls),
    )


@pytest.mark.asyncio
async def test_uds_frozen_lookup_and_reread_join_the_first_publication(
    runtime, wire, probe
):
    check, events, js, _, _, native = probe
    book, waves = _data()
    assert waves[0] == native.tobytes()
    original = deepcopy(book)
    async with service.serve(runtime, book) as server, uds.client(server) as channel:
        assert server.path == runtime / "asr.sock"
        info = server.path.lstat()
        assert stat.S_ISSOCK(info.st_mode) and stat.S_IMODE(info.st_mode) == 0o600
        assert server.snapshot() == _snapshot(original)
        book[sha(waves[0])]["read"]["text"] = "changed"
        for i, raw in enumerate(waves[:2]):
            request = uds.request(wire, pcm_f32le=raw)
            reply = await wire.stub(channel).Transcribe(request, timeout=3)
            assert reply.text == original[sha(raw)]["read"]["text"]
            assert reply.model_id == "ft70-script" and reply.latency_ms == 0
            assert not reply.HasField("wake_replay")
            assert service.rpc._quality(
                {f: getattr(reply, f) for f in SCORES}, True
            ) == service.rpc._quality(SCORES, True)
            assert server.snapshot()["calls"][i]["index"] == i
        events[1:] = [
            _begin(waves[0], 200),
            _end(waves[0], original, 1, 300),
            _begin(waves[1], 400),
            _end(waves[1], original, 3, 500),
        ]
        snapshot = server.snapshot()
        assert snapshot["counts"] == dict(
            ok=2, unknown=0, error=0, cancelled=0, pending=0
        )
        assert not {"identity", "warmup", "load_ns"}.intersection(snapshot)
        assert TEXT.encode() not in encode(snapshot) and CASE.encode() not in encode(
            snapshot
        )
        assert "text" not in snapshot["calls"][0]
        js[:] = service.join([_row(*events)], snapshot, original)[0]
        assert [(r["paired"], r["start"], r["finish"], r["call"]) for r in js] == [
            (True, 1, 2, 0),
            (True, 3, 4, 1),
        ]
        measured = check()
        assert measured["asr_ok"] and measured["primary_read"]["exact"]
        assert measured["reasons"] == ["padded_reread"]
        snapshot["calls"].clear()
        assert len(server.snapshot()["calls"]) == 2
        with pytest.raises(Invalid):
            service.join([_row(*events)], server.snapshot(), book)
    assert not list(runtime.iterdir())


@pytest.mark.asyncio
async def test_changed_pcm_is_not_found_and_no_later_read_repairs_it(
    runtime, wire, probe
):
    check, events, js, *_ = probe
    book, waves = _data()
    unknown = bytes(len(waves[0]))
    async with service.serve(runtime, book) as server, uds.client(server) as channel:
        tx = wire.stub(channel).Transcribe
        with pytest.raises(grpc.aio.AioRpcError) as exc:
            await tx(uds.request(wire, pcm_f32le=unknown), timeout=3)
        assert exc.value.code() == grpc.StatusCode.NOT_FOUND
        await tx(uds.request(wire, pcm_f32le=waves[1]), timeout=3)
        snapshot = await uds.terminal_snapshot(server)
    assert snapshot["counts"] == dict(ok=1, unknown=1, error=0, cancelled=0, pending=0)
    assert all(snapshot["calls"][0][k] is None for k in service.rpc.RESULT)
    events[1:] = [
        _begin(unknown),
        trace.error(1, 5),
        _begin(waves[1]),
        _end(waves[1], book, 3),
    ]
    js[:] = service.join([_row(*events)], snapshot, book)[0]
    assert js[0] == dict(
        start=1,
        finish=2,
        call=0,
        paired=False,
        reasons=["unknown_pcm", "client_not_found", "server_not_found"],
    )
    assert js[1]["paired"]
    measured = check()
    assert measured["primary_read"] is None and not measured["asr_ok"]
    assert {"unpaired_rpc", "asr_other_clip"} <= set(measured["reasons"])


@pytest.mark.asyncio
async def test_only_command_and_canonical_samples_may_reach_lookup(runtime, wire):
    book, waves = _data()
    bad = [
        dict(mode=2),
        dict(mode=0),
        dict(sample_rate=8000),
        dict(language="en"),
        dict(beam_size=4),
        dict(hotwords="x"),
        dict(initial_prompt="y"),
        dict(include_wake_rates=True),
        dict(include_trial_voice=True),
        dict(include_literal_probe=True),
        dict(spanish_pair_recipe=1),
    ]
    malformed = [b"", b"a", bytes(1281 * 4), bytes(92 * 1280 * 4)] + [
        np.full(1280, value, dtype="<f4").tobytes()
        for value in (np.nan, -np.inf, 0.1, -0.0, 1.0)
    ]
    bad.extend(dict(pcm_f32le=raw) for raw in malformed)
    async with service.serve(runtime, book) as server, uds.client(server) as channel:
        tx = wire.stub(channel).Transcribe
        for patch in bad:
            with pytest.raises(grpc.aio.AioRpcError) as exc:
                await tx(
                    uds.request(wire, **({"pcm_f32le": waves[0]} | patch)), timeout=2
                )
            assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        raw_tx = channel.unary_unary("/nexa.v1.MlService/Transcribe")
        for raw in (
            b"\xff",
            uds.request(wire, pcm_f32le=waves[0]).SerializeToString() + b"\xe0\x12\x01",
        ):
            with pytest.raises(grpc.aio.AioRpcError) as exc:
                await raw_tx(raw, timeout=2)
            assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        with pytest.raises(grpc.aio.AioRpcError) as exc:
            await channel.unary_unary("/nexa.v1.MlService/ReloadModel")(b"", timeout=2)
        assert exc.value.code() == grpc.StatusCode.UNIMPLEMENTED
        snapshot = await uds.terminal_snapshot(server)
    assert snapshot["counts"] == dict(
        ok=0, unknown=0, error=len(bad) + 2, cancelled=0, pending=0
    )
    assert all(r["status"] == "INVALID_ARGUMENT" for r in snapshot["calls"])
    with pytest.raises(Invalid):
        service.join([_row()], snapshot, book)


def test_profiles_may_arrive_in_either_order_but_only_under_the_owning_case():
    book, waves = _data((CASE, OTHER))
    rows = [
        _row(
            _begin(waves[0]),
            _begin(waves[1]),
            _end(waves[1], book, 1),
            _end(waves[0], book),
        ),
        _row(_begin(waves[3]), _end(waves[3], book), key=OTHER),
    ]
    snapshot = _snapshot(book, waves[1], waves[0], waves[3])
    before = deepcopy((rows, snapshot, book))
    result = service.join(rows, snapshot, book)
    assert [[r["call"] for r in group] for group in result] == [[1, 0], [2]]
    assert all(r["paired"] for group in result for r in group)
    assert before == (rows, snapshot, book)
    # The two native scripts have identical text and quality. Only the
    # case-to-digest binding prevents reassigning them.
    crossed = deepcopy(rows)
    crossed[0]["case"]["id"], crossed[1]["case"]["id"] = OTHER, CASE
    with pytest.raises(Invalid):
        service.join(crossed, snapshot, book)
    with pytest.raises(Invalid):
        service.join([rows[0], rows[0]], snapshot, book)
    with pytest.raises(Invalid):
        service.join(rows[:1], snapshot, book)


def test_serial_repeat_has_unique_order_while_overlaps_remain_ambiguous():
    book, waves = _data()
    wave = waves[0]
    snapshot = _snapshot(book, wave, wave)
    serial = _row(
        _begin(wave), _end(wave, book), _begin(wave, 3), _end(wave, book, 2, 4)
    )
    (result,) = service.join([serial], snapshot, book)
    assert [(r["paired"], r["call"]) for r in result] == [(True, 0), (True, 1)]
    overlap = _row(_begin(wave), _begin(wave), _end(wave, book, 1), _end(wave, book))
    (result,) = service.join([overlap], snapshot, book)
    assert all(
        r["reasons"] == ["ambiguous"] and not r["paired"] and r["call"] is None
        for r in result
    )


def test_no_invocation_and_missing_or_error_replies_do_not_earn_credit():
    book, waves = _data()
    empty = _snapshot(book)
    assert service.join([_row(trace.event("excluded_mode", 2, None))], empty, book) == [
        []
    ]
    packet = _begin(waves[0])
    for events, expected in (
        ([packet], "missing_finish"),
        ([packet, trace.error(0, 14)], "client_unavailable"),
    ):
        for raw, reason, index in (
            ([], "missing_call", None),
            ([waves[0]], "server_ok", 0),
        ):
            (row,) = service.join([_row(*events)], _snapshot(book, *raw), book)
            assert not row[0]["paired"] and row[0]["call"] == index
            assert row[0]["reasons"] == [expected, reason]
    with pytest.raises(Invalid):
        service.join([_row(packet, _end(waves[0], book))], empty, book)


def test_tampering_is_not_an_unscripted_signal_or_a_valid_answer():
    book, waves = _data()
    raw = waves[0]
    row = _row(_begin(raw), _end(raw, book))
    snapshot = _snapshot(book, raw)
    for target, patch in (
        ("snapshot", dict(model_id=service.rpc.MODEL)),
        ("snapshot", dict(schema="other")),
        ("snapshot", dict(warmup=None)),
        ("snapshot", dict(book_sha256="a" * 64)),
        ("counts", dict(ok=True)),
        ("counts", dict(unknown=1)),
        ("call", dict(index=True)),
        ("call", dict(elapsed_ns=0)),
        ("call", dict(status="PENDING")),
        ("call", dict(status="NOT_FOUND")),
        ("call", dict(model_id=service.rpc.MODEL)),
        ("call", dict(worker_ms=False)),
        ("call", dict(beam_size=1)),
        ("call", dict(avg_logprob=0.0)),
        ("call", dict(include_literal_probe=True)),
        ("call", dict(spanish_pair_recipe=1)),
        ("call", dict(include_wake_rates=True)),
        ("call", dict(text_sha256="a" * 64)),
        ("call", dict(pcm_bytes=4)),
        ("start", dict(language="en")),
        ("start", dict(beam=5.0)),
        ("start", dict(samples=1280)),
        ("start", dict(prompt_sha256="0" * 64)),
        ("start", dict(pcm_sha256=sha(waves[2]))),
        ("end", dict(start=False)),
        ("end", dict(start=1)),
        ("end", dict(latency_ms=1)),
        ("end", dict(text=TEXT + ".")),
        ("end", dict(avg_logprob=0.0)),
        ("end", dict(model=service.rpc.MODEL)),
        ("end", dict(error=5)),
    ):
        r, s = deepcopy((row, snapshot))
        pieces = dict(
            snapshot=s,
            counts=s["counts"],
            call=s["calls"][0],
            start=r["events"][0]["body"],
            end=r["events"][1]["body"],
        )
        pieces[target].update(patch)
        with pytest.raises(Invalid):
            service.join([r], s, book)
    with pytest.raises(Invalid):
        service.join([row], _snapshot(book, raw, raw), book)
    with pytest.raises(Invalid):
        service.join([row], _snapshot(book, raw, waves[1]), book)
    with pytest.raises(Invalid):
        service.join(
            [_row(_begin(raw), _end(raw, book), _end(raw, book))], snapshot, book
        )
    with pytest.raises(Invalid):
        service.join([_row(_begin(raw, 3), _end(raw, book, 0, 2))], snapshot, book)
    with pytest.raises(Invalid):
        service.join(
            [
                _row(
                    _begin(raw),
                    _end(raw, book),
                    _begin(waves[1], 3),
                    _end(waves[1], book, 2, 4),
                )
            ],
            _snapshot(book, waves[1], raw),
            book,
        )


def test_missing_proof_never_relabels_an_unbooked_signal():
    book, waves = _data()
    raw = bytes(len(waves[0]))
    row = _row(_begin(raw), trace.error(0, 5))
    snapshot = _snapshot(book, raw)
    wrong = deepcopy(snapshot)
    wrong["calls"][0]["text_sha256"] = sha(b"")
    with pytest.raises(Invalid):
        service.join([row], wrong, book)
    with pytest.raises(Invalid):
        service.join([_row(_begin(raw), _end(waves[0], book))], snapshot, book)
    with pytest.raises(Invalid):
        service.join([_row()], snapshot, book)


def test_exact_maximum_batch_and_shape_limits():
    ids = [f"holdout-0-{i:03}-1" for i in range(81)]
    book, _ = _data(ids[:80])
    assert (
        service.join([_row(key=k) for k in ids[:80]], _snapshot(book), book)
        == [[]] * 80
    )
    for bad in ({}, _data(ids)[0], _data(size=88 * 1280)[0], _data(size=1279)[0]):
        with pytest.raises(Invalid):
            service._book(bad)


@pytest.mark.asyncio
async def test_no_socket_for_untrusted_books_or_directories(runtime, wire):
    book, waves = _data()
    k = sha(waves[0])
    for patch in (
        dict(profile="left160"),
        dict(profile="left5"),
        dict(samples=False),
        dict(samples=1280),
        dict(id="outside"),
        dict(id=OTHER),
        dict(pcm=waves[0]),
        *(
            dict(read=book[k]["read"] | change)
            for change in (
                dict(text="a\0b"),
                dict(text="ñ" * 2049),
                dict(unknown=True),
                dict(avg_logprob=True),
                dict(avg_logprob=0.1),
                dict(compression_ratio=-1.0),
                dict(no_speech_prob=1.1),
                dict(no_speech_prob=float("nan")),
            )
        ),
    ):
        with pytest.raises(Invalid):
            async with service.serve(runtime, book | {k: book[k] | patch}):
                pytest.fail("opened socket")
        assert not list(runtime.iterdir())
    runtime.chmod(0o755)
    with pytest.raises(Invalid):
        async with service.serve(runtime, book):
            pytest.fail("accepted public directory")
    runtime.chmod(0o700)
    (runtime / "asr.sock").write_bytes(b"sentinel")
    with pytest.raises(Invalid):
        async with service.serve(runtime, book):
            pytest.fail("overwrote existing path")
    assert (runtime / "asr.sock").read_bytes() == b"sentinel"


@pytest.mark.asyncio
async def test_longest_left320_first_retains_the_wire_float_and_no_book_pcm(
    runtime, wire
):
    book, waves = _data(size=87 * 1280)
    raw = waves[2]
    target = book[sha(raw)]
    target["read"].update(text="", no_speech_prob=0.2)
    async with service.serve(runtime, book) as server, uds.client(server) as channel:
        response = await wire.stub(channel).Transcribe(
            uds.request(wire, pcm_f32le=raw), timeout=3
        )
        assert response.text == "" and response.no_speech_prob == float(np.float32(0.2))
    assert server.snapshot()["counts"]["ok"] == 1
    rows = service.join([_row(_begin(raw), _end(raw, book))], server.snapshot(), book)
    assert rows[0][0]["paired"] and rows[0][0]["call"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("index", (0, 2560))
async def test_a_hash_alone_cannot_lie_about_the_prefix_or_its_native_source(
    runtime, wire, index
):
    book, waves = _data()
    altered = np.frombuffer(waves[1], dtype="<f4").copy()
    altered[index] = 1 / 32768
    raw = altered.tobytes()
    book[sha(raw)] = book.pop(sha(waves[1]))
    async with service.serve(runtime, book) as server, uds.client(server) as channel:
        with pytest.raises(grpc.aio.AioRpcError) as exc:
            await wire.stub(channel).Transcribe(
                uds.request(wire, pcm_f32le=raw), timeout=3
            )
        assert exc.value.code() == grpc.StatusCode.INVALID_ARGUMENT
        snap = await uds.terminal_snapshot(server)
        assert snap["counts"]["error"] == 1
        assert snap["calls"][0]["status"] == "INVALID_ARGUMENT"
