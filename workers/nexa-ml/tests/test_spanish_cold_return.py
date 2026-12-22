"""RV361. Expire the private preparation budget inside an indivisible fake ORT call."""

import asyncio
import gc
import logging
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import test_review_spanish as bundle
import test_review_spanish_lane as replay

from nexa_ml import review_spanish as spanish
from nexa_ml.trial_voice import Activity

clock = replay.clock
lane = replay.lane
export = bundle.export
ORDER = ("decoder", "joiner", "encoder")
# Use this interpreter's standard fields. A formatter may add message and asctime.
_LOG_FIELDS = vars(logging.LogRecord("", 0, "", 0, "", (), None)).keys() | {"message", "asctime"}


@pytest.fixture
def cold(lane, clock, export, monkeypatch, capfd, caplog):
    caplog.set_level(logging.DEBUG)
    caplog.set_level(logging.DEBUG, logger="nexa_ml")
    worker, events = lane
    worker._spanish = reader = spanish.SpanishReader(export.folder)
    state = SimpleNamespace(
        worker=worker,
        events=events,
        reader=reader,
        clock=clock,
        ort=export,
        output=capfd,
        log=caplog,
        sessions=[],
        comparisons=[],
        views=[],
        interrupt=None,
    )
    construct = export.InferenceSession
    compare = spanish.SpanishReader.compare

    def session(data, **kwargs):
        result = construct(data, **kwargs)
        state.sessions.append(weakref.ref(result))
        if state.interrupt:
            state.interrupt(result.name)
        return result

    def compare_spy(self, pcm, *, stop):
        state.comparisons.append(stop())
        return compare(self, pcm, stop=stop)

    def decode(self, pcm, lead, stop):
        # Successful grants use a different signal from the expired/revoked one.
        matches = bool(pcm.any()) and np.array_equal(pcm, replay.signal()[::-1])
        state.views.append((lead, pcm, matches, stop(), pcm.flags.writeable))
        return "Nexa, no apagues la luz" if lead else ""

    monkeypatch.setattr(export, "InferenceSession", session)
    monkeypatch.setattr(spanish.SpanishReader, "compare", compare_spy)
    monkeypatch.setattr(spanish.Network, "decode", decode)
    return state


def _check_output(cold, reason=None):
    assert cold.output.readouterr() == ("", "")
    expected = []
    if reason is not None:
        message = f"Private review auxiliary model preparation failed reason={reason} reader=spanish"
        expected.append(("nexa_ml.review", logging.WARNING, message))
    assert cold.log.record_tuples == expected
    # A clean rendered message alone cannot rule out hidden arguments or extra fields.
    for record in cold.log.records:
        assert record.msg == "Private review auxiliary model preparation failed reason=%s reader=%s"
        assert record.args == (reason, "spanish")
        assert record.exc_info is record.exc_text is record.stack_info is None
        assert vars(record).keys() <= _LOG_FIELDS
    cold.log.clear()


async def _read(cold, request, *, paired=False, reason=None):
    audio = replay.signal()[::-1].copy() if paired else replay.signal()
    ref, before = weakref.ref(audio), audio.tobytes()
    result = await replay.native.transcribe(cold.worker, audio, request)
    # The ordinary decode has finished before Spanish setup starts. This tests
    # the internal return only, even if the replay is revoked in a constructor.
    assert result.text == "review hola mundo"
    assert request.voice is None
    assert audio.flags.writeable and audio.tobytes() == before
    del audio
    # A completed Future can wake the loop before the thread drops its work item.
    await asyncio.wrap_future(cold.worker._executor.submit(lambda: None))
    assert ref() is None and not cold.worker._permit.locked()
    _check_output(cold, reason)


async def _ordinary_only(cold, reason=None):
    request = replay.grant()
    await _read(cold, request, reason=reason)
    assert request.status == "ok" and request.result == replay.native.BASE
    assert request.rates == replay.native.RATES and request.literal == replay.LITERAL
    assert request.spanish_pair is None and not cold.comparisons and not cold.views
    return request


async def _paired(cold, left):
    request = replay.grant(left)
    await _read(cold, request, paired=True)
    assert request.status == "ok" and request.spanish_pair == replay.PAIR
    assert request.result == replay.native.BASE and request.rates == replay.native.RATES
    assert request.literal == replay.LITERAL
    assert cold.comparisons == [False]
    assert [lead for lead, *_ in cold.views] == [0, 2560]
    copies = []
    for _, pcm, matches, stopped, writable in cold.views:
        assert matches and not stopped and not writable
        assert not pcm.any()
        copies.append(weakref.ref(pcm))
    del pcm
    cold.views.clear()
    assert all(ref() is None for ref in copies)
    assert tuple(getattr(cold.reader._net, name).name for name in ORDER) == ORDER
    return request


def _discarded(cold):
    gc.collect()
    assert cold.reader._net is None and all(ref() is None for ref in cold.sessions)


async def _reuse(cold):
    net = cold.reader._net
    assert net is not None
    await _denied(cold)
    await _paired(cold, 3)
    assert cold.reader._net is net and tuple(cold.ort.loaded) == ORDER


async def _retry(cold):
    loaded = tuple(cold.ort.loaded)
    _discarded(cold)
    cold.interrupt = cold.ort.change = None
    returned = cold.clock.now
    cold.clock.now = returned + 59.999
    await _ordinary_only(cold)
    assert tuple(cold.ort.loaded) == loaded
    cold.clock.now = returned + 60
    await _paired(cold, 18)
    assert tuple(cold.ort.loaded) == loaded + ORDER


def _delay(cold, stage, seconds):
    def expire(name):
        if name == stage:
            cold.clock.now += seconds

    cold.interrupt = expire


@pytest.mark.parametrize("stage", ORDER)
async def test_just_inside_budget_can_compare_on_the_first_grant(cold, stage):
    _delay(cold, stage, 0.999)
    current = await _paired(cold, 18)
    assert current.elapsed_ms in (998, 999)
    assert tuple(cold.ort.loaded) == ORDER


@pytest.mark.parametrize("stage", ORDER)
@pytest.mark.parametrize("seconds", [1.0, 1.001])
async def test_deadline_in_constructor_never_uses_late_result(cold, stage, seconds):
    _delay(cold, stage, seconds)
    late = await _ordinary_only(cold, "late")
    assert late.elapsed_ms in (1000, 1001)
    assert cold.reader.ready is (stage == "encoder")
    assert tuple(cold.ort.loaded) == ORDER[: ORDER.index(stage) + 1]
    if stage == "encoder":
        await _reuse(cold)
    else:
        await _retry(cold)
    assert late.spanish_pair is None


@pytest.mark.parametrize("stage,seconds", [(s, 0) for s in ORDER] + [("encoder", 1.001)])
async def test_bad_output_signature_never_warms_even_on_last_return(cold, stage, seconds):
    cold.ort.change = stage, 1, "shape"
    _delay(cold, stage, seconds)
    failed = await _ordinary_only(cold, "late" if seconds else "unavailable")
    assert failed.elapsed_ms in ((1000, 1001) if seconds else (0,))
    assert tuple(cold.ort.loaded) == ORDER[: ORDER.index(stage) + 1]
    await _retry(cold)


async def test_native_constructor_exception_only_emits_the_closed_reason(cold):
    cold.ort.fail = True  # The fake ORT exception carries a diagnostic canary.
    await _ordinary_only(cold, "unavailable")
    assert cold.ort.loaded == ["decoder"]
    cold.ort.fail = False
    await _retry(cold)


@pytest.mark.parametrize("stage", ORDER)
async def test_revocation_in_constructor_stops_loading_and_clears_results(cold, stage):
    request = replay.grant()
    revoked = request.revoked
    cold.interrupt = lambda name: revoked.set() if name == stage else None
    await _read(cold, request)
    cold.interrupt = None
    assert request.status == "cancelled" and revoked.is_set()
    assert request.result is request.rates is request.literal is request.spanish_pair is request.voice is None
    loaded = ORDER[: ORDER.index(stage) + 1]
    assert tuple(cold.ort.loaded) == loaded
    assert not cold.comparisons and not cold.views
    if stage == "encoder":
        await _reuse(cold)
    else:
        _discarded(cold)
        await _denied(cold)
        # Revocation alone does not impose the 60 s failed-load backoff.
        await _paired(cold, 18)
        assert tuple(cold.ort.loaded) == loaded + ORDER
    assert revoked.is_set() and request.status == "cancelled" and request.spanish_pair is None


async def _denied(cold):
    events, loaded = list(cold.events.order), list(cold.ort.loaded)
    executor, net = cold.worker._executor, cold.reader._net
    request = replay.grant()
    # Seed stale outputs so an early exit before reset cannot pass by default.
    request.result, request.rates = replay.native.BASE, replay.native.RATES
    request.literal, request.spanish_pair = replay.LITERAL, replay.PAIR
    request.voice, request.elapsed_ms = Activity(4, 1, 1, 1), 1
    request.revoked.set()
    audio = replay.signal()
    ref, before = weakref.ref(audio), audio.tobytes()
    with pytest.raises(replay.SlotUnavailableError, match="^review revoked$"):
        await replay.native.transcribe(cold.worker, audio, request)
    assert audio.flags.writeable and audio.tobytes() == before
    del audio
    gc.collect()
    assert ref() is None
    assert request.status == "cancelled" and not cold.comparisons and not cold.views
    assert cold.events.order == events and cold.ort.loaded == loaded
    assert cold.worker._executor is executor and cold.reader._net is net
    assert request.result is request.rates is request.literal is request.spanish_pair is request.voice is None
    assert request.elapsed_ms is None and not cold.worker._permit.locked()
    _check_output(cold)


async def test_already_revoked_cannot_start_the_lane_or_build_a_session(cold):
    await _denied(cold)
    assert cold.worker._executor is None
