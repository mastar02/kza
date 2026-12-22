"""RV361. Expire the private preparation budget inside an indivisible fake ORT call."""

import asyncio
import gc
import weakref
from types import SimpleNamespace

import pytest
import test_review_spanish as bundle
import test_review_spanish_lane as replay

from nexa_ml import review_spanish as spanish

clock = replay.clock
lane = replay.lane
export = bundle.export
ORDER = ("decoder", "joiner", "encoder")


@pytest.fixture
def cold(lane, clock, export, monkeypatch):
    worker, events = lane
    worker._spanish = reader = spanish.SpanishReader(export.folder)
    state = SimpleNamespace(
        worker=worker,
        events=events,
        reader=reader,
        clock=clock,
        ort=export,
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
        state.views.append((lead, pcm, stop(), pcm.flags.writeable))
        return ""

    monkeypatch.setattr(export, "InferenceSession", session)
    monkeypatch.setattr(spanish.SpanishReader, "compare", compare_spy)
    monkeypatch.setattr(spanish.Network, "decode", decode)
    return state


async def _read(cold, request):
    audio = replay.signal()
    ref, before = weakref.ref(audio), audio.tobytes()
    await replay.native.transcribe(cold.worker, audio, request)
    assert audio.tobytes() == before
    del audio
    # A completed Future can wake the loop before the thread drops its work item.
    await asyncio.wrap_future(cold.worker._executor.submit(lambda: None))
    assert ref() is None


async def _ordinary_only(cold):
    request = replay.grant()
    await _read(cold, request)
    assert request.status == "ok" and request.result == replay.native.BASE
    assert request.rates == replay.native.RATES and request.literal == replay.LITERAL
    assert request.spanish_pair is None and not cold.comparisons and not cold.views
    return request


async def _paired(cold, left):
    request = replay.grant(left)
    await _read(cold, request)
    assert request.spanish_pair == spanish.Pair(replay.N, replay.PLAIN, replay.PLAIN)
    assert cold.comparisons == [False]
    assert [lead for lead, *_ in cold.views] == [0, 2560]
    assert all(not stop and not writable and not pcm.any() for _, pcm, stop, writable in cold.views)
    assert tuple(getattr(cold.reader._net, name).name for name in ORDER) == ORDER


async def _retry(cold):
    loaded = tuple(cold.ort.loaded)
    gc.collect()
    assert cold.reader._net is None and all(ref() is None for ref in cold.sessions)
    cold.interrupt = cold.ort.change = None
    returned = cold.clock.now
    cold.clock.now = returned + 59.999
    await _ordinary_only(cold)
    assert tuple(cold.ort.loaded) == loaded
    cold.clock.now = returned + 60
    await _paired(cold, 18)
    reopened = cold.ort.loaded[len(loaded) :]
    assert sorted(reopened) == sorted(ORDER) and tuple(reopened[: len(loaded)]) == loaded


def _delay(cold, stage, seconds):
    def expire(name):
        if name == stage:
            cold.clock.now += seconds

    cold.interrupt = expire


@pytest.mark.parametrize("stage,seconds", [(s, 1.001) for s in ORDER] + [("encoder", 1.0)])
async def test_deadline_in_constructor_never_uses_late_result(cold, stage, seconds):
    _delay(cold, stage, seconds)
    late = await _ordinary_only(cold)
    assert late.elapsed_ms in (1000, 1001)
    assert cold.reader.ready is (stage == "encoder")
    assert tuple(cold.ort.loaded) == ORDER[: ORDER.index(stage) + 1]
    if stage == "encoder":
        net = cold.reader._net
        await _denied(cold)
        await _paired(cold, 3)
        assert cold.reader._net is net and tuple(cold.ort.loaded) == ORDER
    else:
        await _retry(cold)
    assert late.spanish_pair is None


@pytest.mark.parametrize("stage,seconds", [(s, 0) for s in ORDER] + [("encoder", 1.001)])
async def test_bad_output_signature_never_warms_even_on_last_return(cold, stage, seconds):
    cold.ort.change = stage, 1, "shape"
    _delay(cold, stage, seconds)
    failed = await _ordinary_only(cold)
    assert failed.elapsed_ms in ((1000, 1001) if seconds else (0,))
    assert cold.ort.loaded[-1] == stage
    await _retry(cold)


@pytest.mark.parametrize("stage", ORDER)
async def test_revocation_in_constructor_stops_loading_and_clears_results(cold, stage):
    request = replay.grant()
    cold.interrupt = lambda name: request.revoked.set() if name == stage else None
    await _read(cold, request)
    assert request.status == "cancelled"
    assert request.result is request.rates is request.literal is request.spanish_pair is None
    assert cold.ort.loaded[-1] == stage
    assert not cold.comparisons and not cold.views
    if len(cold.ort.loaded) < 3:
        assert not cold.reader.ready


async def _denied(cold):
    events, loaded = list(cold.events.order), list(cold.ort.loaded)
    request = replay.grant()
    request.revoked.set()
    with pytest.raises(replay.SlotUnavailableError):
        await replay.native.transcribe(cold.worker, replay.signal(), request)
    assert request.status == "cancelled" and not cold.comparisons and not cold.views
    assert cold.events.order == events and cold.ort.loaded == loaded


async def test_already_revoked_cannot_start_the_lane_or_build_a_session(cold):
    await _denied(cold)
    assert cold.worker._executor is None
