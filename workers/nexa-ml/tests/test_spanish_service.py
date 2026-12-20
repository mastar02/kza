"""Use the actual local service, scheduler and projections, with synthetic model doubles."""

import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import test_signal_trial as trial
import test_wake_rates_grpc as rates

from nexa_ml import review_spanish
from nexa_ml.literal_probe import LiteralReading
from nexa_ml.pb import ml_pb2 as pb
from nexa_ml.runtime import MlRuntime

config, ort = rates.config, rates.ort
ROOT = "/var/lib/nexa/.cache/nexa/private-es-rnnt-160-v1"


@pytest.mark.parametrize(
    "changes", [{"offline": False}, {"paths_models_dir": ""}, {"paths_models_dir": None}]
)
async def test_no_implicit_probe_without_local_wake(config, fakes, changes):
    cfg = replace(config, **changes)
    rt = MlRuntime(cfg, fakes.loaders(cfg.ambient_stt_workers))
    assert rt.review._spanish is None
    rt.review.close()
    await rt.review.wait_closed()


def request(*, enabled=True, stale=False):
    pcm = np.full(5120, 0.03125, "<f4")
    pcm[0] = 0.3 if stale else -0.03125
    return rates.request(
        pcm_f32le=pcm.tobytes(),
        include_literal_probe=True,
        spanish_pair_recipe=int(enabled),
    )


@pytest.mark.parametrize("failed", ["none", "literal", "spanish", "second"])
async def test_only_the_same_local_request_can_publish_a_complete_pair(
    harness, ort, monkeypatch, caplog, failed
):
    caplog.set_level("INFO", logger="nexa_ml.server")
    calls = []
    lane = harness.runtime.review
    assert lane._spanish._root == ROOT and not lane._spanish.ready

    def step(label, stop):
        assert not stop()
        calls.append((label, threading.get_ident()))

    def literal(pcm, *, stop):
        step("wn9", stop)
        if failed == "literal":
            raise ValueError("sensitive-fixture")
        return LiteralReading(len(pcm), 1, 3)

    def decode(samples, lead, stop):
        step(lead, stop)
        assert not samples.flags.writeable
        assert samples.size == 5120
        assert samples.tobytes() == request().pcm_f32le
        if failed == "second" and lead:
            raise ValueError("sensitive-fixture")
        return "Nexa, no apagá la luz" if lead else "Nexa, apagá la luz"

    def load(root, stop):
        step("opened", stop)
        assert str(root) == ROOT
        if failed == "spanish":
            raise ValueError("sensitive-fixture")
        return SimpleNamespace(decode=decode)

    monkeypatch.setattr(lane, "_literal", SimpleNamespace(evaluate=literal))
    monkeypatch.setattr(review_spanish, "_open", load)
    send = harness.stub.Transcribe
    plain = await send(request(enabled=False), timeout=18)
    assert not plain.wake_replay.HasField("spanish_pair")
    assert [n for n, _ in calls] == ["wn9"]
    calls.clear()
    for attempt in range(2):
        out = await send(request(), timeout=18)
        assert out.text == plain.text == "review hola mundo"
        replay = out.wake_replay
        assert replay.HasField("rates")
        assert replay.HasField("literal_probe") is (failed != "literal")
        assert replay.HasField("spanish_pair") is (failed in ("none", "literal"))
        if replay.HasField("spanish_pair"):
            assert replay.spanish_pair == pb.SpanishPair(
                recipe=1,
                samples=5120,
                plain=pb.SpanishMarks(address=2, caution=0, target=1, action=2),
                lead160=pb.SpanishMarks(address=2, caution=1, target=1, action=0),
            )
            replay.ClearField("spanish_pair")
        assert replay == plain.wake_replay
        expected = [] if attempt else ["opened"]
        expected.append("wn9")
        if failed != "spanish":
            expected.extend([0, 2560])
        assert [n for n, _ in calls] == expected
        threads = {t for _, t in calls}
        assert len(threads) == 1 and threading.get_ident() not in threads
        calls.clear()
    for message in [request(stale=True), request(enabled=False), trial.tx(5120, include_trial_voice=True)]:
        response = await send(message, timeout=3)
        assert not response.wake_replay.HasField("spanish_pair")
    assert [n for n, _ in calls] == ["wn9", "wn9"]
    assert not any(marker in caplog.text for marker in ("Nexa,", "sensitive-fixture", "review hola", ROOT))
