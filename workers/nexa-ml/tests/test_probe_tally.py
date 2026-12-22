"""Closed summaries of synthetic REVIEW requests. No per-utterance metrics."""

import logging
import threading

import pytest

from nexa_ml import server
from nexa_ml.pb import ml_pb2
from nexa_ml.review import ProbeStage, ReplayRequest


def build():
    grant = threading.Event()
    replay = ReplayRequest(lambda: 1.0, revoked=grant, include_literal=True, include_rates=True)
    replay.literal_stage = replay.spanish_stage = ProbeStage.FINISHED
    wake = ml_pb2.WakeReplay()
    wake.rates.SetInParent()
    wake.literal_probe.SetInParent()
    return replay, wake, grant


def test_only_two_closed_non_overlapping_counters(caplog):
    caplog.set_level(logging.INFO, logger=server.__name__)
    tally = server._ProbeTally()
    args = build()
    for _ in range(29):
        tally.record(*args, spanish=True)
    for status in (ProbeStage.SKIPPED, ProbeStage.LATE, ProbeStage.UNAVAILABLE):
        args[0].literal_stage = status
        args[1].ClearField("literal_probe")
        tally.record(*args, spanish=False)
    assert caplog.messages == [
        "ml_review_probes reader=literal n=32 skipped=1 late=1 unavailable=1 rejected=0 measured=29"
    ]
    assert args[0] not in [getattr(tally, k) for k in vars(tally)]
    assert "_stage" not in repr(args[0])
    args[0].literal_stage = ProbeStage.NONE
    args[1].spanish_pair.SetInParent()
    for _ in range(3):
        tally.record(*args, spanish=True)
    assert len(caplog.messages) == 2
    assert caplog.messages[-1] == (
        "ml_review_probes reader=spanish n=32 skipped=0 late=0 unavailable=0 rejected=29 measured=3"
    )
    assert not tally._literal and not tally._spanish


@pytest.mark.parametrize("case", ["nan", "zero", "none", "switch", "revoked", "no_rates", "unknown", "plain"])
def test_ineligible_is_not_an_observation(case, caplog):
    caplog.set_level(logging.INFO, logger=server.__name__)
    tally = server._ProbeTally()
    replay, wake, grant = build()
    if case in ("nan", "zero", "none"):
        replay.remaining = lambda: {"nan": float("nan"), "zero": 0.0, "none": None}[case]
    elif case == "switch":

        def replace():
            replay.revoked = threading.Event()
            return 1.0

        replay.remaining = replace
    elif case == "revoked":
        grant.set()
    elif case == "no_rates":
        wake.ClearField("rates")
    elif case == "plain":
        replay.literal_stage = replay.spanish_stage = "finished"
    else:
        replay.literal_stage = replay.spanish_stage = object()
    for _ in range(33):
        tally.record(replay, wake, grant, spanish=True)
    assert not tally._literal and not tally._spanish
    assert caplog.records == []


def test_failed_flush_does_not_mix_future_windows(monkeypatch):
    tally = server._ProbeTally()
    args = build()
    for _ in range(31):
        tally.record(*args, spanish=True)

    def fail(*_):
        raise OSError

    monkeypatch.setattr(server.logger, "info", fail)
    tally.record(*args, spanish=False)
    assert not tally._literal and tally._spanish == {"rejected": 31}
    tally.record(*args, spanish=False)
    assert tally._literal == {"measured": 1}


def test_failed_literal_log_cannot_skip_second_reader(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger=server.__name__)
    tally = server._ProbeTally()
    args = build()
    for _ in range(31):
        tally.record(*args, spanish=True)
    log = server.logger.info

    def fail_literal(message, reader, *rest):
        if reader == "literal":
            raise OSError
        log(message, reader, *rest)

    monkeypatch.setattr(server.logger, "info", fail_literal)
    tally.record(*args, spanish=True)
    assert caplog.messages == [
        "ml_review_probes reader=spanish n=32 skipped=0 late=0 unavailable=0 rejected=32 measured=0"
    ]
    assert not tally._literal and not tally._spanish
