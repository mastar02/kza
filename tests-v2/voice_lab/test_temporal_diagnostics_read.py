"""Synthetic HX895 stages paired with a fake lab subscriber."""

from copy import deepcopy

import pytest

from experiment import Invalid
from hybrid_run import encode
import temporal_diagnostics_read as r
import test_temporal_diagnostics_probe as fixtures
import test_temporal_endpoint_compare as examples


def clip():
    return dict(
        start=24 * 1280,
        end=64 * 1280,
        score=r.events.PROBE_MIN,
        kind=5,
        solo=True,
        leading_speech_cut=False,
        command_tail="quiet",
        shadow="Nexa, apagá la luz.",
        shadow_ms=55,
    )


def event():
    return dict(frames=110, detected=1, selected=1, clips=[clip()])


def row():
    return dict(
        probe=fixtures.ENQUEUED.copy(),
        handoff="published",
        receipt=1,
        literal=[1, 1, 1, 1],
    )


def test_unique_receipt_is_the_only_join():
    e = event()
    r._handoff(row(), e, 44)
    other = clip() | dict(shadow="Nada.")
    e["clips"].insert(0, other)
    e.update(detected=2, selected=2)
    r._handoff(row() | dict(receipt=2), e, 44)
    with pytest.raises(Invalid, match="hx908_clip"):
        r._handoff(row(), e, 44)
    # The other publication is not retroactively credited when there
    # is no subscriber receipt for this permit.
    r._handoff(row() | dict(receipt=None), e, 44)
    e.update(clips=[other])
    r._handoff(row() | dict(literal=[1, 0, 1, 0]), e, 44)


@pytest.mark.parametrize(
    "change",
    [
        dict(kind=1),
        dict(score=0.90),
        dict(start=25 * 1280),
        dict(end=63 * 1280),
        dict(shadow=""),
        dict(shadow="Apagá la luz."),
        dict(solo=False),
        dict(leading_speech_cut=True),
        dict(command_tail="continued"),
    ],
)
def test_subscriber_must_match_the_verified_clip(change):
    with pytest.raises(Invalid, match="hx908_clip"):
        r._handoff(row(), event() | dict(clips=[clip() | change]), 44)


@pytest.mark.parametrize(
    "change",
    [
        dict(receipt=0),
        dict(receipt=2),
        dict(receipt=True),
        dict(receipt=1.0),
        dict(literal=[True, 1, 1, 1]),
        dict(literal=[1, 1, 1, 0]),
        dict(literal=[1, 1, 0, 0]),
        dict(literal=[0, 1, 1, 1]),
        dict(literal=[1, 1, 2, 1]),
        dict(literal=[]),
        dict(handoff="secondary_yield"),
        dict(handoff=None),
        dict(handoff=[]),
        dict(handoff="unknown"),
        dict(probe=fixtures.UNPROVEN),
        dict(probe=fixtures.SUBMITTED),
        dict(probe=fixtures.NO_SPEECH),
        dict(unexpected="x"),
    ],
)
def test_receipt_rejects_inconsistent_handoff(change):
    with pytest.raises(Invalid):
        r._handoff(row() | change, event(), 44)


@pytest.mark.parametrize("cause", [*sorted(r._BEFORE | r._AFTER - {"published"}), None])
def test_unobserved_and_explicit_failure_are_distinct(cause):
    e = event() | dict(clips=[])
    checked = int(cause in r._AFTER)
    report = row() | dict(receipt=None, handoff=cause, literal=[checked, checked, 0, 0])
    r._handoff(report, e, 44)
    swapped = 1 - checked
    with pytest.raises(Invalid):
        r._handoff(report | dict(literal=[swapped, swapped, 0, 0]), e, 44)
    with pytest.raises(Invalid):
        r._handoff(report | dict(receipt=1), event(), 44)


def test_never_opened_or_discarded_at_the_queue():
    e = event() | dict(clips=[])
    report = dict(probe=fixtures.UNPROVEN, receipt=None, handoff=None, literal=[0] * 4)
    r._handoff(report, e | dict(detected=0, selected=0), 44)
    submitted = report | dict(probe=fixtures.SUBMITTED, handoff="queue_rejected")
    r._handoff(submitted, e, 44)
    for x in [
        report | dict(handoff="queue_rejected"),
        submitted | dict(handoff=None),
        submitted | dict(probe=fixtures.ENQUEUED),
    ]:
        with pytest.raises(Invalid):
            r._handoff(x, e, 44)
    with pytest.raises(Invalid):
        r._handoff(submitted, e | dict(selected=0), 44)


def test_diagnostic_test_log_cannot_be_used_as_an_ordinary_replay():
    ordinary = examples.LOG
    log = ordinary.replace(b"temporal_capture", b"temporal_diagnostics").replace(
        b"119 filtered", b"120 filtered"
    )
    progress = b"test inference_cache::late_tick::temporal_diagnostics has been running for over 60 seconds"
    slow = log.replace(b"test inference", progress + b"\ntest inference").replace(
        b"49.51", b"61.51"
    )
    assert (
        r.endpoint._cost(
            slow, examples.TIME.replace(b"49.54", b"61.54"), diagnostic=True
        )["wall_ms"]
        == 61540
    )
    assert r.endpoint._cost(log, examples.TIME, diagnostic=True) == r.endpoint._cost(
        ordinary, examples.TIME
    )
    for raw, d in [
        (ordinary, True),
        (log, False),
        (ordinary.replace(b"119", b"120"), True),
        (log.replace(b"120", b"119"), True),
    ]:
        with pytest.raises(Invalid):
            r.endpoint._cost(raw, examples.TIME, diagnostic=d)


@pytest.mark.parametrize("reverse", [False, True])
def test_wrapper_keeps_the_exact_hx856_receipt_and_traversal(monkeypatch, reverse):
    run = dict(a=event(), b=event())
    ticks = {"a": 44, "b": 44}
    cases, base = {"cases": 1}, {"base": 1}

    def verify(*args):
        assert args == (
            b"events",
            b'{"base":1}',
            b"plan",
            "guard",
            "geometry",
            3,
            reverse,
        )
        return ticks

    def events(*args):
        assert args == (b"events", cases, base, ticks, 3, reverse)
        return run

    monkeypatch.setattr(r.endpoint.receipts, "verify", verify)
    monkeypatch.setattr(r.events, "read", events)

    def call(raw):
        return r.read(b"events", raw, b"plan", "guard", 3, reverse, cases, base)

    items = [[k, row()] for k in run]
    if reverse:
        items.reverse()
    original = dict(schema=r.SCHEMA, base=base, stages=items)
    prior = deepcopy(original)
    raw = encode(original)[:-1]
    read, pulses, records = call(raw)
    assert read == run and pulses == ticks and list(records) == list(run)
    assert original == prior
    for trial in [
        items[::-1],
        items[:1],
        items + items,
        [items[0], items[0]],
        ["abc", "def"],
    ]:
        with pytest.raises(Invalid):
            call(encode(original | dict(stages=trial))[:-1])
    for bad in [
        raw + b"\n",
        b"[]",
        raw.replace(b'"schema":', b'"schema":1,"schema":'),
        raw.replace(b"894", b"895"),
        b"[" * 2000,
        b"\xff",
    ]:
        with pytest.raises(Invalid):
            call(bad)
