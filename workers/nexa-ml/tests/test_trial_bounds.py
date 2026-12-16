"""AC6. Exact feasibility of two positive endpoints on private synthetic data."""

from dataclasses import astuple, replace
from itertools import combinations_with_replacement, groupby, product
from types import SimpleNamespace

import pytest

from nexa_ml.pb import ml_pb2
from nexa_ml.review import ReplayRequest
from nexa_ml.server import _valid_activity, _write_replay
from nexa_ml.trial_voice import Activity, Bounds
from nexa_ml.wake_replay import Peaks


def reference(seq):
    voiced = [i for i, value in enumerate(seq, 1) if value]
    strong = [i for i, value in enumerate(seq, 1) if value == 2]
    runs = [len(list(a)) for label, a in groupby(seq) if label == 2]

    def span(where):
        return (where[0], where[-1]) if where else (0, 0)

    return Activity(
        len(seq), len(voiced), len(strong), max(runs, default=0), Bounds(*span(voiced), *span(strong))
    )


@pytest.mark.parametrize("n", range(1, 9))
def test_all_and_only_jointly_possible_sequences(n):
    # Exhaust the complete space of endpoint pairs, counts and run lengths,
    # including summaries that cannot be realized by any ordered sequence.
    expected = {reference(seq) for seq in product(range(3), repeat=n)}
    pairs = [(0, 0), *combinations_with_replacement(range(1, n + 1), 2)]
    spans = [Bounds(*v, *s) for v, s in product(pairs, repeat=2)]
    found = set()
    for v in range(n + 1):
        for s in range(v + 1):
            for run in range(s + 1):
                for bounds in spans:
                    a = Activity(n, v, s, run, bounds)
                    if a.valid_bounds():
                        found.add(a)
    assert found == expected


@pytest.mark.parametrize(
    "counts",
    [
        (5, -1, 0, 0),
        (5, 4, 2, 99),
        (True, True, True, True),
        (None, 1, 0, 0),
        (0, 0, 0, 0),
        (88, 1, 1, 1),
        (5, 1, 1, 0),
        (5, 4, 4, 1),
        (5, 1, 2, 2),
    ],
)
def test_invalid_summary_cannot_validate_even_if_caller_skips_the_wire(counts):
    activity = Activity(*counts, Bounds(1, 1, 1, 1))
    assert not activity.valid_counts()
    assert not activity.valid_bounds()
    assert not _valid_activity(activity, 1280)


def write(voice, include=True):
    r = ml_pb2.TranscribeResponse(text="test", latency_ms=15)
    request = ReplayRequest(lambda: 0.5, result=Peaks(0.42, 0.25, 1, 2), voice=voice, include_voice=include)
    _write_replay(r, request, 1280 * voice.frames + 256, include_rates=False, include_voice=include)
    # Go through proto3 serialization so zero and absence stay distinct.
    packet = ml_pb2.TranscribeResponse.FromString(r.SerializeToString())
    assert packet.text == "test" and packet.latency_ms == 15
    assert packet.HasField("wake_replay") and not packet.wake_replay.HasField("rates")
    return packet.wake_replay


@pytest.mark.parametrize(
    "seq",
    [
        [0],
        [1],
        [2],
        [0] * 87,
        [2] * 87,
        [1, 2] + [0] * 83 + [2, 1],
        [0] * 86 + [2],
        [2, 1] * 43 + [2],
    ],
)
def test_trial_wire_presence_zeros_and_extreme_lengths(seq):
    a = reference(seq)
    assert not write(a, include=False).HasField("trial_voice")
    v = write(a).trial_voice
    assert v.HasField("bounds")
    keys = ("first", "last", "first_strong", "last_strong")
    assert all(v.bounds.HasField(k) for k in keys)
    assert tuple(getattr(v.bounds, k) for k in keys) == astuple(a.bounds)


@pytest.mark.parametrize("key", ["first", "last", "first_strong", "last_strong"])
@pytest.mark.parametrize("value", [None, True, False, 1.0, "1", -1, 88, 2**64])
def test_incorrect_type_including_boolean_or_bad_endpoint_preserves_summary(key, value):
    a = reference([2])
    bad = replace(a, bounds=replace(a.bounds, **{key: value}))
    v = write(bad).trial_voice
    assert v == ml_pb2.TrialVoice(recipe="silero80-v1", frames=1, voiced=1, strong=1, longest=1)


@pytest.mark.parametrize("bounds", [None, "private-marker", 0, SimpleNamespace(), Bounds(1, 0, 0, 0)])
def test_missing_or_malformed_extension_retains_old_packet(bounds):
    v = write(Activity(1, 0, 0, 0, bounds)).trial_voice
    assert not v.HasField("bounds")
    assert v == ml_pb2.TrialVoice(recipe="silero80-v1", frames=1, voiced=0, strong=0, longest=0)
