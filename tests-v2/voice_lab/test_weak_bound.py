"""NV700. Independent native scores, frame clock and window identity."""

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import sha
from test_wake_address_front import Vad
import weak_bound as measure

F = 1280


def _feed(entries, frames=32):
    return [float(np.float32(entries.get(i, 0))) for i in range(1, frames + 1)]


def _probe(real, cache, vad=0):
    raw = np.arange(F * len(real), dtype="<i2").tobytes()

    def stream(pcm):
        assert not pcm.flags.writeable
        return list(range(1, len(real) + 1))

    rows = [measure.native.Frame(0.0, 1.0, 1.0, value) for value in cache]
    return raw, measure._one(raw, rows, stream, lambda w: real[w[-1] - 1], Vad(vad))


@pytest.mark.parametrize("native", [None, 12, 16, 18])
def test_reference_clocks_exclude_earlier_native_crossings(native):
    raw, row = _probe(_feed({16: 0.55, 18: 0.9}), _feed({native: 1}))
    assert row["pcm"] == sha(raw)
    assert row["first"] == dict(p12=18, segmental=16, union=16)
    assert row["native_first"] == native
    assert row["window"] == sha(bytes(3 * F * 2) + raw[: 16 * F * 2])
    assert row["changed_scores"] == (2 if native in (None, 16, 18) else 3)


@pytest.mark.parametrize("tick", [12, 15, 16, 17, 32, None])
def test_causal_reference_on_both_sides_of_the_closing_frame(tick):
    scores = _feed({16: 0.72, tick: 0.9})
    raw, row = _probe(scores, scores)
    expected = tick is None or tick > 16
    assert row["first"] == dict(
        p12=tick, segmental=16 if expected else None, union=16 if expected else tick
    )
    assert row["native_first"] == tick
    assert (row["window"] is not None) is expected
    assert row["changed_scores"] == 0


def test_score_change_outside_proposal_affects_trace_but_not_window():
    a = _feed({16: 0.6})
    b = _feed({16: 0.6, 17: 0.7})
    raw, x = _probe(a, a)
    _, y = _probe(b, a)
    assert x["window"] == y["window"] and x["first"] == y["first"]
    assert x["scores"] != y["scores"]
    assert x["changed_scores"] == 0 and y["changed_scores"] == 1


@pytest.mark.parametrize("bad", [True, 0.9, np.float32(0.60), -1.0, 1.01, float("nan")])
def test_bad_head_is_not_a_miss(bad):
    a = _feed({})
    a[-1] = bad
    with pytest.raises(Invalid, match="^nv700_score$"):
        _probe(a, _feed({}))


def test_changing_one_sample_of_an_eligible_window_fails(monkeypatch):
    a = _feed({16: 0.6})

    def wrong(*args):
        return 16, bytes(19 * F * 2)

    monkeypatch.setattr(measure.weak, "candidate", wrong)
    with pytest.raises(Invalid, match="^wk266a_observer$"):
        _probe(a, a)
