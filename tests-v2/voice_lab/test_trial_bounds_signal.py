"""AC6. Synthetic endpoints and failures. Never open an engine or audio file."""

from itertools import product

import numpy as np
import pytest

import trial_bounds_signal as run
import trial_bounds_score as score
from experiment import Invalid


class Session:
    def __init__(self, expected, peaks, scalar=True):
        self.audio = expected
        self.peaks = peaks
        self.scalar = scalar
        self.position = 0

    def run(self, names, feed):
        assert names == ["output", "stateN"]
        assert set(feed) == {"input", "sr", "state"}
        assert feed["sr"].tolist() == (16000 if self.scalar else [16000])
        state = feed["state"]
        assert state.shape == (2, 1, 128)
        assert np.all(state == self.position)
        at = self.position * 512
        left = self.audio[max(at - 64, 0) : at]
        chunk = self.audio[at : at + 512]
        expected = np.concatenate((left if at else np.zeros(64), chunk))
        np.testing.assert_array_equal(feed["input"], expected[None, :])
        p = self.peaks[self.position]
        self.position += 1
        return np.array([[p]], dtype=np.float32), state + 1


@pytest.mark.parametrize("scalar", [True, False])
@pytest.mark.parametrize("frames,tail", [(1, 0), (2, 100), (3, 1279), (87, 640)])
def test_last_complete_window_and_stateful_context(frames, tail, scalar):
    n = frames * 1280 + tail
    samples = np.arange(n, dtype=np.int32) % 24000 + 3500
    samples = samples.astype(np.float32) / 32768
    steps = frames * 1280 // 512
    session = Session(samples, [0.1] * (steps - 1) + [0.5], scalar)
    assert run.reference(session, samples, scalar) == (
        frames,
        1,
        1,
        1,
        frames,
        frames,
        frames,
        frames,
    )
    assert session.position == steps


@pytest.mark.parametrize("step,block", tuple(enumerate((1, 1, 2, 2, 2, 3, 3, 4, 4, 4))))
def test_window_with_two_halves_belongs_to_the_later_frame(step, block):
    x = np.zeros(1280 * 4, np.float32)
    peaks = [0.0] * 10
    peaks[step] = 0.5
    assert run.reference(Session(x, peaks), x, True) == (4, 1, 0, 0, block, block, 0, 0)


@pytest.mark.parametrize("bad", [-0.1, 1.01, float("nan"), float("inf")])
def test_invalid_reference_probability(bad):
    x = np.zeros(1280, np.float32)
    with pytest.raises(Invalid, match="^ac6_model$"):
        run.reference(Session(x, [bad] * 2), x, True)


def test_rounding_integer_rms_and_noncontiguous_strong_frames():
    x = np.repeat(
        np.array([196, 197, -32768, 0, 32767, 0, -197], np.float32) / 32768, 1280
    )
    session = Session(x, [0.5] * 17)
    assert run.reference(session, x, True) == (7, 7, 4, 2, 1, 7, 2, 7)
    session.position = 0
    session.peaks = [np.nextafter(np.float32(0.5), np.float32(0))] * 17
    assert run.reference(session, x, True) == (7, 0, 0, 0, 0, 0, 0, 0)


@pytest.mark.parametrize("n", range(1, 5))
def test_historical_counts_do_not_suffice_for_a_valid_endpoint_pair(n):
    expected = {run.summaries(seq) for seq in product(range(3), repeat=n)}
    accepted = set()
    for base in {t[:4] for t in expected}:
        for endpoints in product(range(n + 1), repeat=4):
            try:
                accepted.add(score.validate([*base, *endpoints], base))
            except Invalid:
                pass
    assert accepted == expected


def fixture():
    indices = [1, 12]
    digests = {
        i: {
            level: {p: f"{i}-{level}-{p}" for p in run.rec.PROFILES}
            for level in run.rec.LEVELS
        }
        for i in indices
    }
    counts = {
        i: {
            level: {p: (5, 3, 1, 1) for p in run.rec.PROFILES}
            for level in run.rec.LEVELS
        }
        for i in indices
    }
    fields = [5, 3, 1, 1, 1, 5, 2, 2]
    records = {
        arm: [
            [i, level, p, digests[i][level][p], list(fields), list(fields), 10, 20]
            for i, level, p in run.rec.schedule(indices, arm)
        ]
        for arm in run.rec.PASSES
    }
    return indices, digests, counts, records


def test_strict_grid_preserves_timing_and_identity():
    m, t = score.analyze(*fixture())
    assert len(m) == 12 and m[12, "quiet", "peak"] == (5, 3, 1, 1, 1, 5, 2, 2)
    assert t["forward"]["worker_ns"]["total"] == 120
    assert t["reverse"]["oracle_ns"]["total"] == 240


@pytest.mark.parametrize(
    "k,value",
    [
        (0, True),
        (0, 1.0),
        (1, "quiet"),
        (2, "peak"),
        (3, "x"),
        (6, 0),
        (7, True),
        (7, -1),
    ],
)
def test_malformed_case_or_latency(k, value):
    args = fixture()
    args[-1]["forward"][0][k] = value
    with pytest.raises(Invalid):
        score.analyze(*args)


@pytest.mark.parametrize("which", ["forward", "reverse"])
@pytest.mark.parametrize("arm", [4, 5])
@pytest.mark.parametrize("k", range(8))
def test_counter_or_endpoint_substitution(which, arm, k):
    args = fixture()
    args[-1][which][0][arm][k] += 1
    with pytest.raises(Invalid):
        score.analyze(*args)


def test_reordered_replay_cannot_share_a_wrong_answer():
    args = fixture()
    args[-1]["reverse"][-1][4:6] = [[5, 3, 1, 1, 1, 5, 3, 3]] * 2
    with pytest.raises(Invalid, match="^ac6_reordering$"):
        score.analyze(*args)


def test_absence_is_not_a_shift_and_equal_start_does_not_require_equal_end():
    a, b, c, d, e = [
        run.summaries(seq)
        for seq in (
            (0, 0, 0, 0),
            (0, 0, 1, 2),
            (1, 1, 2, 2),
            (0, 1, 2, 0),
            (0, 0, 1, 0),
        )
    ]
    rows = [
        score.Event(i, x, y, m, n)
        for i, (x, y, m, n) in enumerate(
            (
                (a, b, 1, 4),
                (b, c, 4, 1),
                (c, b, 1, 2),
                (b, d, 2, 2),
                (d, b, 1, 1),
                (c, a, 1, 0),
                (b, e, 3, 2),
                (a, a, 1, 1),
            )
        )
    ]
    v = score.effects(rows, "voice")
    assert v["shifts"] == dict(
        clips=8,
        absent_both=1,
        gained=1,
        lost=1,
        both=5,
        first=dict(earlier2=1, earlier1=1, same=1, later1=1, later2=1),
        last=dict(earlier2=0, earlier1=2, same=2, later1=1, later2=0),
    )
    assert v["word_errors_by_start"]["earlier2"] == dict(
        fewer=1, equal=0, more=0, delta=-3
    )
    assert v["word_errors_by_start"]["later2"] == dict(
        fewer=0, equal=0, more=1, delta=1
    )
    assert score.effects(rows, "strong")["shifts"]["lost"] == 2
    assert score.positions([a, b, c, d, e], "voice") == dict(
        clips=5,
        absent=1,
        at_start=1,
        at_end=2,
        first=[(1, 1), (2, 1), (3, 2)],
        last=[(3, 2), (4, 2)],
    )


def test_empty_stratum_keeps_explicit_zeros():
    assert score.effects([], "strong")["shifts"]["clips"] == 0
    assert score.positions([], "voice")["absent"] == 0


@pytest.mark.parametrize("x", [0.1, 1.0, -2.0, np.inf, np.nan])
def test_oracle_rejects_non_pcm_input_before_squaring(x):
    samples = np.full(1280, x, np.float32)
    with pytest.raises(Invalid):
        run.reference(None, samples, True)


def test_empty_transcript_changes_activity_without_a_lexical_pair():
    x = run.summaries([0, 0, 2])
    y = run.summaries([2, 0, 0])
    bounds = {(0, "quiet", "neutral"): x, (0, "quiet", "peak"): y}
    readings = {0: {"quiet": {"neutral": "...", "peak": "dos"}}}
    obs = score.observation(
        {"whole": 3, "text": "dos"}, {"index": 0}, readings, bounds, "quiet", "peak"
    )
    assert not obs.both_read
    effect = score.effects([obs], "strong")
    assert effect["shifts"]["first"]["earlier2"] == 1
    assert effect["missing_text_by_start"]["earlier2"] == 1
    assert sum(effect["word_errors_by_start"]["earlier2"].values()) == 0


def test_duplicate_indices_and_wrong_profile_order_are_not_reconciled(monkeypatch):
    indices, digests, counts, records = fixture()
    for rows in records.values():
        rows[:] = [row for row in rows if row[0] == 1] * 2
    with pytest.raises(Invalid, match="^ac6_duplicate$"):
        score.analyze([1, 1], digests, counts, records)
    monkeypatch.setattr(score.rec, "PROFILES", ("peak", "neutral", "hp100"))
    with pytest.raises(Invalid, match="^ac6_profiles$"):
        score.analyze(indices, digests, counts, records)
