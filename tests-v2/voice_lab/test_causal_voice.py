"""FT56-V. Only synthetic S16 and a stub for ONNX Runtime."""

from pathlib import Path

import numpy as np
import pytest

import causal_voice as cv

F = cv.FRAME


class Session:
    """Index the score by recurrent state, independently of previous calls."""

    def __init__(self):
        self.values = (0.125, 0.625, 0.25, 0.875, 0.375, 0.5, 0.25)
        self.calls = []
        self.buffers = []

    def run(self, names, inputs):
        assert names == ["output", "stateN"]
        audio, state, sr = (inputs[key] for key in ("input", "state", "sr"))
        self.calls.append((audio.tobytes(), state.tobytes(), sr.tobytes()))
        assert audio.shape == (1, 576) and audio.dtype == np.float32
        assert state.shape == (2, 1, 128) and state.dtype == np.float32
        assert sr.dtype == np.int64 and sr.item() == 16000
        self.scalar = sr.ndim == 0
        index = int(state.item(0))
        score = np.array([[self.values[index % len(self.values)]]], np.float32)
        after = state + np.float32(1)
        self.buffers.extend((audio, state, sr, score, after))
        return score, after


def _reader(monkeypatch, scalar=True):
    models = Path("/synthetic/assets/models")
    session = Session()

    def open_stub(root, stop):
        assert root == models and stop() is False
        return session, scalar

    monkeypatch.setattr(cv._worker(), "_open", open_stub)
    return cv.Reader(models), session


def _wave(samples):
    pcm = np.arange(samples).astype("<i2").astype("<f4") / np.float32(32768)
    pcm.setflags(write=False)
    return pcm


@pytest.mark.parametrize("scalar", (True, False))
def test_exact_worker_calls_half_block_carry_and_wave_reset(monkeypatch, scalar):
    reader, session = _reader(monkeypatch, scalar)
    wave = _wave(3 * F + F - 1)
    before = wave.tobytes()
    expected = (0.625, 0.875, 0.5)
    assert reader.peaks(wave) == expected
    assert session.scalar is scalar
    assert len(session.calls) == 7  # 2, 3, 2. Neither tail is padded.
    for i, (audio, state, _) in enumerate(session.calls):
        pos = i * 512
        prefix = wave[pos - 64 : pos].tobytes() if pos else bytes(64 * 4)
        assert audio == prefix + wave[pos : pos + 512].tobytes()
        assert state == np.full((2, 1, 128), i, np.float32).tobytes()
    reference = Session()
    activity = cv._worker()._measure(reference, scalar, wave, lambda: False)
    assert (activity.frames, activity.voiced) == (3, 3)
    assert reference.calls == session.calls
    assert reader.peaks(wave[: 3 * F]) == expected
    assert session.calls == reference.calls * 2
    assert not any(buf.any() for buf in session.buffers)
    assert wave.tobytes() == before


def test_whole_wave_no_restart_at_trial_limit_or_segment_cap(monkeypatch):
    reader, session = _reader(monkeypatch)
    wave = _wave(187 * F)
    scores = reader.peaks(wave)
    assert len(scores) == 187 and len(session.calls) == 467
    assert session.calls[-1][1] == np.full((2, 1, 128), 466, np.float32).tobytes()
    assert cv.intervals(scores) == (
        (0, 80 * F, False),
        (80 * F, 160 * F, False),
        (160 * F, 187 * F, False),
    )


def test_short_wave_and_invalid_model_output_never_pollute_next_wave(monkeypatch):
    reader, session = _reader(monkeypatch)
    assert reader.peaks(_wave(F - 1)) == ()
    assert not session.calls
    session.values = (0.25, np.nan)
    with pytest.raises(ValueError):
        reader.peaks(_wave(F))
    assert not any(buf.any() for buf in session.buffers)
    session.values = (0.25, 0.5)
    assert reader.peaks(_wave(F)) == (0.5,)
    assert session.calls[:2] == session.calls[2:]


def test_reject_noncanonical_even_in_unscored_tail(monkeypatch):
    reader, session = _reader(monkeypatch)
    pcm = _wave(2 * F + 1)
    for bad in (None, [], pcm[:0], pcm[::2], pcm[None], pcm.astype("f8")):
        with pytest.raises(ValueError, match="ft56v_pcm"):
            reader.peaks(bad)
    for sample in (np.nan, np.inf, -1.001, 1.0, -0.0, 0.5 / 32768):
        bad = pcm.copy()
        bad[-1] = sample
        with pytest.raises(ValueError, match="ft56v_pcm"):
            reader.peaks(bad)
    assert not session.calls


def test_no_activity_isolated_noise_and_early_confirmation():
    assert cv.intervals([]) == ()
    assert cv.intervals(np.full(187, 0.49999, np.float32)) == ()
    assert cv.intervals([0.5, 0, 0] * 50 + [1]) == ()
    assert cv.intervals((np.float32(0.5), 1)) == ((0, 2 * F, False),)
    # A stale hit doesn't vote. The new pair spans three frames (6, 7, 8).
    scores = [0, 0, 1, 0, 0, 0, 0.5, 0, 0.5] + [0] * 6
    assert cv.intervals(iter(scores)) == ((3 * F, 11 * F, True),)


def test_pause_confirmation_and_next_prefix_use_disjoint_samples():
    head = [0] * 4 + [1, 1] + [0] * 5
    assert cv.intervals(head) == ((F, 11 * F, False),)
    assert cv.intervals(head + [1] + [0] * 6) == ((F, 14 * F, True),)
    closed = head + [0]
    first = (F, 8 * F, True)
    assert cv.intervals(closed) == (first,)
    assert cv.intervals(closed + [1, 1]) == (first, (9 * F, 14 * F, False))


def test_sixth_quiet_wins_at_cap_but_later_quiet_cannot_change_the_past():
    assert cv.intervals([1] * 74 + [0] * 6) == ((0, 76 * F, True),)
    assert cv.intervals([1] * 75 + [0] * 6) == ((0, 80 * F, False),)
    # The cap includes prefix. A following isolated positive cannot vote
    # with the previous clip, even when its final frame was positive.
    head = [0] * 7 + [1] * 77
    first = (4 * F, 84 * F, False)
    assert cv.intervals(head + [1]) == (first,)
    assert cv.intervals(head + [1, 0, 1] + [0] * 6) == (first, (84 * F, 89 * F, True))


def test_bad_scores_after_closed_clip_invalidate_the_entire_sequence():
    for bad in (None, True, np.bool_(False), np.nan, -0.01, 1.001, "0", [0]):
        with pytest.raises(ValueError, match="ft56v_score"):
            cv.intervals([1, 1] + [0] * 6 + [bad])
    for bad in (
        None,
        "",
        b"\0\1",
        {0: 1},
        np.ones((3, 1)),
        np.ones(()),
        np.zeros((0, 1)),
    ):
        with pytest.raises(ValueError, match="ft56v_score"):
            cv.intervals(bad)


def test_policy_strict_including_on_empty_scores():
    for key, invalid in {
        "lead": (-1, 13, False, 3.0, np.int64(4)),
        "quiet_frames": (3, 21, 6.0, True, None),
        "keep": (-1, 7, True, 2.0, "1"),
    }.items():
        for value in invalid:
            with pytest.raises(ValueError, match="ft56v_policy"):
                cv.intervals([], **{key: value})
    with pytest.raises(TypeError):
        cv.intervals([], 0, 4, 0)


def test_prefix_and_retained_quiet_cannot_overlap():
    bits = [0] * 15 + [1, 1] + [0] * 4 + [1, 1] + [0] * 4
    assert cv.intervals(bits, lead=0, quiet_frames=4, keep=0) == (
        (15 * F, 17 * F, True),
        (21 * F, 23 * F, True),
    )
    assert cv.intervals(bits, lead=12, quiet_frames=4, keep=4) == (
        (3 * F, 21 * F, True),
        (21 * F, 27 * F, True),
    )
    assert cv.intervals(bits, lead=12, quiet_frames=20, keep=0) == (
        (3 * F, 27 * F, False),
    )


def _scan(bits, lead, quiet, keep):
    """Independent reference using string searches for witnesses and gaps."""
    floor = cursor = 0
    spans = []
    while cursor < len(bits):
        openings = [bits.find(pattern, cursor) for pattern in ("11", "101")]
        hits = [p for p in openings if p >= 0]
        if not hits:
            break
        hit = min(hits)
        start = max(floor, hit - lead)
        limit = min(len(bits), start + 80)
        gap = bits.find("0" * quiet, hit, limit)
        if gap < 0:
            floor = cursor = limit
        else:
            floor, cursor = gap + keep, gap + quiet
        spans.append((start * F, floor * F, gap >= 0))
    return tuple(spans)


def test_generated_policies_match_independent_search():
    rng = np.random.default_rng(56)
    for _ in range(300):
        lead = int(rng.integers(13))
        quiet = int(rng.integers(4, 21))
        keep = int(rng.integers(quiet + 1))
        bits = "".join(
            str(i % 2) * int(n) for i, n in enumerate(rng.integers(1, 26, size=16))
        )
        scores = [0.5 if b == "1" else 0.4999 for b in bits]
        assert cv.intervals(scores, lead=lead, quiet_frames=quiet, keep=keep) == _scan(
            bits, lead, quiet, keep
        )
        assert cv.intervals(scores) == _scan(bits, 3, 6, 2)
