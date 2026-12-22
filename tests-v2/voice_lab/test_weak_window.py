"""NV686. Synthetic ramps and a deterministic Silero session, without models."""

import numpy as np
import pytest

from experiment import Invalid
from test_wake_address_front import Vad
import weak_window
from weak_window import candidate, completion

FRAME = 1280
LOW, HIGH = map(np.float32, (0.55, 0.90))


def _wave(frames):
    samples = np.arange(frames * FRAME, dtype="<i2")
    samples[::FRAME], samples[1::FRAME] = -32768, 32767
    pcm = samples.astype("<f4") / np.float32(32768)
    return np.frombuffer(pcm.tobytes(), "<f4"), samples.tobytes()


def _scores(frames, *updates):
    scores = [0.0] * frames
    for index, value in updates:
        scores[index] = float(value)
    return tuple(scores)


@pytest.mark.parametrize("block,f", [(0, 0), (2, 1), (5, 2), (7, 3), (40, 16)])
def test_exact_19_frames_with_only_left_padding_and_final_frame_eligible(block, f):
    tick = f + 16
    pcm, raw = _wave(tick)
    # A byte-order error on both sides of front.window could cancel in the
    # returned clip while sending a different signal to Silero.
    observed = []

    class RecordingVad(Vad):
        def run(self, names, feeds):
            observed.append(feeds["input"][0, -512:].copy())
            return super().run(names, feeds)

    session = RecordingVad(block)
    result = candidate(pcm, _scores(tick, (tick - 1, LOW)), session)
    np.testing.assert_array_equal(np.concatenate(observed), pcm[: (block + 1) * 512])
    expected = bytes(max(0, 3 - f) * FRAME * 2) + raw[max(0, f - 3) * FRAME * 2 :]
    assert result == (tick, expected)
    assert type(result[0]) is int and type(result[1]) is bytes
    assert len(result[1]) == 19 * FRAME * 2
    assert session.seen == block + 1
    assert not pcm.flags.writeable


@pytest.mark.parametrize(
    "updates,eligible",
    [
        ([(12, LOW)], False),  # Immediately before f-3.
        ([(13, LOW)], True),
        ([(13, np.nextafter(LOW, np.float32(1)))], True),
        ([(31, np.nextafter(LOW, np.float32(0)))], False),
        ([(22, np.nextafter(HIGH, np.float32(0)))], True),
        ([(11, HIGH), (15, LOW)], False),  # Strong P12 before the window.
        ([(15, LOW), (31, HIGH)], False),
        ([(31, np.nextafter(HIGH, np.float32(1)))], False),
        ([(32, LOW)], False),
        ([(32, HIGH)], False),
    ],
)
def test_weak_band_and_strong_veto_at_their_float32_edges(updates, eligible):
    pcm, raw = _wave(33)
    result = candidate(pcm, _scores(33, *updates), Vad(40))  # f=16
    expected = (32, raw[13 * FRAME * 2 : 32 * FRAME * 2])
    assert result == (expected if eligible else None)


@pytest.mark.parametrize("value", [0.55, 0.89999995, 0.9])
def test_inexact_scores_are_invalid_before_silero_even_at_the_gates(value):
    # Rounding can turn a miss into a proposal or a proposal into a P12 veto.
    assert float(np.float32(value)) != value
    session = Vad(40)
    with pytest.raises(Invalid, match="^nv686_scores$"):
        candidate(_wave(33)[0], _scores(33, (13, value)), session)
    assert not session.seen


def test_first_complete_prefix_is_invariant_to_later_audio_and_p12():
    pcm, raw = _wave(34)
    short = candidate(pcm[: 32 * FRAME], _scores(32, (22, LOW)), Vad(40))
    other = np.frombuffer(pcm[: 32 * FRAME].tobytes() + bytes(2 * FRAME * 4), "<f4")
    later = candidate(other, _scores(34, (22, LOW), (32, 1.0)), Vad(40))
    assert short == later == (32, raw[13 * FRAME * 2 : 32 * FRAME * 2])


def test_no_window_or_missing_last_frame_never_calls_for_padding():
    pcm, _ = _wave(31)
    assert candidate(pcm, _scores(31, (12, LOW)), Vad(100)) is None
    assert candidate(pcm, _scores(31, (30, LOW)), Vad(40)) is None
    assert candidate(pcm[:FRAME], (0.0,), Vad(0)) is None


def test_first_score_after_warmup_is_already_eligible():
    pcm, raw = _wave(19)
    assert candidate(pcm, _scores(19, (11, LOW)), Vad(7)) == (19, raw)


@pytest.mark.parametrize(
    "bad",
    [
        lambda x: x.copy(),
        lambda x: x.astype(">f4"),
        lambda x: x.astype("f8"),
        lambda x: x.reshape(2, -1),
        lambda x: x[::2],
        lambda x: x[:-1],
        lambda x: x[:0],
        lambda x: x.view(np.dtype("<f4", metadata={"test": 1})),
        lambda x: np.frombuffer(bytes(1025 * FRAME * 4), "<f4"),
        lambda x: None,
    ],
)
def test_rejects_invalid_pcm_layout_before_vad(bad):
    pcm = bad(_wave(20)[0])
    if pcm is not None and pcm.dtype != np.dtype("<f4"):
        pcm.flags.writeable = False
    n = pcm.size // FRAME if pcm is not None else 0
    session = Vad(0)
    with pytest.raises(Invalid, match="^nv686_pcm$"):
        candidate(pcm, (0.0,) * n, session)
    assert not session.seen


@pytest.mark.parametrize(
    "value",
    [-0.0, 0.5 / 32768, 1, -1.1, np.nan, np.inf, np.finfo(np.float32).max],
)
def test_invalid_tail_is_not_ignored_after_an_early_match(value):
    pcm = _wave(20)[0].copy()
    pcm[-1] = value
    pcm.flags.writeable = False
    with pytest.raises(Invalid, match="^nv686_pcm$"):
        candidate(pcm, _scores(20, (11, LOW)), Vad(0))


@pytest.mark.parametrize(
    "scores",
    [
        [0.0] * 18,
        (0.0,) * 17,
        (0.0,) * 19,
        _scores(18, (10, 0.125)),
        *(
            (0.0,) * 17 + (x,)
            for x in (0, True, np.float32(0), -0.1, 1.1, np.nan, np.inf)
        ),
    ],
)
def test_invalid_warmup_length_or_probability_cannot_be_a_miss(scores):
    session = Vad(0)
    with pytest.raises(Invalid, match="^nv686_scores$"):
        candidate(_wave(18)[0], scores, session)
    assert not session.seen


@pytest.mark.parametrize("session", [Vad(0, np.float32(np.nan)), None])
def test_invalid_vad_is_a_closed_failure(session):
    with pytest.raises(Invalid, match="^nv686_vad$") as error:
        candidate(_wave(20)[0], _scores(20, (11, LOW)), session)
    assert error.value.__cause__ is None
    assert error.value.__context__ is None or error.value.__suppress_context__


@pytest.mark.parametrize(
    "reply",
    [
        lambda x: [3, x],
        lambda x: (None, x),
        lambda x: (True, np.concatenate((np.zeros(2 * FRAME, "<f4"), x[: 17 * FRAME]))),
        lambda x: (3.0, x),
        lambda x: (-1, None),
        lambda x: (20, None),
        lambda x: (4, None),  # Exactly enough audio, so a window is mandatory.
        lambda x: (5, x),  # One frame short, so no window is possible.
        lambda x: (3, x[:-1].copy()),
        lambda x: (3, np.append(x, x[0])),
        lambda x: (3, x.reshape(19, FRAME).copy()),
        lambda x: (3, x.astype("f8")),
        lambda x: (3, x.astype(np.dtype("<f4", metadata={"test": 1}), copy=True)),
        lambda x: (3, np.append(x, x[0])[:-1]),  # Tail behind a view.
        lambda x: (3, np.roll(x, 1).copy()),
        lambda x: (3, np.full_like(x, np.finfo(np.float32).max)),
        lambda x: (
            0,
            np.concatenate((np.full(3 * FRAME, -0.0, "<f4"), x[: 16 * FRAME])),
        ),
    ],
)
def test_inconsistent_wn4_replies_fail_before_conversion_or_band_filter(
    monkeypatch, reply
):
    pcm, _ = _wave(20)
    response = reply(pcm[: 19 * FRAME].copy())
    monkeypatch.setattr(weak_window.front, "window", lambda vad, raw: response)
    for s in (0.0, LOW):
        with pytest.raises(Invalid, match="^nv686_vad$"):
            candidate(pcm, _scores(20, (11, s)), None)


@pytest.mark.parametrize(
    "delay,frames,end",
    [
        (0, 16, 16),
        (1, 16, None),
        (1, 17, 17),
        (79_999_999, 17, 17),
        (80_000_000, 17, 17),
        (80_000_001, 17, None),
        (80_000_001, 18, 18),
        (160_000_000, 18, 18),
        (10**30, 18, None),
    ],
)
def test_completion_charges_every_started_frame_including_the_last(delay, frames, end):
    assert completion(16, delay, frames) == end


@pytest.mark.parametrize(
    "args",
    [
        (0, 0, 1),
        (2, 0, 1),
        (1, -1, 1),
        (True, 0, 1),
        (1, False, 1),
        (1, 0, True),
        (1, 0.0, 1),
        (1, 0, 1.0),
    ],
)
def test_bad_clock_cannot_turn_into_a_miss(args):
    with pytest.raises(Invalid, match="^nv686_clock$"):
        completion(*args)
