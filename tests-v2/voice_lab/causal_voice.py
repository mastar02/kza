"""FT56-V. Offline, label-blind speech intervals for synthetic waves only.

Use Reader(root / "assets" / "models").peaks(pcm), then intervals(scores).
Neither a VAD interval nor its closure implies a wake, an addressee or consent.
"""

import importlib
import sys
from collections.abc import Iterable, Mapping
from numbers import Real
from pathlib import Path

import numpy as np

FRAME = 1280  # 80 ms at 16 kHz
_LIMIT = 80  # 6.4 s, including the prefix
_WORKER = Path(__file__).resolve().parents[2] / "workers/nexa-ml/src"


def _worker():
    sys.path.insert(0, str(_WORKER))
    try:
        voice = importlib.import_module("nexa_ml.trial_voice")
    finally:
        del sys.path[0]
    for name in ("__init__", "offline", "trial_voice"):
        module = sys.modules["nexa_ml" if name == "__init__" else f"nexa_ml.{name}"]
        if Path(module.__file__).resolve() != _WORKER / "nexa_ml" / f"{name}.py":
            raise ValueError("ft56v_worker")
    return voice


def _never_stop():
    return False  # trial_voice's stop callback


def _validate(pcm):
    # Whole VD54 waves exceed the private trial's 7 s limit. Check exact S16
    # on the whole signal, including any partial frame that won't be scored.
    if (
        type(pcm) is not np.ndarray
        or pcm.dtype != np.dtype("<f4")
        or pcm.ndim != 1
        or not pcm.flags.c_contiguous
        or not pcm.size
        or not (-1 <= pcm.min() and pcm.max() < 1)
        or np.any(pcm.view("<u4") == 0x80000000)
    ):
        raise ValueError("ft56v_pcm")
    units = pcm * np.float32(32768)
    if not np.array_equal(units, np.trunc(units)):
        raise ValueError("ft56v_pcm")


class Reader:
    """Reuse the verified CPU session, never recurrent state or wave history."""

    def __init__(self, models: Path):
        self._voice = _worker()
        self._session, self._scalar = self._voice._open(models, _never_stop)

    def peaks(self, pcm: np.ndarray) -> tuple[float, ...]:
        """One maximum per complete frame. A sub-frame wave yields no scores."""
        _validate(pcm)
        context, chunk = self._voice._CONTEXT, self._voice._CHUNK
        audio = np.zeros((1, context + chunk), np.float32)
        state = np.zeros((2, 1, 128), np.float32)
        rate = np.array(16000 if self._scalar else [16000], np.int64)
        inputs = dict(input=audio, state=state, sr=rate)
        scores = []
        pos = 0
        try:
            # A block belongs to its final sample's frame. As in _measure,
            # alternate 2 and 3 blocks, leaving 256 unscored after odd N.
            for end in range(FRAME, pcm.size + 1, FRAME):
                peak = 0.0
                while pos + chunk <= end:
                    audio[0, context:] = pcm[pos : pos + chunk]
                    peak = max(
                        peak, self._voice._step(self._session, inputs, _never_stop)
                    )
                    audio[0, :context] = audio[0, -context:]
                    pos += chunk
                scores.append(peak)
            return tuple(scores)
        finally:
            audio.fill(0)
            state.fill(0)
            rate.fill(0)


def _scores(scores):
    if (
        not isinstance(scores, Iterable)
        or isinstance(scores, (str, bytes, bytearray, Mapping))
        or (
            isinstance(scores, np.ndarray)
            and (scores.ndim != 1 or scores.dtype.kind not in "iuf")
        )
    ):
        raise ValueError("ft56v_score")
    for score in scores:
        if (
            isinstance(score, (bool, np.timedelta64))
            or not isinstance(score, Real)
            or not 0 <= score <= 1
        ):
            raise ValueError("ft56v_score")
        yield score


def intervals(
    scores: Iterable[float], *, lead: int = 3, quiet_frames: int = 6, keep: int = 2
) -> tuple[tuple[int, int, bool], ...]:
    """Return disjoint (start, stop, closed) tuples in half-open PCM samples.

    Two scores >= 0.5 in up to three frames open the clip at the first hit
    with up to `lead` preceding frames. A run of `quiet_frames` negatives
    confirms closure. Retain only the first `keep` negatives. A closed clip
    becomes known `quiet_frames - keep` frames after its stop. Closure wins
    a tie with the 80-frame cap or EOF. Otherwise retain all observed frames
    up to that boundary and mark the clip uncertain. A new clip requires
    two fresh votes and cannot reuse any samples, even retained silence.
    """
    if not (
        type(lead) is type(quiet_frames) is type(keep) is int
        and 0 <= lead <= 12
        and 4 <= quiet_frames <= 20
        and 0 <= keep <= quiet_frames
    ):
        raise ValueError("ft56v_policy")
    clips = []
    floor = quiet = 0
    first = start = None
    for i, score in enumerate(_scores(scores)):
        positive = score >= 0.5
        if start is None:
            if not positive:
                continue
            if first is None or i - first > 2:
                first = i
                continue
            start = max(floor, first - lead)
            first = None
        quiet = 0 if positive else quiet + 1
        end = i + 1
        closed = quiet == quiet_frames
        if closed or end - start == _LIMIT:
            floor = end - (quiet_frames - keep) if closed else end
            clips.append((start * FRAME, floor * FRAME, closed))
            start = None
    if start is not None:
        clips.append((start * FRAME, end * FRAME, False))
    return tuple(clips)
