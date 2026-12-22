"""AR228-L. Synthetic objection to an already elected primary, never a vote.

The caller verifies the common frame clock, real trigger index W and primary
eligibility. Use the 19 frames W-15..W+3. Before W, VAD < 0.2 approximates
idle and each level uses the prior noise floor. Freeze the floor at W.
Detector flags come from the trial, not from acoustic evidence here.

A rival that never triggered must sustain its advantage for three frames
overlapping a sustained winner triple by at least one frame. Compare to the
winner's global maxima, not just to the overlapping frames. Joint requires
the same rival triple to clear both bounds. No room or signal leaves here.
"""

from collections import deque
from math import sqrt

import numpy as np

from experiment import require
from name_cover import FRAME, native_score as f32
from wake_onset_gate import BACKGROUND, _floor

_RATIO = f32(1.8)
_LEAD = f32(sqrt(2))
_PRIOR = 15
_AFTER = 3


def _validate(mixes, vads, detected, winner, at):
    require(
        type(mixes) in (tuple, list)
        and type(vads) in (tuple, list)
        and type(detected) is list
        and len(mixes) == len(vads) == len(detected) == 4
        and all(type(d) is bool for d in detected),
        "ar228_roles",
    )
    require(
        type(winner) is int and 0 <= winner < 4 and detected[winner], "ar228_winner"
    )
    for pcm, vad in zip(mixes, vads, strict=True):
        require(
            type(pcm) is np.ndarray
            and pcm.dtype.str == "<f4"
            and pcm.dtype.metadata is None
            and pcm.ndim == 1
            and pcm.size > 0
            and not pcm.flags.writeable
            and -1 <= pcm.min()
            and pcm.max() <= 1,
            "ar228_pcm",
        )
        require(
            type(vad) is list and all(type(p) is float and 0 <= p <= 1 for p in vad),
            "ar228_vad",
        )
        require(pcm.size == len(vad) * FRAME == mixes[0].size, "ar228_length")
    require(type(at) is int and 0 <= at < len(vads[0]), "ar228_at")


def _rms(frame):
    # dsp.rs::frame_rms rounds once, after the ordered f64 sum and sqrt.
    # A reduction such as np.sum can reassociate the additions.
    energy = np.square(frame, dtype=np.float64)
    np.cumsum(energy, out=energy)
    return f32(sqrt(float(energy[-1]) / FRAME))


def _triples(pcm, vad, at):
    frames = pcm.reshape(-1, FRAME)
    first = at - _PRIOR
    noise = deque(maxlen=125)
    for i in reversed(range(first)):
        if f32(vad[i]) < BACKGROUND:
            noise.appendleft(_rms(frames[i]))
            if len(noise) == noise.maxlen:
                break

    recent = deque(maxlen=3)
    for i in range(first, at + _AFTER + 1):
        score = f32(vad[i])
        if i < at and score < BACKGROUND:
            noise.append(_rms(frames[i]))
        if score < 0.5:
            recent.clear()
            continue
        raw = _rms(frames[i])
        relative = f32(raw / f32(_RATIO * _floor(noise)))
        if relative < 1:
            recent.clear()
            continue
        recent.append((raw, relative))
        if len(recent) == 3:
            yield i, min(r for r, _ in recent), min(q for _, q in recent)


def objection(mixes, vads, detected, winner, at):
    """Three Python bools. Missing context or sustained winner means ineligible."""
    _validate(mixes, vads, detected, winner, at)
    result = dict(eligible=False, relative=False, joint=False)
    if at < _PRIOR or at + _AFTER >= len(vads[0]):
        return result
    own = list(_triples(mixes[winner], vads[winner], at))
    if not own:
        return result
    result["eligible"] = True
    raw_bound = f32(_LEAD * max(raw for _, raw, _ in own))
    relative_bound = f32(_LEAD * max(q for _, _, q in own))
    for role, active in enumerate(detected):
        if active:
            continue
        for end, raw, relative in _triples(mixes[role], vads[role], at):
            if relative >= relative_bound and any(abs(end - t) < 3 for t, _, _ in own):
                result["relative"] = True
                if raw >= raw_bound:
                    result["joint"] = True
                    return result
    return result
