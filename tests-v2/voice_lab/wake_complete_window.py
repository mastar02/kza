"""WN5-E. Single closed synthetic prefix with a non-rearming continuation veto."""

import numpy as np

from experiment import require
import wake_address_front as front

FRAME, BLOCK, CONTEXT = front.FRAME, front.BLOCK, front.CONTEXT
CROSS, ACTIVE = front.CROSS, np.float32(0.20)
MIN_VOICE, QUIET, GUARD, KEEP = 3, 12, 12, 3
BUDGET, EXTRA, FIT_MAX = 100, 32, 20 * front.hf.HZ
REASONS = ("ok", "no_vad", "sparse", "no_close", "short_guard", "deadline", "continued")


def _peaks(session, pcm):
    """Cold HF5-C state. Never request a block crossing the current right edge."""
    rate = np.array(front.hf.HZ, np.int64)
    state = np.zeros((2, 1, 128), np.float32)
    feed = np.zeros((1, CONTEXT + BLOCK), np.float32)
    end = BLOCK
    for right in range(FRAME, len(pcm) + 1, FRAME):
        peak = np.float32(0)
        while end <= right:
            feed[0, CONTEXT:] = pcm[end - BLOCK : end] / np.float32(32768)
            pair = session.run(
                ["output", "stateN"], dict(input=feed, state=state, sr=rate)
            )
            require(type(pair) in (tuple, list) and len(pair) == 2, "wn5e_vad")
            score, state = pair
            require(
                isinstance(score, np.ndarray)
                and isinstance(state, np.ndarray)
                and score.shape == (1, 1)
                and state.shape == (2, 1, 128)
                and score.dtype == state.dtype == np.float32
                and np.isfinite(state).all()
                and 0 <= score.item() <= 1,
                "wn5e_vad",
            )
            peak = max(peak, score[0, 0])
            feed[0, :CONTEXT] = feed[0, -CONTEXT:]
            end += BLOCK
        yield peak


def window(session, raw: bytes, *, fit=False):
    """Return a closed trace and an independent clip only after the full guard."""
    require(
        type(fit) is bool
        and type(raw) is bytes
        and 0 < len(raw) <= 2 * (FIT_MAX if fit else front.MAX_FRAMES * FRAME)
        and len(raw) % 2 == 0
        and (fit or len(raw) % (2 * FRAME) == 0),
        "wn5e_pcm",
    )
    pcm = np.frombuffer(raw, dtype="<i2")
    samples = len(pcm)
    pad = -samples % FRAME if fit else 0
    extra = EXTRA if fit else 0
    if fit:
        pcm = np.pad(pcm, (0, pad + extra * FRAME))

    first = start = last = close = None
    voiced = 0
    for i, peak in enumerate(_peaks(session, pcm)):
        if peak >= CROSS:
            if first is None:
                first, start = i, max(0, i - front.BEFORE)
            voiced += 1
        if first is None:
            continue
        if close is None:
            if peak >= ACTIVE:
                last = i
            elif voiced >= MIN_VOICE and i - last == QUIET:
                close = i
        elif peak >= ACTIVE:
            reason = "continued"
            break
        elif i - close == GUARD:
            reason = "ok"
            break
        # Resolve the last admissible frame before expiring the attempt.
        if i - first == BUDGET - 1:
            reason = "deadline"
            break
    else:
        if first is None:
            reason = "no_vad"
        elif voiced < MIN_VOICE:
            reason = "sparse"
        else:
            reason = "no_close" if close is None else "short_guard"

    end = clip = None
    if reason == "ok":
        end = last + 1 + KEEP
        clip = pcm[start * FRAME : end * FRAME].astype(np.float32)
        clip /= np.float32(32768)
    return dict(
        first=first,
        start=start,
        last=last,
        close=close,
        decision=i if first is not None else None,
        end=end,
        voiced=voiced,
        consumed=i + 1,
        samples=samples,
        pad=pad,
        extra=extra,
        result="closed" if reason == "ok" else "abstain",
        reason=reason,
    ), clip
