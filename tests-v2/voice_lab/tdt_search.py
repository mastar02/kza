"""TD1. Time-synchronous token search with a fixed greedy duration head.

The score is the joint path log probability, not a probability of the
transcription. No language model, reference, scores from another engine,
or knowledge of the user's vocabulary enters this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from experiment import require

BEAM = 3
SYMBOLS = 10
DURATIONS = 5


@dataclass(frozen=True, slots=True)
class Hypothesis:
    tokens: tuple[int, ...]
    steps: tuple[tuple[int, int], ...]
    score: float
    # Predictor state immediately *before* the final emitted piece.
    state: object = field(compare=False, repr=False)

    def rank(self):
        return (-self.score, self.tokens, self.steps)


def _centered_log_mass(scores, winner):
    # Subtract in FP64 before summation. Adding the peak back here would
    # lose the log mass to cancellation when a whole head has a large bias.
    weights = scores.astype(np.float64)
    weights -= weights[winner]
    with np.errstate(under="ignore"):
        np.exp(weights, out=weights)
    # Omit exactly one unit contribution, including when the maximum ties.
    # log1p keeps a small nonzero tail that 1 + tail would round away.
    weights[winner] = 0
    return math.log1p(float(weights.sum()))


def _top(scores, blank, wide):
    if not wide:
        return [int(scores.argmax())]
    # A partial sort by itself makes ties at the beam boundary unstable.
    n = min(BEAM, len(scores))
    cut = np.partition(scores, len(scores) - n)[-n]
    indices = np.flatnonzero(scores > cut).tolist()
    indices += np.flatnonzero(scores == cut)[: n - len(indices)].tolist()
    indices.sort(key=lambda i: (-float(scores[i]), i))
    if blank not in indices:
        indices.append(blank)
    return indices


def _offer(bucket, node):
    existing = bucket.get(node.tokens)
    if existing is None or node.rank() < existing.rank():
        bucket[node.tokens] = node
    if len(bucket) > BEAM:
        worst = max(bucket.values(), key=Hypothesis.rank)
        del bucket[worst.tokens]


def decode(*, length, vocabulary, blank, start, step, wide):
    """Return the best path and exact number of decoder queries.

    step(t, last, state) returns separate one-dimensional FP32 logits
    for tokens and durations, plus the state after consuming last.
    A blank emission does not consume that returned state.
    """
    require(
        type(length) is int
        and 0 < length <= 128
        and type(vocabulary) is int
        and 1 < vocabulary <= 16384
        and type(blank) is int
        and 0 <= blank < vocabulary
        and type(wide) is bool,
        "td1_shape",
    )
    calls = 0
    buckets = {(0, 0): {(): Hypothesis((), (), 0.0, start)}}
    best = None
    for t in range(length):
        for count in range(SYMBOLS):
            for hyp in sorted(
                buckets.pop((t, count), {}).values(), key=Hypothesis.rank
            ):
                last = hyp.tokens[-1] if hyp.tokens else blank
                tokens, durations, states = step(t, last, hyp.state)
                calls += 1
                require(
                    all(
                        type(v) is np.ndarray
                        and v.dtype == np.float32
                        and v.shape == (size,)
                        and np.isfinite(v).all()
                        for v, size in ((tokens, vocabulary), (durations, DURATIONS))
                    ),
                    "td1_logits",
                )
                duration = int(durations.argmax())
                choices = _top(tokens, blank, wide)
                peak = float(tokens[choices[0]])
                # Duration is always the argmax, so its centered logit is zero.
                cost = _centered_log_mass(durations, duration) + _centered_log_mass(
                    tokens, choices[0]
                )
                for token in choices:
                    emits = token != blank
                    shift = duration or int(not emits or count + 1 == SYMBOLS)
                    at = t + shift
                    new = Hypothesis(
                        hyp.tokens + (token,) if emits else hyp.tokens,
                        hyp.steps + ((token, duration),),
                        hyp.score + ((float(tokens[token]) - peak) - cost),
                        states if emits else hyp.state,
                    )
                    require(math.isfinite(new.score), "td1_score")
                    if at >= length:
                        if best is None or new.rank() < best.rank():
                            best = new
                        continue
                    _offer(buckets.setdefault((at, 0 if shift else count + 1), {}), new)
    require(
        best is not None
        and not buckets
        and calls <= length * SYMBOLS * (BEAM if wide else 1),
        "td1_completion",
    )
    return best, calls
