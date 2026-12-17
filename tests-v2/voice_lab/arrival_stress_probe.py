"""PR8-B. Blind global veto and paired presentation-order checks."""

from itertools import combinations, permutations
from time import perf_counter_ns

import numpy as np

import arrival_estimate as original
from experiment import require

PAIRS = tuple(combinations(range(4), 2))
ORDERS = tuple(permutations(range(4)))
ARMS = ("base", "guard")
OUTSIDE = 1
NEGATIVE = 2


def veto(correlation, lag):
    """The entire periodic inverse is evidence. Never promote a negative peak."""
    if lag is None:
        return 0
    best = correlation[lag]
    radius = original._RADIUS
    outside = correlation[radius + 1 : -radius]
    return (OUTSIDE if outside.max() >= best else 0) | (
        NEGATIVE if -correlation.min() > best else 0
    )


def guarded(channels):
    if (
        type(channels) is not tuple
        or len(channels) != 4
        or not all(
            type(x) is np.ndarray
            and x.dtype == np.float32
            and x.ndim == 1
            and x.flags.c_contiguous
            and 1601 <= x.size <= 600_000
            and x.size == channels[0].size
            and np.isfinite(x).all()
            for x in channels
        )
    ):
        raise ValueError("channels")
    size = 1 << (2 * channels[0].size - 1).bit_length()
    band = slice((200 * size + 15999) // 16000, (5000 * size) // 16000 + 1)
    spectra = tuple(
        np.fft.rfft(x.astype(np.float64), n=size)[band].copy() for x in channels
    )
    raw, flags = [], []
    radius = original._RADIUS
    for i, j in PAIRS:
        first = int((channels[i] != channels[j]).argmax())
        reverse = channels[i][first] > channels[j][first]
        a, b = (j, i) if reverse else (i, j)
        cross = spectra[a].conj() * spectra[b]
        magnitude = np.abs(cross)
        bins = np.zeros(size // 2 + 1, dtype=np.complex128)
        np.divide(cross, magnitude, out=bins[band], where=magnitude > 1e-12)
        full = np.fft.irfft(bins, n=size)
        lag = original._peak(np.concatenate((full[-radius:], full[: radius + 1])))
        flags.append(veto(full, lag))
        raw.append(-lag if reverse and lag is not None else lag)
    accepted = [None if code else lag for lag, code in zip(raw, flags, strict=True)]
    return original._decision(accepted), raw, flags


def _restore(result, flags, order):
    pairs = [None] * len(PAIRS)
    reasons = [0] * len(PAIRS)
    for (i, j), lag, code in zip(PAIRS, result["pairs"], flags, strict=True):
        a, b = order[i], order[j]
        k = PAIRS.index((min(a, b), max(a, b)))
        pairs[k] = -lag if a > b and lag is not None else lag
        reasons[k] = code
    winner = result["winner"]
    restored = dict(
        result, pairs=pairs, winner=None if winner is None else order[winner]
    )
    require(original._decision(pairs) == restored, "pr8b_sign")
    return restored, reasons


def _costs(saved):
    require(
        type(saved) is dict
        and saved.keys() == set(ARMS)
        and all(
            type(v) is list
            and len(v) == len(ORDERS)
            and all(type(t) is int and 0 < t < 2**63 for t in v)
            for v in saved.values()
        ),
        "pr8b_cost",
    )
    return saved


def evaluate(waves, index, *, replay=None):
    times = {arm: [] for arm in ARMS}
    if replay is not None:
        times = _costs(replay)
    anchor = None
    for i, order in enumerate(ORDERS):
        inputs = tuple(waves[r] for r in order)
        seq = ARMS if (i + index) % 2 == 0 else ARMS[::-1]
        outputs = {}
        for arm in seq:
            method = original.estimate if arm == "base" else guarded
            if replay is None:
                started = perf_counter_ns()
                value = method(inputs)
                times[arm].append(perf_counter_ns() - started)
            else:
                value = method(inputs)
            outputs[arm] = value
        base = outputs["base"]
        guard, raw, flags = outputs["guard"]
        require(original._decision(raw) == base, "pr8b_baseline")
        require(
            guard["winner"] is None or guard["winner"] == base["winner"],
            "pr8b_new_vote",
        )
        a, _ = _restore(base, flags, order)
        b, vetoes = _restore(guard, flags, order)
        observed = dict(base=a, guard=b, vetoes=vetoes)
        if anchor is None:
            anchor = observed
        require(observed == anchor, "pr8b_order")
    return dict(**anchor, elapsed_ns=_costs(times))
