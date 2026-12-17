"""WN9-L complete-path CTC sum. No decoding, prefix acceptance or intent resolution."""

from collections.abc import Callable
from contextlib import ExitStack

import numpy as np

from nexa_ml.trial_voice import _check

VOCAB = dict(
    zip(("<pad>", "<s>", "</s>", "<unk>", *"|'-abcdefghijklmnopqrstuvwxyzáéíñóöúü"), range(41), strict=True)
)
WIDTH = len(VOCAB)
Masses = tuple[float, float, float, float]


def _grammar():
    # Each node has exactly one last emitted ID. Merge only continuations
    # with identical legal suffixes, keeping object and polarity distinct.
    labels = [0]
    edges = []

    def then(parents, *options):
        ends = []
        for option in options:
            start = parents
            for letter in option:
                node = len(labels)
                labels.append(VOCAB[letter])
                edges.extend((parent, node) for parent in start)
                start = (node,)
            ends.extend(start)
        return tuple(ends)

    name = then(then((0,), "", "|"), "n")
    name = then(then(name, "e", "é"), "x", "cs", "ks")
    verb = then(then(name, "a", "á"), "|")
    on = then(then(verb, "prend", "encend"), "e", "é")
    off = then(then(verb, "apag"), "a", "á")
    stems = (then(on, "|"), then(off, "|"))
    ends = [then(then(stem, noun), "", "|") for noun in ("la|luz", "el|escritorio") for stem in stems]
    # A CTC advance can use both sources only for distinct adjacent IDs.
    if len({(src, labels[dst]) for src, dst in edges}) != len(edges) or any(
        labels[src] == labels[dst] for src, dst in edges
    ):
        raise ValueError
    source, target = np.asarray(edges, dtype=np.intp).T
    graph = np.asarray(labels), source, target, np.asarray(ends)
    for a in graph:
        a.flags.writeable = False
    return graph


_LABELS, _SOURCE, _TARGET, _ENDS = _grammar()


def masses(prob: np.ndarray, *, stop: Callable[[], bool] = lambda: False) -> Masses:
    """Absolute masses for on-light, off-light, on-desk and off-desk in this order."""
    _check(stop)
    if (
        type(prob) is not np.ndarray
        or prob.dtype != np.dtype("<f4")
        or not prob.flags.c_contiguous
        or prob.ndim != 2
        or not 1 <= len(prob) <= 512
        or prob.shape[1] != WIDTH
        or not np.isfinite(prob).all()
        or prob.min() < 0
        or prob.max() > 1
    ):
        raise ValueError

    with ExitStack() as cleanup, np.errstate(divide="ignore", under="ignore"):

        def own(x: np.ndarray) -> np.ndarray:
            cleanup.callback(x.fill, 0)
            return x

        logp = own(prob.astype(np.float64))
        # Keep every token in the denominator, even ones outside the grammar.
        sums = own(logp.sum(axis=1, keepdims=True))
        if not (np.abs(sums - 1) <= 2e-5).all():
            raise ValueError
        logp /= sums
        np.log(logp, out=logp)
        blank = own(np.full(len(_LABELS), -np.inf))
        live = own(blank.copy())
        total = own(np.empty_like(blank))
        blank[0] = 0.0
        for i, frame in enumerate(logp):
            if i % 8 == 0:
                _check(stop)
            np.logaddexp(blank, live, out=total)
            # A repeated ID after blank is a new token. Preserve only prior
            # nonblank mass for a contiguous repeat. Add each advance once.
            np.logaddexp.at(live, _TARGET, total[_SOURCE])
            live += frame[_LABELS]
            np.add(total, frame[0], out=blank)
        _check(stop)
        np.logaddexp(blank, live, out=total)
        end = own(total[_ENDS])
        result = own(np.logaddexp.reduce(end, axis=1))
        np.exp(result, out=result)
        if not np.isfinite(result).all() or result.sum() > 1 + 1e-10:
            raise ValueError
        return tuple(min(1.0, float(p)) for p in result)
