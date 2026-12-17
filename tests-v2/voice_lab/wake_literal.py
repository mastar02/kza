"""WN9-L. Absolute CTC masses for four complete, disjoint synthetic requests."""

import numpy as np

from experiment import require

# initial_ctc.PINS["char"]["vocab.json"]. Indices 1..3 are never emitted
# by this grammar, but their probability stays in the denominator.
_ID = {c: i for i, c in enumerate("|'-abcdefghijklmnopqrstuvwxyzáéíñóöúü", 4)}
_WIDTH = 41


def _grammar():
    """Build a deterministic graph, merging alternatives at a common next token."""
    labels = [0]  # Root has only blank mass. Every other node has one label.
    edges = []

    def then(parents, *options):
        ends = []
        for word in options:
            start = parents
            for letter in word:
                node = len(labels)
                labels.append(_ID[letter])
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
    ends = [
        then(then(stem, noun), "", "|")
        for noun in ("la|luz", "el|escritorio")
        for stem in stems
    ]
    # No collapsed spelling contains adjacent equal IDs, even separators.
    # Each advance can therefore take both blank and nonblank source mass.
    require(
        len({(src, labels[dst]) for src, dst in edges}) == len(edges)
        and all(labels[src] != labels[dst] for src, dst in edges),
        "wn9_grammar",
    )
    source, target = np.asarray(edges, dtype=np.intp).T
    graph = np.asarray(labels), source, target, np.asarray(ends)
    for array in graph:
        array.flags.writeable = False
    return graph


_LABELS, _SOURCE, _TARGET, _ENDS = _grammar()


def masses(prob: np.ndarray) -> tuple[float, float, float, float]:
    """Sum all paths in order on_light, off_light, on_desk, off_desk.

    Input follows wake_posterior_cache._prob. No truncation, language model,
    renormalization over accepted paths, thresholds or permission decisions.
    """
    require(
        type(prob) is np.ndarray
        and prob.dtype == np.dtype("<f4")
        and prob.flags.c_contiguous
        and prob.ndim == 2
        and 1 <= len(prob) <= 512
        and prob.shape[1] == _WIDTH
        and np.isfinite(prob).all()
        and prob.min() >= 0
        and prob.max() <= 1,
        "wn9_probability",
    )
    logp = prob.astype(np.float64)
    totals = logp.sum(axis=1, keepdims=True)
    require((np.abs(totals - 1) <= 2e-5).all(), "wn9_probability")
    logp /= totals
    blank = np.full(len(_LABELS), -np.inf)
    live = blank.copy()
    blank[0] = 0.0
    with np.errstate(divide="ignore", under="ignore"):
        np.log(logp, out=logp)
        for frame in logp:
            total = np.logaddexp(blank, live)
            # A repeat stays only from live. From blank the same ID would
            # create another collapsed letter. At shared successors, add
            # every source exactly once before applying this frame's weight.
            np.logaddexp.at(live, _TARGET, total[_SOURCE])
            live += frame[_LABELS]
            blank = total + frame[0]
        end = np.logaddexp(blank, live)[_ENDS]
        result = np.exp(np.logaddexp.reduce(end, axis=1))
    require(np.isfinite(result).all() and result.sum() <= 1 + 1e-10, "wn9_mass")
    return tuple(min(1.0, float(p)) for p in result)
