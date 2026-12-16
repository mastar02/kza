"""SC1-A. Unconditional Spanish prefix posteriors for synthetic CTC trials."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

_KEYS = ("name", "off", "on", "deny", "compete")
_NAME, _OFF, _ON, _DENY, _COMPETE = range(len(_KEYS))
_BLANK = 1024
_WIDTH = _BLANK + 1
_SOFT = "▁ ,"
_BOUNDARY = _SOFT + ".?!:;…¿¡"
_LEADING = ("▁ ¿¡", _SOFT)
_FOLD = str.maketrans("áéíóúü", "aeiouu")


def _enclitics(*roots):
    return {
        word + ending for word in roots for ending in ("me", "la", "lo", "las", "los")
    }


_WORDS = (
    {
        **dict.fromkeys(("nexa", "neksa"), _NAME),
        **dict.fromkeys(
            "alexa aleksa anexa aneksa conexa exa lexa mesa meza mexa nesa neza "
            "nexo nekso nexos nexus next nexas".split(),
            _COMPETE,
        ),
    },
    {
        **dict.fromkeys(
            {"apaga", "apagar", "apague", "apaguen"} | _enclitics("apaga"),
            _OFF,
        ),
        **dict.fromkeys(
            set(
                "encender encende enciende encienda enciendan prender prende prenda prendan".split()
            )
            | _enclitics("encende", "enciende", "prende"),
            _ON,
        ),
        **dict.fromkeys(("no", "ni", "nunca", "jamas", "tampoco"), _DENY),
    },
)
_PREFIXES = tuple(
    frozenset(w[:i] for w in words for i in range(1, len(w) + 1)) for words in _WORDS
)


def _step(state, piece):
    """One *emitted* piece can confirm a name and continue into the next word."""
    phase, word = state
    hits = ()
    for char in piece:
        if char not in _BOUNDARY:
            word += char
            if word not in _PREFIXES[phase]:
                return None, hits
        elif not word:
            if char not in _LEADING[phase]:
                return None, hits
        else:
            event = _WORDS[phase].get(word)
            if event is None:
                return None, hits
            hits += (event,)
            if event != _NAME or char not in _SOFT:
                return None, hits
            phase, word = 1, ""
    return (phase, word), hits


def _transitions(state, pieces):
    moves = []
    hits = [[] for _ in _KEYS]
    for token, piece in enumerate(pieces):
        dest, events = _step(state, piece)
        if dest is not None:
            moves.append((token, dest))
        for event in events:
            hits[event].append(token)
    return moves, hits


@dataclass(frozen=True)
class _Graph:
    size: int
    sources: np.ndarray
    targets: np.ndarray
    columns: np.ndarray
    groups: tuple[np.ndarray, ...]
    final_states: np.ndarray
    final_events: np.ndarray


@lru_cache(maxsize=1)
def _compile(tokens):
    """Expand only reachable (lexical state, last raw ID) pairs, once per alphabet."""
    pieces = tuple(
        unicodedata.normalize("NFC", t.lower()).translate(_FOLD) for t in tokens
    )
    lexical = {}
    # The first five slots receive event mass but have no outgoing edges.
    queue = [((0, ""), _BLANK)]
    indices = {queue[0]: len(_KEYS)}
    edges = []
    final_states, final_events = [], []
    groups = {}

    def index(state, raw_id):
        key = (state, raw_id)
        if key not in indices:
            indices[key] = len(_KEYS) + len(queue)
            queue.append(key)
        return indices[key]

    # Iterating a growing list visits each reachable pair exactly once.
    for src, (state, last) in enumerate(queue, start=len(_KEYS)):
        if state not in lexical:
            lexical[state] = _transitions(state, pieces)
        moves, hits = lexical[state]
        # Blank forgets the previous label. An adjacent repeat keeps it
        # without emitting text, even if the piece starts with a separator.
        edges.append((src, index(state, _BLANK), _BLANK))
        if last != _BLANK:
            edges.append((src, src, last))
        for token, dest in moves:
            if token != last:
                edges.append((src, index(dest, token), token))
        for event, allowed in enumerate(hits):
            # Sum interchangeable boundary IDs only after excluding the raw
            # repeat for this state. A hit may coexist with a continuing path.
            ids = tuple(token for token in allowed if token != last)
            if ids:
                col = (
                    ids[0]
                    if len(ids) == 1
                    else groups.setdefault(ids, _WIDTH + len(groups))
                )
                edges.append((src, event, col))
        phase, word = state
        if word in _WORDS[phase]:
            final_states.append(src)
            final_events.append(_WORDS[phase][word])

    sources, targets, columns = np.asarray(edges, dtype=np.intp).T.copy()
    return _Graph(
        len(_KEYS) + len(queue),
        sources,
        targets,
        columns,
        tuple(np.asarray(g, dtype=np.intp) for g in groups),
        np.asarray(final_states, dtype=np.intp),
        np.asarray(final_events, dtype=np.intp),
    )


def _weights(block, groups):
    if not np.isfinite(block).all() or np.any(block > 0):
        raise ValueError("invalid_logprob")
    weights = np.empty((len(block), _WIDTH + len(groups)), dtype=np.float64)
    probs = weights[:, :_WIDTH]
    np.exp(block, out=probs, dtype=np.float64)
    totals = probs.sum(axis=1, keepdims=True)
    if np.any(np.abs(totals - 1.0) > 5e-5):
        raise ValueError("unnormalized_logprob")
    probs /= totals
    for i, ids in enumerate(groups, start=_WIDTH):
        weights[:, i] = probs[:, ids].sum(axis=1)
    return weights


def score(logprobs: np.ndarray, tokens: tuple[str, ...]) -> dict[str, float]:
    """Sum initial lexical events over all CTC paths. No ASR text or command decision.

    Supply one natural log posterior per ID and frame, with blank at column
    1024. Piece IDs are their indices in tokens. An invalid input raises
    ValueError. No input buffers, posteriors or utterances are cached.
    """
    if (
        type(logprobs) is not np.ndarray
        or logprobs.dtype not in (np.dtype(np.float32), np.dtype(np.float64))
        or logprobs.ndim != 2
        or not len(logprobs)
        or logprobs.shape[1] != _WIDTH
    ):
        raise ValueError("invalid_ctc_matrix")
    if (
        type(tokens) is not tuple
        or len(tokens) != _BLANK
        or not all(type(t) is str and t for t in tokens)
    ):
        raise ValueError("invalid_ctc_pieces")
    graph = _compile(tokens)
    mass = np.zeros(graph.size)
    mass[len(_KEYS)] = 1.0
    hits = np.zeros(len(_KEYS))
    with np.errstate(under="ignore"):
        for start in range(0, len(logprobs), 256):
            for frame in _weights(logprobs[start : start + 256], graph.groups):
                mass = np.bincount(
                    graph.targets,
                    weights=mass[graph.sources] * frame[graph.columns],
                    minlength=graph.size,
                )
                # Sum newly confirmed events once. Arbitrary future frames
                # have unit mass, so no accumulator needs outgoing edges.
                hits += mass[: len(_KEYS)]
        hits += np.bincount(
            graph.final_events, weights=mass[graph.final_states], minlength=len(_KEYS)
        )
    if (
        not np.isfinite(hits).all()
        or np.any(hits < 0)
        or hits[_NAME] + hits[_COMPETE] > 1.0 + 1e-9
        or hits[_OFF] + hits[_ON] + hits[_DENY] > hits[_NAME] + 1e-9
    ):
        raise ArithmeticError("inconsistent_ctc_posteriors")
    return dict(zip(_KEYS, np.minimum(hits, 1.0).tolist(), strict=True))
