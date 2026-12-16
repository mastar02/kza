"""Whole-string CTC over disjoint folded spellings, without a language model."""

from itertools import groupby

import numpy as np

import initial_ctc as ctc
from experiment import require

TOKENS = (
    "<pad>",
    "<s>",
    "</s>",
    "<unk>",
    "|",
    "'",
    "-",
    *"abcdefghijklmnopqrstuvwxyzáéíñóöúü",
)
VOCAB = {symbol: i for i, symbol in enumerate(TOKENS)}
WIDTH = len(TOKENS)
FOLD = str.maketrans("áéíóúü", "aeiouu")
LETTERS = frozenset("abcdefghijklmnopqrstuvwxyzñö")
CLASSES = {
    label: tuple(i for i, token in enumerate(TOKENS) if token.translate(FOLD) == label)
    for label in (*LETTERS, "|")
}
COLUMNS = 1 + max(map(len, CLASSES.values()))


def infer(engine: ctc.Engine, pcm: np.ndarray) -> np.ndarray:
    """Match initial_ctc.Engine.__call__ up to the original float32 logits."""
    x = (pcm - pcm.mean()) / np.sqrt(pcm.var() + np.float32(1e-7))
    (raw,) = engine.session.run(["logits"], {"input_values": x[None, :]})
    require(
        raw.shape == (1, ctc.steps(len(pcm)), WIDTH)
        and raw.dtype == np.float32
        and np.isfinite(raw).all(),
        "invalid_logits",
    )
    return raw[0].astype("<f4", copy=False)


def observe(logits: np.ndarray) -> tuple[np.ndarray, dict]:
    """Free prefix and full greedy path, both from the same 41-symbol softmax."""
    require(
        logits.ndim == 2
        and logits.shape[1] == WIDTH
        and len(logits)
        and np.isfinite(logits).all(),
        "invalid_logits",
    )
    raw = logits.astype(np.float64)
    raw -= raw.max(axis=1, keepdims=True)
    logp = raw - np.log(np.exp(raw).sum(axis=1, keepdims=True))
    ids = raw.argmax(axis=1).tolist()
    prefix = ctc.Prefix("char", VOCAB)
    cols = prefix.columns
    posterior = prefix.posterior(
        dict(zip(cols, row, strict=True)) for row in np.exp(logp[:, cols]).tolist()
    )
    collapsed = [TOKENS[i] for i, _ in groupby(ids) if i != ctc.BLANK]
    greedy = "".join(collapsed).translate(FOLD)
    supported = set(greedy) <= CLASSES.keys()
    return logp, dict(
        greedy_name=prefix.greedy(ids),
        posterior=posterior,
        free=" ".join(greedy.replace("|", " ").split()) if supported else None,
    )


def _trie(strings: list[str]) -> tuple:
    # Reverse both time and labels. CTC collapse commutes with reversal, so
    # competitors differing near the start share the unchanged object states.
    edges, labels, parents = {}, ["|"], [0]

    def extend(src: int, letter: str) -> int:
        if (src, letter) not in edges:
            edges[src, letter] = len(parents)
            parents.append(src)
            labels.append(letter)
        return edges[src, letter]

    ends = []
    for text in strings:
        require(
            text == " ".join(text.split()) and set(text) <= LETTERS | {" "},
            "invalid_spelling",
        )
        state = 0
        for letter in reversed(text.replace(" ", "|")):
            state = extend(state, letter)
        # Root allows leading separators. A final separator is also optional.
        ends.append((state, extend(state, "|") if state else None))
    return np.array(labels), np.array(parents), ends


def log_masses(logp: np.ndarray, strings: list[str]) -> dict[str, float]:
    """Sum all paths for each normalized complete string in the log domain.

    Each node keeps a blank and one state per actual last token. Folding the
    columns before collapse would turn two different accented IDs into one
    repeat. Separators allow runs of delimiters even across intervening blanks.
    """
    require(strings and len(strings) == len(set(strings)), "duplicate_spelling")
    labels, parent, ends = _trie(strings)
    emissions = [
        (i, slot, token)
        for i, label in enumerate(labels)
        for slot, token in enumerate(CLASSES[label], 1)
    ]
    node, slot, token = np.array(emissions).T
    source = parent[node]
    separator = labels[node] == "|"
    repeated = (labels[node] == labels[source]) & ~separator
    # For a doubled letter, exclude only the identical *unfolded* token.
    other = np.array([np.delete(np.arange(COLUMNS), i) for i in range(COLUMNS)])
    previous_node = source[repeated, None]
    previous_slot = other[slot[repeated]]
    state = np.full((len(labels), COLUMNS), -np.inf)
    state[0, 0] = 0
    for frame in logp[::-1]:
        total = np.logaddexp.reduce(state, axis=1)
        enter = total[source]
        enter[node == 0] = -np.inf
        enter[repeated] = np.logaddexp.reduce(
            state[previous_node, previous_slot], axis=1
        )
        stay = state[node, slot]
        stay[separator] = total[node[separator]]
        state[:, 0] = total + frame[ctc.BLANK]
        state[node, slot] = np.logaddexp(enter, stay) + frame[token]
    total = np.logaddexp.reduce(state, axis=1)
    return {
        text: float(total[i] if j is None else np.logaddexp(total[i], total[j]))
        for text, (i, j) in zip(strings, ends, strict=True)
    }
