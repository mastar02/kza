"""KS841. Training-only labels for the frozen KS818 window.

The caller authenticates the ordered WN3 bank, verifies the split with
ssl_probe._partition and supplies the corresponding first VAD frames.
The waveform contributes its length only. No labels enter inference.
"""

import numpy as np

from experiment import require
from polarity_corpus import HIGH, LOW, MARGIN
import ssl_window
from wake_alignment_store import _bound
import wake_sequence_decode as dec
from whisper_contrast_text import RIVALS


def _class(example, first_token):
    # The symbol comes from the whole template, never the timing annotation.
    symbol = dec.TOKENS[first_token]
    if symbol == "name":
        return 0
    if symbol == "rival":
        return 1 + RIVALS.index(example.line.text.partition(", ")[0])
    if symbol == "lead":
        return 8
    require(symbol in ("on", "off"), "ks841_symbol")
    return 7


def make(training, firsts):
    """Return immutable int64 classes [2916] and temporal parts [2916, 63]."""
    require(
        type(training) is list
        and type(firsts) is list
        and len(training) == len(firsts) == 2916,
        "ks841_population",
    )
    centers = np.arange(63, dtype=np.int64) * 320 + 200
    classes = np.empty(len(training), dtype=np.int64)
    parts = np.zeros((len(training), len(centers)), dtype=np.int64)
    for i, (row, f) in enumerate(zip(training, firsts, strict=True)):
        require(type(row) is tuple and len(row) == 3, "ks841_row")
        example, raw, spans = row
        require(
            type(raw) is bytes
            and len(raw) % 2 == 0
            and 2 * LOW <= len(raw) <= 2 * HIGH,
            "ks841_pcm",
        )
        samples = len(raw) // 2
        require(
            type(f) is int
            and 0 <= f
            and (f + 1 + ssl_window.AFTER) * ssl_window.FRAME <= samples,
            "ks841_window",
        )
        tokens = dec.labels(example)
        require(type(spans) is list and len(spans) == len(tokens), "ks841_alignment")
        previous = MARGIN
        for span, token in zip(spans, tokens, strict=True):
            previous = _bound(span, token, previous, samples - MARGIN)

        label = _class(example, tokens[0])
        classes[i] = label
        if label >= 7:
            continue
        # Negative origins preserve the left padding. Only the first span
        # owns targets, and the exclusive end never contributes a fifth part.
        _, start, end = spans[0]
        relative = centers + (f - ssl_window.BEFORE) * ssl_window.FRAME - start
        inside = (0 <= relative) & (relative < end - start)
        phases = 4 * relative[inside] // (end - start)
        require(len(np.unique(phases)) == 4, "ks841_parts")
        parts[i, inside] = phases + (1 if label == 0 else 5)

    return (
        np.frombuffer(classes.tobytes(), dtype=np.int64),
        np.frombuffer(parts.tobytes(), dtype=np.int64).reshape(parts.shape),
    )
