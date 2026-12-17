"""WN3-D. Dense causal states for the two authenticated WN2 training banks."""

from dataclasses import replace

import numpy as np

from experiment import require
from polarity_corpus import HIGH
from wake_alignment_store import _bound
import wake_sequence_decode as decode
import wake_sequence_model as model

_STEP = 320
_FRAME = model.mel.FRAME
assert _FRAME == 4 * _STEP

# State 8 is a bare verb. A tail token (also numbered 8 in WN2) never
# changes state. Only the transitions below change a validated sequence.
_CHANGE = {
    (0, "name"): 1,
    (0, "rival"): 2,
    (0, "lead"): 3,
    (0, "on"): 8,
    (0, "off"): 8,
    (1, "on"): 4,
    (1, "off"): 5,
    (1, "payment"): 6,
    (1, "neg"): 7,
    (4, "retract"): 9,
    (5, "retract"): 9,
}
_FINAL = {
    "on": 4,
    "off": 5,
    "rival": 2,
    "bare": 8,
    "quote": 3,
    "negative": 7,
    "payment": 6,
    "retract_on": 9,
    "retract_off": 9,
}


def targets(example, spans, samples: int) -> tuple[int, ...]:
    """Use raw exclusive ends. Hold the last state through WN2's right pad."""
    tokens = decode.labels(example)
    require(type(samples) is int and 0 < samples <= HIGH, "wn3d_samples")
    require(
        type(spans) in (list, tuple) and len(spans) == len(tokens),
        "wn3d_alignment",
    )
    dense = []
    end = state = 0
    for part, token in zip(spans, tokens, strict=True):
        end = _bound(part, token, end, samples)
        # The first affected step is ceil(end / 320) - 1. If several
        # symbols finish there, consume all before emitting that step.
        index = (end - 1) // _STEP
        dense.extend([state] * (index - len(dense)))
        state = _CHANGE.get((state, decode.TOKENS[token]), state)
    steps = 4 * ((samples + _FRAME - 1) // _FRAME)
    dense.extend([state] * (steps - len(dense)))
    require(
        len(dense) == steps and dense[-1] == _FINAL.get(example.line.role),
        "wn3d_state",
    )
    return tuple(dense)


def partition(bank, spans) -> tuple[list[model.Entry], list[model.Entry]]:
    """Preserve wake_alignment_store.load order and WN2's feature objects."""
    require(
        type(bank) in (tuple, list)
        and type(spans) in (tuple, list)
        and len(bank) == len(spans) == 3240,
        "wn3d_inventory",
    )
    # WN3-A can report missing alignments. WN3-D must stop before feature
    # extraction instead of selecting an easier subset or moving held groups.
    seen = set()
    pending = []
    for row, parts in zip(bank, spans, strict=True):
        require(type(row) in (tuple, list) and len(row) == 2, "wn3d_record")
        e, raw = row
        require(type(raw) is bytes and len(raw) % 2 == 0, "wn3d_pcm")
        dense = targets(e, parts, len(raw) // 2)
        cell = (e.line.group, e.line.role, e.voice, e.profile)
        # labels() checks all four domains: 60 * 9 * 3 * 2 = 3240.
        require(cell not in seen, "wn3d_duplicate")
        seen.add(cell)
        pending.append((e, raw, tuple(p[0] for p in parts), dense))

    train, held = [], []
    for e, raw, tokens, dense in pending:
        entry = model.prepare(e, raw)
        require(
            entry.role == e.line.role
            and entry.targets == tokens
            and type(entry.x) is np.ndarray
            and entry.x.dtype == np.float32
            and entry.x.shape == (len(dense), model.BANDS)
            and np.isfinite(entry.x).all(),
            "wn3d_features",
        )
        dest = held if e.line.group in model.HOLD else train
        dest.append(replace(entry, targets=dense))
    require(len(train) == 2916 and len(held) == 324, "wn3d_split")
    return train, held
