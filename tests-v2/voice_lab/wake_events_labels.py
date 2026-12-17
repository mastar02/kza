"""WN12-L. Ordered CTC targets for the complete synthetic WN8 fit population."""

from experiment import require
from hybrid_run import encode, sha
import wake_complete_bank_text as extra
import wake_complete_data as complete
import wake_sequence_decode as ctc
import wake_sequence_model as wn2
import wake_sequence_pairs as pairs
import whisper_contrast_bank as wla

TOKENS = ctc.TOKENS + ("past", "state", "continuation")
_SOURCES = "d1b0ebc994cbacf7befe1400663baff46da4440321155379414de3a569ad95fb"
SEQUENCES = "b69414850c67f751d195ac8564460892dc3586c9260cfda6c9c69a37805f35b4"


def _sources():
    grids = wla._grid(), pairs.grid(), extra.grid()
    require(tuple(len(rows) for rows, _ in grids) == (2160, 1080, 1728), "wn12_size")
    require(len({e.key for rows, _ in grids for e in rows}) == 4968, "wn12_duplicate")
    # Seal generation order before the WLA2 reader's sort, including text hashes.
    inventory = [(meta, [e.identity() for e in rows]) for rows, meta in grids]
    require(sha(encode(inventory)) == _SOURCES, "wn12_sources")
    (original, _), (controls, _), (new, _) = grids
    return (*sorted(original, key=lambda e: e.key), *controls), new


def _extra(e, destinations):
    role, direction = e.role, e.direction
    require(direction in ("on", "off") and role in extra.ROLES, "wn12_role")
    if role in ("on", "off", "on_polite", "off_polite"):
        require(direction == role.removesuffix("_polite"), "wn12_direction")
        words = ("name", direction, "tail")
    elif role == "state":
        # Use the position actually spoken, including the plural questions.
        target = destinations[e.group]
        first = e.line.text.startswith(f"Nexa, ¿{target} ")
        last = e.line.text.endswith(f" {target}?")
        require(first != last, "wn12_question")
        words = ("name", "tail", "state") if first else ("name", "state", "tail")
    else:
        words = {
            "past": ("name", "past", "tail"),
            "payment": ("name", "payment", "tail"),
            "rival": ("rival", direction, "tail"),
            "quote": ("lead", "name", direction, "tail"),
            "negative": ("name", "neg", direction, "tail"),
            "retract": ("name", direction, "tail", "retract"),
            "continuation": ("name", direction, "tail", "continuation"),
        }[role]
    return tuple(TOKENS.index(word) for word in words)


def _checked(sequence, label):
    require(
        type(sequence) is tuple
        and 2 <= len(sequence) <= 4
        and all(type(i) is int and 0 < i < len(TOKENS) for i in sequence),
        "wn12_symbols",
    )
    expected = {(1, 4, 8): "on", (1, 5, 8): "off"}.get(sequence, "reject")
    require(label == expected, "wn12_label")
    return sequence


def build() -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """Return train and held targets in the per-split order used by WN8."""
    first, new = _sources()
    train, held = [], []
    for e in first:
        target = _checked(ctc.labels(e), e.line.label)
        if e.line.group in wn2.HOLD:
            held.append(target)
        else:
            train.extend((target, target))  # WN2 immediately followed by WN4-A.
    destinations, _ = extra._table()
    for e in new:
        group = held if e.group in complete.HOLD else train
        group.append(_checked(_extra(e, destinations), e.label))
    require((len(train), len(held)) == (7344, 540), "wn12_partition")
    require(sha(encode([train, held])) == SEQUENCES, "wn12_sequences")
    return train, held
