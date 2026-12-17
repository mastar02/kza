"""WN3-A. Turn verified Piper symbol durations into half-open training spans."""

from dataclasses import dataclass
from itertools import accumulate

import followup_duration as duration
import polarity_corpus as vp
import wake_sequence_decode as decode
import whisper_contrast_text as wla
from experiment import require

PUNCTUATION = frozenset(",.!?;:¡¿")


class Unaligned(Exception):
    """Discard the complete alignment, without discarding the PCM comparison."""


def _need(valid, cause):
    if not valid:
        raise Unaligned(cause)


@dataclass(frozen=True)
class Part:
    samples: int
    words: tuple[tuple[int, int], ...]
    cause: str | None = None


def _ranges(chunk, counts, mapping, offset):
    """Identify symbol + separator in the *submitted* sequence, including BOS."""
    symbols = chunk["phonemes"]
    ids, slots = [], []
    for symbol in ("^", *symbols, "$"):
        _need(
            type(symbol) is str
            and len(symbol) == 1
            and mapping.get(symbol)
            and mapping.get("_"),
            "phoneme_map",
        )
        first = len(ids)
        ids.extend(mapping[symbol])
        if symbol != "$":
            ids.extend(mapping["_"])
        slots.append((first, len(ids)))
    _need(
        ids == chunk["ids"] == chunk["effective_ids"] and len(ids) == len(counts),
        "phoneme_ids",
    )
    frames = list(accumulate(counts, initial=0))
    _need(
        frames[-1] * duration.STEP == chunk["graph_samples"] == chunk["samples"],
        "chunk_extent",
    )
    for symbol, (a, b) in zip(symbols, slots[1:-1], strict=True):
        yield (
            symbol,
            offset + frames[a] * duration.STEP,
            offset + frames[b] * duration.STEP,
        )


def native_words(text, chunks, rows, mapping):
    """Count only explicit boundaries. Never split a fused phoneme group."""
    _need(len(chunks) == len(rows) > 0, "chunks")
    source = text.split()
    commas = {i for i, w in enumerate(source, 1) if w.endswith(",")}
    words = []
    offset = 0
    for chunk, counts in zip(chunks, rows, strict=True):
        first = last = None
        letters = False
        for symbol, a, b in _ranges(chunk, counts, mapping, offset):
            if not symbol.isspace() and symbol not in PUNCTUATION:
                if first is None:
                    first = a
                last = b
                letters |= symbol.isalpha() and symbol not in ("ˈ", "ˌ", "ː")
                continue
            if first is not None:
                _need(letters and first < last, "empty_word")
                words.append((first, last))
                first = last = None
                letters = False
            if symbol == ",":
                _need(len(words) in commas, "comma")
        if first is not None:
            _need(letters and first < last, "empty_word")
            words.append((first, last))
        offset += chunk["samples"]
    _need(len(words) == len(source) > 0, "word_count")
    return words


def part(text, chunks, rows, mapping, hz, trim, samples):
    """Resampling aligns output sample 0 to input sample 0 in each part."""
    require(type(hz) is int and hz > 0 and trim >= 0 and samples > 0, "wn3a_grid")

    def convert(n):
        return (n * vp.HZ + hz - 1) // hz - trim

    words = []
    for a, b in native_words(text, chunks, rows, mapping):
        start, end = max(0, convert(a)), min(samples, convert(b))
        _need(start < end, "trimmed_word")
        words.append((start, end))
    return Part(samples, tuple(words))


def layout(example):
    """Exact word counts of WN2 tokens after the closed script check."""
    tokens = decode.labels(example)
    words = example.line.text.split()
    target = wla.DESTINATIONS[example.line.group].split()
    widths = []
    index = 0
    for token in tokens:
        name = decode.TOKENS[token]
        if name == "lead":
            leads = [
                s for s in wla.LEADS if example.line.text.startswith(s + " Nexa, ")
            ]
            require(len(leads) == 1, "wn3a_lead")
            width = len(leads[0].split())
        elif name == "tail":
            width = len(target)
            require(
                [s.rstrip(",") for s in words[index : index + width]] == target,
                "wn3a_target",
            )
        elif name == "retract":
            width = len(decode.pairs.RET.removeprefix(", ").split())
        elif name in ("on", "off"):
            width = 2 if words[index] == "me" else 1
        else:
            require(name in ("name", "rival", "neg", "payment"), "wn3a_token")
            width = 1
        widths.append((token, index, index + width))
        index += width
    require(index == len(words), "wn3a_words")
    return widths


def spans(example, parts, samples):
    expected = example.line.parts() if example.pause_ms else (example.line.text,)
    require(len(parts) == len(expected), "wn3a_parts")
    words = []
    origin = vp.MARGIN
    for i, (phrase, p) in enumerate(zip(expected, parts, strict=True)):
        if p.cause is not None:
            raise Unaligned(p.cause)
        if i:
            origin += example.pause_ms * 16
        _need(len(phrase.split()) == len(p.words), "part_words")
        for a, b in p.words:
            _need(
                0 <= a < b <= p.samples and (not words or words[-1][1] <= origin + a),
                "word_order",
            )
            words.append((origin + a, origin + b))
        origin += p.samples
    require(origin + vp.MARGIN == samples, "wn3a_length")
    result = [(token, words[a][0], words[b - 1][1]) for token, a, b in layout(example)]
    require(tuple(t for t, _, _ in result) == decode.labels(example), "wn3a_labels")
    return result
