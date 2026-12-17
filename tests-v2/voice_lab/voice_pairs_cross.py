"""HF18-D. Exhaustive two-window validation in each private band.

Use real reader and Rust projection, without an installation. The oracle
enumerates actual sequences of observer outcomes, not inequalities.
"""

import itertools
import json
import subprocess
import sys

import mixed_voice_cross as mixed
import raw_pairs_cross as raw

BANDS = ("early", "sustained", "soft", "mixed")
FIELDS = ("known", "quiet", "sustained", "peer_known", "peer_quiet", "both")
INDEX = (20, 17, 26, mixed.SIZE - 3)  # start of each HF16 triple
BASE = mixed._row(25, 25, 2)
ZERO = (0,) * 6


def _possible(n):
    # Per window the active stream is unknown, quiet, brief or sustained.
    # Independently the peer is negative or positive. Include both states
    # of the peer even when no live activity can be established.
    events = []
    for live, peer in itertools.product(range(4), range(2)):
        known = int(live != 0)
        quiet = int(live == 1)
        sustained = int(live == 3)
        events.append(
            (
                peer,
                known,
                quiet,
                sustained,
                peer * known,
                peer * quiet,
                peer * sustained,
            )
        )
    return {
        tuple(map(sum, zip(*attempts, strict=True)))
        for attempts in itertools.combinations_with_replacement(events, n)
    }


def _case(band, assessed, positive, values):
    header = list(BASE)
    pos = INDEX[band]
    if header[pos : pos + 3] != [2, 0, 0]:
        raise ValueError("layout")
    header[pos + 1 : pos + 3] = [assessed, positive]
    pairs = [ZERO] * 4
    pairs[band] = values
    return tuple(header) + tuple(itertools.chain.from_iterable(pairs))


def _cases():
    for band, name in enumerate(BANDS):
        for n in (1, 2):
            allowed = _possible(n)
            if len(allowed) != (8 if n == 1 else 36):
                raise ValueError("oracle")
            for row in itertools.product(range(n + 2), repeat=7):
                if row[0] <= n:
                    yield name, _case(band, n, row[0], row[1:]), row in allowed
        for i in range(6):
            for size in (2**31, 2**63, raw.MAX):
                values = ZERO[:i] + (size,) + ZERO[i + 1 :]
                yield "overflow", _case(band, 2, 1, values), False
        for positive in range(3):
            yield "unassessed", _case(band, 0, positive, ZERO), not positive
        # An otherwise valid HF18 extension cannot cure a missing mixed
        # pair or a malformed raw partition in a complete HF16 message.
        for i in [0, 10, 11, 17, 20, 23, 26, 29, mixed.SIZE - 3]:
            row = _case(band, 2, 1, (2, 1, 1, 1, 0, 1))
            yield "inherited", row[:i] + (raw.MAX,) + row[i + 1 :], False


def _message_parts(row):
    if len(row) != mixed.SIZE + 24:
        raise ValueError("width")
    chunks = []
    pos = 0
    for width in mixed.WIDTHS:
        chunks.append(mixed._scalars(row[pos : pos + width]))
        pos += width
    bands = b"".join(
        mixed._message(i + 1, mixed._scalars(row[pos + 6 * i : pos + 6 * i + 6]))
        for i in range(4)
    )
    floor = (
        chunks[1]
        + b"".join(mixed._message(i, v) for i, v in enumerate(chunks[2:], 8))
        + mixed._message(14, bands)
    )
    return chunks[0], floor


def _accepted(reader, row):
    coverage, floor = _message_parts(row)
    try:
        data = reader["coverage_block"](
            coverage + mixed._message(12, floor), voice_pairs=True
        )
    except ValueError:
        return False
    pairs = tuple(data[f"pair_{band}_{name}"] for band in BANDS for name in FIELDS)
    if pairs != row[mixed.SIZE :]:
        raise ValueError("order")
    return True


def main():
    try:
        if len(sys.argv) != 1:
            raise ValueError("arguments")
        report = raw._measure(
            list(_cases()),
            *mixed._sources(voice_pairs=True),
            accept=_accepted,
            pins=mixed.PINS,
        )
    except (ValueError, OSError, RuntimeError, subprocess.SubprocessError):
        print("HF18-D failed", file=sys.stderr)
        return 2
    print(json.dumps(report, sort_keys=True))
    return int(not report["ok"])


if __name__ == "__main__":
    raise SystemExit(main())
