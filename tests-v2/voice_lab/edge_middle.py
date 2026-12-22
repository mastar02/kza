"""LP206-I. Intermediate synthetic spans for every authenticated LP200 pair.

The caller pins the original grid. S1 and S2 are offline slices with unknown
closure. Neither is an assertion that a native capture would publish them.
"""

from bridge_proof_inputs import FRAME
import edge_bank as bank
import edge_inventory as selector
from experiment import Invalid, require
from hybrid_run import encode
from voice_design_capture import BAD


def _derive(row, pcm):
    i, slot, tags, parts = row
    case, wave, marks = slot
    require(
        type(row) is type(slot) is type(tags) is tuple
        and type(case) is type(marks) is type(parts) is dict
        and all(type(part) is dict for part in parts.values())
        and selector._mono(wave)
        and wave.size % FRAME == 0
        and all(type(marks[k]) is int for k in ("onset", "end", "samples"))
        and 0 <= marks["onset"] < marks["end"] <= marks["samples"] == wave.size,
        "lp206_slot",
    )
    selector.intervals.voice._validate(wave)
    current, candidate = parts["current"], parts["candidate"]
    start, end = current["start"], current["end"]
    old, new = end - start, end - candidate["start"]
    require(
        end == candidate["end"]
        and new == old + 3 * FRAME
        and start % FRAME == end % FRAME == 0
        and 14 * FRAME <= old
        and (new <= 64_000 or old > 64_000)
        and new <= 112_000,
        "lp206_span",
    )
    # Reuse LP200's immutable f32le storage and first-seen deduplication.
    spans = tuple(dict(start=start - n * FRAME, end=end) for n in (1, 2))
    return i, slot, tags, selector._parts(pcm, wave, spans)


def middle(groups, pcm, grid):
    """Return the S1/current and S2/candidate inventory in original slot order."""
    try:
        require(
            type(groups) is type(pcm) is type(grid) is dict
            and all(type(rows) is tuple for rows in groups.values()),
            "lp206_input",
        )
        original = bank.fingerprint(groups, pcm)
        require(original == grid and encode(original) == encode(grid), "lp206_grid")
        signals = {}
        paired = {
            suite: tuple(_derive(row, signals) for row in rows)
            for suite, rows in groups.items()
        }
        return paired, signals, bank.fingerprint(paired, signals)
    except (BufferError, *BAD):
        raise Invalid("lp206_input") from None
