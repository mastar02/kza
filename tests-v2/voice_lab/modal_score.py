"""LQ1-B. Apply the TR1 observations to one complete, sealed LQ1 grid."""

import modal_reserve as lq
import speaker_score as ks2
import transition_score as tr
from experiment import Invalid, require


def _grid(manifest):
    require(type(manifest) is dict and len(manifest) == 288, "lq1_count")
    # grid authenticates the fixed recipe. The generator also validates each
    # row here, while piece reuse and unique wave hashes span multiple rows.
    pairs = lq.recipe()["pairs"]
    waves, lengths = set(), {}
    for (key, row), case in zip(manifest.items(), lq.grid(), strict=True):
        require(type(key) is str and key == case["id"], "lq1_order")
        lq._check_row(case, row)
        digest = row["sha256"]
        require(digest not in waves, "lq1_reuse")
        waves.add(digest)
        sizes = row["first_end"] - row["onset"], row["end"] - row["second_start"]
        for text, n in zip(lq.parts(case["item"], pairs), sizes, strict=True):
            piece = case["voice_index"], text
            require(lengths.setdefault(piece, n) == n, "lq1_piece_length")


def summarize(manifest, capture, reads, receipts, *, initial, profile):
    """Score a single state and mock profile, including all 288 cases."""
    try:
        _grid(manifest)
        before, projected = tr._project(receipts, initial, profile)
        canonical = ks2._validate_evidence(manifest, capture, reads, projected, profile)
        cases, details = tr._waves(
            manifest, capture, reads, receipts, (before, projected, canonical)
        )
        return tr._report(manifest, cases, details, initial, profile) | {
            "schema": "lq1-score-v1"
        }
    except (
        Invalid,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        IndexError,
        OverflowError,
        RecursionError,
        OSError,
    ):
        raise ValueError("invalid_lq1_evidence") from None
