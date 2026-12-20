"""WN15. Typed, memory-only values between the synthetic readers and scorer.

No object here is a service input. Never serialize the source transcript
or PCM into an experiment record. Compare wave keys in canonical bank order.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Wave:
    index: int  # position in dict order of the original bank, even for subsets
    expected: str | None  # on_light, off_light, on_desk, off_desk, or None
    literal: bool  # literal and expected == off_light identifies local OFF
    control: bool  # no legitimate request; excludes variants and other requests
    status: str  # unpublished | unlocated | complete | partial
    cut: bool  # published warning, independent of annotated coverage
    samples: int  # original first publication size at 16 kHz (0 if unpublished)
    pcm_sha256: str | None  # None if unpublished; keep the pub hash if unlocated
    first: str | None = field(repr=False)  # None if no bound RPC, "" for empty
    slot: int | None  # slot even outside duration; None for no unique window


@dataclass(frozen=True, slots=True)
class Bank:
    # Forward and reverse observations sorted by Wave.index. Deduplicate
    # only byte-identical located windows. Include out-of-range ones too.
    forward: list[Wave] = field(repr=False)
    reverse: list[Wave] = field(repr=False)
    slots: list[tuple[str, int]]  # (pcm_sha256, samples), lexicographically sorted
    pcm: list = field(repr=False)  # immutable 1-D little-endian f32 NumPy arrays
    seal: str  # semantic digest of both observations, slots, input receipts
