"""RT55-I. Fixed synthetic REVIEW schedule before either diagnostic is read.

Use only VD54-A's original first publications. The other synthesis order
must reproduce each position and is never an extra example or a substitute.
Within each voice and near/far cell take two requests and two controls, in
the families below. For evaluation voices the local request must be the
literal f02 reference. Rank by least repeated script, then least repeated
expected direction, then SHA-256 of the fixed namespace and slot number.
Neither audio content nor any reader's output participates in that ranking.
This deliberately stratified diagnostic does not estimate population rates.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from experiment import Invalid, require
from hybrid_run import encode, sha
from voice_design_adapter import label
from voice_design_bank import _decode
from voice_design_intervals import Inventory
from voice_design_mix import FRAME, PROFILES
from voice_design_pass import CORE, EXTRA, SLOTS
from voice_design_words import _grid

_HALF = SLOTS // 2
_PLAN = {
    "v0": ("local", "setting", "payment", "prohibition"),
    "v1": ("local", "room", "quoted", "withdrawal"),
    "v2": ("local", "room", "payment", "prohibition"),
}


@dataclass(frozen=True, slots=True)
class Sample:
    slot: int
    key: str
    group: str
    request: bool
    audio: bytes = field(repr=False)

    @property
    def samples(self) -> int:
        return len(self.audio) // 4


def _array(x, key):
    require(
        type(x) is np.ndarray
        and x.dtype == np.dtype("<f4")
        and x.dtype.metadata is None
        and x.ndim == 1
        and x.flags.c_contiguous
        and not x.flags.writeable
        and type(key) is str
        and sha(x) == key,
        "rt55i_pcm",
    )


def _crop(inv, pcm, views, i):
    _, _, _, wave, marks = inv.slots[i]
    event = inv.arms[0][i]
    whole, key = views["whole"][i], views["a"][i]
    if (i % _HALF) // 2 in (45, 72):
        require(wave is event is whole is key is None, "rt55i_hole")
        return None

    _array(wave, whole)
    require(
        type(marks["samples"]) is int
        and marks["samples"] == wave.size
        and event["id"] == label(i)
        and event["sha256"] == marks["sha256"]
        and type(event["clips"]) is list,
        "rt55i_capture",
    )
    if not event["clips"]:
        require(key is None, "rt55i_missing")
        return None
    clip = event["clips"][0]
    start, end = clip["start"], clip["end"]
    require(
        type(start) is type(end) is int
        and 0 <= start < end <= wave.size
        and start % FRAME == 0
        and sha(wave[start:end]) == key,
        "rt55i_interval",
    )
    x = pcm[key]
    _array(x, key)
    # Byte equality after the round trip also rejects negative zero. Never
    # requantize an input to make it eligible for this schedule.
    require(
        np.isfinite(x).all()
        and -1 <= x.min()
        and x.max() < 1
        and _decode((x * 32768).astype("<i2").tobytes()).tobytes() == x.tobytes(),
        "rt55i_s16",
    )
    return start, end


def _eligible(inv, pcm, views):
    require(
        type(inv) is Inventory
        and inv.proof["synthetic_only"] is inv.proof["repeats_match"] is True
        and inv.proof["views_sha256"] == sha(encode(inv.views))
        and type(pcm) is type(views) is dict
        and set(views) == set(CORE + EXTRA)
        and all(type(v) is list and len(v) == SLOTS for v in views.values())
        and {name: views[name] for name in CORE} == inv.views
        and set(inv.pcm) == {k for v in inv.views.values() for k in v if k is not None}
        and set(pcm) == {k for v in views.values() for k in v if k is not None}
        and len(inv.arms[0]) == SLOTS,
        "rt55i_inventory",
    )
    # VD54-I normally carries the same immutable arrays through matrix().
    # Accept a byte-identical copy, never a replacement hidden under its key.
    for key, original in inv.pcm.items():
        if pcm[key] is not original:
            _array(original, key)
            _array(pcm[key], key)
    blank = [None] * SLOTS
    rows = list(_grid(inv.slots, blank, blank))
    intervals = [_crop(inv, pcm, views, i) for i in range(SLOTS)]
    for column, count in ((views["whole"], 236), (views["a"], 198)):
        first = [k for k in column[:_HALF] if k is not None]
        require(
            column[:_HALF] == column[_HALF:] and len(first) == len(set(first)) == count,
            "rt55i_replicas",
        )
    require(intervals[:_HALF] == intervals[_HALF:], "rt55i_geometry")

    eligible = defaultdict(list)
    counts = Counter()
    for i, interval in enumerate(intervals[:_HALF]):
        if interval is None or not 5120 <= interval[1] - interval[0] <= 64000:
            continue
        case, _, profile, _ = rows[i]
        counts[case["request"]] += 1
        if case["voice"] != "v0" and case["family"] == "local":
            if case["goal"] != "f02" or case["cohort"] != "reference":
                continue
        eligible[case["voice"], profile, case["family"]].append(i)
    require(counts == {True: 87, False: 59}, "rt55i_coverage")
    return eligible


def select(inv: Inventory, pcm: dict, views: dict) -> tuple[Sample, ...]:
    """Consume the three in-memory outputs of verified VD54-I with extended=True."""
    try:
        eligible = _eligible(inv, pcm, views)
    except (KeyError, TypeError, AttributeError, IndexError, ValueError, OverflowError):
        raise Invalid("rt55i_inventory") from None
    chosen = []
    scripts, directions = Counter(), Counter()

    def rank(i):
        case = inv.slots[i][0]
        return (
            scripts[case["id"]],
            directions[case["expected"]],
            sha(encode(["rt55-i", i])),
        )

    for voice, families in _PLAN.items():
        for profile in PROFILES:
            for family in families:
                options = eligible[voice, profile, family]
                require(options, "rt55i_stratum")
                i = min(options, key=rank)
                case = inv.slots[i][0]
                scripts[case["id"]] += 1
                directions[case["expected"]] += 1
                key = views["a"][i]
                chosen.append(
                    Sample(i, key, family, case["request"], pcm[key].tobytes())
                )
    require(len(chosen) == 24 and sum(s.request for s in chosen) == 12, "rt55i_balance")
    return tuple(sorted(chosen, key=lambda s: s.slot))
