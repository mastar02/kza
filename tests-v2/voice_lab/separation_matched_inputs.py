"""SS140-I. Read the original synthetic mixture at SS132's first extra interval.

The separator supplied both boundaries. Replaying those coordinates on the
mixture is a retrospective comparison, not a native publication or permission.
No recognition, reference-based selection or signal processing runs here.
"""

from pathlib import Path

import numpy as np

from experiment import Invalid, require
from fresh_waves import _wav
from hybrid_run import encode, sha
import separation_rescue_inputs as src
import separation_rescue_words as words


def _matched(slots, views, rows, data):
    cases, clips, filtered, inventory = data
    arm = inventory["arm"]
    keys = list(clips)
    require(
        keys == inventory["additional"] == [k for k in cases if k in clips]
        and len(keys) == words.REFERENCES[arm][1]
        and all(inventory["baseline_flags"][k]["publications"] == 0 for k in keys),
        "ss140_population",
    )
    matrix = src.fresh.matrix.cases()
    jobs = []
    for key, _, raw in words.plan(filtered, keys, arm, inventory["wave_sha256"]):
        case = cases[key]
        i = case["slot"]
        require(case["id"] == key == src.fresh.label(i), "ss140_position")
        source, x, marks = slots[i]
        require(
            encode(source) == encode(matrix[i // 4])
            and case["source_id"] == source["id"]
            and case["profile"] == marks["profile"] == src.fresh.PROFILES[i % 4]
            and marks["status"] == "ok"
            and type(marks["slot"]) is int
            and marks["slot"] == i,
            "ss140_position",
        )
        # VD86 decodes into a read-only ndarray that can own its memory.
        # _wav checks the S16 payload hash and bit-exact f32 round trip.
        # The other digest covers the full WAV, including its RIFF header.
        require(
            type(x) is np.ndarray
            and x.dtype.metadata is None
            and x.flags.c_contiguous
            and not x.flags.writeable
            and sha(_wav(x, marks)) == marks["sha256"],
            "ss140_original",
        )
        clip = clips[key]
        start, end = clip["start"], clip["end"]
        require(
            encode(clip) == encode(rows[i]["clips"][0])
            and type(start) is type(end) is int
            and 0 <= start < end <= x.size
            and 4 * (end - start) == len(raw)
            and views[i][start:end].tobytes() == raw,
            "ss140_interval",
        )
        # Preserve even a half-frame endpoint at the cap. Only the job owns
        # an immutable byte copy of its exact interval, never the full slot.
        jobs.append((key, arm, np.frombuffer(x[start:end].tobytes(), dtype="<f4")))
    hashes = {k: sha(x.base) for k, _, x in jobs}
    schedule = words.plan(jobs, keys, arm, hashes)
    receipt = dict(
        schema="nexa-ss140-inputs-v1",
        arm=arm,
        anchor=inventory["anchor"],
        inventory_sha256=sha(encode(inventory)),
        wave_sha256=hashes,
        schedule_sha256=sha(
            encode([(k, a, hashes[k], len(raw) // 4) for k, a, raw in schedule])
        ),
    )
    return jobs, receipt


def load(root: Path, arm, anchor):
    """Return the original SS132 tuple, matched mixture jobs and their receipt."""
    try:
        require(
            type(arm) is str
            and arm in src.ARMS
            and type(anchor) is str
            and anchor == words.REFERENCES[arm][0]
            and src.BASE == words.BASE,
            "ss140_reference",
        )
        slots, events, views, rows, result = src._rebuild(root, arm, anchor)
        cases, clips, filtered, flags, counts = src._select(
            arm, slots, events, views, rows
        )
        inventory = src._inventory(
            arm, anchor, result, cases, clips, filtered, flags, counts
        )
        data = cases, clips, filtered, inventory
        jobs, receipt = _matched(slots, views, rows, data)
        return data, jobs, receipt
    except (
        KeyError,
        TypeError,
        IndexError,
        ValueError,
        OSError,
        AttributeError,
        ArithmeticError,
        RecursionError,
    ):
        raise Invalid("ss140_inputs") from None
