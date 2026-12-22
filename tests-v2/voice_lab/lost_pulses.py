"""WK314. Reconstruct the first closed P12 window, including revoked offers.

The caller verifies WK300's two runs and original ceiling. Here one run is
bound to the synthetic manifest again. A closed interval need not have been
submitted or published. Historical reader receipts are matched separately.
"""

from collections import Counter
from dataclasses import asdict

import numpy as np

import bridge_proof_inputs as capture
import closing_ceiling as ceiling
import closing_inputs as evidence
import closing_score as scoring
import experiment as exp
from experiment import require
import function_journey as journey
from hybrid_run import sha
from live_cache import BANKS


def _population(items):
    require(type(items) is list and len(items) == sum(BANKS.values()), "wk314p_count")
    for item in items:
        # Includes the submitted clock and its exact lag relative to closure.
        scoring._identity(item)
        require(not item.issues, "wk314p_attribution")
    evidence._population(items)
    require(
        sum(r.eligible for r in items) == 25
        and Counter(r.origin for r in items if r.cohort == "control")
        == {"ordinary": 180, "new": 60, "unpublished": 742},
        "wk314p_coverage",
    )


def _bind(item, split, key, case):
    # Only FJ references have a WK300 goal. For this sealed population
    # every detected reference was ordinary and every other one was missed.
    label = journey._annotation(case)
    goal = label["goal"] if label["cohort"] == "reference" else None
    cohort = (
        "control" if not case["request"] else "action" if case["action"] else "query"
    )
    require(
        type(case["text"]) is str
        and bool(case["text"].strip())
        and item.split == split == case["split"]
        and item.key == key == case["id"]
        and item.digest == case["sha256"]
        and item.cohort == cohort
        and item.goal == goal
        and item.missed == (goal is not None and item.origin != "ordinary"),
        "wk314p_identity",
    )
    n = case["samples"]
    require(
        all(type(case[k]) is int for k in ("samples", "onset", "end"))
        and 0 <= case["onset"] < case["end"] <= n
        and n % ceiling.STEP == 0,
        "wk314p_marks",
    )
    ceiling.endpoint(asdict(item.window), n // ceiling.STEP)


def _pulse(root, item, case, pcm):
    w = item.window
    if w.close is None:
        return None, None, None
    # Clock indices are one-based. The offer's 24-frame wait is not audio.
    start, end = (w.start - 1) * ceiling.STEP, w.close * ceiling.STEP
    require(
        item.lag == end - case["end"]
        and (
            item.origin != "new"
            or (item.outcome == "missing_start") == (start > case["onset"])
        ),
        "wk314p_alignment",
    )
    raw = evidence.pcm(root, item.split, item.key, item.digest)
    require(type(raw) is bytes and len(raw) == 2 * case["samples"], "wk314p_wave")
    if item.origin == "new":
        evidence.unique(raw, start, end)
    samples = np.frombuffer(raw, "<i2", count=end - start, offset=2 * start)
    encoded = (
        (samples.astype(np.float32) / np.float32(32768))
        .astype("<f4", copy=False)
        .tobytes()
    )
    pin = sha(encoded)
    signal = pcm.setdefault(pin, np.frombuffer(encoded, "<f4"))
    require(
        signal.tobytes() == encoded and np.array_equal(signal * 32768, samples),
        "wk314p_pcm",
    )
    return start, end, pin


def inventory(root, items):
    """Return all 1204 ordered entries and immutable PCM by first occurrence."""
    try:
        _population(items)
        require(root == exp.outside(root) and root.is_dir(), "wk314p_root")
        entries, pcm = [], {}
        for split, size in BANKS.items():
            cases, _ = capture.bank(root / split)
            batch = items[len(entries) : len(entries) + size]
            for item, (key, case) in zip(batch, cases.items(), strict=True):
                _bind(item, split, key, case)
                start, end, pin = _pulse(root, item, case, pcm)
                entries.append(
                    dict(
                        key=key,
                        split=split,
                        cohort=item.cohort,
                        origin=item.origin,
                        goal=item.goal,
                        missed=item.missed,
                        eligible=item.eligible,
                        outcome=item.outcome,
                        reference=case["text"],
                        wave=item.digest,
                        start=start,
                        end=end,
                        clip=pin,
                    )
                )
        return entries, pcm
    except exp.Invalid:
        raise
    except Exception:
        raise exp.Invalid("wk314p_input") from None
