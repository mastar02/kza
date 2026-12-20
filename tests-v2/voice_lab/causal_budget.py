"""FT56-VA. Synthetic voice coverage with a causal pause budget.

Validate both passes of the whole-wave grid before scoring one split. Each
available position counts once, including a wave with no detections. Use
only design until the policy is frozen. Evaluation requires an explicit
request. No output authorizes a wake, recognition or physical action.
"""

from collections.abc import Iterable
from itertools import product

import causal_sweep as sweep
import causal_voice as voice
from experiment import Invalid, require
import measure
from voice_design_capture import BAD
from voice_design_intervals import Inventory

_HITS = (12, 16, 20, 24, 80)
_FAST = (6, 8, 10, 14)
_LEAD, _QUIET, _KEEP = 6, 14, 4
_FRAME = voice.FRAME
_PER_MS = 16


def intervals(
    scores: Iterable[float], *, minimum_hits: int = 16, fast_quiet: int = 8
) -> tuple[tuple[int, int, bool, int], ...]:
    """Return (start, stop, closed, observed) in half-open PCM samples.

    Count both opening votes and later hits, excluding the prefix. The
    fourth coordinate is the end of the confirming frame, or the observed
    stop for an uncertain clip. A closed interval wins at the cap or EOF.
    """
    if not (
        type(minimum_hits) is type(fast_quiet) is int
        and minimum_hits in _HITS
        and fast_quiet in _FAST
    ):
        raise ValueError("ft56va_policy")
    values = tuple(voice._scores(scores))
    clips = []
    first = start = None
    floor = hits = quiet = 0
    for i, score in enumerate(values):
        positive = score >= 0.5
        if start is None:
            if not positive:
                continue
            if first is None or i - first > 2:
                first = i
                continue
            start = max(floor, first - _LEAD)
            first = None
            hits = 1  # First opening vote. Count the second below.
        if positive:
            hits += 1
            quiet = 0
        else:
            quiet += 1
        end = i + 1
        closed = quiet == (fast_quiet if hits >= minimum_hits else _QUIET)
        if closed or end - start == voice._LIMIT:
            floor = end - quiet + _KEEP if closed else end
            clips.append((start * _FRAME, floor * _FRAME, closed, end * _FRAME))
            start = None
    if start is not None:
        stop = len(values) * _FRAME
        clips.append((start * _FRAME, stop, False, stop))
    return tuple(clips)


def _reference(scores):
    clips = voice.intervals(scores, lead=_LEAD, quiet_frames=_QUIET, keep=_KEEP)
    wait = (_QUIET - _KEEP) * _FRAME
    return tuple((lo, hi, c, hi + wait if c else hi) for lo, hi, c in clips)


def _first(ids, waves, clips):
    first = {i: clips[i][0] for i in ids if clips[i]}
    complete = {
        i
        for i, (lo, hi, _, _) in first.items()
        if lo <= waves[i][1] and hi >= waves[i][2]
    }
    confirmed = {i for i, span in first.items() if span[2]}
    delay = {i: (span[3] - waves[i][2]) / _PER_MS for i, span in first.items()}
    return delay, dict(
        first_complete=complete,
        first_confirmed_complete=complete & confirmed,
        first_uncertain=first.keys() - confirmed,
    )


def _group(ids, waves, clips, reference):
    readable = ids.intersection(waves)
    # Reuse the exact geometric and PCM denominators. Replace the three
    # fixed-wait distributions using the observed end of each first clip.
    triples = {i: tuple(span[:3] for span in clips[i]) for i in readable}
    result = sweep._group(ids, waves, triples, 0)
    before, old = _first(readable, waves, reference)
    after, new = _first(readable, waves, clips)
    for name, subset in (
        ("first", after.keys()),
        ("first_confirmed", after.keys() - new["first_uncertain"]),
        ("first_confirmed_complete", new["first_confirmed_complete"]),
    ):
        result[name + "_delay_ms"] = measure.percentiles(
            [after[i] for i in subset], signed=True
        )
    paired = {}
    for name, a in old.items():
        b = new[name]
        paired[name] = dict(
            both=len(a & b),
            lost=len(a - b),
            gained=len(b - a),
            neither=len(readable - a - b),
        )
    common = old["first_confirmed_complete"] & new["first_confirmed_complete"]
    saved = [before[i] - after[i] for i in common]
    paired.update(
        first_confirmed_complete_saved_ms=measure.percentiles(saved, signed=True),
        first_confirmed_complete_faster=sum(ms > 0 for ms in saved),
        first_confirmed_complete_same=sum(ms == 0 for ms in saved),
        first_confirmed_complete_slower=sum(ms < 0 for ms in saved),
    )
    return dict(result, paired=paired)


def report(inv: Inventory, scores, *, split: str = "design") -> dict:
    """Compare twenty policies with 6/14/4, using 480 mirrored score vectors.

    Slot counts include both passes of the requested split. Group counts
    merge mirrors. A paired outcome partitions readable waves only. Positive
    savings mean an earlier confirmed, complete first clip on the same wave.
    A later clip cannot repair the first in this comparison.
    """
    require(type(split) is str and split in ("design", "evaluation"), "ft56va_split")
    try:
        cases, sources = sweep._aligned(inv, scores)
    except BAD:
        raise Invalid("ft56va_input") from None
    ids = {i for i, case in enumerate(cases) if case["split"] == split}
    waves = {i: row for i, row in sources.items() if i in ids}
    requests = {i for i in ids if cases[i]["request"]}
    off = {i for i in requests if cases[i]["goal"] == "f02"}
    groups = dict(
        all=ids,
        request=requests,
        control=ids - requests,
        off_local=off,
        off_literal={i for i in off if cases[i]["cohort"] == "reference"},
    )
    reference = {i: _reference(row[0]) for i, row in waves.items()}

    def score(clips, **policy):
        return dict(
            lead=_LEAD,
            quiet_frames=_QUIET,
            keep=_KEEP,
            **policy,
            **{
                name: _group(subset, waves, clips, reference)
                for name, subset in groups.items()
            },
        )

    presets = []
    for hits, fast in product(_HITS, _FAST):
        policy = dict(minimum_hits=hits, fast_quiet=fast)
        clips = {i: intervals(row[0], **policy) for i, row in waves.items()}
        presets.append(score(clips, **policy))
    return dict(
        schema="nexa-synthetic-ft56va-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        split=split,
        slots=2 * len(ids),
        readable_slots=2 * len(waves),
        baseline=score(reference),
        presets=presets,
    )
