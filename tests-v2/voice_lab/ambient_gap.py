"""FT57-A2. Synthetic counters for the first publishable ambient interval.

Each whole wave starts idle with an empty noise history, a continuous
eligible audience and no wake, follow-up, playback, competing capture or
transport loss. This cannot reconstruct the prior room floor, permissions,
wall clocks, scheduling, delivery or retention. Stop at the first publication
so no post-publication cooldown or continuation is modeled.

Only the first opening gets 14 quiet frames while below ten votes. Reaching
ten restores eight immediately. Every later opening uses eight, including
after a short discard. A gap of 8..13 followed by a new vote while waiting
joins two otherwise separate islands. This is a geometric risk only. Neither
the votes nor the reference establish who spoke, intent or authority.
"""

from collections import deque
from dataclasses import dataclass
from math import sqrt

import numpy as np

import causal_sweep as sweep
from causal_voice import FRAME
from experiment import Invalid
import measure
from name_cover import native_score as f32
from voice_design_capture import BAD
from voice_design_intervals import Inventory, _coverage
from wake_onset_gate import _floor

_LEAD, _MIN, _QUIET, _LONG, _CAP = 6, 10, 8, 14, 150
_MS = 80
_RATIO = f32(1.8)


def _votes(wave, scores):
    # DSP frame_rms sums exact S16 squares in f64, then rounds once.
    # Reshape is a view of the validated, contiguous, read-only input.
    noise = deque(maxlen=125)
    votes = []
    for frame, score in zip(wave.reshape(-1, FRAME), scores, strict=True):
        power = float(np.einsum("i,i->", frame, frame, dtype=np.float64))
        rms = f32(sqrt(power / FRAME))
        if score < 0.2:
            noise.append(rms)
        votes.append(score >= 0.5 and rms >= f32(_floor(noise) * _RATIO))
    return votes


@dataclass(slots=True)
class _Observation:
    # Half-open frame indices and frame count at the publication decision.
    clip: tuple[int, int, int] | None = None
    capped: bool = False
    discarded: int = 0
    eof_hits: int = 0
    first_decision: int | None = None
    extended_at: int | None = None
    bridges: int = 0
    first_resume: int | None = None
    last_resume: int | None = None


def _first(votes, *, shadow):
    out = _Observation()
    start = None
    for i, vote in enumerate(votes):
        if start is None:
            if not vote:
                continue
            start = max(0, i - _LEAD)
            hits = quiet = 0
        if vote:
            if quiet >= _QUIET:
                out.bridges += 1
                if out.first_resume is None:
                    out.first_resume = i
                out.last_resume = i
            hits += 1
            quiet = 0
        else:
            quiet += 1
        end = i + 1
        limit = _LONG if shadow and not out.discarded and hits < _MIN else _QUIET
        if quiet < limit and end - start < _CAP:
            if quiet == _QUIET and out.extended_at is None:
                out.extended_at = end
            continue
        if not out.discarded:
            out.first_decision = end
        if hits >= _MIN:
            out.clip = start, end - quiet, end
            out.capped = quiet < _QUIET
            return out
        out.discarded += 1
        start = None
    if start is not None:
        out.eof_hits = hits
    return out


def _summary(ids, waves, rows):
    geometry = {}
    delays = []
    total = 0
    for i in ids:
        if rows[i].clip is None:
            continue
        lo, hi, observed = rows[i].clip
        _, left, right = waves[i]
        geometry[i] = _coverage(lo * FRAME, hi * FRAME, left, right)
        delays.append((observed * FRAME - right) / 16)
        total += hi - lo
    published = set(geometry)
    start = {i for i, g in geometry.items() if g["samples"] and not g["lost_start"]}
    end = {i for i, g in geometry.items() if g["samples"] and not g["lost_end"]}
    capped = {i for i in published if rows[i].capped}
    discarded = {i for i in ids if rows[i].discarded}
    eof = {i for i in ids if rows[i].eof_hits}
    sets = dict(
        published=published,
        first_complete=start & end,
        first_confirmed_complete=(start & end) - capped,
        first_covers_start=start,
        first_covers_end=end,
        eof_uncertain=eof,
    )
    return (
        dict(
            **{k: len(v) for k, v in sets.items()},
            none=len(ids - published),
            no_vote=len(ids - published - eof - discarded),
            only_discards=len(discarded - published - eof),
            discarded_segments=sum(rows[i].discarded for i in ids),
            published_after_discard=len(published & discarded),
            eof_below_minimum=sum(rows[i].eof_hits < _MIN for i in eof),
            eof_waiting_for_quiet=sum(rows[i].eof_hits >= _MIN for i in eof),
            first_capped=len(capped),
            first_disjoint=sum(not g["samples"] for g in geometry.values()),
            first_pcm_seconds=total * _MS / 1000,
            first_delay_ms=measure.percentiles(delays, signed=True),
            first_lost_start_ms=measure.percentiles(
                [g["lost_start"] / 16 for g in geometry.values()]
            ),
            first_lost_end_ms=measure.percentiles(
                [g["lost_end"] / 16 for g in geometry.values()]
            ),
        ),
        sets,
        geometry,
    )


def _extension(ids, waves, rows, complete):
    touched = {i for i in ids if rows[i].extended_at is not None}
    joined = {i for i in touched if rows[i].bridges}
    # An extension can still be discarded. Do not attribute a later
    # publication to that first attempted join.
    sent = {i for i in joined if rows[i].clip and not rows[i].discarded}
    outside = 0
    wait, censored, decision, pending = [], [], [], []
    for i in touched:
        o = rows[i]
        peaks, left, right = waves[i]
        at = o.extended_at
        if o.first_resume is not None:
            wait.append((o.first_resume + 1 - at) * _MS)
            # The active envelope must overlap votes on both sides of
            # every bridge, including the first and last in a chain.
            if i in sent and not (
                left < (at - _QUIET) * FRAME and right > o.last_resume * FRAME
            ):
                outside += 1
        elif o.first_decision is not None:
            wait.append((o.first_decision - at) * _MS)
        else:
            censored.append((len(peaks) - at) * _MS)
        if o.first_decision is None:
            pending.append((len(peaks) - at) * _MS)
        else:
            decision.append((o.first_decision - at) * _MS)
    return dict(
        opportunities=len(touched),
        joined=len(joined),
        bridges=sum(rows[i].bridges for i in joined),
        joined_published=len(sent),
        joined_complete=len(sent & complete),
        joined_outside_active=outside,
        joined_discarded=sum(rows[i].discarded > 0 for i in joined),
        joined_uncertain=sum(rows[i].first_decision is None for i in joined),
        added_wait_ms=measure.percentiles(wait),
        wait_censored_ms=measure.percentiles(censored),
        first_decision_delta_ms=measure.percentiles(decision),
        decision_censored_ms=measure.percentiles(pending),
    )


def _group(ids, waves, before, after):
    readable = ids.intersection(waves)
    baseline, prior, a = _summary(readable, waves, before)
    shadow, current, b = _summary(readable, waves, after)
    paired = {}
    for key, old in prior.items():
        new = current[key]
        paired[key] = dict(
            both=len(old & new),
            lost=len(old - new),
            gained=len(new - old),
            neither=len(readable - old - new),
        )
    common = prior["published"] & current["published"]
    delta = [(after[i].clip[2] - before[i].clip[2]) * _MS for i in common]
    paired.update(
        first_publication_delta_ms=measure.percentiles(delta, signed=True),
        earlier=sum(t < 0 for t in delta),
        later=sum(t > 0 for t in delta),
        same_time=sum(t == 0 for t in delta),
        less_covered=sum(a[i]["samples"] > b[i]["samples"] for i in common),
        more_covered=sum(a[i]["samples"] < b[i]["samples"] for i in common),
    )
    return dict(
        scheduled=len(ids),
        failed=len(ids) - len(readable),
        readable=len(readable),
        baseline=baseline,
        shadow=shadow,
        paired=paired,
        extension=_extension(readable, waves, after, current["first_complete"]),
    )


def report(inv: Inventory, scores) -> dict:
    """Count mirrored slots once. A missing wave never enters a paired cell.

    Each arm's 'none' partitions into no_vote, only_discards and eof_uncertain.
    A capped publication is eligible geometry but lacks confirmed quiet.
    Delay uses the end of the observed frame minus the active reference end.
    Signed paired differences use shadow minus baseline. Added wait runs
    from the first postponed discard to a new vote or closure. First decision
    includes any resumed speech. Censored durations are lower bounds at EOF.
    Joined counts refer to waves, bridges to individual pauses. A published
    join lies outside the active span if it bridges at least one gap without
    reference overlap on both adjacent voiced frames.
    """
    try:
        cases, waves = sweep._aligned(inv, scores)
    except BAD:
        raise Invalid("ft57a_input") from None
    before, after = {}, {}
    for i, (values, _, _) in waves.items():
        votes = _votes(inv.slots[i][3], values)
        before[i] = _first(votes, shadow=False)
        after[i] = _first(votes, shadow=True)

    def groups(ids):
        requests = {i for i in ids if cases[i]["request"]}
        off = {i for i in requests if cases[i]["goal"] == "f02"}
        return {
            name: _group(subset, waves, before, after)
            for name, subset in dict(
                all=ids,
                request=requests,
                control=ids - requests,
                off_local=off,
                off_literal={i for i in off if cases[i]["cohort"] == "reference"},
            ).items()
        }

    ids = set(range(len(cases)))
    design = {i for i in ids if cases[i]["split"] == "design"}
    return dict(
        schema="nexa-synthetic-ft57a-v1",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        slots=len(scores),
        readable_slots=2 * len(waves),
        model=dict(
            isolated_no_wake=True,
            prior_noise_available=False,
            first_publication_only=True,
            frame_ms=_MS,
            lead_frames=_LEAD,
            minimum_votes=_MIN,
            cap_frames=_CAP,
            quiet_frames=_QUIET,
            first_short_quiet_frames=_LONG,
        ),
        **groups(ids),
        design=groups(design),
        evaluation=groups(ids - design),
    )
