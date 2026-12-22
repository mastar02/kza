"""WK300. Eligibility at a native endpoint, including subsequent cancellations."""

from collections import Counter
from dataclasses import dataclass
from itertools import groupby
from math import ceil
from typing import get_args

import bridge_proof as proof
import bridge_proof_inputs as capture
from experiment import require
from function_journey_types import Goal

STEP = capture.FRAME
TAIL = 24
SAMPLES_PER_MS = 16
GOALS = get_args(Goal)


@dataclass(frozen=True)
class Window:
    start: int | None
    close: int | None
    submitted: int | None


def endpoint(raw, frames):
    require(
        type(raw) is dict
        and raw.keys() == {"start", "close", "submitted"}
        and type(frames) is int
        and frames > 0
        and all(t is None or type(t) is int and 1 <= t <= frames for t in raw.values()),
        "wk300_clock",
    )
    w = Window(**raw)
    require(
        (w.close is None or w.start is not None and w.start < w.close)
        and (
            w.submitted is None or w.close is not None and w.submitted == w.close + TAIL
        ),
        "wk300_order",
    )
    return w


@dataclass(frozen=True)
class Sample:
    split: str
    key: str
    digest: str
    cohort: str
    origin: str
    goal: str | None
    missed: bool
    window: Window
    lag: int | None
    output_lag: int | None
    outcome: str
    issues: tuple[str, ...]

    @property
    def eligible(self):
        return (
            self.goal in GOALS
            and self.missed
            and self.cohort in ("action", "query")
            and self.origin == "new"
            and self.outcome == "timely"
            and not self.issues
        )


def _check_ordinary(current, trial, clock):
    """Compare individual publications in order, excluding Parakeet cost only."""
    old, new = current["clips"], trial["clips"]
    issues = set()
    if len(old) > 1 or len(new) > 1:
        issues.add("multiple")
    if old:
        if list(map(proof.signature, old)) != list(map(proof.signature, new)):
            issues.add("ordinary_changed")
        extra = None
    else:
        extra = new[0] if len(new) == 1 else None

    if extra is not None:
        if (
            clock.submitted is None
            or extra["kind"] != 5
            or extra["start"] != (clock.start - 1) * STEP
            or extra["end"] != clock.close * STEP
            or not extra["shadow"].strip()
            or not extra["solo"]
            or extra["command_tail"] != "quiet"
            or extra["leading_speech_cut"]
        ):
            issues.add("unverified_extra")

    # The offer precedes queue admission. Count it separately, including
    # cases that are revoked later. Never credit offers as publications.
    for k in capture.COUNTERS:
        delta = trial[k] - current[k]
        expected = 0
        if k in ("detected", "selected"):
            expected = int(clock.submitted is not None)
        if k == "dropped":
            expected = int(clock.submitted is not None) - int(extra is not None)
        if delta != expected:
            issues.add("counter_" + k)
    return extra is not None, issues


def sample(case, old, reference, current, trial, clock):
    """Use native sample boundaries, never the onset of a detector peak."""
    extra, issues = _check_ordinary(current, trial, clock)
    if bool(current["clips"]) != (old["origin"] == "ordinary"):
        issues.add("baseline_slot_changed")
    if extra != (old["origin"] == "new"):
        issues.add("probe_slot_changed")
    if trial["clips"] and proof.signature(trial["clips"][0]) != old["clip_sha256"]:
        issues.add("historical_clip_changed")

    lag = None if clock.close is None else clock.close * STEP - case["end"]
    offered = None if clock.submitted is None else clock.submitted * STEP - case["end"]
    if clock.start is None:
        reason = "no_start"
    elif clock.close is None:
        reason = "no_close"
    elif current["clips"]:
        reason = "occupied"
    elif clock.submitted is None:
        reason = "cancelled"
    elif not extra:
        reason = "unpublished"
    elif (clock.start - 1) * STEP > case["onset"]:
        reason = "missing_start"
    elif lag < 0:
        reason = "missing_end"
    elif lag > 1600 * SAMPLES_PER_MS:
        reason = "late"
    else:
        reason = "timely"
    goal, missed = (None, False) if reference is None else reference
    return Sample(
        case["split"],
        case["id"],
        case["sha256"],
        old["cohort"],
        old["origin"],
        goal,
        missed,
        clock,
        lag,
        offered,
        reason,
        tuple(sorted(issues)),
    )


def latency(samples):
    """Nearest rank in samples. Convert to milliseconds only at the end."""
    t = sorted(samples)
    if not t:
        return {"n": 0}
    return {
        "n": len(t),
        **{
            f"p{p}_ms": t[ceil(len(t) * p / 100) - 1] / SAMPLES_PER_MS
            for p in (50, 95, 99)
        },
    }


def counts(items):
    total = len(items)
    closed = [r for r in items if r.window.close is not None]
    sent = [r for r in closed if r.window.submitted is not None]
    eligible = [r for r in items if r.eligible]
    return dict(
        total=total,
        started=sum(r.window.start is not None for r in items),
        closed=len(closed),
        offered=len(sent),
        outcomes=dict(sorted(Counter(r.outcome for r in items).items())),
        attribution_errors=sum(bool(r.issues) for r in items),
        eligible=len(eligible),
        by_800_ms=sum(r.lag <= 800 * SAMPLES_PER_MS for r in eligible),
        local_off=sum(r.goal == "f02" for r in eligible),
        closure=latency(r.lag for r in eligible),
        offer=latency(r.output_lag for r in eligible),
    )


def groups(items, attr):
    def key(item):
        return getattr(item, attr)

    return {k: counts(list(rows)) for k, rows in groupby(sorted(items, key=key), key)}


def ceiling(items, drifts):
    """Test the pre-fit opportunity only. Even cancelled controls must be scored later."""
    require(
        len({r.key for r in items}) == len(items)
        and all(
            type(r.missed) is bool
            and (
                (not r.missed and r.goal is None)
                or (r.goal in GOALS and r.cohort in ("action", "query"))
            )
            for r in items
        ),
        "wk300_reference_keys",
    )
    require(type(drifts) is int and drifts >= 0, "wk300_drift")
    references = [r for r in items if r.goal is not None]
    lost = [r for r in references if r.missed]
    possible = counts(lost)
    veto = Counter(flag for r in items for flag in r.issues)
    if drifts:
        veto["replay_drift"] = drifts
    if possible["eligible"] < 5:
        veto["insufficient"] = 5 - possible["eligible"]
    if not possible["local_off"]:
        veto["no_local_off"] = 1
    return dict(
        production_authorized_by_report=False,
        training_permitted=not bool(veto),
        veto=dict(sorted(veto.items())),
        all=counts(items),
        references=counts(references),
        missing=possible,
        missing_by_goal=groups(lost, "goal"),
        missing_by_split=groups(lost, "split"),
        cohorts=groups(items, "cohort"),
        origins=groups(items, "origin"),
    )
