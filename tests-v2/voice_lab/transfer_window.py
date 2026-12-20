"""FT58-C. Compare first-interval opportunities on a shared BA1 frame clock.

Use transfer_timing's half-open horizon and all raw primary OR bank crossings.
A pre-roll hit must wait for the second VAD hit. P12 never votes. Count it
only when the same window lacks a primary or bank pulse. No text, annotation
or subsequent interval selects evidence. Coverage uses synthetic render
boundaries. negative_control follows rate_views' lexical negations.
by_control keeps withdrawals, including cancellation alone, separate.

'changes' is paired short -> pause on scheduled waves. A gain/loss carries
counts of distinct (split, script ordinal), normalized scripts, voices and
voice/position pairs. These supports can overlap across conditions. Exclusive
pulse reasons partition the waves with a pulse on just one side, even when
both extra margins contain multiple hits. Extra frame counts also include
unshared ticks on waves with other, shared ticks. No authorization follows
from silence, a raw crossing or a confirmed VAD closure.
"""

from typing import NamedTuple

from experiment import Invalid, require
from hybrid_run import encode, sha
import measure
import rate_views
import transfer_timing as timing
from voice_design_capture import BAD

# Proper prefixes matching complete action formulas in FJ1. Fix the positions
# before evaluating the acoustic traces, including non-negative qualifiers.
_RISK = {("holdout", 24), *(("guard", i) for i in (15, 16, 18, 19, 22))}
_EDGES = ("start", "end", "no_interval")


def _position(case):
    return case["split"], int(case["id"].split("-")[2])


def risk_prefix(case):
    """The 68 controls sharing an initial complete action with a request."""
    return not case["request"] and _position(case) in _RISK


class _Window(NamedTuple):
    start: int
    until: int
    hits: frozenset[int]
    probe_only: bool


def _window(parts, event, seq):
    if event is None:
        return None
    start = parts[0]["start"] // timing.F
    ticks = range(start, event.until)
    hits = frozenset(
        i
        for i in ticks
        if seq[i].primary >= timing.PRIMARY_MIN or seq[i].bank >= timing.BANK_MIN
    )
    at = max(event.open_at, min(hits) + 1) if hits else None
    require(event.pulse_at() == at, "ft58c_pulse")
    probe = not hits and any(seq[i].probe >= timing.PROBE_MIN for i in ticks)
    return _Window(start, event.until, hits, probe)


def _edge(tick, other):
    if other is None:
        return "no_interval"
    # Inside the intersection the same absolute tick must be shared.
    require(tick < other.start or tick >= other.until, "ft58c_overlap")
    return "start" if tick < other.start else "end"


def _conditions(rows, column, events, windows):
    first = {i for i, w in enumerate(windows) if w is not None}
    pulse = {i for i in first if windows[i].hits}
    closed = {i for i in first if events[i].closed_at is not None}
    late = {i for i in first if column[i][0]["start"] > rows[i]["onset"]}
    missing_end = {i for i in first if column[i][0]["end"] < rows[i]["end"]}
    # A closure exactly at the exclusive render end has already waited
    # through the whole render. An uncertain EOF/cap supplies no closure.
    premature = {
        i
        for i in missing_end & closed
        if events[i].closed_at * timing.F < rows[i]["end"]
    }
    complete = first - late - missing_end
    return dict(
        first=first,
        closed=closed,
        unclosed=first - closed,
        pulse=pulse,
        pulse_closed=pulse & closed,
        pulse_unclosed=pulse - closed,
        probe_only={i for i in first if windows[i].probe_only},
        late_start=late,
        end_missing=missing_end,
        discarded_after_wait=(missing_end & closed) - premature,
        premature=premature,
        end_missing_unclosed=missing_end - closed,
        complete=complete,
        complete_closed=complete & closed,
        pulse_complete_closed=pulse & complete & closed,
    )


def _compare(cases, views, frames):
    aligned = timing.align(cases, views, frames)
    rows = list(cases.values())
    windows, conditions = {}, {}
    for name, events in aligned.items():
        column = views[name]
        windows[name] = [
            _window(parts, e, seq)
            for parts, e, seq in zip(column, events, frames.values(), strict=True)
        ]
        conditions[name] = _conditions(rows, column, events, windows[name])

    short, pause = conditions["short"], conditions["pause"]
    a, b = windows["short"], windows["pause"]
    pairs = short["pulse"] & pause["pulse"]
    common = {i: a[i].hits & b[i].hits for i in pairs}
    shared = {i for i in pairs if common[i]}
    different = {i for i in shared if min(a[i].hits) != min(b[i].hits)}
    positions = [_position(c) for c in rows]
    scripts = [tuple(measure.words(c["text"])) for c in rows]

    def support(ids):
        return dict(
            n=len(ids),
            positions=len({positions[i] for i in ids}),
            scripts=len({scripts[i] for i in ids}),
            voices=len({rows[i]["voice"] for i in ids}),
            voice_positions=len({(rows[i]["voice"], positions[i]) for i in ids}),
        )

    def margins(ids, src, other):
        only = {k: set() for k in (*_EDGES, "both")}
        extra = dict.fromkeys(_EDGES, 0)
        for i in ids:
            hits = src[i].hits.difference(common.get(i, ()))
            edges = [_edge(tick, other[i]) for tick in hits]
            for edge in edges:
                extra[edge] += 1
            if i not in pairs:
                reason = "both" if len(set(edges)) > 1 else edges[0]
                only[reason].add(i)
        return {k: support(v) for k, v in only.items()}, extra

    def group(ids):
        def changes(key):
            left, right = short[key] & ids, pause[key] & ids
            return dict(
                neither=len(ids - left - right),
                both=len(left & right),
                gained=support(right - left),
                lost=support(left - right),
            )

        short_only, short_extra = margins(ids & short["pulse"], a, b)
        pause_only, pause_extra = margins(ids & pause["pulse"], b, a)
        return dict(
            **support(ids),
            short={k: len(ids & v) for k, v in short.items()},
            pause={k: len(ids & v) for k, v in pause.items()},
            shared=len(ids & shared),
            shared_frames=sum(len(common[i]) for i in ids & shared),
            shared_different_first=len(ids & different),
            disjoint=len((ids & pairs) - shared),
            short_only=short_only,
            pause_only=pause_only,
            short_extra_frames=short_extra,
            pause_extra_frames=pause_extra,
            changes={
                k: changes(k)
                for k in (
                    "pulse",
                    "closed",
                    "pulse_closed",
                    "complete_closed",
                    "pulse_complete_closed",
                )
            },
        )

    def stratify(key):
        labels = sorted({r[key] for r in rows if r[key] is not None})
        return {
            k: group({i for i, c in enumerate(rows) if c[key] == k}) for k in labels
        }

    ids = set(range(len(rows)))
    controls = {i for i in ids if not rows[i]["request"]}
    named = {i for i in controls if rows[i]["named"]}
    return dict(
        schema="nexa-synthetic-ft58c-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        prediction="raw_crossings_only",
        settings=dict(timing.PRESETS),
        frame_ms=timing.MS,
        window_frames=timing.WINDOW,
        primary=timing.PRIMARY_MIN,
        bank=timing.BANK_MIN,
        probe_diagnostic=timing.PROBE_MIN,
        columns=sha(encode(views)),
        timing=sha(encode(aligned)),
        frames=sha(encode(frames)),
        all=group(ids),
        request=group(ids - controls),
        control=group(controls),
        addressed_control=group(named),
        unaddressed_control=group(controls - named),
        risk_prefix=group({i for i in controls if risk_prefix(rows[i])}),
        negative_control=group({i for i in controls if rate_views.markers(scripts[i])}),
        off_literal=group(
            {
                i
                for i in ids
                if rows[i]["goal"] == "f02" and rows[i]["cohort"] == "reference"
            }
        ),
        by_cohort=stratify("cohort"),
        by_goal=stratify("goal"),
        by_split=stratify("split"),
        by_control=stratify("control"),
    )


def compare(cases, views, frames) -> dict:
    """Use the same authenticated inputs and frame identity as transfer_timing.report."""
    try:
        return _compare(cases, views, frames)
    except BAD:
        raise Invalid("ft58c_inputs") from None
