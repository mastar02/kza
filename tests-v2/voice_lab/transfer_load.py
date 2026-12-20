"""FT61-V. Synthetic BA1 frame accounting and counterfactual reader demand.

Use report(*transfer_project._read(root, pins)[:4]) on authenticated inputs.
A wave is a separate reset. Group exposure includes every original frame,
even in waves with no publication. Alternatives, directions and overlapping
groups must not be pooled. Only first crops have an FT58-T pulse category.
The probe is a separate diagnostic, never an ordinary pulse.

Durations are observed on the 80 ms grid. The PCM charge sums every retained
[start, end) even for repeated keys and repeated reads. Decision occupancy
unites [start, observed) per wave. This includes quiet lookahead, which can
overlap the next prefix but is not appended to the submitted crop. An open
window reaches the cap, EOF or both. A confirmed closure wins boundary ties.

Per-hour arrays follow rooms and round to six decimals. They project the same workload per room, with
no alignment, cache, concurrency, latency, consent or production assumption.
Reader costs are counts and input duration, not measured execution times.
Fixed panels charge two through six readers per crop. Conditional demand
adds one call for an ok first read whose folded first token is exactly the
name. Empty and truncated reads still cost the first call. Forward and
reverse are separate repetitions. Later crops never replace the first.
"""

from collections import Counter
import re
import struct
from typing import NamedTuple
import unicodedata

from experiment import Invalid, require
import measure
from transfer_projection import _mask
from transfer_reads import NAMES
import transfer_router as router
import transfer_timing as clock
from voice_design_capture import BAD

_ROOMS = (1, 2, 3, 4)
_PULSES = ("regular", "probe_extra", "neither")
_F32 = struct.Struct("<f")
_MS = clock.MS
_F = clock.F
_HOUR = 3_600_000


class _Window(NamedTuple):
    wave: int
    key: str
    start: int
    end: int
    observed: int
    stop: str


def _mark(read):
    if read["status"] != "ok":
        return read["status"]
    # The first whole folded token, as in nexa-nlu normalize::words.
    # Retain underscores and non-Spanish letters as part of a word.
    folded = unicodedata.normalize("NFD", read["text"].lower())
    plain = "".join(c for c in folded if not unicodedata.category(c).startswith("M"))
    first = re.search(r"\w+", plain)
    return "initial" if first and first[0] == "nexa" else "other"


def _inputs(cases, views, frames, readings):
    # align binds FJ1 labels and order and reconstructs every interval from
    # the frame stream. The two original loaders establish PCM identity.
    evidence = clock.align(cases, views, frames)
    require(
        all(
            _F32.unpack(_F32.pack(x))[0] == x
            for seq in frames.values()
            for f in seq
            for x in f
        ),
        "ft61v_f32",
    )
    lengths, sources = {}, {}
    for column in views.values():
        for i, parts in enumerate(column):
            for p in parts:
                source = (i, p["start"], p["end"])
                require(
                    sources.setdefault(source, p["key"]) == p["key"], "ft61v_source"
                )
                n = p["end"] - p["start"]
                require(lengths.setdefault(p["key"], n) == n, "ft61v_length")
    require(type(readings) is dict and readings.keys() <= set(NAMES), "ft61v_readers")
    router._texts(readings)  # both directions, engine-specific tokens and statuses
    require(
        all(col.keys() == lengths.keys() for pair in readings.values() for col in pair),
        "ft61v_keys",
    )
    marks = {
        name: tuple({k: _mark(v) for k, v in col.items()} for col in readings[name])
        for name in sorted(readings)
    }
    return evidence, marks


def _window(i, part, samples, lookahead):
    start, end = part["start"] // _F, part["end"] // _F
    observed = end
    if part["closed"]:
        stop = "closed"
        observed += lookahead
    else:
        cap = end - start == clock.voice._LIMIT
        eof = end * _F == samples
        require(cap or eof, "ft61v_open")
        stop = "cap_eof" if cap and eof else "cap" if cap else "eof"
    require(observed * _F <= samples, "ft61v_clock")
    return _Window(i, part["key"], start, end, observed, stop)


def _groups(rows):
    groups = {}
    for prefix, ids in (
        ("", list(range(len(rows)))),
        ("holdout_", [i for i, c in enumerate(rows) if c["split"] == "holdout"]),
    ):
        controls = [i for i in ids if not rows[i]["request"]]
        groups[prefix.rstrip("_") or "all"] = ids
        groups[prefix + "request"] = [i for i in ids if rows[i]["request"]]
        groups[prefix + "control"] = controls
        groups[prefix + "addressed_control"] = [i for i in controls if rows[i]["named"]]
        groups[prefix + "unaddressed_control"] = [
            i for i in controls if not rows[i]["named"]
        ]
    return groups


def _rate(n, exposure_ms, *, unit=1):
    return [
        round(n * rooms * _HOUR / (exposure_ms * unit), 6) if exposure_ms else None
        for rooms in _ROOMS
    ]


def _work(windows, exposure_ms, copies=1):
    calls = len(windows) * copies
    pcm_ms = sum(w.end - w.start for w in windows) * _MS * copies
    return dict(
        calls=calls,
        pcm_ms=pcm_ms,
        calls_per_hour=_rate(calls, exposure_ms),
        pcm_seconds_per_hour=_rate(pcm_ms, exposure_ms, unit=1000),
    )


def _summary(windows, exposure_ms):
    durations = [(w.end - w.start) * _MS for w in windows]
    # Intervals are in original wave and time order. Only the decision
    # extent may overlap a later prefix. Reset the union at every wave.
    until = {}
    occupied = observed = 0
    for w in windows:
        prior = until.get(w.wave, 0)
        observed += w.observed - w.start
        occupied += max(0, w.observed - max(w.start, prior))
        until[w.wave] = max(w.observed, prior)
    require(occupied * _MS <= exposure_ms, "ft61v_occupancy")
    return dict(
        **_work(windows, exposure_ms),
        waves=len(until),
        duration_ms=dict(
            measure.percentiles(durations), max=max(durations, default=None)
        ),
        observed_ms=observed * _MS,
        occupied_ms=occupied * _MS,
        overlap_ms=(observed - occupied) * _MS,
        occupied_room_seconds_per_hour=_rate(occupied * _MS, exposure_ms, unit=1000),
    )


def _partition(windows, exposure_ms):
    closed = [w for w in windows if w.stop == "closed"]
    opened = [w for w in windows if w.stop != "closed"]
    counts = Counter(w.stop for w in opened)
    return dict(
        any=_summary(windows, exposure_ms),
        closed=_summary(closed, exposure_ms),
        open=dict(
            _summary(opened, exposure_ms),
            cap=counts["cap"],
            eof=counts["eof"],
            cap_eof=counts["cap_eof"],
        ),
    )


def _conditional(first, marks, masks, exposure_ms):
    # The second reader receives exactly the same crop. Its identity and
    # output cannot affect how many second requests the first one generates.
    counts = Counter(marks[w.key] for w in first)
    second = [w for w in first if marks[w.key] == "initial"]
    return dict(
        empty=counts["empty"],
        truncated=counts["truncated"],
        other=counts["other"],
        second=_work(second, exposure_ms),
        second_by_pulse={
            mask: _work([w for w in second if masks[w.wave] == mask], exposure_ms)
            for mask in _PULSES
        },
        total=_work(first + second, exposure_ms),
    )


def _group(rows, ids, windows, masks, marks):
    exposure = sum(rows[i]["samples"] // _F for i in ids) * _MS
    first = [windows[i][0] for i in ids if windows[i]]
    later = [w for i in ids for w in windows[i][1:]]
    all_parts = [w for i in ids for w in windows[i]]
    after_cap = [
        (a, b)
        for i in ids
        for a, b in zip(windows[i], windows[i][1:])
        if a.stop == "cap"
    ]
    pulse = {
        mask: _partition([w for w in first if masks[w.wave] == mask], exposure)
        for mask in _PULSES
    }
    scopes = dict(
        first=first,
        first_closed=[w for w in first if w.stop == "closed"],
        all=all_parts,
        all_closed=[w for w in all_parts if w.stop == "closed"],
    )
    fixed = {
        str(count): {
            key: _work(items, exposure, count) for key, items in scopes.items()
        }
        for count in range(2, len(NAMES) + 1)
    }
    conditional = {}
    for name, pair in marks.items():
        conditional[name] = {
            direction: {
                key: _conditional(scopes[key], outcomes, masks, exposure)
                for key in ("first", "first_closed")
            }
            for direction, outcomes in zip(("forward", "reverse"), pair, strict=True)
        }
        # Equal request counts can hide different windows selected across runs.
        a, b = ({w.wave for w in first if col[w.key] == "initial"} for col in pair)
        conditional[name]["second_changes"] = dict(
            forward_only=len(a - b),
            reverse_only=len(b - a),
        )
    return dict(
        waves=len(ids),
        exposure_ms=exposure,
        absent=len(ids) - len(first),
        multiple=sum(len(windows[i]) > 1 for i in ids),
        max_windows=max((len(windows[i]) for i in ids), default=0),
        first=_partition(first, exposure),
        later=_partition(later, exposure),
        all=_partition(all_parts, exposure),
        after_cap=dict(
            _summary([b for _, b in after_cap], exposure),
            contiguous=sum(a.end == b.start for a, b in after_cap),
        ),
        pulse=pulse,
        fixed=fixed,
        conditional=conditional,
    )


def report(cases, views, frames, readings) -> dict:
    """Use one verified FT58 batch. No file access, inference or text in output."""
    try:
        evidence, marks = _inputs(cases, views, frames, readings)
        rows = list(cases.values())
        groups = _groups(rows)
        results = {}
        for profile, (_, quiet, keep) in clock.PRESETS.items():
            windows = [
                [_window(i, p, rows[i]["samples"], quiet - keep) for p in parts]
                for i, parts in enumerate(views[profile])
            ]
            masks = [_mask(e) for e in evidence[profile]]
            results[profile] = {
                group: _group(rows, ids, windows, masks, marks)
                for group, ids in groups.items()
            }
        return dict(
            schema="nexa-synthetic-ft61v-v1",
            synthetic_only=True,
            production_authorized_by_report=False,
            independent_validation=False,
            physical_actions_measured=False,
            frame_ms=_MS,
            cap_frames=clock.voice._LIMIT,
            pulse_frames=clock.WINDOW,
            rooms=list(_ROOMS),
            views=results,
        )
    except BAD:
        raise Invalid("ft61v_input") from None
