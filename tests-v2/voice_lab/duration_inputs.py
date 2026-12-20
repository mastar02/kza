"""RT101-I. First native clips from authenticated synthetic FT97 schedules.

Positions are zero-based within a suite, including holes. Population groups
cover every scheduled slot. Groups for measurement contain eligible slots only.
Use the native first publication even if cut, disputed or followed by a better
one. Partial means the nominal [onset, end) is not wholly present (FT85).
It is neither a runtime veto nor an estimate of intelligibility.

Band limits are inclusive on the right, expressed in milliseconds in names.
All comparisons and slices use integer sample coordinates at 16 kHz.
"""

from bisect import bisect_left
import os
from pathlib import Path

import numpy as np

from experiment import Invalid, require
from hybrid_run import encode, sha
import onset_evidence as ft97
import prefix_geometry as geometry
from signal_views import pcm_units

MIN_SAMPLES = 5120
MAX_SAMPLES = 109440
_LIMITS = (64000, 78080, 80640, 93440, 102400)
BANDS = (
    "duration/le4000",
    "duration/4000_4880",
    "duration/4880_5040",
    "duration/5040_5840",
    "duration/5840_6400",
    "duration/gt6400",
)
_SPLITS = {
    "ba1": ft97.prefix.SPLITS,
    "vd54": ("design", "evaluation"),
    "vd86": ("design", "evaluation"),
}


def _first(i, suite, slot, event, activity):
    case, x, m = slot
    if x is None:
        require(
            event is activity is None
            and (
                (suite == "vd54" and m is None)
                or (
                    suite == "vd86"
                    and type(m) is dict
                    and {"slot", "samples", "status"} <= m.keys()
                    and type(m["slot"]) is int
                    and m["slot"] == i
                    and m["samples"] is None
                    and m["status"] != "ok"
                )
            ),
            "rt101i_unavailable",
        )
        return None, "missing_wave"
    if suite == "ba1":
        name = case["id"]
    elif suite == "vd54":
        name = ft97.adapter.label(i)
    else:
        name = ft97.fresh.audio.label(i)
        require(type(m["slot"]) is int and m["slot"] == i, "rt101i_slot")
    require(
        type(x) is np.ndarray
        and x.dtype.str == "<f4"
        and x.dtype.metadata is None
        and x.ndim == 1
        and x.flags.c_contiguous
        and not x.flags.writeable
        and type(m["samples"]) is type(event["frames"]) is int
        and x.size == m["samples"] == event["frames"] * geometry.FRAME
        and type(m["onset"]) is type(m["end"]) is int
        and 0 <= m["onset"] < m["end"] <= x.size
        and event["id"] == activity["id"] == name
        and event["sha256"] == m["sha256"] == activity["sha256"]
        and type(event["clips"]) is list,
        "rt101i_link",
    )
    if not event["clips"]:
        return None, "no_clip"
    first = event["clips"][0]
    start, end = first["start"], first["end"]
    require(
        type(start) is type(end) is type(first["kind"]) is int
        and first["kind"] in (1, 5)
        and 0 <= start < end <= x.size
        and start % geometry.FRAME == 0,
        "rt101i_bounds",
    )
    # FT97._levels has already verified the entire S16 waveform, including
    # out-of-range clips. Only copy and check the buffers returned to RT101.
    n = end - start
    if n < MIN_SAMPLES:
        return None, "too_short"
    if n > MAX_SAMPLES:
        return None, "too_long"
    # Native exhaustion can leave part of a frame. Do not round, pad or re-quantize.
    clip = np.frombuffer(x[start:end].tobytes(), dtype="<f4")
    pcm_units(clip)
    require(not np.any(clip.view("<u4") == 0x80000000), "rt101i_zero")
    return clip, "complete" if geometry._geometry(first, m)["complete"] else "partial"


def _inventory(suite, baseline, slots, events, activities):
    rows = []
    population = {
        k: []
        for k in (
            "request",
            "control",
            "off_literal",
            *("split/" + s for s in _SPLITS[suite]),
        )
    }
    excluded = {k: [] for k in ("missing_wave", "no_clip", "too_short", "too_long")}
    groups = {k: [] for k in ("all", *population, "partial", "complete", *BANDS)}
    for i, (slot, event, activity) in enumerate(
        zip(slots, events, activities, strict=True)
    ):
        clip, status = _first(i, suite, slot, event, activity)
        case = slot[0]
        split, cohort = case["split"], case["cohort"]
        require(
            split in _SPLITS[suite]
            and cohort in ("reference", "variant", "control")
            and case["request"] is (cohort != "control"),
            "rt101i_population",
        )
        labels = ["request" if case["request"] else "control", "split/" + split]
        if cohort == "reference" and case["goal"] == "f02":
            labels.append("off_literal")
        for label in labels:
            population[label].append(i)
        if clip is None:
            excluded[status].append(i)
            continue
        rows.append((i, clip))
        for label in ("all", *labels, status, BANDS[bisect_left(_LIMITS, clip.size)]):
            groups[label].append(i)
    return rows, dict(
        schema="rt101-inputs-v1",
        suite=suite,
        baseline=baseline,
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        scheduled=len(slots),
        eligible=len(rows),
        inventory_sha256=sha(encode([(i, x.size, sha(x)) for i, x in rows])),
        population=population,
        excluded=excluded,
        groups=groups,
    )


def load(root: Path, suite: str, baseline: str):
    """Return (position, immutable f32le) rows and an aggregate position map."""
    require(
        isinstance(root, Path) and type(suite) is str and suite in _SPLITS,
        "rt101i_suite",
    )
    pin = ft97.bank._pin(baseline)
    try:
        state = ft97.store.private(root, folder=True)
        folder = root / ("ft97-" + suite)
        before, raw = ft97._sealed(folder, pin)
        index = ft97.store.record(raw, "rt101i_summary")
        activity = index.get("activity")
        paths = [k + ".jsonl" for k in ft97.SUITES[suite][1]]
        require(
            index.get("suite") == suite
            and "seal" in index
            and type(activity) is dict
            and activity.keys() == set(paths),
            "rt101i_schedule",
        )
        # BA1 split order differs from JSON's sorted key order.
        slots, events, activities, summary = ft97.verified(
            root,
            suite,
            index["seal"],
            [activity[k] for k in paths],
            verify=pin,
        )
        require(
            len(slots) == len(events) == len(activities) == ft97.COUNTS[suite]
            and encode(summary) == raw,
            "rt101i_replay",
        )
        rows, info = _inventory(suite, pin, slots, events, activities)
        require(
            os.path.samestat(state, ft97.store.private(root, folder=True))
            and (before, raw) == ft97._sealed(folder, pin),
            "rt101i_changed",
        )
        return rows, info
    except OSError:
        raise Invalid("rt101i_source") from None
