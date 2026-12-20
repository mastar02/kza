"""SS132-I. Rebuild the additional first publications of one synthetic VD86 arm.

An absent signal is never a miss. A native veto, crossing or detection without
a publication stays observable and cannot grant anything. No eligibility test
looks at a transcript, reference label, simulated room or intended action.
"""

from pathlib import Path

import numpy as np

from experiment import Invalid, require
import fresh_detection as fresh
from hybrid_run import encode, sha
import measure
import separation_measure as s
from voice_design_outcomes import _policy

ARMS = ("noisy", "clean", "enhance")
BASE = "68d6b8a8a48585de048e2fe28f491358ec4cf994e8b95b9847aaa50bcb3aa253"
HOLES = (160, 161, 162, 163, 504, 505, 506, 507)
_VETO = ("guard", "incomplete", "no_speech", "dropped")
_FIELDS = (
    "split",
    "voice",
    "family",
    "expected",
    "text",
    "request",
    "cohort",
    "goal",
    "seed",
)
_MARKS = ("profile", "samples", "onset", "end", "active_onset", "active_end")


def _case(i, source, marks):
    # VD54's policy catalogue applies to these objectives, but its 480-slot
    # aliases and synthesis-order metadata do not apply to VD86.
    return dict(
        schema="nexa-synthetic-v1",
        slot=i,
        id=fresh.label(i),
        source_id=source["id"],
        **{k: source[k] for k in _FIELDS},
        **{k: marks[k] for k in _MARKS},
        control=None if source["request"] else source["family"],
        initial=_policy(source)["initial"],
        action=bool(measure.expected_posts(source["expected"])),
        named=measure.words(source["text"])[:1] == ["nexa"],
        room="escritorio",
    )


def _rebuild(root, arm, pin):
    source = s.adapter._out(root, "vd86", arm, BASE)
    proof = root / (source.name + "-measure")
    stamp, raw = s.onset._sealed(proof, s.bank._pin(pin))
    data = s.store.record(raw, "ss132i_summary")
    inputs = data["inputs"]
    pins = inputs["streams"]
    require(
        data["schema"] == "nexa-synthetic-ss98-measure-v1"
        and data["suite"] == "vd86"
        and data["arm"] == arm
        and data["native_control"] == "vd86_verified_both_orders"
        and data["synthetic_only"] is True
        and data["production_authorized_by_report"] is False
        and data["independent_validation"] is False
        and inputs.keys() == {"baseline", "filtered", "streams"}
        and inputs["baseline"] == BASE
        and pins.keys() == set(s.adapter.ORDERS),
        "ss132i_summary",
    )
    # SS98 authenticates FT97, both wave inventories and both capture orders,
    # including all later clips, decision RMS, cap endings and veto markers.
    streams = [pins[k] for k in s.adapter.ORDERS]
    slots, events, views, rows, rebuilt = s.verified(
        root, "vd86", arm, BASE, inputs["filtered"], streams, verify=pin
    )
    require(
        encode(rebuilt) == raw and s.onset._sealed(proof, pin) == (stamp, raw),
        "ss132i_changed",
    )
    return slots, events, views, rows, rebuilt["result"]


def _select(arm, slots, events, views, rows):
    require(
        all(
            type(v) is list and len(v) == fresh.SLOTS
            for v in (slots, events, views, rows)
        ),
        "ss132i_grid",
    )
    cases, clips, flags, publications, jobs = {}, {}, {}, {}, []
    for i, ((source, x, marks), event, y, row) in enumerate(
        zip(slots, events, views, rows, strict=True)
    ):
        if i in HOLES:
            require(x is event is y is row is None, "ss132i_hole")
            continue
        key = fresh.label(i)
        require(
            x is not None
            and marks["slot"] == i
            and event["id"] == key
            and event["sha256"] == marks["sha256"]
            and row["id"] == s.cross.label(i)
            and type(y) is np.ndarray
            and not y.flags.writeable
            and y.shape == (marks["samples"],)
            and y.dtype == np.dtype("<f4"),
            "ss132i_position",
        )
        cases[key] = _case(i, source, marks)
        native = s.cross._flags(marks, event, True)
        flags[key] = dict(
            primary_crossing=native["primary_crossing"],
            secondary_crossing=native["secondary_crossing"],
            publications=len(event["clips"]),
            **{k: event[k] for k in ("detected", "selected", *_VETO)},
        )
        publications[key] = len(row["clips"])
        if event["clips"] or not row["clips"]:
            continue
        # Preserve the first, even if cut, secondary or worse than the next.
        # Use the actual endpoint, including a possible half-frame at the cap.
        require(row["sha256"] == s.cross._wav(y, y.size), "ss132i_wave")
        clip = clips[key] = row["clips"][0].copy()
        wave = y[clip["start"] : clip["end"]]
        jobs.append((key, arm, np.frombuffer(wave.tobytes(), dtype="<f4")))
    return cases, clips, jobs, flags, publications


def _inventory(arm, pin, result, cases, clips, jobs, flags, publications):
    group = result["groups"]["all"]
    transition = group["transitions"]["published"]
    native = [k for k in cases if flags[k]["publications"]]
    filtered = [k for k in cases if publications[k]]
    require(
        result["matrix_sha256"] == fresh.matrix.MATRIX_SHA256
        and result["repeats_match"] is True
        and group["scheduled"] == fresh.SLOTS
        and tuple(group["missing_positions"]) == HOLES
        and group["readable"] == len(cases) == fresh.SLOTS - len(HOLES)
        and transition["before"] == len(native)
        and transition["after"] == len(filtered)
        and transition["gained"] == len(clips) == len(jobs)
        and transition["gained_positions"] == [cases[k]["slot"] for k in clips]
        and group["paired_publications"] + len(clips) == len(filtered),
        "ss132i_population",
    )
    no_crossing = [
        k
        for k in clips
        if not flags[k]["primary_crossing"] and not flags[k]["secondary_crossing"]
    ]
    vetoed = [k for k in clips if any(flags[k][v] for v in _VETO)]
    veto = set(vetoed)
    groups = dict(
        native=native,
        filtered=filtered,
        additional=list(clips),
        native_multiple=[k for k in native if flags[k]["publications"] > 1],
        filtered_multiple=[k for k in filtered if publications[k] > 1],
        multiple=[k for k in clips if publications[k] > 1],
        no_crossing=no_crossing,
        vetoed=vetoed,
        no_crossing_unmarked=[k for k in no_crossing if k not in veto],
    )
    waves = {k: sha(x) for k, _, x in jobs}
    return dict(
        schema="nexa-ss132-inputs-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
        suite="vd86",
        arm=arm,
        baseline=BASE,
        anchor=pin,
        matrix_sha256=result["matrix_sha256"],
        missing_positions=list(HOLES),
        counts=dict(
            scheduled=fresh.SLOTS,
            readable=len(cases),
            missing=len(HOLES),
            **{k: len(v) for k, v in groups.items()},
        ),
        **groups,
        baseline_flags=flags,
        cases_sha256=sha(encode(list(cases.items()))),
        first_clips_sha256=sha(encode(list(clips.items()))),
        wave_sha256=waves,
        schedule_sha256=sha(encode([(k, a, waves[k], x.size) for k, a, x in jobs])),
    )


def load(root: Path, arm, pin):
    """Return cases, first extra clips, ordered read-only f32 jobs and inventory."""
    try:
        require(type(arm) is str and arm in ARMS, "ss132i_arm")
        slots, events, views, rows, result = _rebuild(root, arm, pin)
        cases, clips, jobs, flags, publications = _select(
            arm, slots, events, views, rows
        )
        inventory = _inventory(
            arm, pin, result, cases, clips, jobs, flags, publications
        )
        return cases, clips, jobs, inventory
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
        raise Invalid("ss132i_inputs") from None
