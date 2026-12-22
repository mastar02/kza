"""LP200-G. Paired native crops from two authenticated synthetic replays.

The caller verifies the FT97 signals, wire plan and complete comparison.
A packet digest binds two replay rows, not the waveform alone. Only the
enabled-to-enabled interval change is measured. No recognition or permission
is inferred from a longer crop.
"""

import numpy as np

from bridge_proof_inputs import FRAME
from experiment import Invalid, require
import fresh_intervals as intervals
from hybrid_run import encode
from journey_identity import digest
import onset_evidence as ft97
import sealed_effects as effects
import sealed_frames as frames
import sealed_wire as wire
from voice_design_capture import BAD


def _change(i, count, left, right):
    require(type(left) is dict and digest(left.get("bytes_sha256")), "lp200_packet")
    record = wire.Record(i, count, left["bytes_sha256"])
    disabled, current = wire.validate(left, record, "ab")["arms"]
    repeat, candidate = wire.validate(right, record, "ab")["arms"]
    require(encode(disabled) == encode(repeat), "lp200_control")
    delta = effects._delta(current, candidate)
    if delta == "same":
        return None
    require(delta == "earlier", "lp200_delta")
    a, b = current["clips"][0], candidate["clips"][0]
    # The wire reader closes both schemas. _delta keeps all other fields,
    # subsequent clips and replies identical, including any existing veto.
    require(
        a["kind"] == 1
        and a["solo"]
        and not a["ambiguous"]
        and not a["leading_speech_cut"],
        "lp200_primary",
    )
    old, new = a["end"] - a["start"], b["end"] - b["start"]
    require(
        new == old + 3 * FRAME
        and new % FRAME == 0
        and (new <= 64_000 or old > 64_000)
        and new <= 112_000,
        "lp200_length",
    )
    return a, b


def _mono(x):
    return (
        type(x) is np.ndarray
        and x.dtype.str == "<f4"
        and x.dtype.metadata is None
        and x.ndim == 1
        and x.flags.c_contiguous
        and not x.flags.writeable
    )


def _parts(pcm, wave, clips):
    parts = {}
    for name, clip in zip(("current", "candidate"), clips, strict=True):
        span = (clip["start"], clip["end"], None)
        part = intervals._put(pcm, wave, span, native=True)
        # _put compares the byte owner on reuse. Also reject an incorrectly
        # typed or shortened view backed by the same bytes.
        x = pcm[part["key"]]
        require(_mono(x) and x.size == clip["end"] - clip["start"], "lp200_cache")
        parts[name] = part
    return parts


def select(suite, slots, left, right, pcm):
    """Return (slot, FT97 groups, paired spans) in schedule order, including controls.

    Commit new f32le keys to the shared dictionary only after the full suite
    passes. Identical crops share bytes across suites, never observations.
    """
    require(
        type(suite) is str
        and suite in ft97.COUNTS
        and type(pcm) is dict
        and all(
            type(xs) is list and len(xs) == ft97.COUNTS[suite]
            for xs in (slots, left, right)
        )
        and all(type(s) is tuple and len(s) == 3 and type(s[0]) is dict for s in slots),
        "lp200_population",
    )
    require(frames._holes(slots) == frames._HOLES[suite], "lp200_holes")
    staged = pcm.copy()
    selected = []
    try:
        for i, (slot, a, b) in enumerate(zip(slots, left, right, strict=True)):
            _, wave, marks = slot
            groups = tuple(ft97._groups(suite, i, slot))
            if wave is None:
                require(
                    a is b is None
                    and (
                        marks is None
                        if suite == "vd54"
                        else type(marks) is dict
                        and all(marks[k] is None for k in ("samples", "onset", "end"))
                    ),
                    "lp200_hole",
                )
                continue
            require(
                _mono(wave)
                and 0 < wave.size <= frames._LIMIT[suite] * FRAME
                and wave.size % FRAME == 0,
                "lp200_wave",
            )
            require(
                type(marks) is dict
                and all(type(marks.get(k)) is int for k in ("samples", "onset", "end"))
                and 0 <= marks["onset"] < marks["end"] <= marks["samples"] == wave.size,
                "lp200_marks",
            )
            intervals.voice._validate(wave)
            clips = _change(i, wave.size // FRAME, a, b)
            if clips is not None:
                selected.append((i, groups, _parts(staged, wave, clips)))
    except BAD:
        raise Invalid("lp200_input") from None
    pcm.update(staged)
    return tuple(selected)
