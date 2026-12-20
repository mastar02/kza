"""FT77-P. Bind both IPA passes to the synthetic VD54 first-pause cuts.

FT77-I supplies the verified layout and immutable F32 views. Every distinct
view goes into the two traversals, including incomplete cuts. Ballots keep
both directions separately. A later interval cannot select or erase a vote.
This module does not run a detector or grant a wake, a quiet tail or consent.
"""

import math

from activity_pcm import _units
import delivery_causal_inputs as causal
import delivery_margins as margins
from experiment import Invalid, require
from hybrid_run import sha
import p12_increment as phonetic
import p12_increment_inputs as ipa
from voice_design_capture import BAD
from voice_design_mix import LIMIT
from voice_design_pass import SLOTS


def _inventory(layout):
    require(
        type(layout) is dict
        and len(layout) == SLOTS
        and all(type(k) is str and k == str(i) for i, k in enumerate(layout)),
        "ft77p_slots",
    )
    lengths = {}
    for i, row in enumerate(layout.values()):
        # This also records first appearance in delivery_edges.NAMES order.
        margins._geometry(row, lengths)
        require(
            row["native_ambiguous"] is row["native_leading_cut"] is None
            and (i < SLOTS // 2 or row == layout[str(i - SLOTS // 2)]),
            "ft77p_mirror",
        )
        # Only the VD54 upper bound is known here. EOF fixes the actual end.
        bound = LIMIT * margins.F
        if row["state"] in ("eof", "cap_eof"):
            bound = row["views"]["l6k4"]["end"]
        require(bound <= LIMIT * margins.F and margins._fits(row, bound), "ft77p_span")
    return lengths


def samples(pcm, layout) -> list[ipa.Sample]:
    """One exact S16LE input per distinct F32 key, in first appearance order."""
    try:
        lengths = _inventory(layout)
        require(
            type(pcm) is dict
            and pcm
            and list(pcm) == list(lengths)
            and all(type(k) is str for k in pcm),
            "ft77p_order",
        )
        result = []
        for key, wave in pcm.items():
            require(wave.size == lengths[key], "ft77p_length")
            units = _units(wave, publication=False)
            require(sha(wave) == key, "ft77p_f32")
            result.append(ipa.Sample(key, units.astype("<i2").tobytes()))

        # A digest and length alone would allow a same-size corner from a
        # different slot. Check the actual slice inside the sealed long view.
        for row in layout.values():
            views = row["views"]
            parent = views["l6k4"]
            if parent is None:
                continue
            wave, start = pcm[parent["key"]], parent["start"]
            for part in views.values():
                if part is not None and part is not parent:
                    crop = wave[part["start"] - start : part["end"] - start]
                    require(sha(crop) == part["key"], "ft77p_corner")
        return result
    except BAD:
        raise Invalid("ft77p_inputs") from None


def _timing(run):
    # contrast checks load, sample count, percentiles, audio duration and
    # the length-prefixed S16 sequence digest, independent of JSON key order.
    t = run["timing"]
    require(
        type(t) is dict
        and t.keys()
        == {
            "pcm16_sequence_sha256",
            "inference_ms",
            "cpu_ms",
            "audio_ms",
            "sum_inference_ms",
            "rtf",
        }
        and all(
            type(t[k]) is dict and t[k].keys() == {"n", "p50", "p95", "p99"}
            for k in ("inference_ms", "cpu_ms")
        )
        and all(
            type(t[k]) in (int, float) and math.isfinite(t[k]) and t[k] >= 0
            for k in ("audio_ms", "sum_inference_ms", "rtf")
        ),
        "ft77p_timing",
    )


def tape(pcm, layout, runs):
    """Return FT75 ballots for slots 0..479, including holes as None."""
    try:
        require(type(runs) is list and len(runs) == 2, "ft77p_runs")
        inputs = samples(pcm, layout)
        for run in runs:
            _timing(run)
        phonetic.contrast(inputs, *runs)
        votes = margins._votes(layout, *runs)
        return {k: causal._first(row, votes) for k, row in layout.items()}
    except BAD:
        raise Invalid("ft77p_receipt") from None
