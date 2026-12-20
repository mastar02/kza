"""FT56-V2. Exploratory geometry on the synthetic VD54-G whole-wave grid.

The caller authenticates the inventory and runs one blind Silero pass for
each available slot. This module never consults wake publications. Mirrored
syntheses must agree before counting the 240 scheduled positions once.
Presets share the same waves and scores. This is neither recognition accuracy
nor independent validation. No interval grants authority to act.

Coverage compares half-open clips with the marked native activity envelope,
including pauses. First-clip metrics keep the chronological first even if a
later clip covers more. A disjoint first clip misses both edges, even if it
starts before the reference or ends after it. Late start and early end are
directional comparisons only. Any-complete requires a single spanning clip.
Unconfirmed clips at cap/EOF remain in geometry and PCM cost. Signed first
delay is the time the clip becomes available minus active_end, in ms. It can
be negative for an early split. Confirmed clips wait for the full quiet run,
even when only part is retained. Unconfirmed clips use their observed stop.
Durations exclude inference time and include only PCM retained for decoding.
"""

import numpy as np

import causal_voice as voice
from experiment import Invalid, require
from hybrid_run import encode, sha
import measure
import voice_design_capture as capture
import voice_design_intervals as intervals
import voice_design_words as words

PRESETS = (
    (3, 6, 2),
    (6, 6, 2),
    (6, 10, 2),
    (6, 14, 2),
    (6, 18, 2),
    (6, 14, 4),
    (9, 14, 4),
    (6, 18, 4),
)
_HALF = 240
_HZ = 16_000


def _source(inv, i, scores):
    _, _, _, wave, marks = inv.slots[i]
    row = inv.proof["rows"][i]
    key = inv.views["whole"][i]
    require(
        type(row["slot"]) is int
        and row["slot"] == i
        and row["status"] == marks["status"]
        and row["wav_sha256"] == marks["sha256"],
        "ft56v_slot",
    )
    if wave is None:
        require(
            key is scores is row["reference"] is row["whole"] is None,
            "ft56v_missing",
        )
        return None
    voice._validate(wave)
    left, right = marks["active_onset"], marks["active_end"]
    require(
        type(left) is type(right) is type(marks["samples"]) is int
        and type(marks["onset"]) is type(marks["end"]) is int
        and 0 <= marks["onset"] <= left < right <= marks["end"] <= wave.size
        and wave.size == marks["samples"] <= 187 * voice.FRAME
        and wave.size % voice.FRAME == 0
        and not wave.flags.writeable
        and sha(wave) == key == row["whole"]["pcm_f32le_sha256"]
        and encode(row["reference"])
        == encode(dict(native=[marks["onset"], marks["end"]], active=[left, right])),
        "ft56v_wave",
    )
    require(
        type(scores) in (list, tuple, np.ndarray)
        and len(scores) == wave.size // voice.FRAME,
        "ft56v_frames",
    )
    # Widen numpy scalars before comparing mirrors. Comparing a Python float
    # directly with float32 can round to the other side of the 0.5 threshold.
    return tuple(map(float, voice._scores(scores))), left, right


def _aligned(inv, scores):
    require(
        type(inv) is intervals.Inventory
        and inv.proof["schema"] == "nexa-synthetic-vd54-intervals-v1"
        and inv.proof["synthetic_only"] is inv.proof["repeats_match"] is True
        and inv.proof["production_authorized_by_report"]
        is inv.proof["independent_validation"]
        is inv.proof["physical_actions_measured"]
        is False
        and type(scores) in (list, tuple)
        and len(scores)
        == len(inv.proof["rows"])
        == len(inv.views["whole"])
        == 2 * _HALF,
        "ft56v_inventory",
    )
    blank = [None] * len(scores)
    grid = list(words._grid(inv.slots, blank, blank))
    waves = {}
    seen = set()
    for i in range(_HALF):
        j = i + _HALF
        first, mirror = inv.slots[i][4], inv.slots[j][4]
        source = _source(inv, i, scores[i])
        require(
            source == _source(inv, j, scores[j])
            and inv.views["whole"][i] == inv.views["whole"][j]
            and first.keys() == mirror.keys()
            and encode(first) == encode(dict(mirror, wav=first["wav"])),
            "ft56v_mirror",
        )
        if source is not None:
            key = inv.views["whole"][i]
            require(key not in seen, "ft56v_duplicate")
            seen.add(key)
            waves[i] = source
    return [row[0] for row in grid[:_HALF]], waves


def _group(ids, waves, clips, wait):
    readable = ids.intersection(waves)
    active = [i for i in readable if clips[i]]
    first_pcm = total_pcm = segments = uncertain = 0
    late = early = disjoint = missed_start = missed_end = missed_both = 0
    complete = any_complete = any_confirmed = 0
    delays, confirmed, full = [], [], []
    for i in active:
        _, left, right = waves[i]
        spans = clips[i]
        lo, hi, closed = spans[0]
        late += lo > left
        early += hi < right
        disjoint += hi <= left or lo >= right
        has_start = lo <= left < hi
        has_end = lo < right <= hi
        missed_start += not has_start
        missed_end += not has_end
        missed_both += not has_start and not has_end
        covers = has_start and has_end
        complete += covers
        any_complete += any(a <= left and b >= right for a, b, _ in spans)
        any_confirmed += any(c and a <= left and b >= right for a, b, c in spans)
        delay = (hi + (wait if closed else 0) - right) / (_HZ // 1000)
        delays.append(delay)
        if closed:
            confirmed.append(delay)
            if covers:
                full.append(delay)
        first_pcm += hi - lo
        total_pcm += sum(b - a for a, b, _ in spans)
        segments += len(spans)
        uncertain += sum(not c for _, _, c in spans)
    single = sum(len(clips[i]) == 1 for i in active)
    return dict(
        scheduled=len(ids),
        failed=len(ids) - len(readable),
        readable=len(readable),
        none=len(readable) - len(active),
        single=single,
        multiple=len(active) - single,
        segments=segments,
        uncertain_segments=uncertain,
        first_uncertain=len(active) - len(confirmed),
        first_complete=complete,
        first_confirmed_complete=len(full),
        first_late_start=late,
        first_early_end=early,
        first_disjoint=disjoint,
        first_missing_start=missed_start,
        first_missing_end=missed_end,
        first_missing_both=missed_both,
        any_complete=any_complete,
        any_confirmed_complete=any_confirmed,
        first_delay_ms=measure.percentiles(delays, signed=True),
        first_confirmed_delay_ms=measure.percentiles(confirmed, signed=True),
        first_confirmed_complete_delay_ms=measure.percentiles(full, signed=True),
        first_pcm_seconds=first_pcm / _HZ,
        total_pcm_seconds=total_pcm / _HZ,
    )


def report(inv: intervals.Inventory, scores) -> dict:
    """Use 480 peak vectors or None for each unavailable wave in slot order."""
    try:
        cases, waves = _aligned(inv, scores)
    except capture.BAD:
        raise Invalid("ft56v_input") from None
    ids = set(range(_HALF))
    requests = {i for i in ids if cases[i]["request"]}
    off = {i for i in requests if cases[i]["goal"] == "f02"}
    groups = dict(
        all=ids,
        request=requests,
        control=ids - requests,
        off_local=off,
        off_literal={i for i in off if cases[i]["cohort"] == "reference"},
    )
    results = []
    for lead, quiet, keep in PRESETS:
        policy = dict(lead=lead, quiet_frames=quiet, keep=keep)
        clips = {i: voice.intervals(row[0], **policy) for i, row in waves.items()}
        wait = (quiet - keep) * voice.FRAME
        results.append(
            dict(
                policy,
                **{
                    name: _group(subset, waves, clips, wait)
                    for name, subset in groups.items()
                },
            )
        )
    return dict(
        schema="nexa-synthetic-ft56v-v2",
        synthetic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        production_authorized_by_report=False,
        slots=len(scores),
        readable_slots=2 * len(waves),
        presets=results,
    )
