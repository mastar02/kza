"""LP5-S. Conditional acoustic masks over every full synthetic FJ1 window."""

from collections import Counter, deque
from hashlib import sha256
from pathlib import Path
from typing import NamedTuple, get_args

import numpy as np

from experiment import digest, require
from function_journey_types import Control
from hybrid_run import encode
import journey_crops
import journey_inputs
from name_cover import native_score as f32
import wake_address_front as front
import wake_complete_window as window
from wake_onset_gate import _floor

FRAME, PRIOR, EXTRA = 1280, 24, 4
COHORTS = dict(reference=80, variant=142, control=982)
ARMS = ("either", "keep15", "keep20")
VETO = (
    "no_vad",
    "position",
    "run_vad",
    "run_rms",
    "prior_vad",
    "zero",
    "detached",
    "too_loud",
)
GEOMETRY = (
    "covered",
    "recoverable",
    "partial",
    "too_early",
    "too_late",
    "outside_mark",
)


class Limits(NamedTuple):
    onset: float = f32(0.35)
    background: float = f32(0.20)
    strong: float = f32(0.50)
    quiet: float = f32(0.004)
    level: float = f32(0.006)


LP5 = Limits()


def _trace(engine, pcm):
    require(
        isinstance(pcm, np.ndarray)
        and pcm.dtype == "<f4"
        and pcm.ndim == 1
        and 0 < pcm.size <= 400_000
        and pcm.size % FRAME == 0
        and ((pcm >= -1) & (pcm < 1)).all(),
        "lp5_pcm",
    )
    raw = (pcm * 32768).astype("<i2")
    restored = raw.astype("<f4") / np.float32(32768)
    require(np.array_equal(pcm.view("<u4"), restored.view("<u4")), "lp5_pcm")
    # The sum is exact even in f64, since S16^2 * 1280 fits in 41 bits.
    # Preserve Rust's f64 division and sqrt before the only f32 rounding.
    energy = np.square(raw.reshape(-1, FRAME), dtype=np.int64).sum(axis=1)
    rms = np.sqrt(energy / (FRAME * 32768**2)).astype("<f4")
    vad = np.asarray(list(window._peaks(engine, raw)))
    require(
        vad.dtype == "<f4"
        and vad.shape == rms.shape
        and ((vad >= 0) & (vad <= 1)).all(),
        "lp5_vad",
    )
    return vad, rms


def _candidate(v, r, cut=LP5):
    """The 24 preceding frames only. Both possible onset zones are disjoint."""
    first = next((i for i, x in enumerate(v) if x >= cut.onset), None)
    if first is None:
        return 0, "no_vad"
    if 9 <= first <= 12:
        kept = 15
    elif 4 <= first <= 7:
        kept = 20
    else:
        return 0, "position"
    if min(v[first : first + 3]) < cut.strong:
        return kept, "run_vad"
    if min(r[first : first + 3]) < cut.level:
        return kept, "run_rms"
    if max(v[:first]) >= cut.background:
        return kept, "prior_vad"
    if min(r[:first]) <= 0:
        return kept, "zero"
    if max(r[: first - 1]) > cut.quiet:
        return kept, "detached"
    if r[first - 1] >= cut.level:
        return kept, "too_loud"
    return kept, None


def _idle_kept(v, r, noise):
    """wake_preroll_start on continuous, idle history. Never used for eligibility."""
    voiced = [p >= LP5.onset for p in v]
    if not all(voiced[9:11]):
        return 15
    first = 9
    while first and voiced[first - 1]:
        first -= 1
    # VAD fallback: 1..3 quiet before a run through the old boundary.
    fallback = 9
    if 5 <= first <= 7 and not any(voiced[4:first]) and (first != 5 or not voiced[3]):
        fallback = 4
    floor = _floor(noise)
    if first > 7:
        if not all(voiced[9:13]) or min(r[7:9]) < max(f32(3 * floor), LP5.level):
            return PRIOR - fallback
        first = 7
    quiet = max(f32(floor * f32(1.8)), f32(0.002))
    lead = 0
    while (
        lead < min(4, first)
        and not voiced[first - lead - 1]
        and r[first - lead - 1] < quiet
    ):
        lead += 1
    return PRIOR - (min(first - lead, fallback) if lead >= 2 else fallback)


def _geometry(w, kept, onset, end):
    if not 0 <= onset < end:
        return "outside_mark"
    if (w + 1) * FRAME <= onset:
        return "too_early"
    start = (w - kept) * FRAME
    if start <= onset:
        return "covered"
    if start - EXTRA * FRAME <= onset:
        return "recoverable"
    return "partial" if start - EXTRA * FRAME < end else "too_late"


def _wave(vad, rms, onset, end):
    """Count one wave. Labels and times never enter the gate or its sensitivity."""
    scores, levels = vad.tolist(), rms.tolist()
    n = len(scores)
    noise = deque(maxlen=125)
    results = {arm: Counter() for arm in ARMS}
    mask = bytearray()
    idle = bytearray()
    for w in range(n):
        if scores[w] < LP5.background:
            noise.append(levels[w])
        if w < PRIOR:
            continue
        v, r = scores[w - PRIOR : w], levels[w - PRIOR : w]
        kept, reason = _candidate(v, r)
        mask.append(0 if reason else kept)
        idle.append(0 if reason else _idle_kept(v, r, noise))
        for arm in ARMS:
            count = results[arm]
            if kept and arm not in ("either", f"keep{kept}"):
                count["position"] += 1
            elif reason:
                count[reason] += 1
            else:
                count["eligible"] += 1
                first = next(i for i, x in enumerate(v) if x >= LP5.onset)
                count["bridge"] += int(r[first - 1] > LP5.quiet)
                matches = idle[-1] == kept
                count["idle" if matches else "base_changed"] += 1
                position = _geometry(w, kept, onset, end)
                count[position] += 1
                if matches:
                    count["idle_" + position] += 1
                for tag, delta in (("earlier_", -FRAME), ("later_", FRAME)):
                    count[tag + _geometry(w, kept, onset + delta, end)] += 1

    for i, kept in enumerate(mask):
        if not kept:
            continue
        for tag, other in (("prev_", i - 1), ("next_", i + 1)):
            state = (
                "edge"
                if not 0 <= other < len(mask)
                else ("kept" if mask[other] == kept else "lost")
            )
            for arm in ("either", f"keep{kept}"):
                results[arm][tag + state] += 1
    return results, mask, idle


def _sensitivity(vad, rms, mask):
    """Only the rows at the active or neighboring f32 boundary can change."""
    summary = {}
    v, r = vad.tolist(), rms.tolist()
    for name, threshold in LP5._asdict().items():
        data = rms if name in ("quiet", "level") else vad
        stats = Counter(equal=int((data == threshold).sum()))
        for tag, direction in (("lower", -1), ("higher", 1)):
            adjacent = float(np.nextafter(np.float32(threshold), np.float32(direction)))
            stats[tag + "_adjacent"] = int((data == adjacent).sum())
            stats[tag + "_gain"] = stats[tag + "_loss"] = 0
            changed = np.flatnonzero((data == threshold) | (data == adjacent))
            affected = {
                i
                for j in changed
                for i in range(max(0, int(j) - 23), min(int(j) + 1, len(mask)))
            }
            limits = LP5._replace(**{name: adjacent})
            for i in affected:
                _, reason = _candidate(v[i : i + PRIOR], r[i : i + PRIOR], limits)
                if bool(mask[i]) != (reason is None):
                    stats[tag + ("_loss" if mask[i] else "_gain")] += 1
        summary[name] = stats
    return summary


def _group():
    keys = (
        *VETO,
        "eligible",
        "idle",
        "base_changed",
        "bridge",
        *(
            prefix + name
            for prefix in ("", "idle_", "earlier_", "later_")
            for name in GEOMETRY
        ),
        *(
            prefix + state
            for prefix in ("prev_", "next_")
            for state in ("edge", "lost", "kept")
        ),
    )
    return dict(
        waves=0,
        frames=0,
        excluded=0,
        windows=0,
        short_waves=0,
        no_vad_waves=0,
        ulp={key: Counter() for key in LP5._fields},
        **{
            a: {k: Counter(dict.fromkeys(keys, 0)) for k in ("windows", "waves")}
            for a in ARMS
        },
    )


def _include(group, vad, results, sensitivity):
    group["waves"] += 1
    group["frames"] += len(vad)
    group["excluded"] += min(PRIOR, len(vad))
    group["windows"] += max(0, len(vad) - PRIOR)
    group["short_waves"] += int(len(vad) <= PRIOR)
    group["no_vad_waves"] += int(not np.any(vad >= LP5.onset))
    for key, count in sensitivity.items():
        group["ulp"][key].update(count)
    for arm, counts in results.items():
        group[arm]["windows"].update(counts)
        group[arm]["waves"].update(k for k, n in counts.items() if n)


def run(root: Path) -> dict:
    """One CPU session. Return aggregates, never per-wave decisions or signals."""
    require(
        (
            journey_crops.HZ,
            journey_crops.FRAME,
            front.hf.HZ,
            window.FRAME,
            window.BLOCK,
            window.CONTEXT,
        )
        == (16000, FRAME, 16000, FRAME, 512, 64)
        and front.ORT == "1.24.3",
        "lp5_format",
    )
    cases = journey_inputs.bank(root)
    require(Counter(c["cohort"] for c in cases.values()) == COHORTS, "lp5_inventory")
    engine = front.engine(root)
    total = _group()
    cohorts = {k: _group() for k in COHORTS}
    controls = {k: _group() for k in get_args(Control)}
    trace = sha256()
    for key, case in cases.items():
        cohort, control = case["cohort"], case["control"]
        require(
            key == case["id"]
            and (control in controls if cohort == "control" else control is None),
            "lp5_case",
        )
        pcm, shift = journey_crops._tracks(root, case, "solo")["escritorio"]
        require(shift == 0 and len(pcm) == case["samples"], "lp5_track")
        vad, rms = _trace(engine, pcm)
        results, mask, idle = _wave(vad, rms, case["onset"], case["end"])
        trace.update(encode([key, case["sha256"], len(vad)]))
        for block in (vad, rms, mask, idle):
            trace.update(block)
        sensitivity = _sensitivity(vad, rms, mask)
        groups = [total, cohorts[cohort]]
        if control is not None:
            groups.append(controls[control])
        for group in groups:
            _include(group, vad, results, sensitivity)
    require(
        digest(root / "assets/models/vad/silero_vad.onnx") == front.hf.VAD, "lp5_silero"
    )
    return dict(
        schema="nexa-lp5-screen-v1",
        source=dict(
            matrix=journey_inputs.MATRIX,
            vad=front.hf.VAD,
            ort=front.ORT,
            hz=16000,
            frame=FRAME,
            block=512,
            context=64,
            scene="solo",
            vad_proxy=True,
        ),
        trace_sha256=trace.hexdigest(),
        all=total,
        by_cohort=cohorts,
        by_control=controls,
    )
