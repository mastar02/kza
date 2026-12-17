"""WE4-W. A conservative acoustic window on sealed, idle WE3 traces only."""

from collections import deque

from name_cover import BANK_MIN, PREROLL, native_score as f32
from rearm_proof_inputs import Tick
from wake_onset_gate import BACKGROUND, VOICE, _floor, describe

RECENT = 15
POST = 15
LOOK_BEHIND = 36
RATIO = f32(1.8)


def _result(reasons, fire=None):
    return dict(
        qualified=not reasons,
        reasons=reasons,
        start=fire - PREROLL if not reasons else None,
        fire=fire if not reasons else None,
        end=fire + POST + 1 if not reasons else None,
    )


def _level_return(ticks, quiet, fire, end):
    # As in runtime.rs, the observation at fire enters the initial endpoint
    # floor only after the onset test. The fire itself is not an endpoint tick.
    noise = deque((t.rms for t in ticks[:quiet] if t.vad < BACKGROUND), maxlen=125)
    for t in ticks[quiet : fire + 1]:
        if t.rms >= f32(_floor(noise) * RATIO):
            return True
        if t.vad < BACKGROUND:
            noise.append(t.rms)

    # On the branch with no voice, peak_voice_rms stays zero. A downward
    # correction replays all post-fire frames against the lower threshold.
    floor = _floor(noise)
    below = []
    post = ticks[fire + 1 : end]
    for t in post:
        if t.vad < 0.5 and t.rms < floor:
            below.append(t.rms)
            if len(below) >= 3:
                candidate = max(f32(0.0006), sorted(below)[2])
                if candidate < f32(floor * f32(0.85)):
                    floor = candidate
    return any(t.rms >= f32(floor * RATIO) for t in post)


def evaluate(ticks: list[Tick], event: dict) -> dict:
    """Return an absolute half-open interval in frames, never a permission.

    The caller authenticates the synthetic cache and delivery. Invalid WE3
    inputs raise experiment.Invalid. Acoustic vetoes have no usable interval.
    """
    candidates = describe(ticks, event)["candidates"]
    if len(candidates) != 1:
        return _result(["multiple_candidates"])
    (candidate,) = candidates
    cross, fire = candidate["cross"], candidate["fire"]
    if fire is None:
        return _result(["no_fire"])

    before, after = candidate["at_cross"], candidate["at_fire"]
    first, last = before["first_voiced"], cross - before["age"]
    begin, end = before["start"], fire + 1 + POST
    # The initial plateau, including its maximum, is one WE3 candidate.
    returned = any(
        ticks[i - 1].bank < BANK_MIN <= ticks[i].bank
        for i in range(cross + 1, fire + 1)
    )
    earlier = ticks[max(0, begin - LOOK_BEHIND) : begin]
    voiced = sum(t.vad >= VOICE for t in ticks[max(0, fire - RECENT) : fire])
    reasons = [
        name
        for name, failed in (
            ("bank_return", returned),
            ("cross_rejected", not before["ok"]),
            ("fire_not_recency_only", after["reject"] != ["no_recent_vad"]),
            ("vad_age", after["age"] != 6),
            ("preroll_vad", voiced < 3),
            ("onset_moved", first != after["first_voiced"]),
            ("split_voice", any(t.vad < VOICE for t in ticks[first : last + 1])),
            ("earlier_voice", any(t.vad >= VOICE for t in earlier)),
            ("short_tail", end > len(ticks)),
            ("digital_blank", any(not t.energy for t in ticks[begin:end])),
            ("vad_return", any(t.vad >= BACKGROUND for t in ticks[last + 1 : end])),
            ("level_return", _level_return(ticks, last + 1, fire, end)),
        )
        if failed
    ]
    return _result(reasons, fire)
