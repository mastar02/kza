"""HF473. Aggregate five authenticated HF110 v5 trials of one room.

Each signed contrast subtracts live (L) from peer (R) subblock counts
within one 1,500-frame trial. It cannot identify coincident subblocks,
speech, a source, or a preferred route. No timestamps or levels leave here.
The caller authenticates times and acquisition. v5 retains absence totals,
not runs. Only the producer checks each 12 s/10-poll bracket, return to
the same block, individual deltas and consent. The missing HF4 low_frames
total is never inferred. Only feasibility of HF12 counts can be checked.
"""

import xvf_monitor as monitor

_ORDER = ("reference", "fast", "fast", "reference", "auto")
_ROOMS = ("escritorio", "living", "hall", "cocina")
_FRAMES = 2 * monitor.FRAMES
_RAW = (
    "live_zero",
    "live_unit",
    "peer_zero",
    "peer_unit",
    "both_floor",
    "mismatch",
    "live_varying",
    "live_raised",
    "live_strong",
    "peer_varying",
    "peer_raised",
    "peer_strong",
    "during_floor_varying",
    "during_floor_raised",
    "during_floor_strong",
    "during_zero_varying",
)
_KEYS = ("measured_frames", "paired_frames", *("raw_" + k for k in _RAW))
_POLLS = ("target_bracketed_polls", "other_room_unavailable_polls")
_RESULT = {
    "schema",
    "room",
    "profile",
    "blocks",
    "counts",
    "reference_confirmed",
    "trial_route_written",
    "recognized_speech_measured",
    *_POLLS,
}


def _need(valid):
    if not valid:
        raise ValueError("hf473_invalid")


def _fields(value, keys):
    _need(
        type(value) is dict
        and value.keys() == set(keys)
        and all(type(k) is str for k in value)
    )


def _counts(watch, counts):
    _fields(counts, _KEYS)
    _need(
        all(type(n) is int and 0 <= n <= 4 * _FRAMES for n in counts.values())
        and counts["measured_frames"] == counts["paired_frames"] == _FRAMES
        and counts["raw_mismatch"] <= _FRAMES
    )
    raw = {"raw_" + name: counts["raw_" + name] for name in _RAW}
    payload = b"".join(
        monitor._wire(tag << 3) + monitor._wire(n)
        for tag, n in enumerate(raw.values(), 1)
    )
    # HF110 omits low_frames. For live floor size L and symmetric difference
    # M, the smallest possible watchdog set has size |L-M| (toggle members
    # first). This tests feasibility only. Never report it as an observation.
    live = counts["raw_live_zero"] + counts["raw_live_unit"]
    lower = abs(live - counts["raw_mismatch"])
    try:
        checked = watch._raw_pair_counts(payload, _FRAMES, lower)
    except ValueError:
        raise ValueError("hf473_invalid") from None
    _need(checked == raw)


def _trial(watch, row, profile, previous):
    _fields(row, ("start", "end", "result"))
    start, end, result = row["start"], row["end"], row["result"]
    _need(
        type(start) is int
        and type(end) is int
        and previous <= start < end < 1 << 64
        and 120 <= end - start <= 305
    )
    _fields(result, _RESULT)
    _need(
        type(result["schema"]) is str
        and result["schema"] == "xvf-right-hf110-v5"
        and type(result["room"]) is str
        and result["room"] in _ROOMS
        and type(result["profile"]) is str
        and result["profile"] == profile
        and type(result["blocks"]) is int
        and result["blocks"] == 2
        and result["reference_confirmed"] is True
        and result["trial_route_written"] is (profile != "reference")
        and result["recognized_speech_measured"] is False
    )
    # One initial fetch, four boundaries (transition, settling, two kept).
    # Each boundary waits >=1 s per poll and must succeed within 65 s.
    polls = 1 + min(end - start, 4 * 65)
    _need(
        all(type(result[k]) is int for k in _POLLS)
        and 0 <= result["target_bracketed_polls"] <= 30
        and 0 <= result["other_room_unavailable_polls"] <= 3 * polls
    )
    _counts(watch, result["counts"])
    return result


def summarize(watch, series):
    """Validate the full schedule. Preserve replica order within each profile."""
    _need(type(series) is list and len(series) == len(_ORDER))
    _need(
        getattr(watch, "_RAW_PAIRS", None) == _RAW
        and callable(getattr(watch, "_raw_pair_counts", None))
    )
    room = None
    previous = 0
    groups = {name: [] for name in _ORDER}
    for row, profile in zip(series, _ORDER, strict=True):
        trial = _trial(watch, row, profile, previous)
        _need(room is None or room == trial["room"])
        room = trial["room"]
        previous = row["end"]
        groups[profile].append(trial)

    profiles = {}
    for profile, trials in groups.items():
        values = [t["counts"] for t in trials]
        profiles[profile] = dict(
            trials=len(trials),
            frames=_FRAMES * len(trials),
            subblocks=4 * _FRAMES * len(trials),
            counts={key: sum(c[key] for c in values) for key in _KEYS},
            right_minus_left={
                k: [c["raw_peer_" + k] - c["raw_live_" + k] for c in values]
                for k in ("raised", "strong")
            },
            **{key: sum(t[key] for t in trials) for key in _POLLS},
        )
    return dict(
        schema="xvf-right-series-hf473-v1",
        room=room,
        recognized_speech_measured=False,
        profiles=profiles,
    )
