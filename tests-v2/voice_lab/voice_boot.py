"""Offline rehearsal of a *post-switch* voice path check with synthetic v1 polls.

A caller must first establish the intended release and units independently.
Poll timestamps mark local request starts, not successful replies, a subscriber
identity, the length of an outage or any particular command. This module neither
attaches a listener nor changes readiness, privacy, delivery or deployment.
"""

from collections import Counter
from io import BytesIO

import voice_health as health

# Two consecutive samples at the 1 s cadence of the existing passive probe.
# Keep scheduling tolerance separate from audiod's 2 s frame expiry.
MIN_GAP_MS = 500
MAX_GAP_MS = 1500
EXPIRES_MS = 2000


def _counters(row):
    return {
        "utterances_dropped": row["audio"]["utterances_dropped"],
        "utterances_lagged": row["audio"]["utterances_lagged"],
        "stream_losses": row["brain"]["stream_losses"],
        "subscribe_failures": row["brain"]["subscribe_failures"],
    }


def _eligible(row):
    return (
        "error" not in row
        and row["audio_state"] == row["brain_state"] == 1
        and row["connected"]
        # Overlap can include an old receiver. Never create a test subscription.
        and row["listeners"] == 1
        and row["rooms"].keys() == set(health.ROOMS)
        and all(
            health._fresh(mic)
            and mic["age_ms"] < EXPIRES_MS
            and mic["signal"]
            and not mic["bad"]
            and "signal_faults" in mic
            for mic in row["rooms"].values()
        )
    )


def _stable(before, after):
    if (
        any(before[k] >= after[k] for k in ("audio_ms", "brain_ms"))
        or _counters(before) != _counters(after)
        or health.MAX_UINT in _counters(after).values()
    ):
        return False
    for room, now in after["rooms"].items():
        old = before["rooms"][room]
        if (
            health._room_edge("covered", old, now) != "covered"
            or not old["frames"] < now["frames"] < health.MAX_UINT
            or old["signal_faults"] != now["signal_faults"]
            or old["dropped"] != now["dropped"]
            or old["recoveries"] != now["recoveries"]
        ):
            return False
    return True


def assess(series: bytes) -> dict:
    """Describe the first and latest matching pair in a synthetic probe series.

    Args:
        series: In-memory JSONL as projected by watch_audio.series, one run.

    Returns:
        A fresh decision at the *last* poll plus independent loss evidence.
        The counter maxima include the initial poll. They are process totals,
        never summed across restarts or attributed to missing subscribers.
    """
    previous = first = None
    eligible = False
    maxima = None
    errors = unconnected = missing = overlap = interrupted = 0
    for index, row in enumerate(health._records(BytesIO(series)), 1):
        edge, dt = health._edge(previous, row, MAX_GAP_MS, Counter())
        continuous = edge == "covered" and dt >= MIN_GAP_MS
        interrupted += previous is not None and not continuous
        if "error" in row:
            errors += 1
        else:
            missing += row["listeners"] == 0
            overlap += row["listeners"] > 1
            unconnected += not row["connected"]
            counts = _counters(row)
            if maxima is None:
                maxima = counts
            else:
                for k, n in counts.items():
                    maxima[k] = max(maxima[k], n)

        current = _eligible(row)
        confirmed = continuous and eligible and current and _stable(previous, row)
        if confirmed and first is None:
            first = row["ms"]
        previous, eligible = row, current

    return dict(
        polls=index,
        errors=errors,
        interrupted_intervals=interrupted,
        no_listener_polls=missing,
        overlap_polls=overlap,
        disconnected_polls=unconnected,
        first_confirmed_poll_ms=first,
        last_poll_ms=row["ms"],
        last_pair_confirmed=confirmed,
        counter_maxima=maxima,
    )
