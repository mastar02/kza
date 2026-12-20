"""FT69-P. Four synthetic BA1 views at two fixed Whisper frame phases.

At 16 kHz, 80 samples shift a 160-sample hop by half a hop. The paired
160 ms context adds 16 whole hops. Added silence and finite endpoints can
also affect decoding. The original publication, its labels and permissions
remain unchanged.

load authenticates the original FT64 inventory. The runner seals selection,
ordered jobs, source and engine. capture and verify require every selected
case's complete quartet in any order, even if two waveforms are identical.
"""

from pathlib import Path

import numpy as np

import delivery_signal_probe as probe
import delivery_signal_runs as source
import delivery_signal_verify as judge
import delivery_signals as signals
from experiment import require
import journey_run as run

NAMES = ("native", "left5", "left160", "left165")
_EXTRA = dict(zip(NAMES, (0, 80, 2560, 2640), strict=True))


def _plan(jobs):
    schedule = probe._plan_views(jobs, NAMES, _EXTRA)
    groups = {}
    for k, view, raw in schedule:
        groups.setdefault(k, {})[view] = raw
    for group in groups.values():
        require(group.keys() == _EXTRA.keys(), "ft69p_quartet")
        native = group["native"]
        signals.activity_pcm._units(np.frombuffer(native, "<f4"), publication=False)
        # The common planner already checked exact relative lengths. Match
        # the prefix and suffix as bytes, including the sign of zero.
        for view, n in _EXTRA.items():
            raw = group[view]
            require(raw.startswith(bytes(4 * n)) and raw.endswith(native), "ft69p_pcm")
    return schedule


def _shift(pcm):
    return np.frombuffer(bytes(4 * _EXTRA["left5"]) + pcm.base, dtype="<f4")


def load(root: Path):
    """Reuse both common FT64 buffers only after verifying the full source."""
    with run._evidence():
        data = signals.load(root)
        source._waves(data)
        views = {
            k: dict(
                native=group["native"],
                left5=_shift(group["native"]),
                left160=group["left160"],
                left165=_shift(group["left160"]),
            )
            for k, group in data[-1].items()
        }
        _plan(
            [
                (k, name, pcm)
                for k, group in views.items()
                for name, pcm in group.items()
            ]
        )
        return *data[:4], views


async def capture(root: Path, jobs: list[tuple[str, str, np.ndarray]]) -> dict:
    """Capture one serial COMMAND pass with the historical worker settings."""
    return await probe._capture_jobs(root, jobs, _plan)


def verify(jobs, record, identity):
    """Verify phase geometry and the full ordered request/response trace."""
    with run._evidence():
        _plan(jobs)
        return judge._verify(jobs, record, identity, NAMES)
