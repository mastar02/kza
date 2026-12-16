"""HF8. Contraste de coincidencia con near_zero en un único prefijo v1."""

from dataclasses import dataclass
from typing import BinaryIO

import voice_health as health
import wake_context as hf7

GROUPS = ("center", "before", "after", "both", "remote", "none")


@dataclass(frozen=True)
class _Comparable(hf7._Delta):
    original: bool


def _near_only(a, b, raw):
    # Preserve all other vetoes, including a fault in a different room
    # hidden by the first reason returned by HF7.
    projected = b["rooms"].copy()
    marked = False
    for name in health.ROOMS:
        old, new = a["rooms"].get(name), b["rooms"].get(name)
        faults = health.SignalFaults()
        faults.observe(health._room_edge("covered", old, new), raw.ms, old, new)
        if not faults.intervals or any(
            count for field, count in faults.totals.items() if field != "near_zero"
        ):
            return None
        if faults.totals["near_zero"]:
            marked = True
            # Preserve every other field of the final snapshot. This check
            # must never restore an unrelated counter from the old endpoint.
            subset = new["signal_faults"] | {
                "near_zero": old["signal_faults"]["near_zero"]
            }
            projected[name] = new | {"signal_faults": subset}
    return hf7._delta(a, b | {"rooms": projected}, False) if marked else None


def _delta(a, b):
    raw = hf7._delta(a, b, False)
    admitted = _near_only(a, b, raw) if raw.kind == "device_fault" else raw
    if admitted is None or admitted.kind != "strict":
        return raw
    rooms = {}
    for name, counts in admitted.rooms.items():
        old, new = a["rooms"][name], b["rooms"][name]
        rooms[name] = counts | dict(
            captured_frames=new["frames"] - old["frames"],
            near_zero_frames=new["signal_faults"]["near_zero"]
            - old["signal_faults"]["near_zero"],
        )
    return _Comparable(raw.ms, "strict", rooms, raw.kind == "strict")


def _group(name, marks):
    before, center, after = marks
    if name in center:
        return "center"
    if name in before:
        return "both" if name in after else "before"
    if name in after:
        return "after"
    return "remote" if any(marks) else "none"


class _Exposure(hf7._Totals):
    def __init__(self, name=None):
        super().__init__()
        if name is not None:
            self.rooms = {name: self.rooms[name]}
        for room in self.rooms.values():
            room.update(captured_frames=0, near_zero_frames=0, near_zero_ms=0)

    def add(self, center, context):
        super().add(center, context)
        for name, counts in center.rooms.items():
            room = self.rooms[name]
            room["captured_frames"] += counts["captured_frames"]
            room["near_zero_frames"] += counts["near_zero_frames"]
            # Audio time, not wall time. Quantization of the polling clock
            # alone can give one more frame than observed_ms // 80.
            room["near_zero_ms"] += 80 * counts["near_zero_frames"]


def _flat(totals, name):
    return dict(
        intervals=totals.intervals,
        observed_ms=totals.ms,
        **totals.report()["rooms"][name],
    )


class _Recent(hf7._Stratum):
    def __init__(self):
        super().__init__()
        self.comparable = _Exposure()
        self.windows = _Exposure()
        self.no_playback_block = _Exposure()
        self.baseline = hf7._Totals()
        self.parts = {
            name: {group: _Exposure(name) for group in GROUPS} for name in health.ROOMS
        }

    def accept(self, left, center, right):
        if center is None or center.kind != "strict":
            return
        n = self.windows.intervals
        super().accept(left, center, right)
        if self.windows.intervals == n:
            return
        context = left, center, right
        if all(d.original for d in context):
            self.baseline.add(center, context)
        marks = [
            {k for k, v in d.rooms.items() if v["near_zero_frames"]} for d in context
        ]
        for name, counts in center.rooms.items():
            # Only one room contributes to its bin. Keep all rooms in context
            # so a remote VAD positive still vetoes no_vad_any.
            one = hf7._Delta(center.ms, center.kind, {name: counts})
            self.parts[name][_group(name, marks)].add(one, context)

    def partition(self):
        result = {}
        for name, bins in self.parts.items():
            room = {key: _flat(bucket, name) for key, bucket in bins.items()}
            for k, count in _flat(self.windows, name).items():
                if type(count) is int:
                    health._check(sum(b[k] for b in room.values()) == count)
            for k, v in _flat(self.baseline, name).items():
                health._check(room["none"][k] == v)
            result[name] = room
        return result


def _summary(stream):
    recent = _Recent()
    elapsed = 0
    excluded = {}
    previous = left = center = None
    for n, row in enumerate(health._records(stream), 1):
        if previous is not None:
            right = _delta(previous, row)
            elapsed += right.ms
            if right.kind != "strict":
                cut = excluded.setdefault(right.kind, dict(intervals=0, observed_ms=0))
                cut["intervals"] += 1
                cut["observed_ms"] += right.ms
            recent.accept(left, center, right)
            left, center = center, right
        previous = row
    recent.accept(left, center, None)
    return dict(
        schema="nexa-floor-context-v1",
        polls=n,
        elapsed_ms=elapsed,
        excluded=excluded,
        rooms=recent.partition(),
        **recent.report("strict"),
    )


def summarize(stream: BinaryIO) -> dict:
    """Sólo agregados por sala y grupo de ventanas. Sin concatenar series."""
    try:
        return _summary(stream)
    except (KeyError, ValueError, RecursionError):
        pass
    raise ValueError("invalid_floor_context")
