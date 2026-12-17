"""HF15-P. Reuse HF6 synthetic sources and cold windows without scoring them."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import NamedTuple

import numpy as np

import peer_phase as phase
import peer_voice as hf
from experiment import require
from hybrid_run import sha
from peer_phase_events import Check


class Trial(NamedTuple):
    index: int
    item: int
    profile: str
    level: str
    length: int
    lookup: Callable[[int], Check]


def _spoken(sources, anchors, pins):
    """Retain one gain for all placements. No window is inferred here."""
    items = tuple(phase.ITEMS)
    for index, (voice, item, profile, row, src) in enumerate(sources):
        mark, end = row.get("onset"), row.get("end")
        require(
            type(voice) is int
            and type(item) is int
            and voice == index // 12
            and item == items[index // 2 % 6]
            and profile == ("near", "far")[index % 2]
            and row.get("id") == f"tune-{voice}-{item:03}-{index % 2}"
            and row.get("profile") == profile
            and row.get("split") == "tune"
            and row.get("schema") == "nexa-synthetic-v1"
            and type(mark) is type(end) is int
            and isinstance(src, np.ndarray)
            and src.dtype == np.dtype("<f4")
            and src.ndim == 1
            and len(src) == row.get("samples")
            and 29440 <= mark <= end - 2560
            and end + 29440 <= len(src)
            and np.all((src >= -1) & (src < 1)),
            "hf15_source",
        )
        start = mark - 1600
        for level in hf.LEVELS:
            gain = hf._gain(src[start : start + hf.N], level)
            if item in hf.ITEMS:
                # Rebind the complete HF5 series, including its two edge views.
                for offset in (start, mark - 29440, end - 2560):
                    pins.append(
                        sha(hf._s16(src[offset : offset + hf.N], gain).tobytes())
                    )
                key = voice, hf.ITEMS[item], profile, level
                require(anchors.get(key) == pins[-3], "hf15_anchor")
            yield item, profile, level, end - mark, src, mark, gain


def _background(controls, pins):
    families = ("white", "filtered", "mains", "pulsed", "tone", "knocks")
    fixed = ("silence", "dc", "saturated", "tail_16ms")
    for index, (pcm, meta) in enumerate(controls):
        if index < 36:
            family = families[index // 6]
            level = hf.LEVELS[index % 2]
            take = index // 2 % 3
            require(type(meta.get("take")) is int and meta["take"] == take, "hf15_take")
        else:
            family, level = fixed[index - 36], "fixed"
        require(
            meta.get("group") == "control"
            and meta.get("family") == family
            and meta.get("level") == level
            and isinstance(pcm, np.ndarray)
            and pcm.dtype == np.dtype("<i2")
            and pcm.shape == (hf.N,),
            "hf15_control",
        )
        pins.append(sha(pcm.tobytes()))
        yield family, level, pcm


def trials(catalog, pool: phase.Pool) -> Iterator[Trial]:
    """Accept only a prevalidated HF6 catalog. Lookup deltas are in samples."""
    sources, controls, anchors = catalog
    require((len(sources), len(controls), len(anchors)) == (36, 40, 48), "hf15_grid")
    pins = []
    spoken = list(_spoken(sources, anchors, pins))
    background = list(_background(controls, pins))
    require(
        len(spoken) == 72 and len(pins) == hf.SIZE and hf._seal(pins) == phase.SERIES,
        "hf15_series",
    )
    # Create each padded buffer and lookup cache only as its trial is requested.
    for index, (item, profile, level, length, src, mark, gain) in enumerate(spoken):
        lookup = phase._voice(pool, index, src, mark, gain)
        yield Trial(index, item, profile, level, length, lookup)
    for index, (family, level, pcm) in enumerate(background, start=len(spoken)):
        yield Trial(index, -1, family, level, 0, phase._control(pool, index, pcm))


def receipt(pool: phase.Pool) -> dict:
    """Seal effective queries and cold inference, never estimate logical uses."""
    # HF6 checks exact replay consumption and the byte cap. Only expose fields
    # independent of its logical-opportunity argument. Compare all five on replay.
    proof = pool.receipt(len(pool.entries))
    return {
        key: proof[key]
        for key in ("unique_windows", "calls", "pcm_order", "lookup", "peaks")
    }
