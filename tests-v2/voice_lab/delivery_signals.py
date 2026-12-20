"""FT64-I. In-memory views of the first synthetic BA1 command publication.

The original trial stays attached to the native bytes, including any cut,
ambiguous source or missing tail evidence. Added zeros are not new capture,
and none of the views changes the trial's timestamps, permissions or labels.

At 16 kHz, left/both add the named duration on each specified side. Level
uses one clip-wide gain (at most 4, target peak 0.80). HP100 starts in the
steady state of the first sample and limits only its emitted values. The two
review profiles instead start from zero, use peak 0.75 and round once to
S16 after gain, as in the private archive's signal_dsp.rs.
"""

from collections import Counter
from pathlib import Path

import numpy as np

import activity_pcm
import delivery_bank as bank
import delivery_echo as echo
import delivery_reads as offline
from experiment import require
from hybrid_run import encode, sha
import journey_run as run
import signal_views as signal

ITEMS = "788942b1d323a51682b714ae53a3ff8ad605641ce12bf3d3ca86ff4b925db635"
NAMES = (
    "native",
    "left160",
    "left320",
    "both160",
    "both320",
    "level",
    "hp100",
    "hp_level",
    "level_both160",
    "review_peak",
    "review_hp100",
)
_PAD = 2560


def _level(pcm):
    peak = float(np.abs(pcm).max())
    gain = min(4.0, 0.80 / peak) if peak else 1.0
    return (pcm.astype(np.float64) * gain).astype("<f4")


def _hp100(pcm):
    result = pcm.astype(np.float64)
    previous, state = float(pcm[0]), 0.0
    for i, sample in enumerate(result):
        current = float(sample)
        state = signal.B * (current - previous) + signal.A * state
        result[i] = state
        previous = current
    return np.clip(result, -1.0, 1.0).astype("<f4")


def _freeze(pcm, size):
    require(
        type(pcm) is np.ndarray
        and pcm.shape == (size,)
        and pcm.dtype == np.dtype("<f4")
        and pcm.flags.c_contiguous
        and np.isfinite(pcm).all()
        and np.abs(pcm).max() <= 1.0
        and np.isfinite(np.square(pcm, dtype=np.float64).sum()),
        "ft64i_signal",
    )
    return np.frombuffer(pcm.tobytes(), dtype="<f4")


def _views(pcm):
    """Render one validated crop, with no shared filter state or re-cropping."""
    n = pcm.size
    level, hp = _level(pcm), _hp100(pcm)
    return dict(
        native=pcm,
        left160=_freeze(np.pad(pcm, (_PAD, 0)), n + _PAD),
        left320=_freeze(np.pad(pcm, (2 * _PAD, 0)), n + 2 * _PAD),
        both160=_freeze(np.pad(pcm, _PAD), n + 2 * _PAD),
        both320=_freeze(np.pad(pcm, 2 * _PAD), n + 4 * _PAD),
        level=_freeze(level, n),
        hp100=_freeze(hp, n),
        hp_level=_freeze(_level(hp), n),
        level_both160=_freeze(np.pad(level, _PAD), n + 2 * _PAD),
        review_peak=_freeze(signal.transform(pcm, "peak")[0], n),
        review_hp100=_freeze(signal.transform(pcm, "hp100")[0], n),
    )


def _bind(cases, ledger, baseline, items, pcm):
    require(
        len(cases) == 1204
        and list(cases) == list(ledger) == list(baseline) == list(items)
        and type(pcm) is dict
        and len(pcm) == 312,
        "ft64i_inventory",
    )
    selected = {}
    counts = Counter()
    for key, case in cases.items():
        entry, item = ledger[key], items[key]
        bits = baseline[key]["bits"]
        require(
            key == case["id"] == baseline[key]["condition"]["id"]
            and bits["command"] is (entry is not None)
            and (item is None) == (entry is None),
            "ft64i_join",
        )
        if entry is None:
            continue
        begin, end = entry["begin"], entry["end"]
        crop = pcm[entry["key"]]
        require(
            item["trace"]["unrepresentable"] == []
            and type(item["kind"]) is type(entry["kind"]) is int
            and item["kind"] == entry["kind"] in (1, 5)
            and item["leading_speech_cut"] is entry["leading_cut"]
            and item["ambiguous"] is entry["ambiguous"] is bits["ambiguous"]
            and bits["coverage"] is entry["complete"]
            and bits["desk"] is True
            and type(begin) is type(end) is type(item["samples"]) is int
            and 0 <= begin < end <= case["samples"]
            and begin % 1280 == 0
            and 0 < end - begin == item["samples"] == crop.size <= 112000,
            "ft64i_delivery",
        )
        # Enforces byte-backed, immutable, aligned f32le and exact S16/32768,
        # including the sign of digital zero. AC5-specific duration is unused.
        activity_pcm._units(crop, publication=False)
        require(sha(crop) == entry["key"], "ft64i_native")
        selected[key] = crop
        counts[case["cohort"]] += 1
    require(
        counts == {"reference": 44, "variant": 88, "control": 180}
        and list(pcm) == [ledger[k]["key"] for k in selected],
        "ft64i_order",
    )
    return selected


def _seals(*mappings):
    return tuple(sha(encode(list(m.items()))) for m in mappings)


def load(root: Path):
    """Return FT63-I unchanged, followed by ordered views of its 312 deliveries."""
    with run._evidence():
        require(
            signal.B.hex() == "0x1.f623a5fe5002dp-1"
            and signal.A.hex() == "0x1.ec474bfca005ap-1"
            and signal.MAX_GAIN == 4.0
            and signal.TARGET == 24576,
            "ft64i_review",
        )
        cases, ledger, baseline, items = echo.load(root)
        original = _seals(cases, ledger, baseline, items)
        require(original[-1] == ITEMS, "ft64i_items")
        other, pcm, entries, history = bank.load(root, offline.SPECS)
        require(
            original == _seals(other, entries, history, items)
            and original == _seals(cases, ledger, baseline, items),
            "ft64i_drift",
        )
        selected = _bind(cases, ledger, baseline, items, pcm)
        views = {k: _views(x) for k, x in selected.items()}
        return cases, ledger, baseline, items, views
