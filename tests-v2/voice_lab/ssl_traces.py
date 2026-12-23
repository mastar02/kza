"""KS828. Rebuild KS824 wave identities and clocks before any scoring.

The caller authenticates the receipts, checks training exclusions with
ssl_acquire._targets and compares feature hashes and ridge scores across
replicas. Here only Silero runs again. The order stamp binds the keys of
each traversal, because JSON serialization sorts the trace dictionaries.
"""

import math
from pathlib import Path
import re

from experiment import outside, require
from hybrid_run import encode, sha
import ssl_window
import template_prefix_run as banks

_BANKS = ("ba1", "hf2", "wn4")
_FIELDS = {"pcm", "p12", "vad", "tick", "score", "features"}


def _check_wave(vad, raw, target, row, seen):
    require(type(row) is dict and row.keys() == _FIELDS, "ks828_fields")
    require(type(target) is tuple and len(target) == 2, "ks828_reference")
    require(
        type(raw) is bytes
        and 0 < len(raw) <= 2560 * ssl_window.front.MAX_FRAMES
        and len(raw) % 2560 == 0,
        "ks828_pcm",
    )
    pin, p12 = target
    digest = sha(raw)
    require(
        type(pin) is type(row["pcm"]) is str
        and pin == digest == row["pcm"]
        and digest not in seen,
        "ks828_pcm",
    )
    seen.add(digest)
    frames = len(raw) // 2560
    require(
        (p12 is None or type(p12) is int and 12 <= p12 <= frames)
        and type(row["p12"]) is type(p12)
        and row["p12"] == p12,
        "ks828_p12",
    )
    f, tick, _ = ssl_window.window(vad, raw)
    require(
        type(row["vad"]) is type(f)
        and row["vad"] == f
        and type(row["tick"]) is type(tick)
        and row["tick"] == tick
        and tick == (f + 13 if f is not None and f + 13 <= frames else None),
        "ks828_clock",
    )
    features, score = row["features"], row["score"]
    if tick is None:
        require(features is score is None, "ks828_absent")
    else:
        # Ridge outputs signed margins, including values outside [0, 1].
        require(type(score) is float and math.isfinite(score), "ks828_score")
        require(
            type(features) is str and re.fullmatch("[0-9a-f]{64}", features),
            "ks828_features",
        )


def validate(root, targets, trace, order, reverse):
    """Return canonical case maps after replaying the requested traversal."""
    require(
        type(reverse) is bool
        and isinstance(root, Path)
        and root.is_absolute()
        and outside(root) == root,
        "ks828_inputs",
    )
    require(
        all(type(d) is dict and set(d) == set(_BANKS) for d in (targets, trace, order)),
        "ks828_banks",
    )
    seen = set()
    catalog = {}
    vad = ssl_window.front.engine(root)
    for name in reversed(_BANKS) if reverse else _BANKS:
        refs, rows = targets[name], trace[name]
        cases, audio = banks._waves(root, name, reverse)
        require(
            all(type(d) is dict for d in (cases, audio, refs, rows))
            and len(cases) == banks._SIZES[name]
            and cases.keys() == audio.keys() == refs.keys() == rows.keys()
            and all(type(key) is str and key for key in cases),
            "ks828_cases",
        )
        keys = list(reversed(cases)) if reverse else list(cases)
        require(
            list(audio) == keys
            and type(order[name]) is str
            and order[name] == sha(encode(keys)),
            "ks828_order",
        )
        for key in keys:
            _check_wave(vad, audio[key], refs[key], rows[key], seen)
        catalog[name] = cases
        del audio
    return {name: catalog[name] for name in _BANKS}
