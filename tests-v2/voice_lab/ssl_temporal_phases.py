"""KS846. Independently replay the KS840 training labels, without the encoder.

The caller verifies the other receipt fields and provenance. WN3 authenticates
the templates, PCM, order and spans. Only the first annotated interval counts
for coverage, even on bare and quoted controls. Partial and outside describe
sample overlap, separate from the required four occupied temporal quarters.
"""

from bisect import bisect_left
import hashlib
from itertools import pairwise
import struct

from experiment import require
from hybrid_run import encode, sha
import ssl_probe
import ssl_window
import template_prefix_run as banks
from whisper_contrast_text import RIVALS


def _label(line, token):
    # Use the WLA2 script rotation, independent of the trainer's text lookup.
    # WN3 starts with name=1, rival=2, narrative lead=3, on/off=4/5.
    require(type(token) is int, "ks846_symbol")
    if line.role == "bare":
        require(token in (4, 5), "ks846_symbol")
        return 7
    if line.role == "quote":
        require(token == 3, "ks846_symbol")
        return 8
    if line.role == "rival":
        rival = (line.group % 6 + line.group // 12) % 6
        require(
            token == 2 and line.text.startswith(RIVALS[rival] + ", "), "ks846_rival"
        )
        return rival + 1
    require(token == 1 and line.text.startswith("Nexa, "), "ks846_symbol")
    return 0


def _steps(left, right, start, end, label):
    row = [0] * 63
    if label >= 7:
        return row
    # Each full 400-sample field starts 320 samples after the preceding one.
    # Round quarter boundaries *up* to the first integer sample they own.
    centers = range(left + 200, right - 200 + 1, 320)
    edges = [
        bisect_left(centers, ((4 - k) * start + k * end + 3) // 4) for k in range(5)
    ]
    for code, (a, b) in enumerate(pairwise(edges), 1 if label == 0 else 5):
        require(a < b, "ks846_quarters")
        row[a:b] = [code] * (b - a)
    return row


def verify(root, fit):
    """Rebuild both little-endian int64 digests and return aggregate counts."""
    require(type(fit) is dict, "ks846_fit")
    labels = fit.get("labels")
    require(
        type(labels) is dict
        and labels.keys() == {"classes", "parts"}
        and all(type(v) is str for v in labels.values()),
        "ks846_labels",
    )
    training, exposures = banks._learn(root)
    ssl_probe._partition(training)
    require(
        type(fit.get("exposures")) is str
        and fit["exposures"] == sha(encode(sorted(exposures))),
        "ks846_exposures",
    )
    vad = ssl_window.front.engine(root)
    classes, parts = hashlib.sha256(), hashlib.sha256()
    counts = {name: [0] * 9 for name in ("classes", "parts", "partial", "outside")}
    for example, raw, spans in training:
        f, tick, pcm = ssl_window.window(vad, raw, training=True)
        require(
            type(f) is int
            and f >= 0
            and type(tick) is int
            and tick == f + 13
            and pcm is not None,
            "ks846_window",
        )
        token, start, end = spans[0]
        label = _label(example.line, token)
        left, right = (f - 3) * 1280, tick * 1280
        if end <= left or start >= right:
            counts["outside"][label] += 1
        elif start < left or end > right:
            counts["partial"][label] += 1

        steps = _steps(left, right, start, end, label)
        classes.update(struct.pack("<q", label))
        parts.update(struct.pack("<63q", *steps))
        counts["classes"][label] += 1
        for step in steps:
            counts["parts"][step] += 1

    require(classes.hexdigest() == labels["classes"], "ks846_classes")
    require(parts.hexdigest() == labels["parts"], "ks846_parts")
    return counts
