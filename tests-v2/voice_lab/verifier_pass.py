"""WT453-Q. Offline, synthetic second opinions on delivered type-5 intervals.

Use a single process per VD54-I CPU reader. Revalidating needs that same
environment and its assets but never opens a model. The caller authenticates
the publication inventory, producer and full payload independently. The
observed latencies describe new reads only and do not replace the house clock.
"""

import math
from pathlib import Path
import subprocess

import numpy as np

from experiment import Invalid, require
from hybrid_run import encode, sha
import profile_stage as stage
from voice_design_cross import CONTEXT
import voice_design_pass as vd
import voice_design_readers as readers

_BAD = (
    OSError,
    RuntimeError,
    ImportError,
    subprocess.SubprocessError,
    ArithmeticError,
    TypeError,
    ValueError,
    AttributeError,
    LookupError,
)


def _native(value):
    if type(value) is dict:
        return all(type(k) is str and _native(v) for k, v in value.items())
    if type(value) is list:
        return all(map(_native, value))
    if type(value) is float:
        return math.isfinite(value)
    return value is None or type(value) in (str, int, bool)


def _header(root, name, pcm):
    require(
        isinstance(root, Path) and type(name) is str and name in ("cohere", "nano"),
        "wt453q_reader",
    )
    stage.private(root, folder=True)
    require(type(pcm) is dict and 1 <= len(pcm) <= 222, "wt453q_inventory")
    rows = []
    for key, x in pcm.items():
        require(
            type(key) is str
            and type(x) is np.ndarray
            and x.dtype.metadata is None
            and 0 < x.size <= vd.CAPTURE_LIMIT
            and x.size % 1280 == 0
            and readers._signal(x).hex() == key,
            "wt453q_pcm",
        )
        # The VD54-H signal check allows +1 and fractions of an S16 unit.
        # Require exactly the bytes obtainable from normalized signed samples.
        units = x * np.float32(32768)
        require(
            x.max() < 1
            and np.array_equal(units, np.rint(units))
            and not np.any((x == 0) & np.signbit(x)),
            "wt453q_s16",
        )
        rows.append([key, x.size])
    context = vd._runtime(root, name)
    require(sha(encode(context)) == CONTEXT[name], "wt453q_runtime")
    return dict(
        schema="nexa-synthetic-wt453-verifier-v1",
        name=name,
        context=context,
        rows_sha256=sha(encode(rows)),
    )


def _receipt(header, run):
    data = dict(header, run=run, run_sha256=sha(encode(run)))
    require(_native(data), "wt453q_json")
    # A run and its own digest alone do not identify the reader.
    return dict(data, binding_sha256=sha(encode(data)))


def acquire(root: Path, name: str, pcm) -> dict:
    """Preserve both physical passes, including empty and divergent reads."""
    try:
        header = _header(root, name, pcm)
        before = encode(header)
        run = vd._infer(root, name, pcm)
        vd._check_inference(name, run, pcm)
        require(encode(_header(root, name, pcm)) == before, "wt453q_changed")
        return _receipt(header, run)
    except _BAD:
        pass
    raise Invalid("wt453q_acquire") from None


def verify(root: Path, name: str, pcm, payload) -> tuple[dict, dict]:
    """Return each text with its own wall time, in first-use order both ways."""
    try:
        header = _header(root, name, pcm)
        return _observations(name, pcm, payload, header)
    except _BAD:
        pass
    raise Invalid("wt453q_verify") from None


def _observations(name, pcm, payload, header):
    """Decode a checked envelope. This alone never attests a native runtime."""
    try:
        require(
            type(payload) is dict
            and _native(payload)
            and encode(payload) == encode(_receipt(header, payload["run"])),
            "wt453q_payload",
        )
        run = payload["run"]
        # VD54-I checks both physical sequences, row lengths, diagnostics,
        # states and clocks before either pass can be indexed by digest.
        _, metrics = vd._check_inference(name, run, pcm)
        metrics["diagnostics"] = dict(metrics["diagnostics"])
        orders = {}
        for order, rows in zip(("forward", "reverse"), run["passes"], strict=True):
            by_key = {
                row["key"]: dict(
                    text=row["read"]["text"], latency_ms=row["wall_ns"] / 1_000_000
                )
                for row in rows
            }
            orders[order] = {key: by_key[key] for key in pcm}
            stats = metrics[order]
            stats["states"] = dict(stats["states"])
            stats["late"] = sum(row["wall_ns"] >= 1_800_000_000 for row in rows)
            stats["max_ns"] = max(row["wall_ns"] for row in rows)
        return orders, metrics
    except _BAD:
        pass
    raise Invalid("wt453q_verify") from None
