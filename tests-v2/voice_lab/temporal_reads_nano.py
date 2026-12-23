"""HX906. Two WT453 Nano passes per compatible batch of synthetic HX904 clips.

The caller authenticates the complete occurrence inventory, seals every
receipt and checks all batch indices. Incompatible intervals remain bound
to the inventory. No padding, text selection, queue timing or authorization.
"""

from contextlib import contextmanager
from importlib import import_module
from itertools import batched
from pathlib import Path
import re

import numpy as np

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import verifier_pass as vp

PLAN = "556b58409fa472e2234b3f0d459ed961a651ee34345644cf69c65f41d2e77c9e"
_READER = "78241b37530b345aa3628dd0e6ebfe28fa000eb5e478308806dbb15410bfef07"


def batches(pcm) -> tuple[dict, ...]:
    """Check all cuts, then partition the whole-frame subsequence in first-use order."""
    require(type(pcm) is dict and len(pcm) <= 4608, "hx906_inventory")
    compatible = []
    for key, x in pcm.items():
        require(
            type(key) is str
            and type(x) is np.ndarray
            and x.dtype.metadata is None
            and 0 < x.size <= 112000
            and vp.readers._signal(x).hex() == key
            and x.max() < 1,
            "hx906_pcm",
        )
        # VD54-H accepts fractional S16 values and negative zero. Both
        # would change bytes on an exact S16 round trip, even in a skipped cut.
        units = x * np.float32(32768)
        require(
            np.array_equal(units, np.rint(units))
            and not np.any((x == 0) & np.signbit(x)),
            "hx906_s16",
        )
        if x.size % 1280 == 0:
            compatible.append((key, x))
    return tuple(dict(chunk) for chunk in batched(compatible, 222))


def _source():
    modules = (
        "temporal_reads_nano",
        "verifier_pass",
        "voice_design_pass",
        "voice_design_readers",
        "voice_design_words",
        "voice_design_mix",
        "voice_design_cross",
        "sherpa_models",
        "sherpa_build",
        "sherpa_diagnostics",
        "profile_stage",
        "hybrid_run",
        "experiment",
        "corpus",
    )
    files = {}
    try:
        plan = exp.LAB / "TEMPORAL_READS.md"
        require(plan == plan.resolve() and exp.digest(plan) == PLAN, "hx906_plan")
        for name in modules:
            p = exp.LAB / f"{name}.py"
            location = getattr(import_module(name), "__file__", None)
            require(
                isinstance(location, (str, Path))
                and Path(location) == p == p.resolve(),
                "hx906_source",
            )
            files[p.name] = exp.digest(p)
    except (OSError, ImportError):
        raise Invalid("hx906_source") from None
    require(files["verifier_pass.py"] == _READER, "hx906_reader")
    return files


def _schedule(pcm, binding, index):
    require(
        type(binding) is str and re.fullmatch("[0-9a-f]{64}", binding),
        "hx906_binding",
    )
    parts = batches(pcm)
    require(type(index) is int and 0 <= index < len(parts), "hx906_index")
    return parts[index], dict(
        schema="nexa-synthetic-hx906-nano-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        physical_actions_measured=False,
        independent_validation=False,
        plan=PLAN,
        source=_source(),
        binding=binding,
        inventory_sha256=sha(encode([[k, x.size] for k, x in pcm.items()])),
        schedule_sha256=sha(encode([list(part) for part in parts])),
        index=index,
    )


@contextmanager
def _bound(pcm, binding, index):
    part, header = _schedule(pcm, binding, index)
    before = encode(header)
    yield part, header
    again, check = _schedule(pcm, binding, index)
    require(encode(check) == before and list(part) == list(again), "hx906_changed")


def _document(header, payload):
    data = dict(header, payload=payload)
    return dict(data, receipt_sha256=sha(encode(data)))


def acquire(root: Path, pcm, binding: str, index: int) -> dict:
    """Run Nano on this batch only. WT453 checks its CPU context before and after."""
    with _bound(pcm, binding, index) as (part, header):
        return _document(header, vp.acquire(root, "nano", part))


def _canonical(receipt):
    """Reject cycles and values outside the JSON encoder's range at the boundary."""
    try:
        if (
            type(receipt) is dict
            and vp._native(receipt)
            and type(receipt.get("payload")) is dict
        ):
            return encode(receipt)
    except (RecursionError, ValueError):
        pass
    raise Invalid("hx906_receipt")


def verify(root: Path, pcm, binding: str, index: int, receipt) -> tuple[dict, dict]:
    """Rebuild both orders and their metrics without opening a recognizer."""
    with _bound(pcm, binding, index) as (part, header):
        before = _canonical(receipt)
        require(
            before == encode(_document(header, receipt["payload"])), "hx906_receipt"
        )
        result = vp.verify(root, "nano", part, receipt["payload"])
        require(_canonical(receipt) == before, "hx906_changed")
        return result
