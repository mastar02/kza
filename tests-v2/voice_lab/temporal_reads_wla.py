"""HX905. In-memory WLA1 CPU column for sealed synthetic HX904 intervals.

Use WT102 first on PYTHONPATH, then this driver, with one process per pass.
The insertion order of pcm is always the original first-use schedule. Receipt
rows and verify's digest map follow the effective traversal (reverse only for
the reverse pass). The caller authenticates the inventory binding and seals
the complete receipt. No receipt, including an empty reading, authorizes action.
"""

from pathlib import Path
import re
import subprocess
import sys

import numpy as np

import experiment as exp
from experiment import Invalid, require
from hybrid_run import encode, sha
import lost_replay as engine
import profile_stage as store
import read_capacity as cap

READER = "d11eea34dd5334bccfee16bcf56c516b2b338f49"
PLAN = "556b58409fa472e2234b3f0d459ed961a651ee34345644cf69c65f41d2e77c9e"
_ENGINE = dict(
    device="cpu",
    device_index=0,
    compute_type="int8_float32",
    cpu_threads=4,
    num_workers=1,
    local_files_only=True,
)


def _pin(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _module_path(module):
    origin = getattr(module, "__file__", None)
    require(type(origin) is str and origin, "hx905_modules")
    return Path(origin)


def _source(root, binary):
    driver = _module_path(sys.modules[__name__])
    here = driver.parent
    files = {
        "temporal_reads_wla.py": driver,
        "lost_replay.py": _module_path(engine),
        "lost_inventory.py": _module_path(engine.inventory),
        "read_capacity.py": _module_path(cap),
        "TEMPORAL_READS.md": here / "TEMPORAL_READS.md",
    }
    try:
        require(
            all(
                p == here / name and p.is_file() and p == p.resolve(strict=True)
                for name, p in files.items()
            )
            and engine.READER == READER
            and engine.storage is store
            and engine.encode is cap.encode is encode
            and cap.COMPUTE == _ENGINE["compute_type"],
            "hx905_modules",
        )
        before = exp.stamps(files)
        code = {name: exp.digest(path) for name, path in files.items()}
        require(code["TEMPORAL_READS.md"] == PLAN, "hx905_plan")
        # WK314 checks both clean checkouts, WT102 imports, the pinned FT58
        # binary and export manifest, local model digests and offline context.
        state, spec = engine._source(root, binary)
        require(
            before == exp.stamps(files)
            and type(spec) is dict
            and spec.get("reader") == READER
            and encode(spec.get("engine")) == encode(_ENGINE)
            and type(spec.get("binaries")) is dict
            and _pin(spec["binaries"].get("wla1")),
            "hx905_reader",
        )
    except (OSError, subprocess.CalledProcessError):
        raise Invalid("hx905_source") from None
    return (before, state), dict(
        source=spec, code=code, model_sha256=spec["binaries"]["wla1"]
    )


def _context(root, binary, pcm, binding, order):
    require(
        isinstance(root, Path) and isinstance(binary, Path) and _pin(binding),
        "hx905_args",
    )
    # CP216 measures the first call separately from a nonempty warm set.
    plan = cap.cpu.ct.reads._plan(pcm, order)
    require(len(plan) >= 2, "hx905_count")
    scale = np.float32(32768)
    for _, x in plan:
        # WT102 _plan enforces finite [-1, 1]. Exclude +1 before casting
        # (32768 is not int16), then check every bit including signed zero.
        require(x.max() < 1, "hx905_s16")
        restored = (x * scale).astype("<i2").astype("<f4") / scale
        require(np.array_equal(restored.view("<u4"), x.view("<u4")), "hx905_s16")
    stamps, source = _source(root, binary)
    header = dict(
        schema="nexa-synthetic-hx905-wla-v1",
        **cap.cpu.FLAGS,
        queue_cost_measured=False,
        **source,
        binding=binding,
        inventory_sha256=sha(encode([[k, x.size] for k, x in pcm.items()])),
        arm="wla1",
        order=order,
        threads=4,
        compute=cap.COMPUTE,
    )
    return (stamps, encode(header)), header


def _receipt(header, pcm, payload):
    try:
        column = dict(header, payload_sha256=sha(encode(payload)))
    except (TypeError, ValueError, RecursionError):
        raise Invalid("hx905_payload") from None
    return cap._receipt(column, pcm, payload)


def acquire(root, binary, pcm, binding, order):
    """Load once and return a JSON-native CP216 receipt, including empty reads."""
    before, header = _context(root, binary, pcm, binding, order)
    payload = cap._measure(root, pcm, "wla1", 4, order)
    raw = _receipt(header, pcm, payload)
    require(before == _context(root, binary, pcm, binding, order)[0], "hx905_changed")
    return store.record(raw, "hx905_receipt")


def verify(root, binary, pcm, binding, order, receipt):
    """Rebuild all fields without opening a model. Return the original rows."""
    require(type(receipt) is dict and "payload" in receipt, "hx905_receipt")
    before, header = _context(root, binary, pcm, binding, order)
    raw = _receipt(header, pcm, receipt["payload"])
    try:
        require(
            encode(receipt) == raw and receipt == store.record(raw, "hx905_receipt"),
            "hx905_receipt",
        )
    except (TypeError, ValueError, RecursionError):
        raise Invalid("hx905_receipt") from None
    require(before == _context(root, binary, pcm, binding, order)[0], "hx905_changed")
    return {row["key"]: row for row in receipt["payload"]["rows"]}
