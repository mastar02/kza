"""WT102-M. Merge externally authenticated WLA adapters into FP16 lab weights.

Launch Python with OPENBLAS_NUM_THREADS=1 before NumPy initializes the BLAS.
The caller authenticates the checkpoint and the arm against the WLA receipts.
The hashes here describe C-order little-endian matrices. The update is the
scaled FP32 product before addition, or all positive zeros for the base arm.
Changes count FP16 bit patterns, including a change in the sign of zero.

This simulates a single FP16 weight conversion. It makes no equivalence claim
about BF16 hooks, inference arithmetic or decoder output.
"""

import os

import numpy as np

from experiment import Invalid, require
from hybrid_run import sha
from whisper_lowrank import D, LAYERS, LOCATIONS, RANK, SCALE


NAMES = tuple(
    f"model.decoder.layers.{layer}.{attention}.{part}.weight"
    for layer in range(LAYERS)
    for attention, part in LOCATIONS
)
_SHAPE = (D, D)


def _adapter(arm, raw):
    require(type(arm) is str and arm in ("base", "wla1", "wla2"), "wt102m_arm")
    require(type(raw) is bytes, "wt102m_bytes")
    if arm == "base":
        require(not raw, "wt102m_base")
        return None
    require(len(raw) == len(NAMES) * 2 * RANK * D * 4, "wt102m_size")
    blocks = np.frombuffer(raw, dtype="<f4").reshape(len(NAMES), 2, RANK * D)
    require(np.isfinite(blocks).all(), "wt102m_factors")
    require(os.environ.get("OPENBLAS_NUM_THREADS") == "1", "wt102m_threads")
    return blocks


def _merge(weight, block):
    down, up = block
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            delta = up.reshape(D, RANK) @ down.reshape(RANK, D)
            delta *= SCALE
            require(np.isfinite(delta).all(), "wt102m_overflow")
            digest = sha(delta.astype("<f4", copy=False))
            # Reuse the FP32 product buffer only after hashing the update.
            np.add(weight, delta, dtype=np.float32, out=delta)
            result = delta.astype("<f2")
            require(np.isfinite(result).all(), "wt102m_overflow")
    except FloatingPointError:
        raise Invalid("wt102m_overflow") from None
    return result, digest


def apply(
    weights: dict[str, np.ndarray], arm: str, raw: bytes
) -> tuple[dict[str, np.ndarray], dict]:
    """Return independent HF projection arrays and a JSON proof in export order."""
    require(
        (D, RANK, SCALE, LAYERS, len(NAMES)) == (1280, 8, 2, 4, 16)
        and NAMES
        == tuple(
            f"model.decoder.layers.{i}.{projection}.weight"
            for i in range(4)
            for projection in (
                "self_attn.q_proj",
                "self_attn.v_proj",
                "encoder_attn.q_proj",
                "encoder_attn.out_proj",
            )
        ),
        "wt102m_recipe",
    )
    require(
        type(weights) is dict
        and all(type(key) is str for key in weights)
        and weights.keys() == set(NAMES),
        "wt102m_names",
    )
    blocks = _adapter(arm, raw)
    if blocks is None:
        zero = sha(np.zeros(_SHAPE, dtype="<f4"))
    output, matrices = {}, {}
    for i, key in enumerate(NAMES):
        weight = weights[key]
        require(
            type(weight) is np.ndarray
            and weight.shape == _SHAPE
            and weight.dtype.str == "<f2"
            and weight.dtype.metadata is None
            and np.isfinite(weight).all(),
            "wt102m_weight",
        )
        weight = np.ascontiguousarray(weight)
        if blocks is None:
            result, digest = weight.copy(), zero
        else:
            result, digest = _merge(weight, blocks[i])
        output[key] = result
        matrices[key] = dict(
            input_sha256=sha(weight),
            update_sha256=digest,
            output_sha256=sha(result),
            changed=int(np.count_nonzero(weight.view("<u2") != result.view("<u2"))),
        )
    return output, dict(
        schema="wt102-merge-v1",
        arm=arm,
        adapter_sha256=sha(raw),
        changed=sum(m["changed"] for m in matrices.values()),
        matrices=matrices,
    )
