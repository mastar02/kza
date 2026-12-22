"""WK356-W. One offline VD54-I Sherpa reader on the ordered WN13-I cuts.

Use one process per reader. Verification needs that reader's CPU environment
and local assets but never opens a recognizer. The caller seals the complete
payload and authenticates the producer and the two synthetic BA15 copies.
Sherpa reports non-EOS fallbacks for the run, not for individual slots.
Neither a text nor an agreement identifies an action or grants permission.
"""

from pathlib import Path
import subprocess

import numpy as np

from experiment import Invalid, require
from hybrid_run import encode, sha
import literal_delivery_inputs as inputs
import profile_stage as stage
from voice_design_cross import CONTEXT
import voice_design_pass as vd

_ROWS = "d18f13a701bf0d98c3303a5c4f82c29a7bc335ec10ed45ef3e0220d666e87889"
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


def _header(root, name, pcm):
    require(
        type(name) is str and name in ("cohere", "nano") and isinstance(root, Path),
        "wk356w_reader",
    )
    stage.private(root, folder=True)
    require(
        type(pcm) is dict
        and all(
            type(x) is np.ndarray and not x.flags.writeable and x.dtype.metadata is None
            for x in pcm.values()
        ),
        "wk356w_pcm",
    )
    # WN13 checks all 521 distinct digests, S16 round trips and 22,158 frames.
    proof = inputs.manifest(list(pcm), list(pcm.values()))
    require(proof["rows_sha256"] == _ROWS, "wk356w_rows")
    context = vd._runtime(root, name)
    require(sha(encode(context)) == CONTEXT[name], "wk356w_runtime")
    return dict(
        schema="nexa-synthetic-wk356-sherpa-v1",
        name=name,
        context=context,
        rows_sha256=_ROWS,
    )


def acquire(root: Path, name: str, pcm) -> dict:
    """Decode once in each direction, retaining the two unprojected passes."""
    try:
        header = _header(root, name, pcm)
        run = vd._infer(root, name, pcm)
        vd._check_inference(name, run, pcm)
        require(encode(_header(root, name, pcm)) == encode(header), "wk356w_changed")
        return dict(header, run=run, run_sha256=sha(encode(run)))
    except _BAD:
        pass
    raise Invalid("wk356w_acquire") from None


def verify(root: Path, name: str, pcm, payload) -> tuple[dict, dict]:
    """Rebuild canonical columns from a sealed run. Never substitute a pass."""
    try:
        header = _header(root, name, pcm)
        require(
            type(payload) is dict
            and payload.keys() == header.keys() | {"run", "run_sha256"}
            and encode({k: payload[k] for k in header}) == encode(header)
            and payload["run_sha256"] == sha(encode(payload["run"])),
            "wk356w_payload",
        )
        run = payload["run"]
        first, metrics = vd._check_inference(name, run, pcm)
        second, _ = vd._review(name, run["passes"][1], pcm, reversed(pcm))
        texts = {
            "forward": [first[k]["text"] for k in pcm],
            "reverse": [second[k]["text"] for k in pcm],
        }
        # Detach diagnostics from the caller's receipt and export plain dicts.
        metrics["diagnostics"] = dict(metrics["diagnostics"])
        for order in texts:
            metrics[order]["states"] = dict(metrics[order]["states"])
        return texts, metrics
    except _BAD:
        pass
    raise Invalid("wk356w_verify") from None
