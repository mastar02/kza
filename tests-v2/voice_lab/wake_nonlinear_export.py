"""Scalar ONNX head for the existing causal openWakeWord frontend."""

from __future__ import annotations

import hashlib

import wake_contrast as lab
import wake_contrast_fit as fit
import wake_nonlinear_fit as net
from corpus import digest
from experiment import require

HEAD = "wake-nonlinear.onnx"
TOLERANCE = 1e-5
TRACKS = 1548
WINDOWS = TRACKS * net.BINS


def export(path, head):
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    node = helper.make_node
    layers = [
        node("Sub", ["x", "center"], ["centered"]),
        node("Div", ["centered", "scale"], ["standard"]),
        node("Clip", ["standard", "low", "high"], ["bounded"]),
        node("Flatten", ["bounded"], ["frames"], axis=2),
        node("Gemm", ["frames", "w", "b"], ["projection"]),
        node("Tanh", ["projection"], ["local"]),
        node("Flatten", ["local"], ["history"], axis=0),
        node("Gemm", ["history", "v", "c"], ["context"]),
        node("Tanh", ["context"], ["hidden"]),
        node("Gemm", ["hidden", "out", "bias"], ["logit"]),
        node("Sigmoid", ["logit"], ["score"]),
    ]
    tensors = {
        "center": head.center,
        "scale": head.scale,
        "low": -net.CLIP,
        "high": net.CLIP,
        **dict(zip(("w", "b", "v", "c", "out", "bias"), head.params, strict=True)),
    }
    initializers = []
    for name, value in tensors.items():
        data = np.asarray(value, dtype=np.float32)
        require(np.isfinite(data).all(), "invalid_export_parameter")
        initializers.append(numpy_helper.from_array(data, name))
    graph = helper.make_graph(
        layers,
        "nexa-causal-contrast",
        [
            helper.make_tensor_value_info(
                "x", TensorProto.FLOAT, [1, fit.WINDOW, fit.WIDTH]
            )
        ],
        [helper.make_tensor_value_info("score", TensorProto.FLOAT, [1, 1])],
        initializer=initializers,
    )
    model = helper.make_model(
        graph,
        producer_name="nexa-voice-lab",
        opset_imports=[helper.make_opsetid("", 17)],
    )
    model.ir_version = 9
    onnx.checker.check_model(model, full_check=True)
    with path.open("xb") as handle:
        handle.write(model.SerializeToString())


def verify_export(path, vectors, head):
    """Check every possible causal end frame, using the P12 detector wrapper."""
    import numpy as np

    score = lab.detector(path)
    view = fit.windows(vectors)
    logits = net.predict(vectors, head)
    expected = np.exp(-np.logaddexp(0, -logits))
    observed = np.empty_like(expected, dtype="<f4")
    for i, track in enumerate(view):
        for end, window in enumerate(track):
            observed[i, end] = score(window)
    maximum = float(np.abs(observed - expected).max())
    changes = (expected >= lab.GATE_F32) != (observed >= lab.GATE_F32)
    require(maximum <= TOLERANCE, "onnx_score_drift")
    require(not changes.any(), "onnx_gate_drift")
    return {
        "windows": observed.size,
        "max_abs_error": maximum,
        "crossing_changes": int(changes.sum()),
        "closest_gate_distance": float(np.abs(expected - lab.GATE_F32).min()),
        "scores_sha256": hashlib.sha256(observed).hexdigest(),
    }


def train(output, paths, run):
    import numpy as np

    run["stage"] = "synthesis"
    x, tracks, pcm_hash = fit.training_set(paths, lab.session, lab.Stream(paths))
    require(
        len(tracks) == TRACKS
        and x.shape == (TRACKS, fit.STEPS, fit.WIDTH)
        and x.dtype == np.float32
        and np.isfinite(x).all(),
        "training_shape",
    )
    run.update(
        stage="calibration",
        training_pcm_sha256=pcm_hash,
        training_vectors_sha256=hashlib.sha256(x.astype("<f4", copy=False)).hexdigest(),
    )
    head, run["fit"] = net.calibrate(x, tracks)
    run["stage"] = "export"
    path = output / HEAD
    export(path, head)
    run["stage"] = "onnx_verification"
    pin = digest(path)
    run["check"] = verify_export(path, x, head)
    require(
        run["check"]["windows"] == WINDOWS and digest(path) == pin, "changed_export"
    )
    for name in lab.FRONT:
        with (output / name).open("xb") as out:
            out.write(paths[name].read_bytes())
    run["artifacts"] = {**lab.FRONT, HEAD: pin}
