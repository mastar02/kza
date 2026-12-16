"""SC2. One bounded speech prefix and a frozen Spanish encoder. CPU only."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

import experiment as exp
import spanish_frontend as frontend
import speech_islands_stream as stream
import wake_contrast as wake
from corpus import FRAME, HZ, digest
from experiment import require

VAD = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
TRAINING = "f6dc75289da087d089b5ca320749417502913c0288f74cb10d7530a58f57b112"
PAST, FUTURE = 5, 15
WIDTH = PAST + FUTURE
DIM = 512
LAYERS = (7, 12, 16)
SHAPE = len(LAYERS), WIDTH, DIM
BLOCK, CONTEXT = 512, 64
RULE = dict(
    width=WIDTH,
    prefix=PAST,
    step=FRAME,
    sample_rate=HZ,
    layers=LAYERS,
    dimension=DIM,
    silero=VAD,
    context=CONTEXT,
    block=BLOCK,
    rms=stream.RMS,
    vad=stream.VAD,
)


@dataclass(frozen=True, slots=True)
class Window:
    anchor: int | None
    decision: int | None

    @property
    def valid(self):
        return self.decision is not None


def first(vad, pcm):
    """Like hardware, take the maximum of 2 or 3 calls in each 80 ms frame."""
    import numpy as np

    require(
        type(pcm) is np.ndarray
        and pcm.dtype == np.float32
        and pcm.ndim == 1
        and 0 < len(pcm) <= HZ * 60
        and np.isfinite(pcm).all()
        and np.min(pcm) >= -1
        and np.max(pcm) < 1,
        "sc2_mono",
    )
    rate = np.array(HZ, dtype=np.int64)
    state = np.zeros((2, 1, 128), np.float32)
    block = np.zeros((1, BLOCK + CONTEXT), np.float32)
    seen = 0
    for i in range(len(pcm) // FRAME):
        stop = (i + 1) * FRAME
        peak = 0.0
        while seen + BLOCK <= stop:
            block[0, CONTEXT:] = pcm[seen : seen + BLOCK]
            score, state = vad.run(
                ["output", "stateN"], dict(input=block, state=state, sr=rate)
            )
            require(
                score.shape == (1, 1)
                and state.shape == (2, 1, 128)
                and score.dtype == state.dtype == np.float32
                and np.isfinite(state).all()
                and 0 <= score.item() <= 1,
                "sc2_vad",
            )
            peak = max(peak, score.item())
            seen += BLOCK
            block[0, :CONTEXT] = pcm[seen - CONTEXT : seen]
        frame = pcm[stop - FRAME : stop]
        rms = float(np.sqrt(np.mean(frame * frame)))
        if stream.Acoustic(peak, rms).voiced:
            limit = i + FUTURE
            return Window(i, limit if limit * FRAME <= len(pcm) else None)
    return Window(None, None)


def prefix(pcm, window):
    import numpy as np

    require(
        type(window.anchor) is int
        and window.anchor >= 0
        and type(window.decision) is int
        and window.decision == window.anchor + FUTURE
        and window.decision * FRAME <= len(pcm),
        "sc2_bounds",
    )
    lo = max(0, window.anchor - PAST) * FRAME
    head = pcm[lo : window.decision * FRAME]
    y = np.zeros(WIDTH * FRAME, np.float32)
    y[-len(head) :] = head
    y.flags.writeable = False
    return y


def expose(model, helper):
    """Keep logprobs and append visible intermediate outputs, never rewrite weights."""
    require([v.name for v in model.graph.output] == ["logprobs"], "sc2_outputs")
    nodes = {path: n.op_type for n in model.graph.node for path in n.output}
    targets = [f"/layers.{i}/norm_out/LayerNormalization_output_0" for i in LAYERS]
    for name in targets:
        require(nodes.get(name) == "LayerNormalization", "sc2_layer")
        model.graph.output.append(
            helper.make_tensor_value_info(name, 1, [None, None, DIM])
        )
    return targets


def build(path):
    import onnx
    import onnxruntime as ort

    require(
        onnx.__version__ == "1.23.2"
        and ort.__version__ == frontend.PACKAGES["onnxruntime"],
        "sc2_versions",
    )
    raw = path.read_bytes()
    require(
        hashlib.sha256(raw).hexdigest()
        == frontend.models.MODELS[frontend.NAME][2]["model.int8.onnx"],
        "sc2_model",
    )
    graph = onnx.load_model_from_string(raw)
    names = expose(graph, onnx.helper)
    instrumented = graph.SerializeToString(deterministic=True)
    pin = hashlib.sha256(instrumented).hexdigest()
    del raw, graph
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = frontend.THREADS
    cfg.inter_op_num_threads = 1
    cfg.enable_profiling = False
    session = ort.InferenceSession(
        instrumented, cfg, providers=["CPUExecutionProvider"]
    )
    require(session.get_providers() == ["CPUExecutionProvider"], "sc2_provider")
    return session, names, pin


class Encoder:
    def __init__(self, root):
        import kaldi_native_fbank as knf
        import onnxruntime as ort

        require(
            os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            and root == exp.outside(root)
            and root.is_dir(),
            "sc2_runtime",
        )
        ort.disable_telemetry_events()
        self.root = root
        self.knf = knf
        self.opts = frontend.options(knf)
        self.vad_file = root / "assets/models/vad/silero_vad.onnx"
        self.models = root / "assets/asr37"
        self.state = self.inventory()
        self.silero = wake.session(self.vad_file)
        self.body, self.targets, self.graph_pin = build(
            self.models / frontend.NAME / "model.int8.onnx"
        )
        self.verify()

    def inventory(self):
        require(
            self.vad_file.resolve() == self.vad_file
            and self.vad_file.is_file()
            and digest(self.vad_file) == VAD
            and self.vad_file.stat().st_nlink == 1,
            "sc2_vad_asset",
        )
        return frontend.models.verify(self.models, frontend.NAME), exp.stamps(
            {"vad": self.vad_file}
        )

    def verify(self):
        require(self.inventory() == self.state, "sc2_change")
        return dict(model=self.state[0][0], graph=self.graph_pin, rule=RULE)

    def window(self, pcm):
        import numpy as np

        t = first(self.silero, pcm)
        if not t.valid:
            return t, np.zeros(SHAPE, np.float32)
        x = frontend.features(self.knf, self.opts, prefix(pcm, t))
        fields = {"audio_signal": x, "length": np.array([x.shape[-1]], np.int64)}
        results = self.body.run(self.targets, fields)
        require(
            len(results) == len(LAYERS)
            and all(
                r.shape == (1, WIDTH, DIM)
                and r.dtype == np.float32
                and np.isfinite(r).all()
                for r in results
            ),
            "sc2_activations",
        )
        return t, np.stack([r[0] for r in results])


def training(assets, encoder):
    """Reconstruct the sealed fitting set using its original synthesizer and RNG."""
    import numpy as np

    state = wake.fixed_inputs(assets, True)
    paths, pins, _ = state
    recipe = wake.fit.recipe()
    count = recipe["utterances"] * len(recipe["profiles"]) * len(recipe["voices"])
    require(count == 1548, "sc2_training_count")
    x = np.empty((count, *SHAPE), np.float32)
    windows = []

    def read(pcm):
        require(len(windows) < count, "sc2_extra_train")
        t, x[len(windows)] = encoder.window(pcm)
        windows.append(t)
        # The frozen generator also has a return slot for an OWW frontend.
        # Broadcast a zero in that unused slot. No OWW features enter the head.
        return 0.0

    unused, tracks, pin = wake.fit.training_set(paths, wake.session, read)
    del unused
    require(
        len(windows) == len(tracks) == count
        and pin == TRAINING
        and wake.fixed_inputs(assets, True) == state,
        "sc2_training",
    )
    return (
        x,
        np.array([t.valid for t in windows], bool),
        tracks,
        dict(sha256=pin, recipe=recipe, pins=pins),
    )
