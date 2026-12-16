"""SC2. Frozen Spanish encoder and a CPU-only residual CTC projection.

The fit accepts only in-memory training pairs. Its caller seals the VP1-D
inventory, never passes test strings to the model, and compares two fits.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np
import spanish_frontend as sc
from experiment import require
from hybrid_run import sha, encode

HIDDEN = 512
CLASSES = sc.SIZE + 1
FEATURE = "/layers.16/norm_out/LayerNormalization_output_0"
CONFIG = dict(
    hidden=HIDDEN,
    classes=CLASSES,
    batch=24,
    seed=4817,
    epochs=4,
    clip=1.0,
    lr=0.002,
    weight_decay=0.01,
    reject=2,
    eps=1e-5,
    threads=2,
    inter_threads=1,
)
TRAIN = 2160


def pieces(word, ids):
    """Shortest segmentation, with lexicographic tie break on token indices."""
    word = "▁" + word
    dp = {len(word): ()}
    for start in reversed(range(len(word))):
        choices = []
        for end in range(start + 1, len(word) + 1):
            i = ids.get(word[start:end])
            if i is not None and end in dp:
                choices.append((i,) + dp[end])
        if choices:
            dp[start] = min(choices, key=lambda p: (len(p), p))
    require(0 in dp, "sc2_word")
    return dp[0]


def targets(texts, tokens):
    require(
        len(tokens) == sc.SIZE and len(set(tokens)) == sc.SIZE and tokens[0] == "<unk>",
        "sc2_tokens",
    )
    ids = {w: i for i, w in enumerate(tokens) if i}
    bank = {}
    out = []
    for text in texts:
        require(
            type(text) is str
            and re.fullmatch(r"[ a-záéíóúüñ¿?¡!,.:;-]+", text.lower()),
            "sc2_text",
        )
        words = re.findall(r"[a-záéíóúüñ]+", text.lower())
        require(words, "sc2_labels")
        target = []
        for word in words:
            if word not in bank:
                bank[word] = pieces(word, ids)
            target.extend(bank[word])
        seq = tuple(target)
        require(sc.decode(_ctc_path(seq), tokens) == " ".join(words), "sc2_encoding")
        out.append(seq)
    return tuple(out)


def _ctc_path(seq):
    prev = None
    for i in seq:
        if i == prev:
            yield sc.SIZE
        yield i
        prev = i


def _usable(pcm):
    require(
        isinstance(pcm, np.ndarray)
        and pcm.dtype == np.float32
        and pcm.ndim == 1
        and 0 < pcm.size <= 256 * sc.FRAME
        and pcm.size % sc.FRAME == 0
        and np.isfinite(pcm).all()
        and np.max(np.abs(pcm)) <= 1,
        "sc2_pcm",
    )


def _checked(values, frames, width):
    require(
        isinstance(values, np.ndarray)
        and values.dtype == np.float32
        and values.shape == (1, frames, width)
        and np.isfinite(values).all(),
        "sc2_tensor",
    )
    return values[0]


def scale(activations):
    rms = np.sqrt(np.mean(activations**2, axis=1, keepdims=True))
    return activations / np.maximum(rms, np.float32(CONFIG["eps"]))


@dataclass(frozen=True, slots=True, repr=False, eq=False)
class Step:
    hidden: np.ndarray
    original: np.ndarray

    def checked(self, n):
        require(
            0 < n <= 256
            and self.hidden.shape == (n, HIDDEN)
            and self.original.shape == (n, CLASSES)
            and all(
                a.dtype == np.float32 and np.isfinite(a).all()
                for a in (self.hidden, self.original)
            ),
            "sc2_shape",
        )
        require(
            np.allclose(np.exp(self.original).sum(axis=1), 1.0, atol=1e-4, rtol=0.0),
            "sc2_probabilities",
        )


class Encoder:
    def __init__(self, root):
        import onnx
        import onnxruntime as ort

        require(onnx.__version__ == "1.23.2", "sc2_onnx")
        self.base = sc.Spanish(root)
        self.tokens = self.base.tokens
        path = self.base.location / sc.NAME / "model.int8.onnx"
        graph = onnx.load_model_from_string(path.read_bytes())
        matches = [n for n in graph.graph.node if FEATURE in n.output]
        require(
            len(matches) == 1
            and matches[0].op_type == "LayerNormalization"
            and [v.name for v in graph.graph.output] == ["logprobs"],
            "sc2_graph",
        )
        graph.graph.output.append(
            onnx.helper.make_tensor_value_info(
                FEATURE, onnx.TensorProto.FLOAT, [None, None, HIDDEN]
            )
        )
        session = ort.SessionOptions()
        session.intra_op_num_threads = CONFIG["threads"]
        session.inter_op_num_threads = CONFIG["inter_threads"]
        self.model = ort.InferenceSession(
            graph.SerializeToString(), session, providers=["CPUExecutionProvider"]
        )
        require(self.model.get_providers() == ["CPUExecutionProvider"], "sc2_provider")
        self.base.verify()

    def observe(self, pcm):
        _usable(pcm)
        frames = pcm.size // sc.FRAME
        start = perf_counter_ns()
        x = sc.features(self.base.knf, self.base.opts, pcm)
        y, h = self.model.run(
            ["logprobs", FEATURE],
            {"audio_signal": x, "length": np.array([x.shape[-1]], dtype=np.int64)},
        )
        step = Step(scale(_checked(h, frames, HIDDEN)), _checked(y, frames, CLASSES))
        elapsed = perf_counter_ns() - start
        step.checked(frames)
        # Independently execute the unmodified serialized model on the same
        # waveform. Do not charge this second inference to the adapter.
        ref = self.base.logprobs(pcm)
        require(
            np.array_equal(ref.argmax(axis=1), step.original.argmax(axis=1)),
            "sc2_greedy_drift",
        )
        return step, elapsed, float(np.max(np.abs(ref - step.original)))


def runtime():
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "sc2_device")
    import torch

    require(
        torch.__version__ == "2.15.0+cpu" and torch.version.cuda is None, "sc2_torch"
    )
    torch.set_num_threads(CONFIG["threads"])
    torch.set_num_interop_threads(CONFIG["inter_threads"])
    torch.use_deterministic_algorithms(True)
    return torch


def _validate_fit(steps, labels, negative):
    require(
        len(steps) == len(labels) == len(negative) == TRAIN
        and all(type(b) is bool for b in negative)
        and sum(negative) * 3 == TRAIN,
        "sc2_population",
    )
    for step, seq in zip(steps, labels, strict=True):
        frames = len(step.original)
        step.checked(frames)
        require(
            type(seq) is tuple
            and seq
            and all(type(i) is int and 0 < i < sc.SIZE for i in seq)
            and sum(1 for _ in _ctc_path(seq)) <= frames,
            "sc2_target",
        )


def fit(torch, steps, labels, negative):
    _validate_fit(steps, labels, negative)
    size = CONFIG["batch"]
    require(len(steps) % size == 0, "sc2_batch")
    rng = np.random.Generator(np.random.PCG64(CONFIG["seed"]))
    weight = torch.zeros(HIDDEN, CLASSES, dtype=torch.float32, requires_grad=True)
    bias = torch.zeros(CLASSES, dtype=torch.float32, requires_grad=True)
    params = [weight, bias]
    opt = torch.optim.AdamW(
        params, lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"], foreach=False
    )
    pairs = [(torch.from_numpy(s.hidden), torch.from_numpy(s.original)) for s in steps]
    loss_fn = torch.nn.CTCLoss(blank=sc.SIZE, reduction="none", zero_infinity=False)
    losses = []
    order = []
    for _ in range(CONFIG["epochs"]):
        permutation = rng.permutation(len(steps)).tolist()
        order.append(sha(encode(permutation)))
        total = 0.0
        for start in range(0, len(steps), size):
            ids = permutation[start : start + size]
            batch, ref = zip(*(pairs[i] for i in ids), strict=True)
            pad = torch.nn.utils.rnn.pad_sequence
            lengths = torch.tensor([len(x) for x in batch], dtype=torch.long)
            label_lengths = torch.tensor(
                [len(labels[i]) for i in ids], dtype=torch.long
            )
            target = torch.tensor([t for i in ids for t in labels[i]], dtype=torch.long)
            factors = torch.tensor(
                [CONFIG["reject"] if negative[i] else 1.0 for i in ids],
                dtype=torch.float32,
            )
            opt.zero_grad(set_to_none=True)
            posterior = (pad(ref) + pad(batch) @ weight + bias).log_softmax(dim=2)
            per_piece = (
                loss_fn(posterior, target, lengths, label_lengths) / label_lengths
            )
            loss = (per_piece * factors).sum() / factors.sum()
            require(math.isfinite(loss.item()), "sc2_loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                params, CONFIG["clip"], error_if_nonfinite=True
            )
            opt.step()
            total += loss.item()
        losses.append(total * size / len(steps))
    weights = tuple(t.detach().contiguous() for t in params)
    require(all(torch.isfinite(t).all().item() for t in weights), "sc2_finite")
    report = dict(
        loss=losses,
        order_sha256=order,
        parameters=sum(t.numel() for t in weights),
        weights_sha256=[sha(t.numpy()) for t in weights],
    )
    return weights, report


def predict(torch, step, weights, tokens):
    weight, bias = weights
    hidden = torch.from_numpy(step.hidden)
    ref = torch.from_numpy(step.original)
    corrected = ref + hidden @ weight + bias
    require(torch.isfinite(corrected).all().item(), "sc2_prediction")
    return tuple(sc.decode(v.argmax(dim=1).tolist(), tokens) for v in (ref, corrected))
