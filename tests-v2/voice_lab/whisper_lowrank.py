"""WLA1. Deterministic attention-only adapters for an isolated Turbo decoder."""

from __future__ import annotations

import math
import os
import time

import numpy as np

import experiment as exp
import profile_stage as stage
from experiment import require
from hybrid_run import encode, sha
import whisper_cache as cache

HF_COMMIT = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
HF_MANIFEST = "36a1f218413e4e0ba574f0b275cb38e996956e430efee1d1ac4322ee74f24140"
HF_WEIGHTS = "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1"
D = 1280
RANK = 8
SCALE = 2
PREFIX = (50258, 50262, 50360, 50364)
END = 50257
VOCAB = 51866
EPOCHS = 3
BATCH = 12
SEED = 5217
LIMIT = 48
LAYERS = 4
LOCATIONS = (
    ("self_attn", "q_proj"),
    ("self_attn", "v_proj"),
    ("encoder_attn", "q_proj"),
    ("encoder_attn", "out_proj"),
)
LR = 0.0003
DECAY = 0.01
NORM = 1.0
CONFIG = dict(
    source=HF_COMMIT,
    weights=HF_WEIGHTS,
    manifest=HF_MANIFEST,
    rank=RANK,
    scale=SCALE,
    prefix=PREFIX,
    end=END,
    locations=LOCATIONS,
    layers=LAYERS,
    width=D,
    epochs=EPOCHS,
    batch=BATCH,
    seed=SEED,
    limit=LIMIT,
    lr=LR,
    decay=DECAY,
    clip_grad=NORM,
    controls=2,
    precision="bf16",
    adapter="float32",
    device="cpu",
    threads=4,
)


def weights(root):
    stage.private(root, folder=True)
    files = stage.locked(root / "wla52-fetch52.sha256", HF_MANIFEST)
    folder = root / "assets" / "wla52"
    stage.private(folder, folder=True)
    pins = {}
    for row in files.decode("ascii").splitlines():
        pin, name = row.split("  ")
        f = folder / name
        stage.private(f)
        require(exp.digest(f) == pin, "wla1_model_weight")
        pins[name] = pin
    require(
        len(pins) == 11
        and pins["model.safetensors"] == HF_WEIGHTS
        and pins.keys() == {p.name for p in folder.iterdir()},
        "wla1_model_files",
    )
    return folder


def runtime():
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and all(
            os.environ.get(k) == "1"
            for k in (
                "HF_HUB_OFFLINE",
                "TRANSFORMERS_OFFLINE",
                "HF_HUB_DISABLE_TELEMETRY",
            )
        ),
        "wla1_environment",
    )
    import torch
    import transformers

    require(
        torch.__version__ == "2.11.0+cpu"
        and torch.version.cuda is None
        and transformers.__version__ == "5.24.1",
        "wla1_runtime",
    )
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    return torch


def valid_script(ids):
    return (
        type(ids) is tuple
        and len(PREFIX) + 1 < len(ids) <= len(PREFIX) + LIMIT
        and all(type(k) is int for k in ids)
        and ids[: len(PREFIX)] == PREFIX
        and ids[-1:] == (END,)
        and all(0 <= k < END for k in ids[len(PREFIX) : -1])
    )


def script(tokenizer, text):
    require(type(text) is str and text.strip() == text and text, "wla1_text")
    body = " " + text
    ids = tuple(tokenizer(body)["input_ids"])
    require(
        valid_script(ids)
        and tokenizer.decode(ids[len(PREFIX) : -1], clean_up_tokenization_spaces=False)
        == body,
        "wla1_target",
    )
    return ids


def teaching(torch, targets, reject):
    """Right padding is behind the causal mask. Never train on prefix or pad."""
    require(
        0 < len(targets) == len(reject)
        and all(type(k) is bool for k in reject)
        and all(map(valid_script, targets)),
        "wla1_batch",
    )
    n = max(map(len, targets)) - 1
    ids = torch.full((len(targets), n), END, dtype=torch.long)
    labels = torch.full_like(ids, -100)
    for i, row in enumerate(targets):
        ids[i, : len(row) - 1] = torch.tensor(row[:-1])
        labels[i, len(PREFIX) - 1 : len(row) - 1] = torch.tensor(row[len(PREFIX) :])
    return (
        ids,
        labels,
        torch.tensor([2.0 if r else 1.0 for r in reject], dtype=torch.float32),
    )


def objective(torch, logits, labels, w):
    loss = torch.nn.functional.cross_entropy(
        logits.float().transpose(1, 2), labels, ignore_index=-100, reduction="none"
    )
    per = loss.sum(1) / (labels != -100).sum(1)
    return (per * w).sum() / w.sum()


def permutation(size=cache.LEARN):
    rng = np.random.default_rng(SEED)
    require(0 < size and size % BATCH == 0, "wla1_epoch")
    for _ in range(EPOCHS):
        yield rng.permutation(size).reshape(-1, BATCH).tolist()


class Adapter:
    """Use hooks on already frozen projections. No replacement of model classes."""

    def __init__(self, torch, decoder):
        self.active = False
        self.params = []
        self.handles = []
        try:
            self._attach(torch, decoder)
        except BaseException:
            self.remove()
            raise

    def _attach(self, torch, decoder):
        generator = torch.Generator(device="cpu").manual_seed(SEED)
        require(len(decoder.layers) == LAYERS, "wla1_layers")
        for layer in decoder.layers:
            for attention, part in LOCATIONS:
                linear = getattr(getattr(layer, attention), part)
                require(
                    type(linear) is torch.nn.Linear
                    and linear.weight.shape == (D, D)
                    and not linear.weight.requires_grad
                    and linear.weight.device.type == "cpu"
                    and (linear.bias is None or not linear.bias.requires_grad)
                    and linear.weight.dtype == torch.bfloat16,
                    "wla1_linear",
                )
                a = torch.empty((RANK, D), dtype=torch.float32)
                a.uniform_(-1 / math.sqrt(D), 1 / math.sqrt(D), generator=generator)
                b = torch.zeros((D, RANK), dtype=torch.float32)
                self.params.extend([a.requires_grad_(), b.requires_grad_()])

                def add(_, args, result, down=a, up=b):
                    if not self.active:
                        return result
                    x = torch.nn.functional.linear(args[0].float(), down)
                    delta = torch.nn.functional.linear(x, up) * SCALE
                    return (result.float() + delta).to(result.dtype)

                self.handles.append(linear.register_forward_hook(add))

    def remove(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.active = False

    def export(self):
        return b"".join(
            v.detach().numpy().astype("<f4", copy=False).tobytes() for v in self.params
        )

    def restore(self, torch, raw):
        block = D * RANK * 4
        require(
            type(raw) is bytes
            and len(raw) == block * len(self.params)
            and np.isfinite(np.frombuffer(raw, dtype="<f4")).all(),
            "wla1_tensor",
        )
        with torch.no_grad():
            for i, p in enumerate(self.params):
                a = np.frombuffer(raw, dtype="<f4", offset=i * block, count=D * RANK)
                p.copy_(torch.from_numpy(a.copy()).reshape_as(p))
        require(raw == self.export(), "wla1_reload")


class Decoder:
    def __init__(self, torch, root):
        path = weights(root)
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        processor = WhisperProcessor.from_pretrained(path, local_files_only=True)
        self.tokenizer = processor.tokenizer
        self.tokenizer.set_prefix_tokens(
            language="es", task="transcribe", predict_timestamps=False
        )
        m = WhisperForConditionalGeneration.from_pretrained(
            path,
            local_files_only=True,
            use_safetensors=True,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        m.requires_grad_(False).eval()
        require(
            m.config.d_model == D
            and m.config.vocab_size == VOCAB
            and tuple(self.tokenizer.prefix_tokens) == PREFIX
            and self.tokenizer.eos_token_id == m.generation_config.eos_token_id == END
            and m.generation_config.begin_suppress_tokens == [220, END]
            and len(m.generation_config.suppress_tokens) == 88,
            "wla1_config",
        )
        self.torch = torch
        self.begin = tuple(m.generation_config.begin_suppress_tokens)
        self.suppressed = tuple(
            k for k in m.generation_config.suppress_tokens if k < END
        )
        self.decoder = m.model.decoder
        self.output = m.proj_out
        self.adapter = Adapter(torch, self.decoder)

    def hidden(self, folder, pins, indices):
        h = np.stack([cache.fetch(folder, pins, i) for i in indices])
        return self.torch.from_numpy(h).to(self.torch.bfloat16)

    def logits(self, hidden, ids):
        state = self.decoder(
            input_ids=ids, encoder_hidden_states=hidden, use_cache=False
        )
        return self.output(state.last_hidden_state).float()

    def learn(self, folder, pins, texts, reject, *, progress=None):
        torch = self.torch
        require(
            len(texts) == len(reject) == cache.LEARN and sum(reject) == 720,
            "wla1_fit_set",
        )
        goals = [script(self.tokenizer, t) for t in texts]
        opt = torch.optim.AdamW(
            self.adapter.params, lr=LR, weight_decay=DECAY, foreach=False
        )
        history = []
        origin = sha(self.adapter.export())
        for epoch, order in enumerate(permutation()):
            losses = []
            norms = []
            start = time.perf_counter_ns()
            for step, indices in enumerate(order):
                x, labels, w = teaching(
                    torch, [goals[i] for i in indices], [reject[i] for i in indices]
                )
                hidden = self.hidden(folder, pins, indices)
                if not epoch and not step:
                    with torch.no_grad():
                        self.adapter.active = False
                        base = self.logits(hidden, x)
                        self.adapter.active = True
                        require(
                            torch.equal(base, self.logits(hidden, x)),
                            "wla1_nonzero_initial",
                        )
                        del base
                opt.zero_grad(set_to_none=True)
                loss = objective(torch, self.logits(hidden, x), labels, w)
                require(math.isfinite(loss.item()), "wla1_nonfinite_loss")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(
                    self.adapter.params, NORM, error_if_nonfinite=True
                )
                losses.append(loss.item())
                norms.append(norm.item())
                opt.step()
                if progress and not (step + 1) % 30:
                    progress(epoch + 1, step + 1, round(loss.item(), 5))
            spent = time.perf_counter_ns() - start
            history.append(
                dict(
                    epoch=epoch + 1,
                    order=sha(encode(order)),
                    losses=losses,
                    norms=norms,
                    end=sha(self.adapter.export()),
                    elapsed_ns=spent,
                )
            )
        raw = self.adapter.export()
        require(
            sha(raw) != origin and np.isfinite(np.frombuffer(raw, dtype="<f4")).all(),
            "wla1_unchanged",
        )
        return raw, dict(origin=origin, targets=sha(encode(goals)), epochs=history)
