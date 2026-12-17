"""WIC1. CPU head over the real steps of frozen synthetic Whisper sequences.

The caller supplies a deterministic CPU Torch runtime and authenticates the
split. No model loader, transcripts, inventory keys or file access here.
"""

from __future__ import annotations

import math
import time

import numpy as np

from experiment import require
from hybrid_run import encode, sha

D = 1280
WIDTH = 96
HEADS = 4
LEARN = 2160
TEST = 2119
BATCH = 24
EPOCHS = 8
SEED = 20261217


def _sequences(sequences, count):
    require(type(sequences) is tuple and len(sequences) == count, "wic1_count")
    for x in sequences:
        require(
            type(x) is np.ndarray
            and x.dtype == np.dtype("<f4")
            and x.ndim == 2
            and x.shape[1] == D
            and 3 <= len(x) <= 1500
            and np.isfinite(x).all(),
            "wic1_sequence",
        )


def _batch(sequences, indices):
    """Copy only this batch. Never expose a read-only cache view to Torch."""
    lengths = np.array([len(sequences[i]) for i in indices], dtype=np.int64)
    batch = np.zeros((len(indices), int(lengths.max()), D), dtype="<f4")
    for row, i in enumerate(indices):
        batch[row, : lengths[row]] = sequences[i]
    return batch, lengths


def build(torch):
    nn = torch.nn
    cpu = dict(device="cpu", dtype=torch.float32)

    class Intent(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(D, elementwise_affine=False)
            self.project = nn.Linear(D, WIDTH, **cpu)
            self.conv = nn.Conv1d(WIDTH, WIDTH, 3, padding=1, **cpu)
            self.attention = nn.Linear(WIDTH, HEADS, **cpu)
            self.dropout = nn.Dropout(0.1)
            self.head = nn.Linear((HEADS + 1) * WIDTH, 3, **cpu)

        def forward(self, batch, lengths):
            require(
                torch.is_tensor(batch)
                and batch.device.type == "cpu"
                and batch.dtype == torch.float32
                and batch.ndim == 3
                and batch.shape[0] > 0
                and batch.shape[2] == D
                and torch.is_tensor(lengths)
                and lengths.device.type == "cpu"
                and lengths.dtype in (torch.int32, torch.int64)
                and lengths.shape == (batch.shape[0],)
                and bool(
                    ((lengths >= 3) & (lengths <= min(batch.shape[1], 1500))).all()
                ),
                "wic1_batch",
            )
            steps = torch.arange(batch.shape[1], device="cpu")
            pad = (steps[None, :] >= lengths[:, None]).unsqueeze(2)
            # Eliminate arbitrary padding before normalization, then the
            # projection bias before the kernel sees the last valid step.
            x = self.norm(batch.masked_fill(pad, 0.0))
            x = nn.functional.gelu(self.project(x)).masked_fill(pad, 0.0)
            local = self.conv(x.transpose(1, 2)).transpose(1, 2)
            x = (x + nn.functional.gelu(local)).masked_fill(pad, 0.0)
            scores = self.attention(x).masked_fill(pad, -torch.inf)
            weights = scores.softmax(dim=1).transpose(1, 2)
            pooled = (weights @ x).flatten(1)
            mean = x.sum(1) / lengths[:, None]
            return self.head(self.dropout(torch.cat((pooled, mean), dim=1)))

    return Intent()


def export(net):
    """Raw row-major FP32 LE, weight then bias of each layer in forward order."""
    shapes = {
        "project.weight": (WIDTH, D),
        "project.bias": (WIDTH,),
        "conv.weight": (WIDTH, WIDTH, 3),
        "conv.bias": (WIDTH,),
        "attention.weight": (HEADS, WIDTH),
        "attention.bias": (HEADS,),
        "head.weight": (3, (HEADS + 1) * WIDTH),
        "head.bias": (3,),
    }
    state = net.state_dict()
    require(state.keys() == shapes.keys(), "wic1_state")
    parts = []
    for name, shape in shapes.items():
        value = state[name].numpy()
        require(
            value.shape == shape
            and value.dtype == np.float32
            and np.isfinite(value).all(),
            "wic1_weights",
        )
        parts.append(value.astype("<f4", copy=False).tobytes())
    return b"".join(parts)


def _orders(torch):
    # Keep permutations independent from module initialization and dropout.
    rng = torch.Generator(device="cpu").manual_seed(SEED)
    for _ in range(EPOCHS):
        order = torch.randperm(LEARN, device="cpu", generator=rng)
        yield order.reshape(-1, BATCH).tolist()


def train(torch, sequences, labels, *, progress=None):
    """Fit one complete fresh model. Only the launcher compares repetitions."""
    _sequences(sequences, LEARN)
    require(
        type(labels) is tuple
        and len(labels) == LEARN
        and all(type(x) is int and x in (0, 1, 2) for x in labels)
        and all(labels.count(k) * 3 == LEARN for k in range(3))
        and LEARN % BATCH == 0,
        "wic1_labels",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        net = build(torch)
        origin = sha(export(net))
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.002, weight_decay=0.01, foreach=False
        )
        weights = torch.tensor([1.0, 1.0, 2.0], device="cpu", dtype=torch.float32)
        epochs = []
        for epoch, order in enumerate(_orders(torch), 1):
            losses, norms = [], []
            for ids in order:
                batch, lengths = _batch(sequences, ids)
                targets = torch.tensor(
                    [labels[i] for i in ids], device="cpu", dtype=torch.long
                )
                opt.zero_grad(set_to_none=True)
                logits = net(torch.from_numpy(batch), torch.from_numpy(lengths))
                loss = torch.nn.functional.cross_entropy(
                    logits, targets, weight=weights
                )
                value = loss.item()
                require(math.isfinite(value), "wic1_loss")
                loss.backward()
                # Torch returns the total norm *before* clipping.
                norm = torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1.0, error_if_nonfinite=True, foreach=False
                )
                losses.append(value)
                norms.append(norm.item())
                opt.step()
            epochs.append(
                dict(
                    order=sha(encode(order)),
                    loss=math.fsum(losses) / len(losses),
                    max_grad=max(norms),
                )
            )
            if progress is not None:
                with torch.random.fork_rng(devices=[]):
                    progress(epoch)
        final = sha(export(net))
        require(final != origin, "wic1_unchanged")
        return net.eval(), dict(origin=origin, final=final, epochs=epochs)


def infer(torch, net, sequences, reverse: bool):
    """Time single-example forwards. Restore both results to canonical order."""
    require(type(reverse) is bool, "wic1_order")
    _sequences(sequences, TEST)
    logits = np.empty((TEST, 3), dtype="<f4")
    elapsed_ns = [0] * TEST
    net.eval()
    with torch.inference_mode():
        for i in reversed(range(TEST)) if reverse else range(TEST):
            values, sizes = _batch(sequences, [i])
            batch, lengths = torch.from_numpy(values), torch.from_numpy(sizes)
            start = time.perf_counter_ns()
            result = net(batch, lengths)
            elapsed_ns[i] = time.perf_counter_ns() - start
            row = result.numpy()
            require(
                row.shape == (1, 3)
                and row.dtype == np.float32
                and np.isfinite(row).all()
                and elapsed_ns[i] > 0,
                "wic1_output",
            )
            logits[i] = row[0]
    return logits, elapsed_ns
