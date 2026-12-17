"""WN5-M. Three-way diagnostic over one already completed synthetic phrase.

The process uses wake_sequence_fit.runtime(). A leading-region statistic
shares the full encoder and can depend on later speech. These probabilities
are neither an early wake signal nor permission to send a command.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from experiment import require
import wake_sequence_model as base

SEED, BATCH, EPOCHS = 2026121705, 64, 18
LABELS = ("on", "off", "reject")
BANDS, WIDTH, PREFIX, MAX_STEPS = base.BANDS, 64, 76, 424
DILATIONS = (1, 2, 4, 8, 16, 32)


class _Row(NamedTuple):
    x: np.ndarray
    y: int


def _window(x):
    require(
        type(x) is np.ndarray
        and x.dtype == np.float32
        and x.ndim == 2
        and x.shape[1] == BANDS
        and 4 <= len(x) <= MAX_STEPS
        and len(x) % 4 == 0
        and np.isfinite(x).all(),
        "wn5m_window",
    )


def _rows(data, limit):
    require(type(data) is list and 0 < len(data) <= limit, "wn5m_rows")
    rows = []
    for row in data:
        require(type(row) in (tuple, list) and len(row) == 2, "wn5m_pair")
        x, label = row
        _window(x)
        require(type(label) is str and label in LABELS, "wn5m_label")
        rows.append(_Row(x, LABELS.index(label)))
    return rows


def _scaled(x, params):
    # Finite extreme differences can overflow f32 before clipping to ±6.
    with np.errstate(over="ignore"):
        return base.standard(x, params)


def _batches(rows, order, params):
    # Allocate padding only for the current batch. Never sort by class or size.
    for start in range(0, len(order), BATCH):
        group = [rows[i] for i in order[start : start + BATCH]]
        lengths = np.array([len(r.x) for r in group], dtype=np.int64)
        x = np.zeros((len(group), lengths.max(), BANDS), dtype=np.float32)
        y = np.empty(len(group), dtype=np.int64)
        for i, row in enumerate(group):
            x[i, : lengths[i]] = _scaled(row.x, params)
            y[i] = row.y
        yield x, lengths, y


def _mask(torch, batch, lengths):
    require(
        torch.is_tensor(batch)
        and batch.device.type == "cpu"
        and batch.dtype == torch.float32
        and batch.ndim == 3
        and batch.shape[0] > 0
        and batch.shape[2] == BANDS
        and 4 <= batch.shape[1] <= MAX_STEPS
        and batch.shape[1] % 4 == 0
        and torch.is_tensor(lengths)
        and lengths.device.type == "cpu"
        and lengths.dtype == torch.int64
        and lengths.shape == (batch.shape[0],)
        and ((lengths >= 4) & (lengths <= batch.shape[1]) & (lengths % 4 == 0))
        .all()
        .item()
        and torch.isfinite(batch).all().item(),
        "wn5m_batch",
    )
    return (
        torch.arange(batch.shape[1], device="cpu")[None, None, :]
        >= lengths[:, None, None]
    )


def _pool(x, missing):
    # x is exactly zero on absent steps. A zero must never beat a negative max.
    count = (~missing).sum(dim=2).to(x.dtype)
    return x.sum(dim=2) / count, x.masked_fill(missing, -math.inf).amax(dim=2)


def network(torch):
    nn = torch.nn
    cpu = dict(device="cpu", dtype=torch.float32)

    class Channels(nn.LayerNorm):
        def forward(self, x):
            return super().forward(x.transpose(1, 2)).transpose(1, 2)

    class Complete(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv1d(BANDS, WIDTH, 7, padding=3, **cpu),
                Channels(WIDTH, **cpu),
                nn.GELU(),
            )
            self.blocks = nn.ModuleList(
                nn.Sequential(
                    nn.Conv1d(WIDTH, WIDTH, 5, dilation=d, padding=2 * d, **cpu),
                    Channels(WIDTH, **cpu),
                    nn.GELU(),
                    nn.Conv1d(WIDTH, WIDTH, 1, **cpu),
                )
                for d in DILATIONS
            )
            self.head = nn.Linear(4 * WIDTH, len(LABELS), **cpu)

        def forward(self, batch, lengths):
            missing = _mask(torch, batch, lengths)
            x = batch.transpose(1, 2).masked_fill(missing, 0)
            x = self.stem(x).masked_fill(missing, 0)
            for block in self.blocks:
                x = nn.functional.gelu(x + block(x)).masked_fill(missing, 0)
            whole = _pool(x, missing)
            prefix = _pool(x[:, :, :PREFIX], missing[:, :, :PREFIX])
            return self.head(torch.cat((*whole, *prefix), dim=1))

    return Complete()


def _layout():
    layers = [("stem.0", (WIDTH, BANDS, 7)), ("stem.1", (WIDTH,))]
    for i in range(len(DILATIONS)):
        layers.extend(
            (
                (f"blocks.{i}.0", (WIDTH, WIDTH, 5)),
                (f"blocks.{i}.1", (WIDTH,)),
                (f"blocks.{i}.3", (WIDTH, WIDTH, 1)),
            )
        )
    layers.append(("head", (len(LABELS), 4 * WIDTH)))
    return {
        f"{name}.{part}": shape if part == "weight" else shape[:1]
        for name, shape in layers
        for part in ("weight", "bias")
    }


_SHAPES = _layout()
SIZE = 4 * (2 * BANDS + sum(map(math.prod, _SHAPES.values())))


def _check(params):
    require(type(params) is tuple and len(params) == 2, "wn5m_params")
    base._check(params)


def dump(params, net) -> bytes:
    _check(params)
    state = net.state_dict()
    require(
        tuple(state) == tuple(_SHAPES)
        and all(state[k].shape == shape for k, shape in _SHAPES.items()),
        "wn5m_layout",
    )
    return base.dump(params, net)


def restore(torch, raw):
    """Fixed f32le packet. Return (net, params) in classify argument order."""
    require(type(raw) is bytes and len(raw) == SIZE, "wn5m_size")
    values = np.frombuffer(raw, dtype="<f4")
    require(np.isfinite(values).all(), "wn5m_weights")
    params = tuple(values[: 2 * BANDS].reshape(2, BANDS).astype(np.float32))
    _check(params)
    net = network(torch)
    state = {}
    pos = 2 * BANDS
    for name, shape in _SHAPES.items():
        end = pos + math.prod(shape)
        state[name] = torch.from_numpy(
            values[pos:end].reshape(shape).astype(np.float32)
        )
        pos = end
    net.load_state_dict(state, strict=True)
    net.eval()
    require(dump(params, net) == raw, "wn5m_reload")
    return net, params


def loss(torch, logits, y):
    value = torch.nn.functional.cross_entropy(logits, y, reduction="mean")
    require(math.isfinite(value.item()) and value.item() >= 0, "wn5m_loss")
    return value


def _epoch(torch, net, params, rows, order, opt=None):
    total = 0.0
    for x, lengths, y in _batches(rows, order, params):
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        logits = net(torch.from_numpy(x), torch.from_numpy(lengths))
        value = loss(torch, logits, torch.from_numpy(y))
        if opt is not None:
            value.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 5.0, error_if_nonfinite=True, foreach=False
            )
            opt.step()
        total += value.item() * len(y)
    return total / len(rows)


def learn(torch, train, held, *, progress=None):
    """Last epoch only. Held rows enter the read-only diagnostic after each epoch."""
    train, held = _rows(train, 8856), _rows(held, 540)
    require(progress is None or callable(progress), "wn5m_progress")
    require(
        torch.get_num_threads() == 2 and torch.are_deterministic_algorithms_enabled(),
        "wn5m_cpu",
    )
    params = base.estimate(train)
    _check(params)
    torch.manual_seed(SEED)
    rng = np.random.Generator(np.random.PCG64(SEED))
    net = network(torch)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.001,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        foreach=False,
    )
    history = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        train_ce = _epoch(torch, net, params, train, rng.permutation(len(train)), opt)
        net.eval()
        with torch.inference_mode():
            held_ce = _epoch(torch, net, params, held, range(len(held)))
        history.append([train_ce, held_ce])
        if progress is not None:
            progress(epoch, train_ce, held_ce)
    return dump(params, net), history


def classify(torch, net, params, x) -> tuple[float, float, float]:
    _window(x)
    _check(params)
    with torch.inference_mode():
        feed = torch.from_numpy(_scaled(x, params)).unsqueeze(0)
        lengths = torch.from_numpy(np.array([len(x)], dtype=np.int64))
        logits = net(feed, lengths)
        require(
            torch.is_tensor(logits)
            and logits.device.type == "cpu"
            and logits.dtype == torch.float32
            and logits.shape == (1, len(LABELS))
            and torch.isfinite(logits).all().item(),
            "wn5m_logits",
        )
        p = tuple(torch.softmax(logits[0], dim=0).tolist())
    require(
        all(type(v) is float and 0 <= v <= 1 for v in p)
        and math.isclose(sum(p), 1, abs_tol=1e-6),
        "wn5m_probability",
    )
    return p
