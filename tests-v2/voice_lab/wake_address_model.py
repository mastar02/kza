"""WN4. CPU-only binary head over one complete, already observed LM1 window."""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from experiment import require
import wake_sequence_model as base

SEED, BATCH, EPOCHS = 2026121704, 64, 16
STEPS, BANDS = 76, base.BANDS
DILATIONS = (1, 2, 4, 8)


class _Row(NamedTuple):
    x: np.ndarray
    y: int


def _window(x):
    require(
        type(x) is np.ndarray
        and x.shape == (STEPS, BANDS)
        and x.dtype == np.float32
        and np.isfinite(x).all(),
        "wn4m_window",
    )


def _rows(data, limit):
    require(type(data) is list and 0 < len(data) <= limit, "wn4m_rows")
    rows = []
    for row in data:
        require(type(row) in (tuple, list) and len(row) == 2, "wn4m_pair")
        x, y = row
        _window(x)
        require(type(y) is int and y in (0, 1), "wn4m_label")
        rows.append(_Row(x, y))
    return rows


def _inputs(rows, params):
    x = np.empty((len(rows), STEPS, BANDS), dtype=np.float32)
    y = np.empty(len(rows), dtype=np.int64)
    for i, row in enumerate(rows):
        x[i] = base.standard(row.x, params)
        y[i] = row.y
    return x, y


def network(torch):
    nn = torch.nn
    cpu = dict(device="cpu", dtype=torch.float32)

    class Address(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv1d(BANDS, 64, 7, padding=3, **cpu),
                nn.GroupNorm(8, 64, **cpu),
                nn.GELU(),
            )
            self.blocks = nn.ModuleList(
                nn.Sequential(
                    nn.Conv1d(64, 64, 5, padding=2 * d, dilation=d, **cpu),
                    nn.GroupNorm(8, 64, **cpu),
                    nn.GELU(),
                    nn.Conv1d(64, 64, 1, **cpu),
                )
                for d in DILATIONS
            )
            self.head = nn.Linear(128, 2, **cpu)

        def forward(self, batch):
            require(
                torch.is_tensor(batch)
                and batch.device.type == "cpu"
                and batch.dtype == torch.float32
                and batch.ndim == 3
                and batch.shape[0] > 0
                and batch.shape[1:] == (STEPS, BANDS),
                "wn4m_batch",
            )
            x = self.stem(batch.transpose(1, 2))
            for block in self.blocks:
                x = nn.functional.gelu(x + block(x))
            return self.head(torch.cat((x.mean(dim=2), x.amax(dim=2)), dim=1))

    return Address()


def _layout():
    layers = [("stem.0", (64, BANDS, 7)), ("stem.1", (64,))]
    for i in range(len(DILATIONS)):
        layers.extend(
            (
                (f"blocks.{i}.0", (64, 64, 5)),
                (f"blocks.{i}.1", (64,)),
                (f"blocks.{i}.3", (64, 64, 1)),
            )
        )
    layers.append(("head", (2, 128)))
    return {
        f"{k}.{attr}": shape if attr == "weight" else shape[:1]
        for k, shape in layers
        for attr in ("weight", "bias")
    }


_SHAPES = _layout()
SIZE = 4 * (2 * BANDS + sum(map(math.prod, _SHAPES.values())))


def _check(params):
    require(type(params) is tuple and len(params) == 2, "wn4m_params")
    base._check(params)


def dump(params, net) -> bytes:
    """Center, scale, then layer weights and biases in fixed forward order."""
    _check(params)
    state = net.state_dict()
    require(
        tuple(state) == tuple(_SHAPES)
        and all(state[k].shape == shape for k, shape in _SHAPES.items()),
        "wn4m_layout",
    )
    return base.dump(params, net)


def restore(torch, raw):
    require(type(raw) is bytes and len(raw) == SIZE, "wn4m_size")
    values = np.frombuffer(raw, dtype="<f4")
    require(np.isfinite(values).all(), "wn4m_weights")
    params = tuple(values[: 2 * BANDS].reshape(2, BANDS).astype(np.float32))
    _check(params)
    net = network(torch)
    state = {}
    pos = 2 * BANDS
    for name, shape in _SHAPES.items():
        stop = pos + math.prod(shape)
        state[name] = torch.from_numpy(
            values[pos:stop].reshape(shape).astype(np.float32)
        )
        pos = stop
    net.load_state_dict(state, strict=True)
    net.eval()
    require(dump(params, net) == raw, "wn4m_reload")
    return params, net


def loss(torch, logits, y):
    # Cross entropy's default weighted mean would divide by the sum of the
    # weights. WN4 fixes the denominator to the actual number of windows.
    per = torch.nn.functional.cross_entropy(logits, y, reduction="none")
    value = (per * (2 - y)).mean()
    require(math.isfinite(value.item()), "wn4m_loss")
    return value


def _batches(data, order):
    x, y = data
    for i in range(0, len(order), BATCH):
        indices = order[i : i + BATCH]
        yield x[indices], y[indices]


def learn(torch, train, held, *, progress=None):
    """Consume exactly the usable rows supplied by the arm, including its copies."""
    train, held = _rows(train, 5832), _rows(held, 324)
    params = base.estimate(train)
    _check(params)
    train = _inputs(train, params)
    held = _inputs(held, params)
    count, diagnostic = len(train[1]), len(held[1])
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
        total = 0.0
        for x, y in _batches(train, rng.permutation(count)):
            opt.zero_grad(set_to_none=True)
            value = loss(torch, net(torch.from_numpy(x)), torch.from_numpy(y))
            value.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 5.0, error_if_nonfinite=True, foreach=False
            )
            opt.step()
            total += value.item() * len(y)
        net.eval()
        with torch.inference_mode():
            check = sum(
                loss(torch, net(torch.from_numpy(x)), torch.from_numpy(y)).item()
                * len(y)
                for x, y in _batches(held, np.arange(diagnostic))
            )
        history.append([total / count, check / diagnostic])
        if progress is not None:
            progress(epoch, *history[-1])
    return dump(params, net), history


def classify(torch, net, params, x) -> float:
    _window(x)
    _check(params)
    with torch.inference_mode():
        feed = torch.from_numpy(base.standard(x, params)).unsqueeze(0)
        logits = net(feed)
        require(
            torch.is_tensor(logits)
            and logits.device.type == "cpu"
            and logits.dtype == torch.float32
            and logits.shape == (1, 2)
            and torch.isfinite(logits).all().item(),
            "wn4m_logits",
        )
        p = float(torch.softmax(logits[0], dim=0)[1])
    require(0 <= p <= 1, "wn4m_probability")
    return p
