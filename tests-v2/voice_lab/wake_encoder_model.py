"""WN8-M. Ordered pooling over one complete, frozen Turbo encoder input.

The caller supplies synthetic features only, together with the deterministic
two-thread CPU Torch runtime. The verifier sees no transcript or split index.
Its three probabilities cannot authorize an invocation or an action.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from experiment import require

SEED, BATCH, EPOCHS = 2026121708, 32, 18
LABELS = ("on", "off", "reject")
BANDS, MAX_STEPS, WIDTH = 1280, 1000, 48
DILATIONS = (1, 3)
ANCHORS = (0.0, 0.25, 0.5, 0.75, 1.0)
POOLED = (2 * len(ANCHORS) + 2) * WIDTH
FLOOR = 1e-4


class _Row(NamedTuple):
    x: np.ndarray
    y: int


def _window(x):
    require(
        type(x) is np.ndarray
        and x.dtype == np.float32
        and x.flags.c_contiguous
        and x.ndim == 2
        and 1 <= len(x) <= MAX_STEPS
        and x.shape[1] == BANDS
        and np.isfinite(x).all(),
        "wn8m_window",
    )


def _rows(data, limit):
    require(type(data) is list and 0 < len(data) <= limit, "wn8m_rows")
    rows = []
    for pair in data:
        require(type(pair) in (tuple, list) and len(pair) == 2, "wn8m_pair")
        x, y = pair
        _window(x)
        require(type(y) is str and y in LABELS, "wn8m_label")
        rows.append(_Row(x, LABELS.index(y)))
    return rows


def _check(params):
    require(
        type(params) is tuple
        and len(params) == 2
        and all(
            type(p) is np.ndarray
            and p.shape == (BANDS,)
            and p.dtype == np.float32
            and np.isfinite(p).all()
            for p in params
        )
        and (params[1] >= np.float32(FLOOR)).all(),
        "wn8m_params",
    )


def _estimate(rows):
    # At most one phrase in f64 at a time, never concatenate the training set.
    total = sum(len(r.x) for r in rows)
    mean = np.zeros(BANDS, np.float64)
    for row in rows:
        mean += row.x.sum(axis=0, dtype=np.float64)
    mean /= total
    variance = np.zeros_like(mean)
    for row in rows:
        centered = row.x - mean
        np.square(centered, out=centered)
        variance += centered.sum(axis=0)
        del centered
    scale = np.maximum(np.sqrt(variance / total), FLOOR)
    return mean.astype(np.float32), scale.astype(np.float32)


def _standardize(x, params, out):
    mean, scale = params
    with np.errstate(over="ignore"):
        np.subtract(x, mean, out=out)
        np.divide(out, scale, out=out)
        np.clip(out, -6, 6, out=out)


def _batches(rows, order, params):
    for start in range(0, len(order), BATCH):
        group = [rows[i] for i in order[start : start + BATCH]]
        lengths = np.array([len(r.x) for r in group], dtype=np.int64)
        x = np.zeros((len(group), lengths.max(), BANDS), dtype=np.float32)
        y = np.empty(len(group), dtype=np.int64)
        for i, r in enumerate(group):
            _standardize(r.x, params, x[i, : lengths[i]])
            y[i] = r.y
        yield x, lengths, y


def _present(torch, batch, lengths):
    require(
        torch.is_tensor(batch)
        and batch.device.type == "cpu"
        and batch.dtype == torch.float32
        and batch.ndim == 3
        and batch.shape[0] > 0
        and batch.shape[2] == BANDS
        and 1 <= batch.shape[1] <= MAX_STEPS
        and torch.is_tensor(lengths)
        and lengths.device.type == "cpu"
        and lengths.dtype == torch.int64
        and lengths.shape == (batch.shape[0],)
        and ((lengths >= 1) & (lengths <= batch.shape[1])).all().item(),
        "wn8m_batch",
    )
    missing = torch.arange(batch.shape[1], device="cpu")[None, :] >= lengths[:, None]
    x = batch.masked_fill(missing[:, :, None], 0)
    require(torch.isfinite(x).all().item(), "wn8m_nonfinite")
    return x, missing


def _attention(torch, content, lengths, missing):
    """Two scales, each with a shared content term and five increasing centers.

    Within a scale the log ratio between successive anchor distributions is
    affine in time with nonnegative slope. This keeps their expected times
    ordered without hard boundaries or any externally supplied alignment.
    """
    cpu = dict(device="cpu", dtype=content.dtype)
    time = torch.arange(content.shape[-1], **cpu)
    span = (lengths - 1).to(content.dtype)
    unit = span.clamp_min(1)
    centers = span[:, None] * torch.tensor(ANCHORS, **cpu)
    widths = torch.stack((unit * 0.18, (unit * 0.14).clamp_max(20)), dim=1)
    gap = (time - centers[:, None, :, None]) / widths[:, :, None, None]
    scores = 4 * torch.tanh(content[:, :, None, :] / 4) - 0.5 * gap.square()
    return torch.softmax(
        scores.masked_fill(missing[:, None, None, :], -math.inf), dim=3
    )


def network(torch):
    nn = torch.nn
    cpu = dict(device="cpu", dtype=torch.float32)

    class Channels(nn.LayerNorm):
        def forward(self, x):
            return super().forward(x.transpose(1, 2)).transpose(1, 2)

    class EncoderHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Linear(BANDS, WIDTH, **cpu), nn.LayerNorm(WIDTH, **cpu), nn.GELU()
            )
            self.blocks = nn.ModuleList(
                nn.Sequential(
                    nn.Conv1d(WIDTH, WIDTH, 5, padding=2 * d, dilation=d, **cpu),
                    Channels(WIDTH, **cpu),
                    nn.GELU(),
                    nn.Conv1d(WIDTH, WIDTH, 1, **cpu),
                )
                for d in DILATIONS
            )
            self.salience = nn.Linear(WIDTH, 2, **cpu)
            self.head = nn.Sequential(
                nn.Dropout(0.15),
                nn.Linear(POOLED, 64, **cpu),
                nn.GELU(),
                nn.Linear(64, len(LABELS), **cpu),
            )

        def forward(self, batch, lengths):
            batch, missing = _present(torch, batch, lengths)
            x = self.stem(batch).transpose(1, 2).masked_fill(missing[:, None, :], 0)
            for block in self.blocks:
                x = nn.functional.gelu(x + block(x)).masked_fill(missing[:, None, :], 0)
            valid = x.transpose(1, 2)
            content = self.salience(valid).transpose(1, 2)
            weights = _attention(torch, content, lengths, missing)
            attended = torch.bmm(weights.flatten(1, 2), valid).flatten(1)
            mean = x.sum(2) / lengths[:, None].to(x.dtype)
            peak = x.masked_fill(missing[:, None, :], -math.inf).amax(2)
            return self.head(torch.cat((attended, mean, peak), dim=1))

    return EncoderHead()


def _layout():
    layers = [("stem.0", (WIDTH, BANDS)), ("stem.1", (WIDTH,))]
    for i in range(len(DILATIONS)):
        layers.extend(
            (
                (f"blocks.{i}.0", (WIDTH, WIDTH, 5)),
                (f"blocks.{i}.1", (WIDTH,)),
                (f"blocks.{i}.3", (WIDTH, WIDTH, 1)),
            )
        )
    layers.extend(
        (
            ("salience", (2, WIDTH)),
            ("head.1", (64, POOLED)),
            ("head.3", (len(LABELS), 64)),
        )
    )
    return {
        f"{name}.{kind}": shape if kind == "weight" else shape[:1]
        for name, shape in layers
        for kind in ("weight", "bias")
    }


_SHAPES = _layout()
SIZE = 4 * (2 * BANDS + sum(map(math.prod, _SHAPES.values())))


def dump(params, net) -> bytes:
    _check(params)
    state = net.state_dict()
    require(tuple(state) == tuple(_SHAPES), "wn8m_layout")
    chunks = [p.astype("<f4", copy=False).tobytes() for p in params]
    for name, shape in _SHAPES.items():
        x = state[name].detach().cpu().numpy()
        require(
            x.shape == shape and x.dtype == np.float32 and np.isfinite(x).all(),
            "wn8m_weights",
        )
        chunks.append(x.astype("<f4", copy=False).tobytes())
    return b"".join(chunks)


def restore(torch, raw):
    """Return (net, params). Only local code determines tensor names and shapes."""
    require(type(raw) is bytes and len(raw) == SIZE, "wn8m_size")
    values = np.frombuffer(raw, dtype="<f4")
    require(np.isfinite(values).all(), "wn8m_weights")
    pos = 2 * BANDS
    params = tuple(values[:pos].reshape(2, BANDS).astype(np.float32))
    _check(params)
    net = network(torch)
    state = {}
    for name, shape in _SHAPES.items():
        stop = pos + math.prod(shape)
        state[name] = torch.from_numpy(
            values[pos:stop].reshape(shape).astype(np.float32)
        )
        pos = stop
    net.load_state_dict(state, strict=True)
    net.eval()
    require(dump(params, net) == raw, "wn8m_reload")
    return net, params


def loss(torch, logits, y):
    value = torch.nn.functional.cross_entropy(logits, y, reduction="mean")
    require(math.isfinite(value.item()) and value.item() >= 0, "wn8m_loss")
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
    """Fit only on the supplied training rows, retaining the last epoch."""
    train, held = _rows(train, 7344), _rows(held, 540)
    require(progress is None or callable(progress), "wn8m_progress")
    require(
        torch.get_num_threads() == 2 and torch.are_deterministic_algorithms_enabled(),
        "wn8m_cpu",
    )
    params = _estimate(train)
    _check(params)
    torch.manual_seed(SEED)
    rng = np.random.Generator(np.random.PCG64(SEED))
    net = network(torch)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.0008,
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
    require(not getattr(net, "training", False), "wn8m_eval")
    with torch.inference_mode():
        feed = np.empty_like(x)
        _standardize(x, params, feed)
        lengths = torch.from_numpy(np.array([len(x)], dtype=np.int64))
        logits = net(torch.from_numpy(feed).unsqueeze(0), lengths)
        require(
            torch.is_tensor(logits)
            and logits.device.type == "cpu"
            and logits.dtype == torch.float32
            and logits.shape == (1, len(LABELS))
            and torch.isfinite(logits).all().item(),
            "wn8m_logits",
        )
        p = tuple(torch.softmax(logits[0], dim=0).tolist())
    require(
        len(p) == len(LABELS)
        and all(type(v) is float and 0 <= v <= 1 for v in p)
        and math.isclose(sum(p), 1, abs_tol=1e-6),
        "wn8m_probability",
    )
    return p
