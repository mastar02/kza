"""WN12-M. Complete CTC events on sealed synthetic Turbo encoder outputs."""

import math
from typing import NamedTuple

import numpy as np

from experiment import require
import wake_encoder_model as base
from wake_events_labels import TOKENS

SEED, BATCH, EPOCHS = base.SEED, base.BATCH, base.EPOCHS
BANDS, LABELS, GROUP = base.BANDS, base.LABELS, 4
_SHAPES = {k: v for k, v in base._SHAPES.items() if k.startswith(("stem.", "blocks."))}
_SHAPES.update({"out.weight": (len(TOKENS), base.WIDTH), "out.bias": (len(TOKENS),)})
SIZE = 4 * (2 * BANDS + sum(map(math.prod, _SHAPES.values())))


class _Row(NamedTuple):
    x: np.ndarray
    y: tuple[int, ...]


def _steps(n):
    return (n + GROUP - 1) // GROUP


def _rows(data, limit):
    require(type(data) is list and 0 < len(data) <= limit, "wn12m_rows")
    rows = []
    for pair in data:
        require(type(pair) in (tuple, list) and len(pair) == 2, "wn12m_pair")
        x, y = pair
        base._window(x)
        require(
            type(y) is tuple
            and 2 <= len(y) <= 4
            and all(type(t) is int and 0 < t < len(TOKENS) for t in y),
            "wn12m_target",
        )
        need = len(y) + sum(a == b for a, b in zip(y, y[1:]))
        require(_steps(len(x)) >= need, "wn12m_short")
        rows.append(_Row(x, y))
    return rows


def _pool(torch, x, missing):
    """x has zeroes at missing times. Preserve partial groups at either length."""
    right = (-x.shape[-1]) % GROUP
    pad = torch.nn.functional.pad
    values = pad(x, (0, right)).unflatten(2, (-1, GROUP)).sum(-1)
    count = pad((~missing).to(x.dtype), (0, right)).unflatten(1, (-1, GROUP)).sum(-1)
    return values.transpose(1, 2) / count.clamp_min(1).unsqueeze(-1)


def network(torch):
    nn = torch.nn

    class Events(nn.Module):
        def __init__(self):
            super().__init__()
            backbone = base.network(torch)
            self.stem, self.blocks = backbone.stem, backbone.blocks
            self.drop = nn.Dropout(0.15)
            self.out = nn.Linear(
                base.WIDTH, len(TOKENS), device="cpu", dtype=torch.float32
            )
            with torch.no_grad():
                self.out.bias[0] = -2.0

        def forward(self, batch, lengths):
            batch, missing = base._present(torch, batch, lengths)
            x = self.stem(batch).transpose(1, 2).masked_fill(missing[:, None, :], 0)
            for block in self.blocks:
                x = nn.functional.gelu(x + block(x)).masked_fill(missing[:, None, :], 0)
            return self.out(self.drop(_pool(torch, x, missing)))

    return Events()


def dump(params, net):
    base._check(params)
    state = net.state_dict()
    require(tuple(state) == tuple(_SHAPES), "wn12m_layout")
    arrays = list(params)
    for name, shape in _SHAPES.items():
        x = state[name].detach().cpu().numpy()
        require(
            x.shape == shape and x.dtype == np.float32 and np.isfinite(x).all(),
            "wn12m_weights",
        )
        arrays.append(x)
    return b"".join(x.astype("<f4", copy=False).tobytes() for x in arrays)


def restore(torch, raw):
    require(type(raw) is bytes and len(raw) == SIZE, "wn12m_size")
    values = np.frombuffer(raw, dtype="<f4")
    require(np.isfinite(values).all(), "wn12m_weights")
    pos = 2 * BANDS
    params = tuple(values[:pos].reshape(2, BANDS).astype(np.float32))
    base._check(params)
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
    require(dump(params, net) == raw, "wn12m_reload")
    return net, params


def _epoch(torch, net, params, rows, order, opt=None):
    total = 0.0
    for start in range(0, len(order), BATCH):
        group = [rows[i] for i in order[start : start + BATCH]]
        lengths = np.array([len(r.x) for r in group], dtype=np.int64)
        x = np.zeros((len(group), lengths.max(), BANDS), dtype=np.float32)
        for i, row in enumerate(group):
            base._standardize(row.x, params, x[i, : lengths[i]])
        actual = torch.from_numpy(lengths)
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        logits = net(torch.from_numpy(x), actual)
        targets = torch.tensor(
            [v for r in group for v in r.y], dtype=torch.int64, device="cpu"
        )
        sizes = torch.tensor([len(r.y) for r in group], dtype=torch.int64, device="cpu")
        value = torch.nn.functional.ctc_loss(
            logits.log_softmax(-1).transpose(0, 1),
            targets,
            _steps(actual),
            sizes,
            blank=0,
            reduction="mean",
            zero_infinity=False,
        )
        require(math.isfinite(value.item()) and value.item() >= 0, "wn12m_loss")
        if opt is not None:
            value.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 5.0, error_if_nonfinite=True, foreach=False
            )
            opt.step()
        total += value.item() * len(group)
    return total / len(rows)


def learn(torch, train, held, *, progress=None):
    train, held = _rows(train, 7344), _rows(held, 540)
    require(progress is None or callable(progress), "wn12m_progress")
    require(
        torch.get_num_threads() == 2 and torch.are_deterministic_algorithms_enabled(),
        "wn12m_cpu",
    )
    params = base._estimate(train)
    base._check(params)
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
        a = _epoch(torch, net, params, train, rng.permutation(len(train)), opt)
        net.eval()
        with torch.inference_mode():
            b = _epoch(torch, net, params, held, range(len(held)))
        history.append([a, b])
        if progress is not None:
            progress(epoch, a, b)
    return dump(params, net), history


def _mass(probabilities, verb):
    # Exactly (name, verb, tail). Consecutive tokens differ, so each can
    # follow its predecessor directly. A blank prevents returning to it.
    empty, name, pause, action, gap, tail, end = 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    for row in probabilities:
        blank = row[0]
        empty, name, pause, action, gap, tail, end = (
            empty * blank,
            (name + empty) * row[1],
            (pause + name) * blank,
            (action + pause + name) * row[verb],
            (gap + action) * blank,
            (tail + gap + action) * row[8],
            (end + tail) * blank,
        )
    return float(tail + end)


def classify(torch, net, params, x):
    base._window(x)
    base._check(params)
    require(not getattr(net, "training", False), "wn12m_eval")
    with torch.inference_mode():
        feed = np.empty_like(x)
        base._standardize(x, params, feed)
        lengths = torch.from_numpy(np.array([len(x)], dtype=np.int64))
        logits = net(torch.from_numpy(feed).unsqueeze(0), lengths)
        require(
            torch.is_tensor(logits)
            and logits.device.type == "cpu"
            and logits.dtype == torch.float32
            and logits.shape == (1, _steps(len(x)), len(TOKENS))
            and torch.isfinite(logits).all().item(),
            "wn12m_logits",
        )
        prob = torch.softmax(logits[0], dim=-1, dtype=torch.float64).numpy()
        on, off = (_mass(prob, v) for v in (4, 5))
    require(0 <= on and 0 <= off and on + off <= 1 + 1e-12, "wn12m_mass")
    return min(on, 1.0), min(off, 1.0), max(0.0, 1.0 - (on + off))
