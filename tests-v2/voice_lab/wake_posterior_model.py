"""WN6-M. A completed phrase on two clocks, CTC event order and frame time.

Only validated synthetic posteriors enter the model. No vocabulary, learned
normalization, early detection, decision threshold or dispatch authority.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from experiment import require

SEED, BATCH, EPOCHS = 2026121706, 64, 18
LABELS = ("on", "off", "reject")
BANDS, WIDTH, MAX_STEPS = 41, 32, 512
TOLERANCE = 2e-5
DILATIONS = (1, 3, 7)
INITIAL, SENSE, ENDING = tuple(range(6)), tuple(range(3, 16)), tuple(range(7, -1, -1))


class _Row(NamedTuple):
    x: np.ndarray
    y: int


def _window(x):
    require(
        type(x) is np.ndarray
        and x.ndim == 2
        and x.dtype == np.float32
        and x.flags.c_contiguous
        and 1 <= len(x) <= MAX_STEPS
        and x.shape[1] == BANDS
        and np.isfinite(x).all()
        and (x >= 0).all()
        and (x <= 1).all()
        and (np.abs(x.sum(axis=1, dtype=np.float64) - 1) <= TOLERANCE).all(),
        "wn6m_window",
    )


def _rows(data, limit):
    require(type(data) is list and 0 < len(data) <= limit, "wn6m_rows")
    out = []
    for pair in data:
        require(type(pair) in (list, tuple) and len(pair) == 2, "wn6m_pair")
        x, y = pair
        _window(x)
        require(type(y) is str and y in LABELS, "wn6m_label")
        out.append(_Row(x, LABELS.index(y)))
    return out


def _batches(rows, order):
    for start in range(0, len(order), BATCH):
        group = [rows[i] for i in order[start : start + BATCH]]
        lengths = np.array([len(r.x) for r in group], dtype=np.int64)
        p = np.zeros((len(group), lengths.max(), BANDS), dtype=np.float32)
        y = np.empty(len(group), dtype=np.int64)
        for i, r in enumerate(group):
            p[i, : lengths[i]] = r.x
            y[i] = r.y
        yield p, lengths, y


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
        "wn6m_batch",
    )
    missing = torch.arange(batch.shape[1], device="cpu")[None, :] >= lengths[:, None]
    p = batch.masked_fill(missing[:, :, None], 0)
    sums = p.sum(2, dtype=torch.float64)
    require(
        ((p >= 0) & (p <= 1)).all().item()
        and (((sums - 1).abs() <= TOLERANCE) | missing).all().item(),
        "wn6m_batch",
    )
    return p, missing


def _clocks(torch, p):
    # Probability of a nonblank that differs from the immediately preceding
    # draw. A blank resets repetition, not the accumulated event count.
    letters = p[:, :, 1:]
    previous = torch.cat((torch.zeros_like(letters[:, :1]), letters[:, :-1]), dim=1)
    q = (letters * (1 - previous)).sum(2).clamp(0, 1)
    left = q.cumsum(1) - q
    right = q.flip((1,)).cumsum(1).flip((1,)) - q
    return q, left, right


def _slots(torch, x, q, clock, positions):
    # Keep chronological order even when counting from the end. Low-mass
    # slots must not turn arbitrary diffuse evidence into a full event.
    r = torch.tensor(positions, dtype=x.dtype, device="cpu")
    delta = (clock[:, None, :] - r[None, :, None]).abs()
    w = q[:, None, :] * (1 - delta).clamp_min(0)
    mass = w.sum(2)
    pooled = torch.bmm(w, x) / mass.clamp_min(1)[:, :, None]

    # Relative times distinguish separated events that have identical ranks.
    t = torch.arange(x.shape[1], dtype=x.dtype, device="cpu")
    center = (w * t).sum(2) / mass.clamp_min(1e-6)
    distance = (center[:, 1:] - center[:, :-1]).clamp_min(0)
    confidence = mass.clamp_max(1)
    gaps = (
        torch.log1p(distance)
        / math.log1p(MAX_STEPS)
        * confidence[:, 1:]
        * confidence[:, :-1]
    )
    gaps = torch.cat((torch.zeros_like(center[:, :1]), gaps), dim=1)
    return torch.cat((pooled, gaps[:, :, None]), dim=2)


def network(torch):
    nn = torch.nn
    cpu = dict(device="cpu", dtype=torch.float32)

    class Channels(nn.LayerNorm):
        def forward(self, x):
            return super().forward(x.transpose(1, 2)).transpose(1, 2)

    def branch(positions):
        return nn.Sequential(
            nn.Linear(len(positions) * (WIDTH + 1), WIDTH, **cpu),
            nn.GELU(),
        )

    class Posterior(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Linear(BANDS + 1, WIDTH, **cpu), nn.GELU())
            self.blocks = nn.ModuleList(
                nn.Sequential(
                    nn.Conv1d(WIDTH, WIDTH, 5, padding=2 * d, dilation=d, **cpu),
                    Channels(WIDTH, **cpu),
                    nn.GELU(),
                    nn.Conv1d(WIDTH, WIDTH, 1, **cpu),
                )
                for d in DILATIONS
            )
            self.initial = branch(INITIAL)
            self.sense = branch(SENSE)
            self.ending = branch(ENDING)
            self.head = nn.Sequential(
                nn.Linear(5 * WIDTH, 64, **cpu),
                nn.GELU(),
                nn.Linear(64, len(LABELS), **cpu),
            )

        def forward(self, batch, lengths):
            p, missing = _present(torch, batch, lengths)
            q, left, right = _clocks(torch, p)
            features = torch.cat(((p + 1e-6).sqrt() - 0.001, q[:, :, None]), dim=2)
            local = self.stem(features).masked_fill(missing[:, :, None], 0)
            x = local.transpose(1, 2)
            for block in self.blocks:
                x = nn.functional.gelu(x + block(x)).masked_fill(missing[:, None, :], 0)
            context = x.transpose(1, 2)
            prefix = self.initial(_slots(torch, local, q, left, INITIAL).flatten(1))
            sense = self.sense(_slots(torch, context, q, left, SENSE).flatten(1))
            ending = self.ending(_slots(torch, context, q, right, ENDING).flatten(1))
            mean = x.sum(2) / lengths[:, None].to(x.dtype)
            peak = x.masked_fill(missing[:, None, :], -math.inf).amax(2)
            return self.head(torch.cat((prefix, sense, ending, mean, peak), dim=1))

    return Posterior()


def _layout():
    layers = [("stem.0", (WIDTH, BANDS + 1))]
    for i in range(len(DILATIONS)):
        layers.extend(
            (
                (f"blocks.{i}.0", (WIDTH, WIDTH, 5)),
                (f"blocks.{i}.1", (WIDTH,)),
                (f"blocks.{i}.3", (WIDTH, WIDTH, 1)),
            )
        )
    for name, positions in (("initial", INITIAL), ("sense", SENSE), ("ending", ENDING)):
        layers.append((name + ".0", (WIDTH, len(positions) * (WIDTH + 1))))
    layers.extend((("head.0", (64, 5 * WIDTH)), ("head.2", (len(LABELS), 64))))
    return {
        f"{name}.{kind}": shape if kind == "weight" else shape[:1]
        for name, shape in layers
        for kind in ("weight", "bias")
    }


_SHAPES = _layout()
SIZE = 4 * sum(map(math.prod, _SHAPES.values()))


def _check(params):
    require(type(params) is tuple and not params, "wn6m_params")


def dump(params, net) -> bytes:
    _check(params)
    state = net.state_dict()
    require(tuple(state) == tuple(_SHAPES), "wn6m_layout")
    chunks = []
    for name, shape in _SHAPES.items():
        x = state[name].detach().cpu().numpy()
        require(
            x.shape == shape and x.dtype == np.float32 and np.isfinite(x).all(),
            "wn6m_weights",
        )
        chunks.append(x.astype("<f4", copy=False).tobytes())
    return b"".join(chunks)


def restore(torch, raw):
    """State order and tensor shapes are local. No pickle or input metadata."""
    require(type(raw) is bytes and len(raw) == SIZE, "wn6m_size")
    values = np.frombuffer(raw, dtype="<f4")
    require(np.isfinite(values).all(), "wn6m_weights")
    net = network(torch)
    state = {}
    pos = 0
    for name, shape in _SHAPES.items():
        stop = pos + math.prod(shape)
        state[name] = torch.from_numpy(
            values[pos:stop].reshape(shape).astype(np.float32)
        )
        pos = stop
    net.load_state_dict(state, strict=True)
    net.eval()
    require(dump((), net) == raw, "wn6m_reload")
    return net, ()


def loss(torch, logits, y):
    value = torch.nn.functional.cross_entropy(logits, y, reduction="mean")
    require(math.isfinite(value.item()) and value.item() >= 0, "wn6m_loss")
    return value


def _epoch(torch, net, rows, order, opt=None):
    total = 0.0
    for p, lengths, y in _batches(rows, order):
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        logits = net(torch.from_numpy(p), torch.from_numpy(lengths))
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
    """Caller supplies the deterministic two-thread WN2 CPU runtime."""
    train, held = _rows(train, 8856), _rows(held, 540)
    require(progress is None or callable(progress), "wn6m_progress")
    require(
        torch.get_num_threads() == 2 and torch.are_deterministic_algorithms_enabled(),
        "wn6m_cpu",
    )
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
        train_ce = _epoch(torch, net, train, rng.permutation(len(train)), opt)
        net.eval()
        with torch.inference_mode():
            held_ce = _epoch(torch, net, held, range(len(held)))
        history.append([train_ce, held_ce])
        if progress is not None:
            progress(epoch, train_ce, held_ce)
    return dump((), net), history


def classify(torch, net, params, x) -> tuple[float, float, float]:
    _window(x)
    _check(params)
    with torch.inference_mode():
        feed = torch.from_numpy(x.copy()).unsqueeze(0)
        lengths = torch.from_numpy(np.array([len(x)], dtype=np.int64))
        logits = net(feed, lengths)
        require(
            torch.is_tensor(logits)
            and logits.device.type == "cpu"
            and logits.dtype == torch.float32
            and logits.shape == (1, len(LABELS))
            and torch.isfinite(logits).all().item(),
            "wn6m_logits",
        )
        p = tuple(torch.softmax(logits[0], dim=0).tolist())
    require(
        all(type(v) is float and 0 <= v <= 1 for v in p)
        and math.isclose(sum(p), 1, abs_tol=1e-6),
        "wn6m_probability",
    )
    return p
