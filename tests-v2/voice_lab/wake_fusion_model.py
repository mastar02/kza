"""WN14-M. One paired synthetic window, shared trunk, two independent readouts.

No wave, transcript, reference time, room or grant reaches this model.
A readout is a measurement only. No prediction authorizes an action.
"""

import math
from typing import NamedTuple

import numpy as np

from experiment import require
import wake_encoder_model as turbo
import wake_events_labels as labels
import wake_events_model as paths
import wake_posterior_model as char

SEED, BATCH, EPOCHS = 2026121714, 32, 18
RULES = ("direction", "events", "both")
LABELS = turbo.LABELS
_EXTRA = {
    "characters.0.weight": (48, 42),
    "characters.0.bias": (48,),
    "characters.1.weight": (48,),
    "characters.1.bias": (48,),
    "events.weight": (13, 48),
    "events.bias": (13,),
}
SIZE = turbo.SIZE + 4 * sum(map(math.prod, _EXTRA.values()))


class _Row(NamedTuple):
    x: np.ndarray
    posterior: np.ndarray
    target: tuple[int, ...]
    direction: int


def _paired(pair):
    require(type(pair) is tuple and len(pair) == 2, "wn14m_pair")
    x, p = pair
    turbo._window(x)
    char._window(p)
    require(len(x) == len(p) + 1, "wn14m_clock")
    return x, p


def _rows(items, limit):
    require(type(items) is list and 0 < len(items) <= limit, "wn14m_rows")
    rows = []
    for row in items:
        require(type(row) is tuple and len(row) == 2, "wn14m_target")
        pair, target = row
        x, p = _paired(pair)
        require(
            type(target) is tuple and all(type(v) is int for v in target),
            "wn14m_symbols",
        )
        direction = (
            "on" if target == (1, 4, 8) else "off" if target == (1, 5, 8) else "reject"
        )
        labels._checked(target, direction)
        steps = len(target) + sum(a == b for a, b in zip(target, target[1:]))
        require(paths._steps(len(x)) >= steps, "wn14m_alignment")
        rows.append(_Row(x, p, target, LABELS.index(direction)))
    return rows


def _features(torch, p, lengths):
    # A stride covers 320 samples, the CTC receptive field spans 400.
    # Emission t needs a second stride, so it joins Turbo at t+1.
    p, missing = char._present(torch, p, lengths - 1)
    q, _, _ = char._clocks(torch, p)
    features = torch.cat(((p + 1e-6).sqrt() - 0.001, q[:, :, None]), dim=2)
    return features, missing


def network(torch, encoder=None):
    nn = torch.nn
    cpu = dict(device="cpu", dtype=torch.float32)

    class Fusion(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = turbo.network(torch) if encoder is None else encoder
            self.characters = nn.Sequential(
                nn.Linear(42, 48, **cpu), nn.LayerNorm(48, **cpu), nn.GELU()
            )
            self.dropout = nn.Dropout(0.15)
            self.events = nn.Linear(48, len(labels.TOKENS), **cpu)
            with torch.no_grad():
                self.events.bias[0] = -2.0

        def combined(self, batch, prob, lengths):
            batch, missing = turbo._present(torch, batch, lengths)
            features, unused = _features(torch, prob, lengths)
            require(
                features.shape[:2] == (len(batch), batch.shape[1] - 1), "wn14m_clock"
            )
            # Mask *after* the biased projection, before temporal mixing.
            extra = self.characters(features).masked_fill(unused[:, :, None], 0)
            extra = nn.functional.pad(extra, (0, 0, 1, 0))
            joined = self.encoder.stem(batch) + extra
            return joined.transpose(1, 2).masked_fill(missing[:, None, :], 0), missing

        def forward(self, batch, prob, lengths):
            x, missing = self.combined(batch, prob, lengths)
            enc = self.encoder
            for block in enc.blocks:
                x = nn.functional.gelu(x + block(x)).masked_fill(missing[:, None, :], 0)
            valid = x.transpose(1, 2)
            weights = turbo._attention(
                torch, enc.salience(valid).transpose(1, 2), lengths, missing
            )
            ordered = torch.bmm(weights.flatten(1, 2), valid).flatten(1)
            global_mean = x.sum(2) / lengths[:, None].to(x.dtype)
            peak = x.masked_fill(missing[:, None, :], -math.inf).amax(2)
            direction = enc.head(torch.cat((ordered, global_mean, peak), dim=1))
            events = self.events(self.dropout(paths._pool(torch, x, missing)))
            return direction, events

    return Fusion()


def dump(params, net):
    """Fixed F32LE layout. The WN8 prefix contains no fitted WN8 weights."""
    blocks = [turbo.dump(params, net.encoder)]
    extra = {k: v for k, v in net.state_dict().items() if not k.startswith("encoder.")}
    require(tuple(extra) == tuple(_EXTRA), "wn14m_layout")
    for key, shape in _EXTRA.items():
        arr = extra[key].detach().cpu().numpy()
        require(
            arr.shape == shape and arr.dtype == np.float32 and np.isfinite(arr).all(),
            "wn14m_weights",
        )
        blocks.append(arr.astype("<f4", copy=False).tobytes())
    return b"".join(blocks)


def restore(torch, raw):
    require(type(raw) is bytes and len(raw) == SIZE, "wn14m_size")
    encoder, params = turbo.restore(torch, raw[: turbo.SIZE])
    net = network(torch, encoder)
    weights = np.frombuffer(raw, dtype="<f4", offset=turbo.SIZE)
    require(np.isfinite(weights).all(), "wn14m_weights")
    state = net.state_dict()
    pos = 0
    for key, shape in _EXTRA.items():
        end = pos + math.prod(shape)
        state[key] = torch.from_numpy(
            weights[pos:end].reshape(shape).astype(np.float32)
        )
        pos = end
    net.load_state_dict(state, strict=True)
    net.eval()
    require(pos == len(weights) and dump(params, net) == raw, "wn14m_reload")
    return net, params


def _batch(torch, group, params):
    lengths = np.array([len(r.x) for r in group], dtype=np.int64)
    n = lengths.max()
    batch = np.zeros((len(group), n, turbo.BANDS), dtype=np.float32)
    post = np.zeros((len(group), n - 1, char.BANDS), dtype=np.float32)
    for i, r in enumerate(group):
        turbo._standardize(r.x, params, batch[i, : len(r.x)])
        post[i, : len(r.posterior)] = r.posterior
    return torch.from_numpy(batch), torch.from_numpy(post), torch.from_numpy(lengths)


def _loss(torch, group, lengths, direction, events):
    index = dict(dtype=torch.int64, device="cpu")
    expected = torch.tensor([r.direction for r in group], **index)
    target = torch.tensor([t for r in group for t in r.target], **index)
    count = torch.tensor([len(r.target) for r in group], **index)
    ctc = torch.nn.functional.ctc_loss(
        events.log_softmax(-1).transpose(0, 1),
        target,
        paths._steps(lengths),
        count,
        blank=0,
        reduction="mean",
        zero_infinity=False,
    )
    require(math.isfinite(ctc.item()) and ctc.item() >= 0, "wn14m_ctc")
    return turbo.loss(torch, direction, expected) + 0.5 * ctc


def _epoch(torch, net, params, rows, order, opt=None):
    total = 0.0
    for start in range(0, len(order), BATCH):
        group = [rows[i] for i in order[start : start + BATCH]]
        x, p, lengths = _batch(torch, group, params)
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        loss = _loss(torch, group, lengths, *net(x, p, lengths))
        require(math.isfinite(loss.item()), "wn14m_loss")
        if opt is not None:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 5.0, error_if_nonfinite=True, foreach=False
            )
            opt.step()
        total += loss.item() * len(group)
    return total / len(rows)


def learn(torch, train, held, *, progress=None):
    train, held = _rows(train, 7344), _rows(held, 540)
    require(progress is None or callable(progress), "wn14m_progress")
    require(
        torch.get_num_threads() == 2
        and torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled(),
        "wn14m_cpu",
    )
    params = turbo._estimate(train)
    turbo._check(params)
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


def _residual(on, off):
    require(0 <= on <= 1 and 0 <= off <= 1 and on + off <= 1 + 1e-12, "wn14m_mass")
    return on, off, max(0.0, 1.0 - (on + off))


def classify(torch, net, params, pair):
    x, p = _paired(pair)
    turbo._check(params)
    require(not getattr(net, "training", False), "wn14m_eval")
    with torch.inference_mode():
        feed = np.empty_like(x)
        turbo._standardize(x, params, feed)
        lengths = torch.tensor([len(x)], dtype=torch.int64, device="cpu")
        direction, events = net(
            torch.from_numpy(feed)[None], torch.from_numpy(p.copy())[None], lengths
        )
        for y, shape in ((direction, (1, 3)), (events, (1, paths._steps(len(x)), 13))):
            require(
                torch.is_tensor(y)
                and y.device.type == "cpu"
                and y.dtype == torch.float32
                and y.shape == shape
                and torch.isfinite(y).all().item(),
                "wn14m_logits",
            )
        vote = tuple(torch.softmax(direction[0], dim=-1, dtype=torch.float64).tolist())
        grid = torch.softmax(events[0], dim=-1, dtype=torch.float64).numpy()
        path = _residual(*(paths._mass(grid, v) for v in (4, 5)))
        both = _residual(min(vote[0], path[0]), min(vote[1], path[1]))
    return dict(direction=vote, events=path, both=both)
