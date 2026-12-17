"""WN3. Causal sequence of states. No partial search, no CTC and no device access."""

from __future__ import annotations

import math

import numpy as np

from experiment import require
import wake_sequence_model as base


def loss(torch, net, batch):
    """Mean by valid step of each example, then by example, including short tails."""
    require(
        bool(batch)
        and all(
            len(e.x) == len(e.targets) > 0
            and all(type(k) is int and 0 <= k < base.N for k in e.targets)
            for e in batch
        ),
        "wn3_batch",
    )
    pad = torch.nn.utils.rnn.pad_sequence
    x = pad([torch.from_numpy(e.x) for e in batch], batch_first=True)
    y = pad(
        [torch.tensor(e.targets, dtype=torch.long) for e in batch],
        batch_first=True,
        padding_value=-100,
    )
    logits, _ = base.forward(net, x)
    losses = torch.nn.functional.cross_entropy(
        logits.transpose(1, 2), y, ignore_index=-100, reduction="none"
    )
    value = (losses.sum(dim=1) / y.ne(-100).sum(dim=1)).mean()
    require(math.isfinite(value.item()), "wn3_loss")
    return value


def learn(torch, train, held, *, progress=None):
    # WN2 is immutable and authenticated as an input to the alignment.
    # Share its feature extraction, GRU, block order and weight serialization.
    params = base.estimate(train)

    def transform(entries):
        return [
            base.Entry(e.role, e.targets, base.standard(e.x, params)) for e in entries
        ]

    train, held = transform(train), transform(held)
    torch.manual_seed(base.SEED)
    rng = np.random.Generator(np.random.PCG64(base.SEED))
    net = base.network(torch)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.003,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        foreach=False,
    )
    history = []
    for epoch in range(1, base.EPOCHS + 1):
        net.train()
        total = 0.0
        for batch in base.blocks(train, rng.permutation(len(train))):
            opt.zero_grad(set_to_none=True)
            value = loss(torch, net, batch)
            value.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 5.0, error_if_nonfinite=True, foreach=False
            )
            opt.step()
            total += value.item() * len(batch)
        net.eval()
        with torch.inference_mode():
            check = sum(
                loss(torch, net, b).item() * len(b)
                for b in base.blocks(held, range(len(held)))
            )
        history.append([total / len(train), check / len(held)])
        if progress is not None:
            progress(epoch, *history[-1])
    return base.dump(params, net), history


def classify(torch, net, params, x, *, stride=None):
    """Inspect only the last step of a nonempty prefix."""
    require(
        type(x) is np.ndarray
        and x.dtype == np.float32
        and x.ndim == 2
        and len(x) > 0
        and x.shape[1] == base.BANDS
        and np.isfinite(x).all()
        and (stride is None or (type(stride) is int and stride > 0)),
        "wn3_steps",
    )
    feed = torch.from_numpy(base.standard(x, params)).unsqueeze(0)
    with torch.inference_mode():
        state = None
        for block in feed.split(stride or feed.size(1), dim=1):
            logits, state = base.forward(net, block, state)
        values = torch.softmax(logits[0, -1], dim=0)
        require(
            values.size(0) == base.N and torch.isfinite(values).all().item(),
            "wn3_logits",
        )
        return float(values[4]), float(values[5])


def internal(torch, net, params, held):
    counts = {}
    for e in held:
        key = base.winner(classify(torch, net, params, e.x))
        counts.setdefault(e.role, dict(on=0, off=0, reject=0))[key] += 1
    return counts
