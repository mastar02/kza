"""WN2. A forward GRU, causal Mel features and fixed-layout f32 weights."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from experiment import require
import mel_causal as mel
import wake_sequence_decode as dec

SEED = 2026121702
LAYERS, WIDTH, N = 2, 64, 10
HOLD = (0, 7, 14, 21, 28, 35)
BATCH, EPOCHS = 72, 24
BANDS = mel.BANDS
assert BANDS == 24 and mel.WIDTH == 4 * BANDS and len(dec.TOKENS) == N


@dataclass(frozen=True)
class Entry:
    role: str
    targets: tuple[int, ...]
    x: np.ndarray


def features(pcm):
    return mel.features(pcm).reshape(-1, BANDS)


def prepare(example, raw):
    require(type(raw) is bytes and len(raw) > 0 and len(raw) % 2 == 0, "wn2_pcm")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / np.float32(32768)
    extra = -pcm.size % mel.FRAME
    x = features(np.pad(pcm, (0, extra)))
    return Entry(example.line.role, dec.labels(example), x)


def partition(bank):
    train, held = [], []
    for example, raw in bank:
        target = held if example.line.group in HOLD else train
        target.append(prepare(example, raw))
    return train, held


def estimate(train):
    x = np.concatenate([e.x for e in train])
    require(np.isfinite(x).all(), "wn2_feature")
    center = x.mean(axis=0, dtype=np.float64)
    size = x.std(axis=0, dtype=np.float64)
    return center.astype(np.float32), np.maximum(size, 1e-6).astype(np.float32)


def standard(x, params):
    center, scale = params
    return np.clip((x - center) / scale, -6, 6)


def network(torch):
    rnn = torch.nn.GRU(
        BANDS,
        WIDTH,
        num_layers=LAYERS,
        batch_first=True,
        dropout=0.0,
        bidirectional=False,
    )
    head = torch.nn.Linear(WIDTH, N)
    with torch.no_grad():
        head.bias[0] = -2
    return torch.nn.ModuleList([rnn, head])


def forward(bundle, x, state=None):
    rnn, head = bundle
    latent, hidden = rnn(x, state)
    return head(latent), hidden


def _check(params):
    center, scale = params
    require(
        all(
            type(p) is np.ndarray
            and p.dtype == np.float32
            and p.shape == (BANDS,)
            and np.isfinite(p).all()
            for p in params
        )
        and (scale >= np.float32(1e-6)).all(),
        "wn2_scales",
    )


def dump(params, net):
    _check(params)
    chunks = []
    for x in (*params, *(x.detach().cpu().numpy() for x in net.state_dict().values())):
        require(x.dtype == np.float32 and np.isfinite(x).all(), "wn2_weights")
        chunks.append(x.astype("<f4", copy=False).tobytes())
    return b"".join(chunks)


def restore(torch, raw):
    # No pickle. Shapes and order come only from our own architecture.
    net = network(torch)
    state = net.state_dict()
    n = sum(w.numel() for w in state.values()) + 2 * BANDS
    require(type(raw) is bytes and len(raw) == 4 * n, "wn2_size")
    arr = np.frombuffer(raw, dtype="<f4")
    require(np.isfinite(arr).all(), "wn2_weights")
    params = tuple(arr[: 2 * BANDS].reshape(2, BANDS).astype(np.float32))
    _check(params)
    start = 2 * BANDS
    for name, w in state.items():
        stop = start + math.prod(w.shape)
        values = arr[start:stop].reshape(w.shape).astype(np.float32)
        state[name] = torch.from_numpy(values)
        start = stop
    net.load_state_dict(state, strict=True)
    net.eval()
    require(dump(params, net) == raw, "wn2_reload")
    return params, net


def loss(torch, net, batch):
    # Only a right-side pad is introduced here. The recurrent states have
    # no path back from these frames to a step in the loss.
    x = torch.nn.utils.rnn.pad_sequence(
        [torch.from_numpy(e.x) for e in batch], batch_first=True
    )
    lengths = torch.tensor([len(e.x) for e in batch], dtype=torch.long)
    targets = torch.tensor([n for e in batch for n in e.targets], dtype=torch.long)
    target_lengths = torch.tensor([len(e.targets) for e in batch], dtype=torch.long)
    logits, _ = forward(net, x)
    logprob = torch.log_softmax(logits, dim=2).transpose(0, 1)
    value = torch.nn.functional.ctc_loss(
        logprob,
        targets,
        lengths,
        target_lengths,
        blank=0,
        reduction="mean",
        zero_infinity=False,
    )
    require(math.isfinite(value.item()), "wn2_loss")
    return value


def blocks(data, indices):
    for i in range(0, len(indices), BATCH):
        yield [data[k] for k in indices[i : i + BATCH]]


def learn(torch, train, held, *, progress=None):
    params = estimate(train)

    def apply(e):
        return Entry(e.role, e.targets, standard(e.x, params))

    train = [apply(e) for e in train]
    held = [apply(e) for e in held]
    torch.manual_seed(SEED)
    rng = np.random.Generator(np.random.PCG64(SEED))
    net = network(torch)
    opt = torch.optim.AdamW(
        net.parameters(),
        lr=0.003,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
        foreach=False,
    )
    history = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        total = 0.0
        for batch in blocks(train, rng.permutation(len(train))):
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
                for b in blocks(held, range(len(held)))
            )
        history.append([total / len(train), check / len(held)])
        if progress is not None:
            progress(epoch, *history[-1])
    return dump(params, net), history


def winner(masses):
    return "on" if masses[0] >= 0.95 else "off" if masses[1] >= 0.95 else "reject"


def classify(torch, net, params, x, *, stride=None):
    """Input x consists only of the available 20 ms steps of the prefix."""
    require(
        len(x) > 0 and (stride is None or type(stride) is int and stride > 0),
        "wn2_steps",
    )
    x = torch.from_numpy(standard(x, params)).unsqueeze(0)
    with torch.inference_mode():
        pieces = []
        state = None
        for block in x.split(stride or x.size(1), dim=1):
            logits, state = forward(net, block, state)
            pieces.append(logits)
        probabilities = torch.softmax(torch.cat(pieces, dim=1)[0], dim=1)
        values = dec.decode(probabilities.numpy())[-1]
    return tuple(float(v) for v in values)


def internal(torch, net, params, held):
    counts = {}
    for e in held:
        result = winner(classify(torch, net, params, e.x))
        by_role = counts.setdefault(e.role, dict(on=0, off=0, reject=0))
        by_role[result] += 1
    return counts
