"""KS840. Fixed time-resolved probe on frozen mHuBERT steps.

Training uses only the supplied synthetic partition. Scoring sees one
window and has no access to the VAD offset, labels, metadata or other rows.
The checkpoint is a digest of CPU weights and training normalization.
The complete fit receipt binds these weights to both calibrated cutoffs.
"""

from dataclasses import dataclass

import numpy as np

from experiment import require
from hybrid_run import encode, sha
import ssl_encoder
import ssl_probe
import ssl_temporal_cuts as cuts
import ssl_temporal_inputs as inputs
import ssl_temporal_targets as targets

_SEED = 20261223
_WEIGHTS = (1, 3, 3, 3, 3, 3, 3, 2, 2)


def _head(torch):
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self, dilation):
            super().__init__()
            self.norm = nn.LayerNorm(64)
            self.filter = nn.Conv1d(
                64, 64, kernel_size=5, padding=2 * dilation, dilation=dilation
            )

        def forward(self, x):
            y = self.filter(self.norm(x).transpose(1, 2))
            return x + nn.functional.gelu(y.transpose(1, 2))

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.temporal = nn.Sequential(
                nn.Linear(768, 64), nn.GELU(), Block(1), Block(3), nn.LayerNorm(64)
            )
            self.parts = nn.Linear(64, 9)
            self.classes = nn.Linear(128, 9)

        def forward(self, x):
            y = self.temporal(x)
            span = y[:, 6:50]
            pooled = torch.cat((span.mean(dim=1), span.amax(dim=1)), dim=1)
            return self.classes(pooled), self.parts(y)

    return Head()


def _loss(torch, prediction, classes, parts):
    cross_entropy = torch.nn.functional.cross_entropy
    main, aux = prediction
    penalty = main.new_tensor(_WEIGHTS)[classes]
    loss = penalty * cross_entropy(main, classes, reduction="none")
    terms = cross_entropy(aux.transpose(1, 2), parts, reduction="none")
    weight = 1 + 3 * (parts != 0)
    phase = (terms * weight).sum(dim=1) / weight.sum(dim=1)
    return (loss + 0.5 * phase).mean()


def _pin(x, dtype):
    return sha(x.astype(dtype, copy=False).tobytes())


@dataclass(frozen=True, slots=True, repr=False)
class _Probe:
    torch: object
    head: object
    mean: np.ndarray
    scale: np.ndarray

    def digest(self):
        state = []
        for name, value in self.head.state_dict().items():
            arr = value.detach().numpy()
            require(arr.dtype == np.float32 and np.isfinite(arr).all(), "ks840_weights")
            state.append((name, arr.shape, _pin(arr, "<f4")))
        return sha(encode([_pin(self.mean, "<f8"), _pin(self.scale, "<f8"), state]))

    def score(self, features):
        require(
            type(features) is np.ndarray
            and features.shape == (63, 768)
            and not self.head.training,
            "ks840_row",
        )
        with self.torch.inference_mode():
            x = inputs.transform(features, self.mean, self.scale)
            logits, _ = self.head(self.torch.from_numpy(x).unsqueeze(0))
            return cuts.margin(logits[0].numpy())


def _batches(n):
    rng = np.random.Generator(np.random.PCG64(_SEED))
    for _ in range(12):
        order = rng.permutation(n)
        for start in range(0, n, 48):
            yield order[start : start + 48]


def _train(torch, x, classes, parts, ids):
    mean, scale = inputs.statistics(x, ids)
    # Avoid keeping a second, unnormalized copy of the entire fold.
    subset = torch.empty((len(ids), 63, 768), dtype=torch.float32)
    for i in range(0, len(ids), 48):
        rows = ids[i : i + 48]
        z = inputs.transform(x[rows], mean, scale)
        subset[i : i + len(rows)] = torch.from_numpy(z)
    cls = torch.from_numpy(classes[ids])
    phases = torch.from_numpy(parts[ids])
    torch.manual_seed(_SEED)
    head = _head(torch)
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    head.train()
    for batch in _batches(len(ids)):
        idx = torch.from_numpy(batch)
        opt.zero_grad(set_to_none=True)
        pred = head(subset.index_select(0, idx))
        loss = _loss(torch, pred, cls[idx], phases[idx])
        require(torch.isfinite(loss).item(), "ks840_loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            head.parameters(), max_norm=5.0, error_if_nonfinite=True
        )
        opt.step()
    head.eval().requires_grad_(False)
    return _Probe(torch, head, mean, scale)


def fit(training, x, firsts, progress=None):
    """Reinitialize for each held voice and family, and for the final probe."""
    _, splits, _, _ = ssl_probe._partition(training)
    classes, parts = targets.make(training, firsts)
    torch, _ = ssl_encoder._runtime()
    require(
        torch.get_default_dtype() == torch.float32
        and torch.get_default_device().type == "cpu"
        and torch.is_grad_enabled()
        and not torch.is_inference_mode_enabled(),
        "ks840_runtime",
    )
    oof = np.full(2916, np.nan)
    receipts = []
    for train, test in splits:
        probe = _train(torch, x, classes, parts, train)
        receipts.append(probe.digest())
        require(np.isnan(oof[test]).all(), "ks840_overlap")
        for i in test:
            oof[i] = probe.score(x[i])
        if progress:
            progress("fold", len(receipts))
    oof.setflags(write=False)
    final = _train(torch, x, classes, parts, np.arange(2916, dtype=np.intp))
    fitted = cuts.summarize(training, oof, receipts, final.digest())
    labels = dict(classes=_pin(classes, "<i8"), parts=_pin(parts, "<i8"))
    return final, fitted, labels
