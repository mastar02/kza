"""WLA2. WLA1 decoder optimization over the two fixed synthetic training banks."""

import math
import re
import time

import numpy as np

from experiment import require
from hybrid_run import encode, sha
import whisper_lowrank as model
from whisper_training import COUNT


SIZE = 4320
REJECTS = (720, 1440)
# Exact texts and rejection mask, each bank ordered by its own Example.key.
TRAINING = "4ea685f6fdbd935d7f7e03730cd15d1bead047283d723aaaa5b2a63d4f39b606"


def _hidden(torch, fetch, indices):
    # Copy each borrowed representation before requesting the next one.
    hidden = np.empty((len(indices), *model.cache.SHAPE), dtype="<f2")
    for j, i in enumerate(indices):
        require(type(i) is int and 0 <= i < SIZE, "wla2_index")
        row = fetch(i)
        require(
            type(row) is np.ndarray
            and row.shape == model.cache.SHAPE
            and row.dtype == np.dtype("<f2")
            and np.isfinite(row).all(),
            "wla2_hidden",
        )
        hidden[j] = row
    return torch.from_numpy(hidden).to(torch.bfloat16)


def fit(torch, root, fetch, texts, reject, *, progress=None):
    """Run one fresh fit. The caller owns runtime setup and sealed feature lookup."""
    require(
        callable(fetch)
        and (progress is None or callable(progress))
        and type(texts) is tuple
        and type(reject) is tuple
        and len(texts) == len(reject) == SIZE
        and all(type(t) is str for t in texts)
        and all(type(r) is bool for r in reject)
        and (sum(reject[: model.cache.LEARN]), sum(reject[model.cache.LEARN :]))
        == REJECTS
        and sha(encode((texts, reject))) == TRAINING,
        "wla2_training",
    )
    net = model.Decoder(torch, root)
    try:
        return _learn(torch, net, fetch, texts, reject, progress)
    finally:
        net.adapter.remove()


def _learn(torch, net, fetch, texts, reject, progress):
    # Decoder.learn fixes both the VP1-D inventory and its cache interface.
    # Keep its update order and use its own target, loss and permutation helpers.
    goals = [model.script(net.tokenizer, t) for t in texts]
    params = net.adapter.params
    opt = torch.optim.AdamW(
        params, lr=model.LR, weight_decay=model.DECAY, foreach=False
    )
    origin = sha(net.adapter.export())
    epochs = []
    for epoch, order in enumerate(model.permutation(SIZE), 1):
        losses, norms = [], []
        start = time.perf_counter_ns()
        for step, indices in enumerate(order, 1):
            x, labels, w = model.teaching(
                torch, [goals[i] for i in indices], [reject[i] for i in indices]
            )
            hidden = _hidden(torch, fetch, indices)
            if epoch == step == 1:
                with torch.no_grad():
                    net.adapter.active = False
                    base = net.logits(hidden, x)
                    net.adapter.active = True
                    require(
                        torch.equal(base, net.logits(hidden, x)), "wla2_nonzero_initial"
                    )
                    del base
            opt.zero_grad(set_to_none=True)
            loss = model.objective(torch, net.logits(hidden, x), labels, w)
            require(math.isfinite(loss.item()), "wla2_nonfinite_loss")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                params, model.NORM, error_if_nonfinite=True
            )
            losses.append(loss.item())
            norms.append(norm.item())
            opt.step()
            if progress is not None and step % 30 == 0:
                progress(epoch, step, round(loss.item(), 5))
        elapsed = time.perf_counter_ns() - start
        epochs.append(
            dict(
                epoch=epoch,
                order=sha(encode(order)),
                losses=losses,
                norms=norms,
                end=sha(net.adapter.export()),
                elapsed_ns=elapsed,
            )
        )
    raw = net.adapter.export()
    history = dict(origin=origin, targets=sha(encode(goals)), epochs=epochs)
    _audit(history, _digest(raw))
    return raw, history


def _digest(raw):
    require(
        type(raw) is bytes
        and len(raw) == 4 * COUNT
        and np.isfinite(np.frombuffer(raw, dtype="<f4")).all(),
        "wla2_tensor",
    )
    return sha(raw)


def _pin(value):
    return type(value) is str and re.fullmatch(model.cache.DIGEST, value)


def _audit(history, digest):
    require(
        type(history) is dict
        and history.keys() == {"origin", "targets", "epochs"}
        and _pin(history["origin"])
        and _pin(history["targets"])
        and type(history["epochs"]) is list
        and len(history["epochs"]) == model.EPOCHS,
        "wla2_history",
    )
    steps = []
    for epoch, order in enumerate(model.permutation(SIZE), 1):
        item = history["epochs"][epoch - 1]
        require(
            type(item) is dict
            and item.keys()
            == {"epoch", "order", "losses", "norms", "end", "elapsed_ns"}
            and type(item["elapsed_ns"]) is int
            and item["elapsed_ns"] > 0
            and type(item["epoch"]) is int
            and item["epoch"] == epoch
            and type(item["order"]) is str
            and item["order"] == sha(encode(order))
            and _pin(item["end"]),
            "wla2_epoch",
        )
        for name in ("losses", "norms"):
            values = item[name]
            require(
                type(values) is list
                and len(values) == len(order)
                and all(
                    type(v) is float and math.isfinite(v) and v >= 0 for v in values
                )
                and any(v > 0 for v in values),
                "wla2_metric",
            )
        steps.append({k: v for k, v in item.items() if k != "elapsed_ns"})
    require(steps[-1]["end"] == digest != history["origin"], "wla2_result")
    return encode(dict(history, epochs=steps))


def check(passes, raw):
    """Require complete identical histories, apart from the measured epoch costs."""
    require(type(passes) is list and len(passes) == 2, "wla2_passes")
    digest = _digest(raw)
    require(_audit(passes[0], digest) == _audit(passes[1], digest), "wla2_repeat")
