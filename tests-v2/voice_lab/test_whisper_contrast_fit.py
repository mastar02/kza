"""WLA2 optimizer contract. Tiny synthetic projections, no model or cache I/O."""

from contextlib import nullcontext
from copy import deepcopy
from types import SimpleNamespace as NS

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import polarity_corpus_text as vp
import whisper_contrast_fit as wla
import whisper_contrast_text as supplement
import whisper_lowrank as model


def test_training_identity_and_continuous_epoch_order():
    examples = [
        e
        for bank in (vp, supplement)
        for e in sorted(bank.grid()[0], key=lambda e: e.key)
    ]
    texts = tuple(e.line.text for e in examples)
    reject = tuple(e.line.label == "reject" for e in examples)
    assert (sum(reject[:2160]), sum(reject[2160:])) == wla.REJECTS == (720, 1440)
    assert sha(encode((texts, reject))) == wla.TRAINING
    assert wla.COUNT == 327680 and len(examples) == wla.SIZE == 4320
    rng = np.random.Generator(np.random.PCG64(5217))
    orders = list(model.permutation(wla.SIZE))
    assert len(orders) == 3
    for order in orders:
        assert order == rng.permutation(4320).reshape(360, 12).tolist()


class Tokens:
    def __call__(self, body):
        token = int(body.removeprefix(" señal "))
        return {"input_ids": (*model.PREFIX, token, model.END)}

    def decode(self, ids, *, clean_up_tokenization_spaces):
        assert not clean_up_tokenization_spaces
        return f" señal {ids[0]}"


@pytest.fixture
def toy(monkeypatch):
    # Keep the entire WLA1 and WLA2 schedules. Only the tensors are small.
    texts = tuple(f"señal {i}" for i in range(4320))
    reject = tuple((i % 3 == 0) if i < 2160 else (i % 3 != 0) for i in range(4320))
    state = NS(calls=[], removed=0, backward=0, trained=0, nonzero=False)
    monkeypatch.setattr(wla, "TRAINING", sha(encode((texts, reject))))
    monkeypatch.setattr(wla, "COUNT", 1)
    monkeypatch.setattr(model.cache, "SHAPE", (1, 2))

    class Decoder(model.Decoder):
        def __init__(self, torch, root):
            assert root is None
            self.torch = torch
            self.tokenizer = Tokens()
            step = np.zeros(1, dtype="<f4")

            def remove():
                state.removed += 1
                self.adapter.active = False

            self.adapter = NS(
                active=False, params=[step], export=step.tobytes, remove=remove
            )
            state.net = self

        def logits(self, hidden, ids):
            idx = (100 * hidden[:, 0, 0] + hidden[:, 0, 1]).astype("int64")
            assert np.array_equal(idx, ids[:, -1])
            return idx + int(self.adapter.active and state.nonzero)

    class Optim:
        def __init__(self, params, **kw):
            assert kw == dict(lr=0.0003, weight_decay=0.01, foreach=False)
            self.params = params

        def zero_grad(self, *, set_to_none):
            assert set_to_none

        def step(self):
            assert state.trained < state.backward
            self.params[0] += 1
            state.trained += 1

    def objective(torch, indices, labels, w):
        assert state.net.adapter.active
        assert (labels[:, :3] == -100).all() and (labels[:, -1] == model.END).all()
        assert np.array_equal(indices, labels[:, 3])
        assert w.tolist() == [2.0 if reject[i] else 1.0 for i in indices]

        def backward():
            state.backward += 1

        return NS(item=lambda: float(indices[0] + 1) / 7, backward=backward)

    def clip(params, limit, *, error_if_nonfinite):
        assert params is state.net.adapter.params and limit == 1 and error_if_nonfinite
        return np.float32(1.5)

    def fetch(i):
        assert type(i) is int and 0 <= i < len(texts)
        state.calls.append(i)
        return np.array([divmod(i, 100)], dtype="<f2")

    torch = NS(
        long=np.int64,
        float32=np.float32,
        bfloat16=np.float32,
        full=np.full,
        full_like=np.full_like,
        tensor=np.asarray,
        equal=np.array_equal,
        from_numpy=lambda h: NS(to=h.astype),
        no_grad=nullcontext,
        optim=NS(AdamW=Optim),
        nn=NS(utils=NS(clip_grad_norm_=clip)),
    )
    monkeypatch.setattr(model, "Decoder", Decoder)
    monkeypatch.setattr(model, "objective", objective)
    return NS(torch=torch, fetch=fetch, texts=texts, reject=reject, state=state)


def test_matches_original_learn_with_its_original_inventory(toy, monkeypatch):
    texts, reject = toy.texts[:2160], toy.reject[:2160]
    monkeypatch.setattr(wla, "SIZE", 2160)
    monkeypatch.setattr(wla, "REJECTS", (720, 0))
    monkeypatch.setattr(wla, "TRAINING", sha(encode((texts, reject))))
    monkeypatch.setattr(model.cache, "fetch", lambda folder, pins, i: toy.fetch(i))
    original = model.Decoder(toy.torch, None)
    left, right = [], []
    ref, first = original.learn(
        None, None, texts, reject, progress=lambda *args: left.append(args)
    )
    raw, second = wla.fit(
        toy.torch,
        None,
        toy.fetch,
        texts,
        reject,
        progress=lambda *args: right.append(args),
    )
    assert raw == ref and left == right
    wla.check([first, second], raw)
    assert toy.state.removed == 1


def test_complete_schedule_preserves_order_and_repeats(toy):
    callbacks = []
    raw, first = wla.fit(
        toy.torch,
        None,
        toy.fetch,
        toy.texts,
        toy.reject,
        progress=lambda *args: callbacks.append(args),
    )
    expected = [
        i for order in model.permutation(4320) for batch in order for i in batch
    ]
    assert toy.state.calls == expected
    assert [(e, s) for e, s, _ in callbacks] == [
        (e, s) for e in (1, 2, 3) for s in range(30, 361, 30)
    ]
    assert all(
        v == round(first["epochs"][e - 1]["losses"][s - 1], 5) for e, s, v in callbacks
    )
    again, second = wla.fit(toy.torch, None, toy.fetch, toy.texts, toy.reject)
    assert toy.state.calls == 2 * expected and raw == again
    assert toy.state.trained == toy.state.backward == 2160 and toy.state.removed == 2
    assert not toy.state.net.adapter.active
    second["epochs"][1]["elapsed_ns"] += 5
    assert wla.check([first, second], raw) is None


@pytest.mark.parametrize(
    "fault", ["cache", "short", "type", "switch", "swap", "masks", "progress"]
)
def test_rejects_wrong_partition_before_loading(toy, fault):
    texts, reject, fetch, progress = toy.texts, toy.reject, toy.fetch, None
    if fault == "cache":
        fetch = "folder"
    elif fault == "short":
        texts = texts[:-1]
    elif fault == "type":
        reject = (1, *reject[1:])
    elif fault == "switch":
        reject = reject[2160:] + reject[:2160]
    elif fault == "swap":
        texts = (texts[1], texts[0], *texts[2:])
    elif fault == "masks":
        reject = (reject[1], reject[0], *reject[2:])
    else:
        progress = object()
    with pytest.raises(Invalid, match="wla2_training"):
        wla.fit(toy.torch, None, fetch, texts, reject, progress=progress)
    assert not hasattr(toy.state, "net") and not toy.state.calls


@pytest.mark.parametrize(
    "fault", ["shape", "precision", "endian", "nan", "fetch", "initial", "progress"]
)
def test_removes_hooks_on_all_exit_paths(toy, fault):
    def read(i):
        x = toy.fetch(i)
        if fault == "shape":
            return x.ravel()
        if fault == "precision":
            return x.astype("<f4")
        if fault == "endian":
            return x.astype(">f2")
        if fault == "nan":
            x[0, 0] = np.nan
        if fault == "fetch":
            raise RuntimeError("synthetic")
        return x

    def progress(*args):
        if fault == "progress":
            raise KeyboardInterrupt

    toy.state.nonzero = fault == "initial"
    error = {"fetch": RuntimeError, "progress": KeyboardInterrupt}.get(fault, Invalid)
    with pytest.raises(error):
        wla.fit(toy.torch, None, read, toy.texts, toy.reject, progress=progress)
    assert toy.state.removed == 1 and not toy.state.net.adapter.active


def test_fetch_converts_full_fp16_and_owns_each_row(toy):
    buffer = np.zeros((1, 2), dtype="<f2")

    def read(i):
        buffer.fill(i)
        return buffer

    assert wla._hidden(toy.torch, read, [2, 5]).tolist() == [[[2, 2]], [[5, 5]]]
    for invalid in (-1, True, 4320):
        with pytest.raises(Invalid, match="wla2_index"):
            wla._hidden(toy.torch, read, [invalid])


@pytest.fixture
def passes(monkeypatch):
    monkeypatch.setattr(wla, "COUNT", 1)
    raw = np.array([1], dtype="<f4").tobytes()
    epochs = [
        dict(
            epoch=i,
            order=sha(encode(order)),
            elapsed_ns=i * 247,
            end=sha(raw),
            losses=[0.25] * 360,
            norms=[1.5] * 360,
        )
        for i, order in enumerate(model.permutation(4320), 1)
    ]
    first = dict(origin="a" * 64, targets="b" * 64, epochs=epochs)
    return [first, deepcopy(first)], raw


@pytest.mark.parametrize(
    "fault,cause",
    [
        ("only", "passes"),
        ("size", "tensor"),
        ("mutable", "tensor"),
        ("inf", "tensor"),
        ("schedule", "epoch"),
        ("epoch", "epoch"),
        ("elapsed", "epoch"),
        ("missing", "history"),
        ("sparse", "metric"),
        ("zero", "metric"),
        ("nan", "metric"),
        ("type", "metric"),
        ("drift", "repeat"),
        ("origin", "repeat"),
        ("target", "repeat"),
        ("intermediate", "repeat"),
        ("end", "result"),
        ("unchanged", "result"),
        ("extra", "epoch"),
    ],
)
def test_history_is_exact_except_for_positive_epoch_times(passes, fault, cause):
    history, raw = passes
    wla.check(history, raw)
    second = history[1]
    item = second["epochs"][1]
    if fault == "only":
        history.pop()
    elif fault == "size":
        raw = raw[:-1]
    elif fault == "mutable":
        raw = bytearray(raw)
    elif fault == "inf":
        raw = np.array([np.inf], dtype="<f4").tobytes()
    elif fault == "schedule":
        for p in history:
            p["epochs"][1]["order"] = p["epochs"][0]["order"]
    elif fault == "epoch":
        item["epoch"] = 2.0
    elif fault == "elapsed":
        item["elapsed_ns"] = True
    elif fault == "missing":
        second["epochs"].pop()
    elif fault == "sparse":
        item["losses"].pop()
    elif fault == "zero":
        item["norms"] = [0.0] * 360
    elif fault == "nan":
        item["norms"][1] = float("nan")
    elif fault == "type":
        item["losses"][1] = 0
    elif fault == "drift":
        item["losses"][1] = 0.4
    elif fault == "origin":
        second["origin"] = "f" * 64
    elif fault == "target":
        second["targets"] = "f" * 64
    elif fault == "intermediate":
        item["end"] = "f" * 64
    elif fault == "end":
        second["epochs"][-1]["end"] = "e" * 64
    elif fault == "unchanged":
        second["origin"] = sha(raw)
    elif fault == "extra":
        item["elapsed_s"] = 1
    with pytest.raises(Invalid, match="wla2_" + cause):
        wla.check(history, raw)


def test_full_shape_immutable_fp16_last_value_checked():
    block = np.zeros((1500, 1280), dtype="<f2")
    block[-1, -1] = 0.25
    fixed = np.frombuffer(block.tobytes(), dtype="<f2").reshape(block.shape)
    torch = NS(from_numpy=lambda h: NS(to=h.astype), bfloat16=np.float32)
    hidden = wla._hidden(torch, lambda _: fixed, [4319])
    assert hidden.shape == (1, 1500, 1280) and hidden[0, -1, -1] == 0.25
    block[-1, -1] = np.inf
    with pytest.raises(Invalid, match="wla2_hidden"):
        wla._hidden(torch, lambda _: block, [4319])


@pytest.mark.parametrize("failure", ["tokenization", "optimizer", "objective", "clip"])
def test_early_decoder_and_optimizer_errors_are_terminal(toy, monkeypatch, failure):
    def stop(*args, **kw):
        raise Invalid("stop")

    error = "stop"
    if failure == "tokenization":
        monkeypatch.setattr(model, "script", stop)
    elif failure == "optimizer":
        monkeypatch.setattr(toy.torch.optim, "AdamW", stop)
    elif failure == "objective":
        error = "wla2_nonfinite_loss"
        monkeypatch.setattr(model, "objective", lambda *args: np.float32(np.nan))
    else:
        monkeypatch.setattr(toy.torch.nn.utils, "clip_grad_norm_", stop)
    with pytest.raises(Invalid, match=error):
        wla.fit(toy.torch, None, toy.fetch, toy.texts, toy.reject)
    assert toy.state.trained == 0 and toy.state.removed == 1
    assert not toy.state.net.adapter.active
