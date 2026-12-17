"""Exercise the WIC1 launcher and its actual private archive with synthetic doubles."""

from contextlib import nullcontext
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import whisper_intent as w


@pytest.mark.parametrize(
    "issue", ["ok", "cuda", "offline", "version", "intra", "interop", "determinism"]
)
def test_runtime_requires_the_offline_cpu_process(monkeypatch, issue):
    for key, expected in {
        "CUDA_VISIBLE_DEVICES": "",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "2",
        "MKL_NUM_THREADS": "2",
    }.items():
        monkeypatch.setenv(key, expected)
    if issue == "offline":
        monkeypatch.delenv("HF_HUB_OFFLINE")
    calls = []
    cpu = SimpleNamespace(
        __version__="2.11.0+cpu" if issue != "version" else "2.10.0+cpu",
        version=SimpleNamespace(cuda="x" if issue == "cuda" else None),
        set_num_threads=calls.append,
        set_num_interop_threads=calls.append,
        use_deterministic_algorithms=calls.append,
        get_num_threads=lambda: 1 if issue == "intra" else 2,
        get_num_interop_threads=lambda: 2 if issue == "interop" else 1,
        are_deterministic_algorithms_enabled=lambda: issue != "determinism",
    )
    monkeypatch.setitem(sys.modules, "torch", cpu)
    if issue == "ok":
        assert w.runtime() is cpu
    else:
        code = {"offline": "environment", "cuda": "runtime", "version": "runtime"}.get(
            issue, "cpu"
        )
        with pytest.raises(Invalid, match=f"^wic1_{code}$"):
            w.runtime()
    assert encode(calls) == encode(
        [] if issue in ("offline", "cuda", "version") else [2, 1, True]
    )


def test_class_binding_uses_keys_and_exact_reject_flags(monkeypatch):
    labels = (2, 0, 1) * 720
    texts = tuple(f"line-{i}" for i in range(2160))
    reject = tuple(x == 2 for x in labels)
    rows = [
        SimpleNamespace(
            key=f"e{i:04}",
            line=SimpleNamespace(text=texts[i], label=("off", "on", "reject")[k]),
        )
        for i, k in enumerate(labels)
    ]
    monkeypatch.setattr(w.recipe, "grid", lambda: (rows[::-1], {}))
    samples = tuple(range(2160))
    assert w.classes((samples, texts, reject, {})) == labels
    for bad in (reject[::-1], tuple(map(int, reject)), reject[1:], list(reject)):
        with pytest.raises(Invalid, match="^wic1_classes$"):
            w.classes((samples, texts, bad, {}))
    with pytest.raises(Invalid, match="^wic1_recipe$"):
        w.classes((samples, (texts[1], texts[0], *texts[2:]), reject, {}))
    rows[1].line.label = "on"  # a balanced rejection mask alone is not sufficient
    with pytest.raises(Invalid, match="^wic1_classes$"):
        w.classes((samples, texts, reject, {}))
    rows[1].line.label = "unknown"
    with pytest.raises(Invalid, match="^wic1_recipe$"):
        w.classes((samples, texts, reject, {}))
    rows[1].line.label = "off"
    rows[2].key = rows[1].key
    with pytest.raises(Invalid, match="^wic1_recipe$"):
        w.classes((samples, texts, reject, {}))


def test_trims_whisper_duration_after_floor_then_ceil_and_uses_absolute_index(
    monkeypatch,
):
    calls = []
    hidden = np.arange(3000, dtype="<f2").reshape(1500, 2)

    def fetch(folder, pins, i):
        calls.append((folder, pins, i))
        return hidden

    monkeypatch.setattr(w.cache, "fetch", fetch)
    # 1119 has six whole mel hops, 1120 has seven. Inside zeros survive.
    hidden[1] = 0
    sizes = (800, 959, 960, 1119, 1120, 479840, 480000)
    seq = tuple(w.sequences("folder", "pins", map(range, sizes), 2160))
    assert calls == [("folder", "pins", 2160 + i) for i in range(len(sizes))]
    for x, n in zip(seq, [3, 3, 3, 3, 4, 1500, 1500], strict=True):
        assert x.flags.c_contiguous and not x.flags.writeable and x.flags.owndata
        assert x.dtype == np.dtype("<f4") and np.array_equal(x, hidden[:n])
    hidden[:] = -1
    assert seq[0][0, 0] == 0
    for bad in (0, 799, 480160):
        with pytest.raises(Invalid, match="^wic1_steps$"):
            list(w.sequences("folder", "pins", [range(bad)], 0))
    assert len(calls) == len(sizes)


class Tensor:
    def __init__(self, data):
        self.data = data

    def numel(self):
        return self.data.size

    def reshape_as(self, target):
        return Tensor(self.data.reshape(target.data.shape))

    def copy_(self, other):
        self.data[:] = other.data

    def numpy(self):
        return self.data


class Head:
    """No inference. Real net.export must see each parameter restored in order."""

    def __init__(self, sizes):
        self.training = True
        self.state = {}
        for name, shape in zip(
            ("project", "conv", "attention", "head"), sizes, strict=True
        ):
            weight = Tensor(np.zeros(shape, "<f4"))
            bias = Tensor(np.zeros(shape[0], "<f4"))
            self.state[name + ".weight"] = weight
            self.state[name + ".bias"] = bias
            setattr(self, name, SimpleNamespace(weight=weight, bias=bias))

    def state_dict(self):
        return self.state

    def eval(self):
        self.training = False
        return self


def test_whole_production_layout_restored_and_checked_byte_for_byte(monkeypatch):
    sizes = [(96, 1280), (96, 96, 3), (4, 96), (3, 480)]
    torch = SimpleNamespace(no_grad=nullcontext, from_numpy=Tensor)
    monkeypatch.setattr(w.net, "build", lambda _: Head(sizes))
    values = np.arange(152551, dtype="<f4")
    values[0] = -0.0
    body = values.tobytes()
    restored = w.restore(torch, body)
    assert not restored.training and w.net.export(restored) == body
    for bad in (
        body[4:],
        body + b"\0" * 4,
        bytearray(body),
        body[:-4] + np.float32(np.inf).tobytes(),
    ):
        with pytest.raises(Invalid, match="^wic1_state$"):
            w.restore(torch, bad)
    monkeypatch.setattr(Tensor, "copy_", lambda self, other: None)
    with pytest.raises(Invalid, match="^wic1_restore$"):
        w.restore(torch, body)


@pytest.fixture
def trial(tmp_path, monkeypatch):
    """Use real fetch, restore, source hashes, report construction and staging."""
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / "wla-enc1"
    folder.mkdir(mode=0o700)
    t = SimpleNamespace(
        root=root, out=root / "wic1-r1", folder=folder, events=[], models=[]
    )
    sizes = [(2, 3), (2, 2, 3), (4, 2), (3, 10)]
    for module, attrs in (
        (w.cache, dict(LEARN=3, TEST=4, SHAPE=(8, 3), SIZE=48)),
        (w.net, dict(D=3, WIDTH=2)),
    ):
        for key, value in attrs.items():
            monkeypatch.setattr(module, key, value)
    empty = w.net.export(Head(sizes))
    t.body = np.arange(len(empty) // 4, dtype="<f4").tobytes()
    monkeypatch.setattr(w, "MODEL_SIZE", len(t.body))

    pins = []
    for i in range(7):
        raw = np.full((8, 3), i, "<f2").tobytes()
        pins.append(sha(raw))
        w.stage.publish(folder / w.cache._key(i), raw)
    header = encode(dict(pins=pins))
    w.stage.publish(folder / w.cache.HEADER, header)
    monkeypatch.setattr(w, "ENCODER", sha(header))
    learn = (tuple(map(range, (960, 1280, 1600))), (), (), {})
    test = SimpleNamespace(
        pcm=tuple(map(range, (960, 1280, 1600, 1920))), rows=("fixed",)
    )

    def cache(base, path, pin, producer):
        assert (base, path, pin, producer) == (
            root,
            folder,
            sha(header),
            "2df188835c3eef0feef76fe73687351d8d1d3c78",
        )
        return (
            learn,
            test,
            w.stage.record(w.stage.locked(path / w.cache.HEADER, pin), "fixture"),
        )

    monkeypatch.setattr(w.cache, "from_cache", cache)

    def classes(train):
        assert train is learn
        return (1, 2, 0)

    monkeypatch.setattr(w, "classes", classes)
    monkeypatch.setattr(w.exp, "source", lambda: dict(git="f" * 40))
    torch = SimpleNamespace(
        __version__="2.11.0+cpu",
        random=SimpleNamespace(fork_rng=lambda devices: nullcontext()),
        no_grad=nullcontext,
        from_numpy=Tensor,
        manual_seed=lambda seed: t.events.append(("seed", seed)),
    )
    monkeypatch.setattr(w, "runtime", lambda: torch)
    monkeypatch.setattr(w.net, "build", lambda _: Head(sizes))
    orders = [[[(n + k) % 3 for k in range(3)]] for n in range(8)]
    monkeypatch.setattr(w.net, "_orders", lambda _: iter(orders))
    clock = iter([10, 30, 41, 71])
    monkeypatch.setattr(w, "time", SimpleNamespace(perf_counter_ns=lambda: next(clock)))
    original_fetch = w.cache.fetch

    def fetch(path, digests, i):
        t.events.append(("fetch", i))
        return original_fetch(path, digests, i)

    def train(runtime, xs, labels, *, progress):
        assert runtime is torch and labels == (1, 2, 0)
        assert [len(x) for x in xs] == [3, 4, 5]
        assert [x[0, 0] for x in xs] == [0, 1, 2]
        t.events.append(("fit", len(t.models)))
        model = w.restore(runtime, t.body)
        t.models.append(model)
        history = dict(
            origin=sha(empty),
            final=sha(t.body),
            epochs=[
                dict(order=sha(encode(order)), loss=1.5, max_grad=0.25)
                for order in orders
            ],
        )
        return model, history

    def infer(runtime, model, xs, reverse):
        assert runtime is torch and w.net.export(model) == t.body
        assert [len(x) for x in xs] == [3, 4, 5, 6]
        assert [x[0, 0] for x in xs] == [3, 4, 5, 6]
        slot = t.models.index(model) if model in t.models else "restored"
        t.events.append((slot, reverse))
        return np.arange(12, dtype="<f4").reshape(4, 3), [9, 4, 2, 6] if reverse else [
            2,
            3,
            4,
            5,
        ]

    def summarize(rows, values):
        assert rows is test.rows and values.shape == (4, 3)
        return dict(count=len(rows), logits=sha(values.tobytes()))

    monkeypatch.setattr(w.cache, "fetch", fetch)
    monkeypatch.setattr(w.net, "train", train)
    monkeypatch.setattr(w.net, "infer", infer)
    monkeypatch.setattr(w.score, "summarize", summarize)
    return t


@pytest.fixture
def stored(trial):
    t = trial
    t.pin = w.run(t.root, t.out)
    t.report = w.stage.record((t.out / w.HEADER).read_bytes(), "fixture")
    return t


def test_two_fits_before_evaluation_and_one_order_replayed_without_fitting(stored):
    t = stored
    train = [("fetch", i) for i in range(3)]
    test = [("fetch", i) for i in range(3, 7)]
    seed = ("seed", 20261217)
    assert t.events == [
        *train,
        ("fit", 0),
        ("fit", 1),
        seed,
        *test,
        (0, False),
        (1, True),
        seed,
    ]
    assert t.pin == sha(encode(t.report))
    assert t.report["fit_ns"] == [20, 30]
    assert t.report["context"]["labels"] == sha(encode((1, 2, 0)))
    assert t.report["cost"] == {
        "forward": dict(p50_ns=3, p95_ns=5, p99_ns=5, max_ns=5, total_ns=14),
        "reverse": dict(p50_ns=4, p95_ns=9, p99_ns=9, max_ns=9, total_ns=21),
    }
    assert {p.name for p in t.out.iterdir()} == {
        "forward.bin",
        "reverse.bin",
        "report.json",
        "head.bin",
    }
    assert (t.out / w.WEIGHTS).read_bytes() == t.body
    t.events.clear()
    assert w.run(t.root, t.out, t.pin) == t.pin
    assert t.events == [seed, *train, *test, ("restored", False)]
    with pytest.raises(Invalid, match="^wic1_destination$"):
        w.run(t.root, t.out)


@pytest.mark.parametrize(
    ("issue", "code"),
    [
        ("model", "model"),
        ("history", "repetitions"),
        ("mutation", "mutation"),
        ("reverse", "pair"),
        ("source", "source"),
    ],
)
def test_failed_repetitions_never_publish_partial_results(
    trial, issue, code, monkeypatch
):
    t = trial
    original_train = w.net.train
    original_infer = w.net.infer

    def train(*args, **kwargs):
        model, history = original_train(*args, **kwargs)
        if len(t.models) == 2:
            if issue == "model":
                model.head.bias.data[-1] += 1
            elif issue == "history":
                history["epochs"][-1]["loss"] += 1
        return model, history

    def infer(*args):
        values, times = original_infer(*args)
        if args[-1]:
            if issue == "reverse":
                values[0, 0] = -0.0  # Numerically equal but different bytes.
            elif issue == "mutation":
                args[1].head.bias.data[-1] += 1
        return values, times

    monkeypatch.setattr(w.net, "train", train)
    monkeypatch.setattr(w.net, "infer", infer)
    if issue == "source":
        monkeypatch.setattr(w.exp, "source", lambda: dict(git=str(len(t.models)) * 40))
    with pytest.raises(Invalid, match=f"^wic1_{code}$"):
        w.run(t.root, t.out)
    assert list(t.root.iterdir()) == [t.folder]


@pytest.mark.parametrize(
    "which",
    [
        "header",
        "head.bin",
        "forward.bin",
        "reverse.bin",
        "training",
        "evaluation",
        "encoder",
        "foreign",
    ],
)
def test_byte_drift_uses_the_actual_sealed_member_or_original_encoder(stored, which):
    t = stored
    pin = t.pin
    path = {
        "header": t.out / w.HEADER,
        "training": t.folder / w.cache._key(0),
        "evaluation": t.folder / w.cache._key(6),
        "encoder": t.folder / w.cache.HEADER,
    }.get(which, t.out / which)
    if which == "foreign":
        pin = sha(b"another valid looking sha")
    else:
        raw = path.read_bytes()
        path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    t.events.clear()
    with pytest.raises(Invalid, match="^ac7_seal$"):
        w.run(t.root, t.out, pin)
    assert ("restored", False) not in t.events


@pytest.mark.parametrize(
    ("issue", "code"),
    [
        ("missing", "wic1_archive"),
        ("extra", "wic1_archive"),
        ("mode", "ac7_private"),
        ("hardlink", "ac7_private"),
        ("link", "ac7_outside"),
        ("folder", "ac7_private"),
    ],
)
def test_archive_must_be_complete_private_and_unaliased(stored, issue, code):
    t = stored
    weight = t.out / w.WEIGHTS
    if issue == "missing":
        weight.unlink()
    elif issue == "extra":
        w.stage.publish(t.out / "stray", b"x")
    elif issue == "mode":
        weight.chmod(0o640)
    elif issue == "folder":
        t.out.chmod(0o750)
    elif issue == "hardlink":
        (t.root / "alias").hardlink_to(weight)
    elif issue == "link":
        weight.rename(t.root / "alias")
        weight.symlink_to(t.root / "alias")
    with pytest.raises(Invalid, match=f"^{code}$"):
        w.run(t.root, t.out, t.pin)


@pytest.mark.parametrize(
    ("issue", "code"),
    [
        ("labels", "rebuild"),
        ("order", "epoch"),
        ("metric", "epoch"),
        ("repetitions", "repetitions"),
        ("initial", "history"),
        ("final", "history"),
        ("duration", "duration"),
        ("bool", "duration"),
        ("overflow", "duration"),
        ("fit", "meta"),
        ("direction", "meta"),
        ("extra", "rebuild"),
        ("cost", "rebuild"),
        ("digest", "header"),
        ("comparison", "rebuild"),
        ("json", "json"),
        ("canonical", "header"),
    ],
)
def test_new_header_hash_does_not_bypass_internal_consistency(stored, issue, code):
    t = stored
    report = t.report
    if issue == "labels":
        report["context"]["labels"] = sha(encode((0, 2, 1)))
    elif issue in ("order", "metric", "initial", "final"):
        # Apply to both tapes, so comparing repetitions cannot catch this.
        for record in report["training"]:
            if issue == "order":
                record["epochs"][0], record["epochs"][1] = (
                    record["epochs"][1],
                    record["epochs"][0],
                )
            elif issue == "metric":
                record["epochs"][-1]["max_grad"] = 0
            else:
                record["origin" if issue == "initial" else "final"] = "f" * 64
    elif issue == "repetitions":
        report["training"][1]["epochs"][0]["loss"] = 1.0
    elif issue == "direction":
        del report["elapsed_ns"]["reverse"]
    elif issue == "duration":
        report["elapsed_ns"]["reverse"].pop()
    elif issue == "bool":
        report["elapsed_ns"]["forward"][0] = True
    elif issue == "overflow":
        report["elapsed_ns"]["reverse"][-1] = 2**63
    elif issue == "fit":
        report["fit_ns"][0] = 0
    elif issue == "extra":
        report["extra"] = True
    elif issue == "cost":
        report["cost"]["forward"]["p95_ns"] += 1
    elif issue == "digest":
        report["sha256"]["head.bin"] = "g" * 64
    elif issue == "comparison":
        report["comparison"]["count"] += 1
    body = encode(report)
    if issue == "json":
        body = b'{"schema":"abc",' + body[1:]
    elif issue == "canonical":
        body += b"\n"
    (t.out / w.HEADER).write_bytes(body)
    with pytest.raises(Invalid, match=f"^wic1_{code}$"):
        w.run(t.root, t.out, sha(body))


@pytest.mark.parametrize(
    ("issue", "code"),
    [
        ("short", "scores"),
        ("nonfinite", "finite"),
        ("zero", "replay"),
    ],
)
def test_two_identical_resealed_columns_still_need_valid_shape_and_forward_replay(
    stored, issue, code
):
    t = stored
    fake = np.arange(12, dtype="<f4")
    if issue == "short":
        fake = fake[:-1]
    elif issue == "nonfinite":
        fake[-1] = np.inf
    elif issue == "zero":
        fake[0] = -0.0
    raw = fake.tobytes()
    for key in w.LOGITS.values():
        (t.out / key).write_bytes(raw)
        t.report["sha256"][key] = sha(raw)
    t.report["comparison"]["logits"] = sha(raw)
    header = encode(t.report)
    (t.out / w.HEADER).write_bytes(header)
    t.events.clear()
    with pytest.raises(Invalid, match=f"^wic1_{code}$"):
        w.run(t.root, t.out, sha(header))
    assert (("restored", False) in t.events) == (issue == "zero")


def test_cli_fails_closed_for_missing_training_tape(stored, capsys):
    t = stored
    del t.report["training"]
    raw = encode(t.report)
    (t.out / w.HEADER).write_bytes(raw)
    assert (
        w.main(["--root", str(t.root), "--out", str(t.out), "--verify", sha(raw)]) == 1
    )
    assert capsys.readouterr() == ("", "wic1_invalid\n")


def test_cost_nearest_rank_bounds_cover_50_95_and_99_separately(monkeypatch):
    monkeypatch.setattr(w.cache, "TEST", 100)
    times = list(range(100, 0, -1))
    assert w._cost(times) == dict(
        p50_ns=50, p95_ns=95, p99_ns=99, max_ns=100, total_ns=5050
    )
    assert times[0] == 100


def test_pinned_protocol_and_destination_checked_before_loading_inputs(
    trial, monkeypatch
):
    t = trial
    for path, seal in (
        (t.root / "wic1-r01", None),
        (t.root / "nested" / "wic1-r1", None),
        (t.out, "x" * 64),
    ):
        with pytest.raises(Invalid, match="^wic1_destination$"):
            w.run(t.root, path, seal)
    monkeypatch.setattr(w, "PLAN", sha(b"unrelated protocol"))
    with pytest.raises(Invalid, match="^wic1_protocol$"):
        w.run(t.root, t.out)
    assert not t.events and not t.out.exists()


@pytest.mark.parametrize("changed", ["output", "encoder"])
def test_verify_rechecks_seals_after_the_last_replayed_row(
    stored, monkeypatch, changed
):
    t = stored
    original = w.net.infer
    target = (
        t.folder / w.cache.HEADER if changed == "encoder" else t.out / "reverse.bin"
    )

    def drift(*args):
        result = original(*args)
        target.write_bytes(b"changed after use")
        return result

    monkeypatch.setattr(w.net, "infer", drift)
    with pytest.raises(Invalid, match="^ac7_seal$"):
        w.run(t.root, t.out, t.pin)
    assert t.events[-1] == ("restored", False)
