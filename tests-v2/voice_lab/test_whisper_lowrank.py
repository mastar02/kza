"""WLA1. Invented token streams and tiny frozen projections, no model loading."""

import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import whisper_lowrank as fit

TEXT = "Nexa,  no apagués la luz."


def test_weight_directory_is_closed_and_rechecked(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    folder = root / "assets" / "wla52"
    folder.mkdir(mode=0o700, parents=True)
    manifest = root / "wla52-fetch52.sha256"
    names = ["model.safetensors", *(f"fake-{i}" for i in range(10))]
    pins = []
    for name in names:
        data = name.encode()
        (folder / name).write_bytes(data)
        (folder / name).chmod(0o600)
        pins.append(f"{sha(data)}  {name}\n")
    manifest.write_bytes("".join(pins).encode())
    manifest.chmod(0o600)
    monkeypatch.setattr(fit, "HF_MANIFEST", sha(manifest.read_bytes()))
    monkeypatch.setattr(fit, "HF_WEIGHTS", sha(names[0].encode()))
    assert fit.weights(root) == folder
    extra = folder / "extra"
    extra.touch()
    with pytest.raises(Invalid, match="^wla1_model_files$"):
        fit.weights(root)
    extra.unlink()
    (folder / names[-1]).write_bytes(b"changed")
    with pytest.raises(Invalid, match="^wla1_model_weight$"):
        fit.weights(root)
    manifest.write_bytes(b"replacement")
    with pytest.raises(Invalid, match="^ac7_seal$"):
        fit.weights(root)


def test_runtime_rejects_visible_gpu_online_or_unpinned_libraries(monkeypatch):
    calls = []
    fake = SimpleNamespace(
        __version__="2.11.0+cpu",
        version=SimpleNamespace(cuda=None),
        set_num_threads=lambda n: calls.append(("threads", n)),
        set_num_interop_threads=lambda n: calls.append(("interop", n)),
        use_deterministic_algorithms=lambda v: calls.append(("deterministic", v)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(__version__="5.24.1")
    )
    env = dict(
        CUDA_VISIBLE_DEVICES="",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
    )
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    for name, value in env.items():
        monkeypatch.setenv(name, "0")
        with pytest.raises(Invalid, match="^wla1_environment$"):
            fit.runtime()
        monkeypatch.setenv(name, value)
    for obj, key, value in (
        (fake, "__version__", "2.11.0"),
        (fake.version, "cuda", "12"),
        (sys.modules["transformers"], "__version__", "5.24.0"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(obj, key, value)
            with pytest.raises(Invalid, match="^wla1_runtime$"):
                fit.runtime()
    assert not calls and fit.runtime() is fake
    assert calls == [("threads", 4), ("interop", 1), ("deterministic", True)]


class Tokens:
    def __init__(self, sequence, decoded=" " + TEXT):
        self.sequence = sequence
        self.decoded = decoded

    def __call__(self, body):
        assert body == " " + TEXT
        return {"input_ids": self.sequence}

    def decode(self, ids, *, clean_up_tokenization_spaces):
        assert not clean_up_tokenization_spaces
        assert ids == tuple(self.sequence[4:-1])
        return self.decoded


def target(*body):
    return (*fit.PREFIX, *body, fit.END)


def test_prefix_body_eos_and_maximum_steps_round_trip_without_cleanup():
    assert fit.PREFIX == (50258, 50262, 50360, 50364)
    assert fit.END == 50257 and fit.LIMIT == 48
    for seq in (target(0), target(15, 0, 50256), target(*range(47))):
        assert fit.script(Tokens(seq), TEXT) == seq
    for text in ("", None, TEXT + " ", " " + TEXT):
        with pytest.raises(Invalid, match="^wla1_text$"):
            fit.script(None, text)
    for changed in (TEXT, " " + TEXT.replace("no ", ""), " " + TEXT.replace("é", "e")):
        with pytest.raises(Invalid, match="^wla1_target$"):
            fit.script(Tokens(target(3), changed), TEXT)


@pytest.mark.parametrize(
    "seq",
    [
        target(),
        target(*range(48)),
        target(-1),
        target(True),
        target(fit.END),
        target(fit.PREFIX[0]),
        target(3)[:-1],
        (0, *target(3)[1:]),
    ],
)
def test_rejects_incomplete_and_nonlexical_targets(seq):
    with pytest.raises(Invalid, match="^wla1_target$"):
        fit.script(Tokens(seq), TEXT)


def non_integer(index):
    seq = list(target(3))
    seq[index] = float(seq[index])
    return tuple(seq)


def test_three_epochs_share_one_pcg64_stream_and_do_not_reseed_between_epochs():
    rng = np.random.Generator(np.random.PCG64(5217))
    order = list(fit.permutation())
    assert order == list(fit.permutation()) and len(order) == 3
    assert len({sha(encode(epoch)) for epoch in order}) == 3
    for epoch in order:
        assert epoch == rng.permutation(2160).reshape(180, 12).tolist()
        assert sorted(i for batch in epoch for i in batch) == list(range(2160))
    for n in (0, -12, 13):
        with pytest.raises(Invalid, match="^wla1_epoch$"):
            list(fit.permutation(n))


@pytest.mark.parametrize("index", [0, -1], ids=["start", "eos"])
def test_numeric_equality_is_not_a_token_id(index):
    with pytest.raises(Invalid, match="^wla1_target$"):
        fit.script(Tokens(non_integer(index)), TEXT)


@pytest.fixture
def cpu():
    torch = pytest.importorskip("torch")
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        try:
            torch.set_num_threads(1)
            yield torch
        finally:
            torch.set_num_threads(threads)


@pytest.mark.parametrize("index", [0, -1], ids=["start", "eos"])
def test_teaching_must_not_silently_cast_a_non_integer_boundary(cpu, index):
    with pytest.raises(Invalid, match="^wla1_batch$"):
        fit.teaching(cpu, [non_integer(index)], [False])


@pytest.fixture
def tiny(cpu, monkeypatch):
    """Nonsquare low-rank blocks expose swapped dimensions and transposition."""
    monkeypatch.setattr(fit, "D", 12)
    nn = cpu.nn
    decoder = nn.Module()
    decoder.layers = nn.ModuleList(nn.Module() for _ in range(4))
    for layer in decoder.layers:
        for name in ("self_attn", "encoder_attn"):
            attention = nn.Module()
            setattr(layer, name, attention)
            for part in ("q_proj", "k_proj", "v_proj", "out_proj"):
                linear = nn.Linear(12, 12, bias=False, dtype=cpu.bfloat16)
                linear.requires_grad_(False)
                linear.weight.copy_(cpu.eye(12))
                setattr(attention, part, linear)
    return decoder.eval()


def test_rejected_last_projection_leaves_no_hooks(cpu, tiny, monkeypatch):
    # The caller gets no Adapter handle after a failed constructor.
    first = tiny.layers[0].self_attn.q_proj
    register = first.register_forward_hook
    calls = []

    def track(hook):
        def observed(*args):
            calls.append(True)
            return hook(*args)

        return register(observed)

    monkeypatch.setattr(first, "register_forward_hook", track)
    tiny.layers[-1].encoder_attn.out_proj.weight.requires_grad_(True)
    with pytest.raises(Invalid, match="^wla1_linear$"):
        fit.Adapter(cpu, tiny)
    first(cpu.ones(12, dtype=cpu.bfloat16))
    assert not calls


def test_causal_targets_shift_one_position_and_end_is_distinct_from_pad(cpu):
    sequences = [target(7), target(11, 17, 0)]
    ids, labels, weights = fit.teaching(cpu, sequences, [True, False])
    assert ids.dtype == labels.dtype == cpu.long and weights.dtype == cpu.float32
    assert ids.tolist() == [
        [*fit.PREFIX, 7, fit.END, fit.END],
        [*fit.PREFIX, 11, 17, 0],
    ]
    assert labels.tolist() == [
        [-100, -100, -100, 7, fit.END, -100, -100],
        [-100, -100, -100, 11, 17, 0, fit.END],
    ]
    assert weights.tolist() == [2.0, 1.0]
    for flags in ([True], [False, 1], [None, False]):
        with pytest.raises(Invalid, match="^wla1_batch$"):
            fit.teaching(cpu, sequences, flags)


def test_weighted_phrase_mean_and_derivative_include_eos_but_not_prefix_or_pad(
    cpu, monkeypatch
):
    monkeypatch.setattr(fit, "END", 3)  # Only four columns of logits.
    _, y, w = fit.teaching(cpu, [target(1), target(2, 0, 2)], [True, False])
    logits = cpu.tensor([0.0, -1.0, 0.5, 1.0]).repeat(2, 7, 1).requires_grad_()
    loss = fit.objective(cpu, logits, y, w)
    loss.backward()
    # Independent analytic reference. Both phrases must count regardless of
    # the number of tokens, including a full 2/3 share for the short control.
    p = np.exp([0.0, -1.0, 0.5, 1.0])
    p /= p.sum()
    expected = 0.0
    derivative = np.zeros((2, 7, 4))
    for i, (phrase, share) in enumerate([([1, 3], 2 / 3), ([2, 0, 2, 3], 1 / 3)]):
        for t, label in enumerate(phrase, start=3):
            expected -= math.log(p[label]) * share / len(phrase)
            derivative[i, t] = (p - np.eye(4)[label]) * share / len(phrase)
    assert loss.item() == pytest.approx(expected)
    np.testing.assert_allclose(logits.grad.numpy(), derivative, atol=1e-7)
    changed = logits.detach().clone()
    changed[y == -100] = cpu.tensor([200.0, -200.0, 0.0, 1.0])
    assert fit.objective(cpu, changed, y, w).item() == loss.item()


def projections(tiny):
    for layer in tiny.layers:
        yield layer.self_attn.q_proj
        yield layer.self_attn.v_proj
        yield layer.encoder_attn.q_proj
        yield layer.encoder_attn.out_proj


def snapshot(tiny):
    return [(p, p.detach().clone()) for p in tiny.parameters()]


def assert_frozen(cpu, tiny, frozen):
    for p, (original, before) in zip(tiny.parameters(), frozen, strict=True):
        assert p is original and cpu.equal(p, before)
        assert not p.requires_grad and p.grad is None


def test_seeded_fp32_zero_residual_and_first_gradient_do_not_touch_base(cpu, tiny):
    frozen = snapshot(tiny)
    state = cpu.get_rng_state().clone()
    a = fit.Adapter(cpu, tiny)
    try:
        assert cpu.equal(cpu.get_rng_state(), state)
        assert len(a.handles) == 16 and len(a.params) == 32
        assert not a.active
        x = cpu.arange(1, 13).reshape(1, 1, 12).to(cpu.bfloat16)
        rng = cpu.Generator(device="cpu").manual_seed(5217)
        bound = 1 / math.sqrt(12)
        for i, linear in enumerate(projections(tiny)):
            down, up = a.params[2 * i : 2 * i + 2]
            assert down.shape == (8, 12) and up.shape == (12, 8)
            assert down.dtype == up.dtype == cpu.float32
            assert down.requires_grad and up.requires_grad
            ref = cpu.empty((8, 12)).uniform_(-bound, bound, generator=rng)
            assert cpu.equal(down, ref) and not up.count_nonzero()
            assert cpu.equal(linear(x), x) and not linear(x).requires_grad
        a.active = True
        outputs = [linear(x) for linear in projections(tiny)]
        assert all(t.dtype == cpu.bfloat16 and cpu.equal(t, x) for t in outputs)
        sum(t.float().sum() for t in outputs).backward()
        for down, up in zip(a.params[::2], a.params[1::2], strict=True):
            assert not down.grad.count_nonzero()
            expected = (x.float().reshape(1, 12) @ down.T).repeat(12, 1) * 2
            cpu.testing.assert_close(up.grad, expected)
            assert up.grad.count_nonzero()
        assert_frozen(cpu, tiny, frozen)
    finally:
        a.remove()


def test_restore_exact_layout_switching_and_removal(cpu, tiny):
    frozen = snapshot(tiny)
    a = fit.Adapter(cpu, tiny)
    x = cpu.arange(1, 13).to(cpu.bfloat16)
    # Different blocks at each of 16 locations. The dyadic values make
    # intermediate products exactly representable before the final BF16 cast.
    values = ((np.arange(32 * 96) * 17 % 113 - 56) / 64).astype("<f4")
    raw = values.tobytes()
    try:
        a.restore(cpu, raw)
        assert a.export() == raw and not a.active
        damaged = []
        for nonfinite in (np.inf, -np.inf, np.nan):
            spoof = values.copy()
            spoof[-1] = nonfinite
            damaged.append(spoof.tobytes())
        for bad in (raw[:-1], raw + b"x", bytearray(raw), *damaged):
            with pytest.raises(Invalid, match="^wla1_tensor$"):
                a.restore(cpu, bad)
            assert a.export() == raw
        for active in (False, True, False, True):
            a.active = active
            for linear, pair in zip(
                projections(tiny), values.reshape(16, 2, 96), strict=True
            ):
                expected = x
                if active:
                    down = cpu.from_numpy(pair[0].reshape(8, 12))
                    up = cpu.from_numpy(pair[1].reshape(12, 8))
                    expected = (x.float() + 2 * (up @ (down @ x.float()))).to(
                        cpu.bfloat16
                    )
                assert cpu.equal(linear(x), expected)
            for layer in tiny.layers:
                assert cpu.equal(layer.self_attn.k_proj(x), x)
                assert cpu.equal(layer.encoder_attn.v_proj(x), x)
            assert_frozen(cpu, tiny, frozen)
    finally:
        a.remove()
    a.remove()
    assert not a.active and not a.handles
    # Merely toggling active=False without removing the hooks must not pass.
    a.active = True
    assert all(cpu.equal(linear(x), x) for linear in projections(tiny))
    assert_frozen(cpu, tiny, frozen)


def test_invalid_training_population_fails_before_loading_a_single_target():
    d = fit.Decoder.__new__(fit.Decoder)
    d.torch = None
    for size, controls in ((2159, 720), (2160, 719), (2160, 721)):
        with pytest.raises(Invalid, match="^wla1_fit_set$"):
            d.learn(None, None, [TEXT] * size, [i < controls for i in range(size)])


def test_constructor_uses_only_the_pinned_path_and_freezes_before_installing_hooks(
    cpu, tiny, monkeypatch
):
    path = object()
    monkeypatch.setattr(fit, "weights", lambda root: path)
    language = []
    tokenizer = SimpleNamespace(
        prefix_tokens=fit.PREFIX,
        eos_token_id=fit.END,
        set_prefix_tokens=lambda **kw: language.append(kw),
    )
    model = cpu.nn.Module()
    model.model = cpu.nn.Module()
    model.model.decoder = tiny
    model.proj_out = cpu.nn.Linear(12, 4)
    model.config = SimpleNamespace(d_model=12, vocab_size=51866)
    model.generation_config = SimpleNamespace(
        eos_token_id=fit.END,
        begin_suppress_tokens=[220, fit.END],
        suppress_tokens=[*range(87), fit.END + 1],
    )
    model.requires_grad_(True).train()

    def processor(p, **options):
        assert p is path and options == {"local_files_only": True}
        return SimpleNamespace(tokenizer=tokenizer)

    def load(p, **options):
        assert p is path and options == dict(
            local_files_only=True,
            use_safetensors=True,
            dtype=cpu.bfloat16,
            attn_implementation="sdpa",
        )
        return model

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            WhisperProcessor=SimpleNamespace(from_pretrained=processor),
            WhisperForConditionalGeneration=SimpleNamespace(from_pretrained=load),
        ),
    )
    d = fit.Decoder(cpu, None)
    try:
        assert language == [
            dict(language="es", task="transcribe", predict_timestamps=False)
        ]
        assert not any(m.training for m in model.modules())
        assert not any(p.requires_grad for p in model.parameters())
        assert d.decoder is tiny and d.output is model.proj_out
        assert d.suppressed == tuple(range(87)) and d.begin == (220, fit.END)
    finally:
        d.adapter.remove()
    model.generation_config.eos_token_id += 1
    with pytest.raises(Invalid, match="^wla1_config$"):
        fit.Decoder(cpu, None)


class BinaryTokens:
    def __call__(self, body):
        return {"input_ids": target({" no": 2, " sí": 1}[body])}

    def decode(self, ids, *, clean_up_tokenization_spaces):
        return {(2,): " no", (1,): " sí"}[ids]


def test_two_fits_match_every_batch_parameter_digest_and_loss(cpu, tiny, monkeypatch):
    # Keep the actual inventory counts, permutations, optimizer and reporting.
    # A four-class toy output and one hooked projection make each step cheap.
    monkeypatch.setattr(fit, "END", 3)
    frozen = snapshot(tiny)
    controls = tuple(i % 3 == 0 for i in range(2160))
    texts = tuple("no" if flag else "sí" for flag in controls)
    visits = []

    def fetch(folder, pins, i):
        visits.append(i)
        return np.full((1, 12), 2 if controls[i] else 1, dtype="<f2")

    def forward(*, input_ids, encoder_hidden_states, use_cache):
        assert not use_cache and encoder_hidden_states.dtype == cpu.bfloat16
        # The synthetic signal identifies which target must accompany it.
        assert cpu.equal(input_ids[:, 4], encoder_hidden_states[:, 0, 0].long())
        h = encoder_hidden_states.expand(-1, input_ids.shape[1], -1)
        return SimpleNamespace(last_hidden_state=tiny.layers[0].self_attn.q_proj(h))

    monkeypatch.setattr(fit.cache, "fetch", fetch)
    d = fit.Decoder.__new__(fit.Decoder)
    d.torch = cpu
    d.tokenizer = BinaryTokens()
    d.decoder = forward
    d.output = lambda h: h[..., :4]

    def run():
        visits.clear()
        log = []
        d.adapter = fit.Adapter(cpu, tiny)
        initial = sha(d.adapter.export())
        try:
            raw, report = d.learn(
                None, None, texts, controls, progress=lambda *args: log.append(args)
            )
        finally:
            d.adapter.remove()
        assert_frozen(cpu, tiny, frozen)
        assert initial == report["origin"] != sha(raw)
        assert report["targets"] == sha(
            encode([target(2 if c else 1) for c in controls])
        )
        assert report["epochs"][-1]["end"] == sha(raw)
        assert visits == [
            i for epoch in fit.permutation() for batch in epoch for i in batch
        ]
        expected = []
        for n, (row, order) in enumerate(
            zip(report["epochs"], fit.permutation(), strict=True), 1
        ):
            assert row["epoch"] == n and row["order"] == sha(encode(order))
            assert len(row["losses"]) == len(row["norms"]) == 180
            assert all(math.isfinite(v) and v > 0 for v in row["losses"])
            assert all(math.isfinite(v) and v >= 0 for v in row["norms"])
            assert row["norms"][0] > 0
            assert row.pop("elapsed_ns") >= 0
            expected.extend(
                (n, k, round(row["losses"][k - 1], 5)) for k in range(30, 181, 30)
            )
        assert log == expected
        return raw, report

    first = run()
    cpu.rand(11)  # Fitting and initialization must not depend on the global RNG.
    assert run() == first
