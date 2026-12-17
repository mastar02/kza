"""WLA1. Invented token streams and tiny frozen projections, no model loading."""

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import whisper_lowrank as fit

TEXT = "Nexa,  no apagués la luz."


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
    """Keep the four real hook locations in each layer, with width eight."""
    monkeypatch.setattr(fit, "D", 8)
    nn = cpu.nn
    decoder = nn.Module()
    decoder.layers = nn.ModuleList(nn.Module() for _ in range(4))
    for layer in decoder.layers:
        for name in ("self_attn", "encoder_attn"):
            attention = nn.Module()
            setattr(layer, name, attention)
            for part in ("q_proj", "k_proj", "v_proj", "out_proj"):
                linear = nn.Linear(8, 8, bias=False, dtype=cpu.bfloat16)
                linear.requires_grad_(False)
                linear.weight.copy_(cpu.eye(8))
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
    first(cpu.ones(8, dtype=cpu.bfloat16))
    assert not calls
