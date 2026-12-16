"""No models required. Synthetic S16, token tables and filter banks."""

from types import SimpleNamespace

import pytest

import spanish_frontend as front
from experiment import Invalid


def tokens():
    return (
        ["<unk> 0", "▁Ne 1", "x 2", "a 3"]
        + [f"a {i}" for i in range(4, 1024)]
        + ["<blk> 1024"]
    )


def test_ctc_repeats_require_blank_and_join_bpe():
    pieces = front.vocabulary("\n".join(tokens()) + "\n")
    assert len(pieces) == 1024
    assert front.decode([1, 1, 1024, 2, 3, 3, 1, 2, 1024, 2, 3], pieces) == "Nexa Nexxa"
    assert front.decode([1024, 1024], pieces) == ""
    with pytest.raises(Invalid):
        front.decode([1025], pieces)


@pytest.mark.parametrize(
    "index,value",
    [
        (0, "a 0"),
        (1, " 1"),
        (3, "a 002"),
        (1024, "<blank> 1024"),
        (5, "x 05"),
        (4, "x a 4"),
    ],
)
def test_bad_vocabularies(index, value):
    rows = tokens()
    rows[index] = value
    with pytest.raises(Invalid):
        front.vocabulary("\n".join(rows))


def test_pcm_endianness_and_amplitude():
    np = pytest.importorskip("numpy")
    x = front.samples(b"\x00\x80\xff\x7f\x01\x00\xff\xff" * (front.FRAME // 4))
    assert x.dtype == np.float32 and not x.flags.writeable
    assert list(x[:4]) == [-1, 32767 / 32768, 1 / 32768, -1 / 32768]
    for bad in (
        b"",
        b"\x00" * front.FRAME,
        b"\x00" * (front.FRAME * 176),
        bytearray(x.tobytes()),
    ):
        with pytest.raises(Invalid):
            front.samples(bad)


def test_setup_and_population_variance():
    np = pytest.importorskip("numpy")
    stub = SimpleNamespace(
        FbankOptions=lambda: SimpleNamespace(
            frame_opts=SimpleNamespace(), mel_opts=SimpleNamespace()
        )
    )
    opts = front.options(stub)
    assert not opts.use_log_floor and opts.eps == 2**-24
    assert opts.mel_opts.is_librosa and opts.mel_opts.num_bins == 80
    assert not opts.frame_opts.remove_dc_offset and opts.frame_opts.dither == 0
    a = np.zeros((8, 80), dtype=np.float32)
    a[::2, 0] = 6
    a[1::2, 0] = 2
    x = front.normalize(a)
    assert x.shape == (1, 80, 8) and x.dtype == np.float32 and x.flags.c_contiguous
    assert np.all(x[:, 1:, :] == 0)
    np.testing.assert_allclose(x[0, 0], np.array([2, -2] * 4) / (2 + 1e-5), rtol=1e-6)
    for bad in (a[:0], a[:, :20], a.astype(np.float64), np.full_like(a, np.nan)):
        with pytest.raises(Invalid):
            front.normalize(bad)


def test_model_rejects_wrong_frame_or_vocab_count(monkeypatch):
    np = pytest.importorskip("numpy")
    pcm = front.samples(bytes(2 * front.FRAME))
    monkeypatch.setattr(
        front, "features", lambda *args: np.zeros((1, 80, 8), dtype=np.float32)
    )

    def forward(names, values):
        assert names is None
        assert values["length"].tolist() == [8]
        return [np.zeros(shape, dtype=np.float32)]

    model = SimpleNamespace(knf=None, opts=None, direct=SimpleNamespace(run=forward))
    for shape in ((1, 0, 1025), (1, 1, 1024), (2, 1, 1025)):
        with pytest.raises(Invalid):
            front.Spanish.logprobs(model, pcm)
    shape = (1, 1, 1025)
    assert front.Spanish.logprobs(model, pcm).shape == (1, 1025)
