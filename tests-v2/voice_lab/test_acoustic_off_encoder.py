"""AP973. Synthetic arrays check exact time bins and the frozen front end."""

from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest

import acoustic_off_encoder as lab
from experiment import Invalid
from hybrid_run import sha


@pytest.mark.parametrize(
    "samples,n",
    [(1, 0), (399, 0), (400, 1), (2639, 7), (2640, 8), (20480, 63), (320000, 999)],
)
def test_receptive_field(samples, n):
    assert lab.steps(bytes(2 * samples)) == n


@pytest.mark.parametrize("raw", [None, b"", b"x", bytearray(5280), bytes(640002)])
def test_bad_audio(raw):
    with pytest.raises(Invalid, match="^ap973_pcm$"):
        lab.steps(raw)


@pytest.mark.parametrize("n", [8, 9, 10, 17, 63, 319, 999])
def test_pooling_preserves_time_bins_not_just_global_statistics(n):
    rows = np.arange(n, dtype=np.float32)
    x = rows[:, None] + (np.arange(768, dtype=np.float32)[None, :] - 62) / 512
    before = x.copy()
    data = lab.pool(x)
    assert np.array_equal(x, before)
    assert {k: a.size for k, a in data.items()} == lab.WIDTHS
    assert all(a.dtype == np.float32 and not a.flags.writeable for a in data.values())
    for j in (0, 20, 767):
        assert data["mean"][j] == np.float32(x[:, j].mean(dtype=np.float64))
        for m, view, stride in [(3, "thirds", 2), (8, "eighths", 1)]:
            chunk, extra = divmod(n, m)
            for t in range(m):
                a = chunk * t + min(t, extra)
                col = x[a : a + chunk + (t < extra), j].astype(np.float64)
                base = 768 * t * stride + j
                assert data[view][base] == np.float32(col.mean())
                if m == 3:
                    assert data[view][base + 768] == np.float32(col.std())


@pytest.mark.parametrize(
    "case", ["short", "wide", "long", "dtype", "ndim", "nan", "inf", "metadata"]
)
def test_invalid_state_shape_or_precision(case):
    x = np.zeros(
        (dict(short=7, long=1000).get(case, 8), 769 if case == "wide" else 768),
        np.float32,
    )
    if case in ("nan", "inf"):
        x[-1, -1] = float(case)
    elif case == "dtype":
        x = x.astype(np.float64)
    elif case == "metadata":
        x = x.view(np.dtype("float32", metadata={"v": 1}))
    elif case == "ndim":
        x = x[None]
    with pytest.raises(Invalid, match="^ap973_sequence$"):
        lab.pool(x)


class _Network:
    config = SimpleNamespace(
        conv_kernel=(10, 3, 3, 3, 3, 2, 2), conv_stride=(5, 2, 2, 2, 2, 2, 2)
    )

    def __init__(self, seq):
        self.seq = seq

    def __call__(self, *, input_values, output_hidden_states):
        self.x = input_values
        assert output_hidden_states is False
        return SimpleNamespace(last_hidden_state=self)

    def detach(self):
        return self

    def numpy(self):
        return self.seq


@pytest.fixture
def encoder(tmp_path, monkeypatch):
    net = _Network(np.arange(768 * 8, dtype=np.float32).reshape(1, 8, 768))
    check = []

    def fake(root, name):
        assert root == tmp_path and name == "mh"

        def front(samples, *, sampling_rate, return_tensors):
            assert sampling_rate == 16000 and return_tensors == "pt"
            return dict(input_values=samples)

        return SimpleNamespace(
            spec=lab.prefix.MODELS["mh"],
            check=lambda: check.append(1),
            _torch=SimpleNamespace(inference_mode=nullcontext),
            _model=net,
            _front=front,
            load_ns=321,
            prepare_ns=123,
            tones=["a", "b"],
        )

    monkeypatch.setattr(lab.prefix, "Encoder", fake)
    return lab.Extractor(tmp_path), net, check


def test_every_s16_sample_including_the_last_reaches_the_front(encoder):
    model, net, check = encoder
    raw = np.arange(2640, dtype="<i2")
    raw[[0, 1, -2, -1]] = [-32768, 32767, -1, 2]
    obs = model.extract(raw.tobytes())
    assert net.x.dtype == np.float32
    assert np.array_equal(net.x * 32768, raw)
    assert obs.states == sha(net.seq.astype("<f4").tobytes())
    assert obs.digests() == {
        k: sha(v.tobytes()) for k, v in lab.pool(net.seq[0]).items()
    }
    assert obs.wall_ns > 0 and obs.cpu_ns >= 0
    assert model.check()["layer"] == 9 and len(check) == 2
    with pytest.raises(Invalid, match="^ap973_short$"):
        model.extract(raw[1:].tobytes())
    net.seq = net.seq[:, :-1, :]
    with pytest.raises(Invalid, match="^ap973_frames$"):
        model.extract(raw.tobytes())


def test_reject_changed_stride_even_with_same_width(encoder):
    model, net, _ = encoder
    net.config = SimpleNamespace(
        conv_kernel=net.config.conv_kernel, conv_stride=(1,) * 7
    )
    with pytest.raises(Invalid, match="^ap973_encoder$"):
        model.check()
