"""Spanish clip-local RNN-T. Synthetic arithmetic and instrumented CPU adapters only."""

from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest

from nexa_ml import _spanish_net as net
from nexa_ml.review_spanish import SpanishReader


def live():
    return False


def signal(n=5120):
    return ((np.arange(n) * 3449) % 65536 - 32768).astype(np.float32) / 32768


@pytest.mark.parametrize("n", [5120, 5199, 5200, 5201, 5279, 10240, 109440, 112000])
@pytest.mark.parametrize("lead", [0, 2560])
def test_sample_domain_and_partial_hop_reflection(n, lead):
    y = signal(n)
    carry = np.pad(y, (lead, 0))
    count = (n + lead + 80) // 160
    expected = np.pad(carry, (120, 200), mode="symmetric")
    with ExitStack() as cleanup:
        view = net._frames(y, lead, cleanup)
        assert view.shape == (count, 400)
        for i in [0, 1, min(count - 1, 16), count - 1]:
            np.testing.assert_array_equal(view[i], expected[160 * i : 160 * i + 400])
    assert not view.any()
    np.testing.assert_array_equal(y, signal(n))


def reference(x):
    # Independently implement the mel trapezoids in double precision.
    hz = []
    for m in np.linspace(0, 15 + 27 * np.log(7.6) / np.log(6.4), 82):
        hz.append(m / 0.015 if m < 15 else 1000 * 6.4 ** ((m - 15) / 27))
    freqs = np.fft.rfftfreq(512, 1 / 16000)
    mel = []
    for j in range(80):
        lft, mid, end = hz[j : j + 3]
        w = np.interp(freqs, [lft, mid, end], [0, 1, 0])
        mel.append(w * 2 / (end - lft))
    src = np.pad(x.astype("d"), (120, 200), mode="symmetric")
    result = []
    for t in range(0, len(x) - 79, 160):
        frame = src[t : t + 400]
        emph = frame - 0.97 * np.r_[frame[0], frame[:-1]]
        spec = np.fft.rfft(emph * np.hanning(400) ** 0.85, n=512)
        result.append(np.log(np.array(mel) @ np.abs(spec) ** 2 + 2**-24))
    f = np.array(result)
    return (np.array(mel).T, ((f - f.mean(0)) / (f.std(0) + 1e-5)).T[None])


@pytest.mark.parametrize("n", [5120, 5201, 16337])
@pytest.mark.parametrize("lead", [0, 2560])
def test_independent_feature_reference(n, lead):
    x = np.random.default_rng(1507).integers(-32768, 32768, n).astype("f") / 32768
    bank, wanted = reference(np.pad(x, (lead, 0)))
    np.testing.assert_allclose(net._FILTERS, bank, atol=3e-7, rtol=5e-5)
    assert not net._FILTERS.flags.writeable and not net._POVEY.flags.writeable
    with ExitStack() as cleanup:
        features = net._features(x, lead, live, cleanup)
        assert features.flags.c_contiguous and features.dtype == np.float32
        np.testing.assert_allclose(features, wanted, atol=0.0004, rtol=0.0001)
    assert not features.any()


class Engines:
    def __init__(self, alter=None):
        self.alter = alter
        self.seen = []
        self.steps = []
        self.answer = [1, 1, 1024, 2, 1024]
        self.starts = []
        self.frames = []
        self.states = []
        self.seq = 0

    def retain(self, phase, result, feeds):
        self.steps.append(phase)
        if self.alter:
            self.alter(phase, result)
        self.seen.extend(result)
        self.seen.extend(v for k, v in feeds.items() if k not in ("length", "target_length"))
        return result

    def encoder(self, output, feed):
        self.seq = 0
        x = feed["audio_signal"]
        assert output is None and x.shape[:2] == (1, 80)
        assert x.shape[-1] == feed["length"].item()
        self.frames.append(x.shape[-1])
        steps = (x.shape[-1] + 7) // 8
        return self.retain("enc", [np.ones((1, 512, steps), "f"), np.array([steps], np.int64)], feed)

    def decoder(self, output, feed):
        assert output is None
        i = int(feed["targets"].item())
        h, c = feed["states.1"], feed["onnx::LSTM_3"]
        if i == 1024:
            self.starts.append((bool(h.any()), bool(c.any())))
            self.index = 0
        self.states.append((i, int(h[0, 0, 0]), int(c[0, 0, 0])))
        pred = np.full((1, 640, 1), i + 1, "f")
        return self.retain("dec", [pred, np.ones(1, np.int32), h + 1, c + 2], feed)

    def joiner(self, output, feed):
        assert output is None
        assert feed["encoder_outputs"].shape == (1, 512, 1) and feed["decoder_outputs"].any()
        i = self.answer[self.seq] if self.seq < len(self.answer) else 1024
        scores = np.zeros((1, 1, 1, 1025), "f")
        scores[0, 0, 0, i] = 3.0
        self.seq += 1
        return self.retain("join", [scores], feed)

    def reader(self):
        r = SpanishReader("")
        r._net = net.Network(
            *(SimpleNamespace(run=f) for f in (self.encoder, self.decoder, self.joiner)),
            ("<unk>", "▁uno", "▁dos", *("x" for _ in range(1021))),
        )
        return r

    def cleared(self):
        return all(not x.any() for x in self.seen)


def test_joint_path_repeated_token_frame_advancement_and_state_ownership():
    engines = Engines()
    r = engines.reader()
    pcm = signal()
    for _ in range(2):
        pair = r.compare(pcm, stop=live)
        assert pair is not None and pair.valid() and pair.samples == 5120
        assert pair.plain == pair.lead160 == (1, 0, 0, 0)
        assert engines.cleared()
    assert engines.frames == [32, 48, 32, 48]
    assert engines.starts == [(False, False)] * 4
    assert engines.states == [(1024, 0, 0), (1, 1, 2), (1, 2, 4), (2, 3, 6)] * 4
    assert engines.steps.count("join") == 4 + 6 + 4 + 6 + 12
    np.testing.assert_array_equal(pcm, signal())


def test_never_publish_a_saturated_or_partial_frame():
    e = Engines()
    e.answer = [2] * 10
    assert e.reader().compare(signal(), stop=live) is None
    assert e.steps.count("join") == 10
    assert e.cleared()


@pytest.mark.parametrize("value", [0.0, 1 / 32768, -1.0, 32767 / 32768])
def test_constant_audio_has_no_synthetic_edge(value):
    e = Engines()
    x = np.full(109440, value, "f")
    assert e.reader().compare(x, stop=live) is None
    assert not e.steps


@pytest.mark.parametrize(
    "x",
    [
        None,
        b"1",
        signal(5119),
        signal(109441),
        signal(112001),
        signal().astype("d"),
        signal()[:, None],
        signal().astype("i"),
        signal().view(np.recarray),
    ],
)
def test_invalid_input_before_inference(x):
    e = Engines()
    assert e.reader().compare(x, stop=live) is None
    assert e.steps == []


@pytest.mark.parametrize("tail", [float("nan"), float("inf"), -0.0, 1.0, -1.1, 0.5 / 32768])
def test_reject_invalid_partial_tail(tail):
    e = Engines()
    x = signal(5199)
    x[-1] = tail
    assert e.reader().compare(x, stop=live) is None
    assert e.steps == []


@pytest.mark.parametrize("flag", [0, 1, np.bool_(False), None, "false"])
def test_never_coerce_implicit_permission(flag):
    e = Engines()
    assert e.reader().compare(signal(), stop=lambda: flag) is None
    assert not e.steps


@pytest.mark.parametrize(
    ("phase", "index"), [("enc", 0), ("enc", 1), ("dec", 0), ("dec", 1), ("dec", 2), ("dec", 3), ("join", 0)]
)
@pytest.mark.parametrize("mode", ["dtype", "shape", "value", "count"])
def test_malformed_native_output_refused_and_cleared(phase, index, mode, capsys, caplog):
    def damage(where, result):
        if phase != where:
            return
        target = result[index]
        if mode == "dtype":
            result[index] = target.astype(np.float64)
        if mode == "shape":
            result[index] = target[..., None].copy()
        if mode == "value":
            target.flat[0] = np.nan if target.dtype == np.float32 else 91
        if mode == "count":
            result.append(np.ones(1))

    e = Engines(damage)
    assert e.reader().compare(signal(), stop=live) is None
    assert e.cleared()
    assert capsys.readouterr() == ("", "") and not caplog.records


def test_cancel_at_every_gate_on_both_sides_of_each_native_call():
    x = signal()
    e = Engines()
    last = None

    def cancel():
        nonlocal calls
        calls += 1
        return last is not None and calls >= last

    calls = 0
    assert e.reader().compare(x, stop=cancel)
    assert calls > 25
    for limit in range(1, calls + 1):
        last = limit
        calls = 0
        e = Engines()
        assert e.reader().compare(x, stop=cancel) is None
        assert e.cleared()
        np.testing.assert_array_equal(x, signal())


def test_inference_error_is_private_and_interrupt_is_not_swallowed(capsys, caplog):
    for failure in (ValueError, KeyboardInterrupt):

        def fail(phase, values, error=failure):
            if phase == "join":
                raise error("native-marker")

        e = Engines(fail)
        r = e.reader()
        if failure is KeyboardInterrupt:
            with pytest.raises(KeyboardInterrupt):
                r.compare(signal(), stop=live)
        else:
            assert r.compare(signal(), stop=live) is None
        assert e.cleared()
    assert capsys.readouterr() == ("", "") and not caplog.records


def test_unknown_piece_rejects_entire_comparison():
    e = Engines()
    e.answer = [0, 2, 1024]
    assert e.reader().compare(signal(), stop=live) is None
    assert e.steps.count("join") == 1 and e.cleared()
