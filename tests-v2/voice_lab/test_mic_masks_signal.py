"""Pure synthetic controls with a scripted recurrent session. No ONNX inference."""

from types import SimpleNamespace

import corpus
import experiment as exp
import mic_levels_signal as audio
import mic_masks_score as score
import mic_masks_signal as dsp
import pytest
import test_mic_levels_signal as demo
import wake_signal as wake

np = pytest.importorskip("numpy")
FRAME = corpus.FRAME


def test_control_exact_rank_and_coverage():
    assert [s["delta_tenths"] for s in score.control()] == [-90, 193]
    assert [score.rank(x) for x in (-30, -29, 29, 30)] == [
        "second",
        "tie",
        "tie",
        "first",
    ]
    a = [2] * 3 + [1] * 3 + [10**12]
    b = [1] * 7
    assert score.fixed_pair(a, b, "VVVBBBU")["delta_tenths"] == 30
    assert score.fixed_pair(a, b, "BBBVVVU")["delta_tenths"] == -30
    for mask in ("VVBBBBU", "VVVVBBU", "UUUUUUU"):
        assert score.fixed_pair(a, b, mask)["rank"] == "absent"
    # Include zero frames in the mean. An all-zero class has no finite ratio.
    assert score.compare([0, 3, 3, 1, 1, 1], b[:6], "VVVBBB")["ratios_tenths"] == [
        30,
        0,
    ]
    for z in ([0] * 3 + [1] * 3, [1] * 3 + [0] * 3):
        assert score.fixed_pair(z, b[:6], "VVVBBB")["rank"] == "absent"


def test_window_edges_and_rust_probability_bits():
    def below(p):
        return float(np.nextafter(np.float32(p), np.float32(0)))

    assert score.labels([0, below(0.2), wake.f32(0.2), below(0.5), 0.5, 1]) == "BBUUVV"
    for x in (-0.1, 1.1, float("nan")):
        with pytest.raises(exp.Invalid):
            score.labels([x])
    assert score.window(FRAME, 4 * FRAME)[:6] == "BVVVBB"
    assert score.window(FRAME + 1, 5 * FRAME - 1)[:6] == "BUVVUB"
    assert score.window(0, wake.SAMPLES + 1) == "V" * wake.FRAMES


def test_transition_separates_eligibility_from_disagreements():
    def pair(i, a, b):
        def view(delta):
            return dict(rank=score.rank(delta), delta_tenths=delta)

        return dict(
            voice_index=i,
            masks={"A": "VBU", "B": "BBU"},
            pairs={"A/B": dict(first=view(a), second=view(b))},
        )

    rows = [
        pair(0, 30, -30),
        pair(0, 30, 0),
        pair(1, 0, 1),
        pair(2, None, 30),
        pair(2, 30, None),
        pair(2, None, None),
    ]

    def summary(observations):
        return score.transition(observations, ("A/B", "first"), ("A/B", "second"))

    result = summary(rows)
    assert result["coverage_lost"] == result["coverage_gained"] == 1
    assert result["flips"]["rate"] == 1 / 3 and result["changes"]["rate"] == 2 / 3
    assert result["changes"]["leave_voice_out_range"] == [0, 1]
    assert result["flips"]["wilson95"] == pytest.approx([0.061492, 0.79234], abs=1e-5)
    assert result["ranks"]["absent"]["absent"] == 1
    assert result["frames"]["V"]["B"] == result["frame_changes"] == 6
    assert result["shift_tenths"] == {"p10": -60, "p50": -30, "p90": 1}
    gaps = summary(rows[-3:])
    assert gaps["changes"]["rate"] is gaps["flips"]["wilson95"] is None
    assert gaps["flips"]["leave_voice_out_range"] is None
    assert gaps["shift_tenths"]["p50"] is None


def test_capture_exact_integers_and_int64_accumulation():
    raw = np.full(FRAME, -32768, dtype=np.float32)
    raw[:6] = [-32769, -2.5, -1.5, 0.5, 1.5, 32768]
    samples, energies, meta = dsp.capture(raw / 32768)
    assert list(samples[:6] * 32768) == [-32768, -2, -2, 0, 2, 32767]
    assert energies == [(FRAME - 5) * 32768**2 + 12 + 32767**2]
    assert meta["clipped"] == 2


def test_role_effect_is_not_just_a_reversed_display_sign(monkeypatch):
    # Route the registered control through quantization, frame grouping,
    # mask selection, ranking and aggregation. The trailing frames abstain.
    def samples(n, value):
        return (
            np.repeat(
                np.array(
                    [value] * n + [256] * (12 - n) + [0] * (wake.FRAMES - 12),
                    np.float32,
                ),
                FRAME,
            )
            / 32768
        )

    def mask(n):
        return (
            np.array([1] * n + [0] * (12 - n) + [0.25] * (wake.FRAMES - 12), np.float32)
            .view(np.uint32)
            .tolist()
        )

    a, b = samples(3, 4096), samples(6, 8192)
    waves = {"original": a, "A": a, "B": b, "C": b, "A160": a}
    case = dict(
        id="tune-0-000-0",
        sha256=demo.SHA,
        profile="near",
        onset=0,
        end=6 * FRAME,
        samples=wake.SAMPLES,
    )
    item = dict(
        signal=dict(
            id=case["id"],
            wav=demo.SHA,
            frames=[dsp.sha(x.tobytes()) for x in a.reshape(-1, FRAME)],
        ),
        scores=[dict(vad=v) for v in mask(3)],
    )
    monkeypatch.setattr(dsp, "signals", lambda *_: (waves, {}))
    monkeypatch.setattr(
        dsp, "silero", lambda _, pcm: mask(3 if np.array_equal(pcm, a) else 6)
    )
    row = dsp.observe(case, a, item, session=object())
    report = score.summarize([row])
    role = report["pairs"]["A/B"]["role"]
    assert role["ranks"]["first"]["second"] == 1
    assert role["shift_tenths"]["p50"] == -283
    assert role["flips"]["rate"] == role["changes"]["rate"] == 1
    assert role["frames"]["B"]["V"] == 3
    assert report["pairs"]["B/C"]["role"]["changes"]["hits"] == 0
    assert report["suppress_first_160_ms"]["second"]["frame_changes"] == 0


@pytest.mark.parametrize("duration", [100, dsp.SUPPRESS, 2 * dsp.SUPPRESS])
def test_intervention_preserves_added_noise_and_indices(duration):
    raw = demo.pcm()
    start = audio.PREFIX + 7
    case = dict(sha256=demo.SHA, onset=start, end=start + duration)
    waves, mixing = dsp.signals(case, raw)
    end = start + min(duration, dsp.SUPPRESS)
    levels = mixing["levels"]["A"]
    noise = audio.background(demo.SHA, len(raw)) * levels["added_amplitude"]
    assert levels["added_amplitude"] > 0
    assert np.array_equal(waves["A160"][start:end], noise[start:end].astype(np.float32))
    assert np.array_equal(waves["A160"][:start], waves["A"][:start])
    assert np.array_equal(waves["A160"][end:], waves["A"][end:])
    mixes, _ = audio.mixtures(raw, case["onset"], case["end"], demo.SHA)
    for k in "ABC":
        assert np.array_equal(waves[k], audio.view(raw, mixes, k + "0")[0])


class Session:
    def __init__(self, shape=()):
        self.shape = list(shape)
        self.calls = 0

    def get_inputs(self):
        return [
            SimpleNamespace(name=k, shape=self.shape if k == "sr" else [])
            for k in ("input", "state", "sr")
        ]

    def run(self, output, feed):
        assert output == ["output", "stateN"]
        assert feed["input"].shape == (1, 576) and feed["state"].shape == (2, 1, 128)
        assert feed["input"].dtype == feed["state"].dtype == np.float32
        assert feed["sr"].dtype == np.int64 and feed["sr"].item() == 16000
        assert feed["sr"].shape == ((1,) if self.shape else ())
        self.calls += 1
        return np.array([0.0], dtype=np.float32), feed["state"]


@pytest.mark.parametrize("shape", [(), (1,), (-1,), ("batch",)])
def test_stream_pending_context_peak_and_reset(shape):
    pcm = np.arange(wake.SAMPLES, dtype=np.float32) / wake.SAMPLES

    class Trace(Session):
        def run(self, output, feed):
            index = self.calls % 217
            start = index * 512
            expected = np.r_[
                pcm[start - 64 : start] if start else np.zeros(64),
                pcm[start : start + 512],
            ]
            assert np.array_equal(feed["input"][0], expected)
            assert np.all(feed["state"] == index)
            _, state = super().run(output, feed)
            return np.array(
                [[0.75, 0.25, 0.125, 0.875, 0.5][index % 5]], dtype=np.float32
            ), state + 1

    fake = Trace(shape)
    for i in (1, 2):
        assert dsp.unpack(dsp.silero(fake, pcm)) == [0.75, 0.875] * 43 + [0.75]
        assert fake.calls == 217 * i


@pytest.mark.parametrize(
    "error", ["invalid_rate", "bad_score", "nan_state", "bad_state_size"]
)
def test_bad_inference_contract_fails_closed(error):
    class Bad(Session):
        def run(self, *args):
            value, state = super().run(*args)
            if error == "bad_score":
                value.fill(np.nan)
            if error == "nan_state":
                state.fill(np.nan)
            if error == "bad_state_size":
                state = state[0]
            return value, state

    with pytest.raises(exp.Invalid):
        dsp.silero(Bad((2,) if error == "invalid_rate" else ()), demo.pcm())


def test_parity_fails_on_a_single_frame_even_when_within_tolerance():
    bits = np.array([0.5] * wake.FRAMES, dtype=np.float32).view(np.uint32).tolist()
    pcm = demo.pcm()
    case = dict(id="test", sha256=demo.SHA, samples=wake.SAMPLES)
    item = dict(
        signal=dict(
            wav=demo.SHA,
            id="test",
            frames=[dsp.sha(x.tobytes()) for x in pcm.reshape(-1, FRAME)],
        ),
        scores=[dict(vad=v) for v in bits],
    )

    def check(delta):
        return dsp.parity(
            [*bits[:-1], bits[-1] + delta], dsp.reference(case, pcm, item)
        )

    assert check(0)["bits_changed"] == 0 and check(1)["bits_changed"] == 1
    for delta in (-1, 5000):
        with pytest.raises(exp.Invalid, match="silero_drift"):
            check(delta)
    pcm[-1] = 0
    with pytest.raises(exp.Invalid, match="changed_pcm"):
        check(0)
