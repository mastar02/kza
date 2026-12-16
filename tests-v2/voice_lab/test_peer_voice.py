"""HF5-C. Synthetic short-lived fixture, fake VAD and closed native evidence."""

import io
import json
import tempfile
import wave
from pathlib import Path

import numpy as np
import pytest

import peer_voice as pv
from experiment import Invalid
from hybrid_run import encode, sha


@pytest.fixture
def bank(monkeypatch):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        folder = root / "tune"
        folder.mkdir()
        labels = []
        rng = np.random.default_rng(302)
        for voice in range(3):
            for item in (1, 18, 43, 55):
                for p, profile in enumerate(("near", "far")):
                    key = f"tune-{voice}-{item:03}-{p}"
                    x = rng.integers(-10, 11, 80000, dtype="<i2")
                    x[32000:48000] *= 300
                    data = io.BytesIO()
                    with wave.open(data, "wb") as wav:
                        wav.setparams((1, 2, 16000, 0, "NONE", ""))
                        wav.writeframes(x.tobytes())
                    raw = data.getvalue()
                    (folder / f"{key}.wav").write_bytes(raw)
                    labels.append(
                        encode(
                            dict(
                                schema="nexa-synthetic-v1",
                                split="tune",
                                id=key,
                                samples=len(x),
                                onset=32000,
                                end=48000,
                                profile=profile,
                                sha256=sha(raw),
                                text="private-marker",
                            )
                        )
                    )
        manifest = b"".join(labels)
        (folder / "manifest.jsonl").write_bytes(manifest)
        model = root / "assets/models/vad/silero_vad.onnx"
        model.parent.mkdir(parents=True)
        model.write_bytes(b"fake")
        monkeypatch.setattr(pv, "VAD", sha(b"fake"))
        monkeypatch.setitem(pv.ep.BANKS, "tune", sha(manifest))
        monkeypatch.setitem(pv.ep.SPLITS, "tune", 24)
        monkeypatch.setattr(pv, "TUNE", sha(manifest))
        monkeypatch.setattr(pv, "_source", lambda: {"git": "f" * 40})
        yield root


def test_grid_order_levels_and_granted_identity(bank, capsys):
    pins, groups = [], []
    for i, (pin, pcm, meta) in enumerate(pv.windows(bank)):
        assert pin == sha(pcm.tobytes())
        assert pcm.shape == (32000,) and pcm.dtype == "<i2" and not pcm.flags.writeable
        pins.append(pin)
        groups.append(meta["group"])
        rms = np.sqrt(np.square(pcm, dtype=np.float64).mean()) / 32768
        if meta["group"] == "main" or 144 <= i < 180:
            assert rms == pytest.approx(float(meta["level"]), abs=1 / 32768)
        elif i < 144:
            assert rms < float(meta["level"]) * 0.6
        if i == 182:
            assert np.count_nonzero(pcm == 32767) and np.count_nonzero(pcm == -32768)
    assert len(set(pins)) == len(pins) == 184
    assert groups == ["main", "first_160", "last_160"] * 48 + ["control"] * 40
    assert pv.main([str(bank), "--seal"]) == 0
    assert capsys.readouterr().out == sha(("\n".join(pins) + "\n").encode()) + "\n"


@pytest.mark.parametrize("fault", ["manifest", "hash", "link", "model", "repeat"])
def test_substitution_or_missing_bank_fails_closed(bank, monkeypatch, fault, capsys):
    clip = bank / "tune/tune-0-001-0.wav"
    if fault == "manifest":
        (bank / "tune/manifest.jsonl").write_bytes(b"private-marker")
    elif fault == "hash":
        clip.write_bytes(b"private-marker")
    elif fault == "link":
        target = clip.rename(bank / "alias")
        clip.symlink_to(target)
    elif fault == "model":
        (bank / "assets/models/vad/silero_vad.onnx").write_bytes(b"private-marker")
    else:
        controls = list(pv._controls())
        controls[-1] = controls[0]
        monkeypatch.setattr(pv, "_controls", lambda: controls)
    monkeypatch.setattr(pv, "_engine", lambda path: pytest.fail("model opened"))
    assert pv.main([str(bank)]) == 1
    out = capsys.readouterr()
    assert not out.out and "private-marker" not in out.err and str(bank) not in out.err


def test_completion_frame_context_cold_restart_and_unconsumed_tail():
    signal = np.arange(-16000, 16000, dtype="<i2")
    signal[0] = -32768
    expected = signal.astype(np.float32) / np.float32(32768)

    class Model:
        calls = 0

        def run(self, targets, fields):
            i = self.calls % 62
            self.calls += 1
            assert targets == ["output", "stateN"]
            assert fields.keys() == {"input", "state", "sr"}
            assert fields["sr"].shape == () and fields["sr"].item() == 16000
            assert fields["sr"].dtype == np.int64
            state, chunk = fields["state"], fields["input"]
            assert state.shape == (2, 1, 128) and np.all(state == i)
            assert chunk.shape == (1, 576) and chunk.dtype == state.dtype == np.float32
            if i:
                np.testing.assert_array_equal(
                    chunk[0, :64], expected[i * 512 - 64 : i * 512]
                )
            else:
                assert not chunk[0, :64].any()
            np.testing.assert_array_equal(
                chunk[0, 64:], expected[i * 512 : (i + 1) * 512]
            )
            score = {1: 0.75, 2: 0.25, 4: 0.5, 5: 0.5, 61: 1.0}.get(i, 0.0)
            return np.array([[score]], np.float32), state + 1

    model = Model()
    first = pv.peaks(model, signal)
    signal[-256:] = -32768
    second = pv.peaks(model, signal)
    assert model.calls == 124
    assert list(first) == list(second) == [0.75, 0.5, 0.5] + [0.0] * 21 + [1.0]
    assert pv._run_length(first) == 3
    first[1] = np.nextafter(np.float32(0.5), np.float32(0.0))
    assert pv._run_length(first) == 1
    assert pv._run_length(np.array([1, 1, 0, 1, 1])) == 2


@pytest.mark.parametrize(
    "size,dtype", [(31999, "<i2"), (32001, "<i2"), (32000, "<f4"), ((32000, 1), "<i2")]
)
def test_pcm_must_be_exact(size, dtype):
    with pytest.raises(Invalid, match="hf5_s16"):
        pv.peaks(None, np.zeros(size, dtype))


class FakeSilero:
    calls = 0

    def run(self, _, fields):
        self.calls += 1
        return np.array([[0.5]], dtype=np.float32), fields["state"]


@pytest.mark.parametrize(
    "fault", ["nan", "negative", "above", "shape", "type", "state"]
)
def test_native_output_bounds(fault):
    class Bad:
        def run(self, targets, fields):
            y, state = FakeSilero().run(targets, fields)
            if fault == "state":
                state[0, 0, 0] = np.nan
            elif fault == "shape":
                y = y.ravel()
            elif fault == "type":
                y = y.astype(float)
            else:
                y.fill(dict(nan=np.nan, negative=-0.01, above=1.001)[fault])
            return y, state

    with pytest.raises(Invalid, match="hf5_vad"):
        pv.peaks(Bad(), np.zeros(32000, "<i2"))


def test_energy_is_s16_per_frame_without_vad_gate():
    x = np.repeat(np.array([131, -132, 393, 394, -32768] + [0] * 20, "<i2"), 1280)
    row = pv._observation({}, x, np.zeros(25))
    assert (row["raised"], row["strong"], row["detected"]) == (4, 2, False)


def _row(key):
    return dict(pcm_sha256=key, peaks=[0x3F000000] * 25, detected=True)


def test_cli_complete_matrix_and_parity_without_wave_identifiers(
    bank, monkeypatch, capsys
):
    pins = [pin for pin, _, _ in pv.windows(bank)]
    data = b"".join(encode(_row(pin)) for pin in reversed(pins))
    model = FakeSilero()
    monkeypatch.setattr(pv, "_engine", lambda _: (model, "fake"))
    monkeypatch.setattr(pv.sys, "stdin", io.TextIOWrapper(io.BytesIO(data)))
    assert pv.main([str(bank), "--rust-sha", sha(data)]) == 0
    body = capsys.readouterr().out
    report = json.loads(body)
    assert model.calls == 184 * 62
    assert report["pcm_order_sha256"] == pv._seal(pins)
    assert report["comparison"]["peaks"] == 4600 and report["comparison"]["exact"]
    assert not report["production_authorized_by_report"]
    groups = report["by_group"]
    for key in ("main", "first_160", "last_160"):
        assert groups[key]["windows"] == groups[key]["detected"] == 48
        assert groups[key]["paired_levels"]["both"] == 24
        assert groups[key]["by_profile"]["far"]["windows"] == 24
        assert groups[key]["by_content"]["no_name"]["windows"] == 12
    assert groups["control"]["windows"] == 40
    assert groups["control"]["paired_levels"]["both"] == 18
    assert groups["control"]["by_level"]["fixed"]["windows"] == 4
    assert not any(
        x in body for x in (*pins, "private-marker", str(bank), "tune-0-001")
    )


@pytest.mark.parametrize(
    "fault",
    [
        "hash",
        "missing",
        "duplicate",
        "foreign",
        "extra",
        "bool",
        "count",
        "negative",
        "wide",
        "nan",
        "inf",
        "above",
        "decision",
        "duplicate_key",
    ],
)
def test_reject_witness_substitution_even_if_resealed(fault):
    key = "f" * 64
    row = _row(key)
    if fault == "foreign":
        row["pcm_sha256"] = "e" * 64
    elif fault == "extra":
        row["text"] = "private-marker"
    elif fault == "decision":
        row["detected"] = 1
    elif fault == "count":
        row["peaks"].pop()
    else:
        row["peaks"][1] = dict(
            bool=True,
            negative=-1,
            wide=2**32,
            nan=0x7FC00000,
            inf=0x7F800000,
            above=0x3F800001,
        ).get(fault, 0)
    raw = encode(row)
    if fault == "duplicate":
        raw *= 2
    if fault == "duplicate_key":
        raw = b'{"detected":true,' + raw[1:]
    digest = sha(raw) if fault != "hash" else "0" * 64
    with pytest.raises(Invalid):
        pv._native(raw, digest, [key, "e" * 64] if fault == "missing" else [key])


def test_three_independent_decisions_and_signed_zero_bits():
    values = np.array([0.5] * 3 + [0.0] * 22, "<f4")
    native = values.copy()
    native[1] = np.nextafter(np.float32(0.5), np.float32(0.0))
    zero = values.copy()
    zero[-1] = -0.0
    result = pv._compare(
        dict.fromkeys("abc", values),
        {"a": (native, True), "b": (values, False), "c": (zero, True)},
    )
    assert result["windows"] == 3 and result["peaks"] == 75
    assert result["changed_peaks"] == result["changed_windows"] == 2
    assert result["changed_crossings"] == result["python_vs_native_rule"] == 1
    assert result["python_vs_observer"] == 1
    assert result["native_rule_vs_observer"] == 2
    assert result["max_abs_error"] == 2**-25 and not result["exact"]


def test_reference_alone_and_fixed_level_pairing(bank, monkeypatch):
    monkeypatch.setattr(pv, "_engine", lambda _: (FakeSilero(), "fake"))
    report = pv.run(bank)
    assert report["comparison"] is None and report["rust_sha256"] is None
    assert report["by_group"]["main"]["paired_levels"]["pairs"] == 24
    rows = []
    for take, level, hit in [
        (0, "0.004", True),
        (1, "0.004", False),
        (0, "0.012", False),
        (1, "0.012", True),
    ]:
        rows.append(
            dict(
                level=level,
                family="white",
                take=take,
                detected=hit,
                longest=3 if hit else 0,
                rms=0.0,
                raised=0,
                strong=0,
            )
        )
    assert pv._summary(rows)["paired_levels"] == dict(
        pairs=2, gained=1, lost=1, both=0, neither=0
    )
    rows[-1], rows[-2] = rows[-2], rows[-1]
    with pytest.raises(Invalid, match="hf5_level_pair"):
        pv._summary(rows)


def test_model_substitution_after_open_invalidates_result(bank, monkeypatch):
    def invalidated(path):
        path.write_bytes(b"changed")
        return FakeSilero(), "fake"

    monkeypatch.setattr(pv, "_engine", invalidated)
    with pytest.raises(Invalid, match="hf5_model"):
        pv.run(bank)
