"""Synthetic timing and provenance checks. No model files needed."""

import hashlib
import wave
from importlib import import_module

import pytest

from experiment import Invalid

np = pytest.importorskip("numpy")
run = import_module("hybrid_run")


def fixture(path, rate=16000):
    pcm = np.zeros(1280 * 16, dtype="<i2")
    pcm[[0, -1]] = [-32768, 32767]
    with wave.open(str(path), "wb") as fp:
        fp.setparams((1, 2, rate, 0, "NONE", "none"))
        fp.writeframes(pcm.tobytes())
    return {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "samples": len(pcm),
    }


def test_one_read_uses_original_s16_clock_and_signed_range(tmp_path):
    path = tmp_path / "t.wav"
    pcm = run.sample(path, fixture(path))
    assert pcm.dtype == np.float32 and not pcm.flags.writeable
    assert pcm.size == 16 * 1280 and np.count_nonzero(pcm) == 2
    assert (pcm[0], pcm[-1]) == (-1, 32767 / 32768)


@pytest.mark.parametrize("defect", ["digest", "symlink", "short", "rate", "incomplete"])
def test_refuse_mismatches_even_with_plausible_metadata(tmp_path, defect):
    path = tmp_path / "t.wav"
    case = fixture(path, 8000 if defect == "rate" else 16000)
    if defect == "symlink":
        (tmp_path / "link.wav").symlink_to(path)
        path = tmp_path / "link.wav"
    elif defect == "digest":
        case["sha256"] = "0" * 64
    elif defect == "short":
        path.write_bytes(path.read_bytes()[:-2])
        case["sha256"] = run.sha(path.read_bytes())
    elif defect == "incomplete":
        case["samples"] -= 1280
    with pytest.raises(Invalid):
        run.sample(path, case)


@pytest.mark.parametrize("duration", [12, 13, 54])
def test_same_pcm_and_history_end_at_each_identical_frame(monkeypatch, duration):
    pcm = np.zeros(duration * 1280, dtype=np.float32)
    model = object()

    def mel(m, x):
        assert x is pcm and m is model
        v = np.zeros(duration, dtype=np.float32)
        v[-1] = 1.0
        return v

    def front(x):
        assert x is pcm
        return np.arange(duration)

    def head(v):
        assert v.tolist() == list(range(v[-1] - 11, v[-1] + 1))
        return float(np.float32(0.9)) if v[-1] == 11 else 0.0

    monkeypatch.setattr(run.lm, "scores", mel)
    row, base, seal = run.pair(pcm, model, front, head)
    assert row["frames"] == duration
    assert row["first"]["p12"] == 12 and row["first"]["lm1"] == duration
    assert base["reference"]["peak_frame"] == 12
    assert base["candidate"]["peak_frame"] == duration
    assert seal == run.sha(
        np.array([0] * 11 + [0.9] + [0] * (duration - 12), dtype="<f4").tobytes()
    )


def test_initial_zero_peak_indexes_first_valid_window():
    v = run.p12_scores(np.arange(16), lambda _: 0.0)
    assert run.evidence(v, None) == dict(peak=0.0, peak_frame=12, first=None)
    with pytest.raises(Invalid):
        run.p12_scores(np.arange(11), lambda _: 1.0)


@pytest.mark.parametrize("name", ["tune", "guard", "holdout", "blind"])
def test_never_open_an_unregistered_grid(tmp_path, name):
    bank = tmp_path / name
    bank.mkdir()
    (bank / "manifest.jsonl").write_bytes(b"{}\n")
    with pytest.raises(Invalid, match="hf1_grid"):
        run.inventory(tmp_path, tmp_path / "missing", bank)


def test_never_replace_a_result_or_follow_its_link(tmp_path, monkeypatch):
    def stop(*args):
        pytest.fail("attempted inference")

    monkeypatch.setattr(run, "run", stop)
    path = tmp_path / "protected"
    path.write_bytes(b"keep")
    link = tmp_path / "link"
    link.symlink_to(path)
    for dest in [link, path]:
        assert (
            run.main(
                [
                    "--assets",
                    ".",
                    "--weights",
                    ".",
                    "--bank",
                    ".",
                    "--output",
                    str(dest),
                ]
            )
            == 1
        )
        assert path.read_bytes() == b"keep"
