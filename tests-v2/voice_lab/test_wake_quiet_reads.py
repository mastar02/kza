from io import BytesIO
import wave
import numpy as np
import pytest

import wake_quiet_reads as w
from experiment import Invalid


def _pcm():
    return np.arange(-25600, 25600, dtype=np.float32) / 32768


def test_padding_before_native_reader_and_f32_identity():
    files, expected = w._fixture(_pcm())
    with wave.open(BytesIO(files[w.NAME + ".wav"])) as f:
        assert f.getparams()[:4] == (1, 2, 16000, 48 * 1280)
        data = np.frombuffer(f.readframes(f.getnframes()), "<i2").astype("<f4") / 32768
    assert np.array_equal(data, np.pad(_pcm(), 5120))
    assert expected["pcm_f32le_sha256"] == w.sha(data)
    assert expected["start"] == 0 and expected["end"] == len(data)
    assert expected["sha256"] == w.sha(files[w.NAME + ".wav"])


@pytest.mark.parametrize(
    "change", ["truncated", "wrong_bits", "wrong_s16", "nonfinite"]
)
def test_invalid_pcm(change):
    pcm = _pcm()
    if change == "truncated":
        pcm = pcm[:-1]
    if change == "wrong_bits":
        pcm = pcm.astype("f8")
    if change == "wrong_s16":
        pcm[0] = 1 / 65536
    if change == "nonfinite":
        pcm[1] = np.nan
    with pytest.raises(Invalid):
        w._fixture(pcm)


def _reading():
    _, expected = w._fixture(_pcm())
    actual = dict(**expected, latency_ms=20, reads=[dict(text="ok")])
    del actual["split"]
    return actual, expected


@pytest.mark.parametrize(
    "change",
    [
        {"pcm_f32le_sha256": "0" * 64},
        {"start": False},
        {"end": 51200},
        {"clip": 1},
        {"id": "tune-other"},
        {"reads": []},
        {"latency_ms": False},
        {"latency_ms": 0},
        {"reads": [{"text": "ok", "extra": 1}]},
        {"reads": [{"text": 1}]},
    ],
)
def test_binds_only_accepted_full_interval(change):
    row, expected = _reading()
    assert w._shadow(w.encode(row), expected) == ("ok", 20)
    with pytest.raises(Invalid):
        w._shadow(w.encode(row | change), expected)


def test_correct_reread_cannot_silently_replace_the_first():
    body = "Nexa, apagá la luz."
    one = dict(text="Nexa, pagá la luz", no_speech_prob=0.01, avg_logprob=-0.22)
    r = w._score(one, dict(text=body), body)
    assert r["first"]["word_errors"] == 1 and not r["first"]["verb"]
    assert r["padded"]["exact"] and r["verifier"]["exact"] and not r["equal"]
    assert r["primary_confident"]
    two = one | dict(text=body, no_speech_prob=0.04)
    r = w._score(two, one, body)
    assert r["equal"] and not r["primary_confident"]
    with pytest.raises(Invalid):
        w._score(one | dict(avg_logprob=np.inf), two, body)
