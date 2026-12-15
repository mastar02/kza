"""Artificial CTC paths and integer PCM. No real inference or local assets."""

from collections import Counter
from types import SimpleNamespace

import pytest

import experiment as exp
import initial_ctc as ctc
import test_ctc_crops as fake
import test_nbest
import word_gap as lab
import word_gap_signal as signal

np = pytest.importorskip("numpy")
PATH = "neksa__ap"
CENTER = 4 * 320 + 200 + 480


def pcm(n=len(PATH), center=CENTER, level=4096):
    s = np.full((n - 1) * 320 + 400, level, dtype=np.int16)
    if center is not None:
        s[center - 80 : center + 80] = 0
    return s


def locate(path=PATH, samples=None, limit=None, peak=1.0):
    probe = signal.Locator(fake.VOCAB)
    probe.limit = len(path) if limit is None else limit
    codes = [fake.frame(c) for c in path]
    frames = [{token: 1.0} for token in codes]
    evidence, raw = probe.posterior(iter(frames))
    if len(path) > 7:
        raw[7][codes[7]] = peak
    x = pcm(len(path)) if samples is None else samples
    return probe.decide(x, evidence, raw, probe.greedy(codes))


def test_elapsed_vowel_clock_and_equal_phonemes_on_opposite_sides_of_blanks():
    hit = locate()
    assert hit["reason"] == "insert" and hit["at"] == CENTER
    assert (
        hit["marks"] == [4, 7] and hit["blanks"] == 2 and hit["plausible_centers"] > 0
    )
    held = "nɛɣzɑɑ_ɑp"
    middle = 5 * 320 + 200 + 320
    result = locate(held, pcm(len(held), middle))
    assert result["marks"] == [5, 7] and result["at"] == middle
    assert list(signal.events([3, 3, 0, 3, 2])) == [(3, 0, 1), (3, 3, 3), (2, 4, 4)]


@pytest.mark.parametrize(
    "path,reason",
    [
        ("neksaaaaapa", "no_second_vowel"),
        ("neksa", "no_second_vowel"),
        ("neksa__pa", "no_second_vowel"),
        ("neksae", "blank_count"),
        ("neksa___________a", "blank_count"),
        ("neksas__p", "name_posterior"),
        ("no__neksa__ap", "name_posterior"),
        ("aneksaa__ap", "name_posterior"),
        ("nekso__ap", "name_posterior"),
    ],
)
def test_never_invent_a_boundary_or_restart_midphrase(path, reason):
    result = locate(path)
    assert result["reason"] == reason and "at" not in result


def test_anchored_greedy_and_acoustic_vetoes_are_independent():
    assert locate(limit=0)["reason"] == "name_posterior"
    assert locate(peak=0.249)["reason"] == "uncertain_vowels"
    assert locate(peak=0.25)["reason"] == "insert"
    assert locate(samples=pcm(level=63))["reason"] == "weak_marks"
    assert locate(samples=pcm(level=64))["reason"] == "insert"
    assert locate(samples=pcm(center=None))["reason"] == "no_valley"
    x = pcm()
    x[CENTER - 80 : CENTER + 80] = 2048
    assert locate(samples=x)["at"] == CENTER
    x[CENTER] += 1
    assert locate(samples=x)["reason"] == "no_valley"
    x[CENTER - 180 : CENTER + 180] = 0
    assert locate(samples=x)["at"] == CENTER
    x[CENTER : CENTER + 1] = 4096
    assert locate(samples=x)["at"] == CENTER - 80
    graph = signal.Locator(fake.VOCAB)
    graph.limit = 9
    frames = [{fake.frame(c): 1.0} for c in PATH]
    evidence, raw = graph.posterior(frames)
    wrong = [fake.frame(c) for c in "neksu__ap"]
    assert graph.decide(x, evidence, raw, wrong)["reason"] == "initial_alignment"


def test_real_preprocessing_and_logits_interface_with_stubbed_network():
    inner = ctc.Engine.__new__(ctc.Engine)
    inner.np = np
    inner.width = 392
    inner.prefix = signal.Locator(fake.VOCAB)

    def logits(names, values):
        assert names == ["logits"]
        vector = values["input_values"]
        assert vector.dtype == np.float32 and vector.shape == (1, len(pcm()))
        assert abs(float(vector.mean())) < 1e-5
        out = np.full((1, len(PATH), 392), -50, dtype=np.float32)
        for step, c in enumerate(PATH):
            out[0, step, fake.frame(c)] = 50
        return (out,)

    inner.session = SimpleNamespace(run=logits)
    model = signal.Engine.__new__(signal.Engine)
    model.engine = inner
    assert model(pcm().astype(np.float32) / 32768)["at"] == CENTER
    assert model(np.zeros(399, np.float32)) == dict(reason="too_short")


def test_order_per_eligible_row_only():
    hit = locate()
    orders = [lab.order(hit, i) for i in range(6)]
    assert len(set(map(tuple, orders))) == 6
    for column in zip(*orders, strict=True):
        assert Counter(column) == dict.fromkeys(signal.VIEWS, 2)
    assert lab.order({"reason": "no_valley"}, 5) == ["neutral"]
    assert lab.order(hit, 6) == orders[0]


@pytest.mark.parametrize("key", signal.VIEWS)
def test_exact_recomposition_and_no_decoder_mutation(key):
    source = pcm().astype(np.float32) / 32768
    raw = source.copy()
    digest = signal.digest(source)
    result = signal.infer(
        source, key, CENTER, digest, lambda x: test_nbest.transcript()
    )
    assert result["recomposed_f32le_sha256"] == digest
    audio = signal.prepare(source, key, CENTER)
    i = result["offset"] or 0
    n = result["inserted"]
    assert len(audio) == len(source) + n
    assert audio.tobytes() == source[:i].tobytes() + bytes(n * 4) + source[i:].tobytes()

    def mutate(x):
        x[-1] *= -1
        return test_nbest.transcript()

    with pytest.raises(exp.Invalid):
        signal.infer(source, key, CENTER, digest, mutate)
    assert np.array_equal(source, raw)


@pytest.mark.parametrize(
    "damage",
    [
        "negative_zero",
        "removed",
        "duplicated",
        "wrong_end",
        "bad_grid",
        "overlength",
        "short",
    ],
)
def test_integrity_vetoes(damage):
    s = pcm().astype(np.float32) / 32768
    point = CENTER
    audio = signal.prepare(s, "gap", point)
    if damage == "negative_zero":
        audio[point] = -0.0
    elif damage == "removed":
        audio = audio[:-1]
    elif damage == "duplicated":
        audio = np.concatenate((audio, audio[-1:]))
    elif damage == "wrong_end":
        point = 0
    elif damage == "bad_grid":
        s[0] = 0.1
    elif damage == "overlength":
        s = np.zeros(signal.MAX_SAMPLES + 1, np.float32)
    else:
        s = s[:point]
    with pytest.raises(exp.Invalid):
        signal.prepare(s, "gap", point)
        signal.proof(s, audio, "gap", point, signal.digest(s))
