"""HX877. Real BA15 validators over two tiny synthetic banks and replay passes."""

from copy import deepcopy

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import temporal_addressed_inputs as hx
import test_addressed_inputs as tiny
from test_live_cache import archive
from test_rearm_proof import bits
from wake_sequence_pairs import _hashes

tiny_lab = tiny.lab
TRAINING = {sha(b"synthetic training")}


@pytest.fixture
def lab(tiny_lab):
    # The generic BA15 fixture has nonzero dummy scores throughout. Each
    # native P12 stream instead begins with eleven exact f32 zeros.
    for wave in tiny_lab.bank["waves"]:
        for row in wave["scores"][:11]:
            row["probe"] = bits(0.0)
    return tiny_lab


def _seal(lab, monkeypatch):
    root, native, replay = tiny._publish(lab)
    monkeypatch.setattr(hx.acquisition, "NATIVE", native)
    monkeypatch.setattr(hx.acquisition, "PRODUCER", replay[2:])
    monkeypatch.setattr(hx, "REPLAY", replay[1])
    monkeypatch.setattr(hx, "CACHE", sha(archive(lab.bank)))
    return root


def _pcm(root, key):
    return (root / hx.ba.BANK / (key + ".wav")).read_bytes()[44:]


def test_seals_bind_the_registered_replay_and_only_ba15():
    assert (
        hx.REPLAY == "d34572bde6409f910d731030455588c00a03543d54c7c7b5aceeda2c82bb3bdb"
    )
    assert (
        hx.CACHE == "ff3e79cdf014ed208e81896783df4c7ebf6ea6348c5d4f80a8b106b095084167"
    )
    assert (
        hx.ba.MANIFEST
        == "44f21b682cc3f2bfa4d59a0a6354276092737caab9b622905e32c32f369e5dcf"
    )


def test_probe_only_and_current_publication_are_independent(lab, monkeypatch):
    first, last = lab.cases
    a, b = lab.bank["waves"]
    # An exact f32 tie precedes the larger hit at frame 25. A publication on
    # observe alone does not count, and primary/bank crossings are not P12.
    a["scores"][11]["probe"] = bits(0.9) - 1
    a["scores"][12]["probe"] = bits(0.9)
    b["scores"][24]["probe"] = bits(0.9) - 1
    b["scores"][24].update(primary=bits(1), bank=bits(1))
    for run in lab.runs:
        run["current"][last] = deepcopy(run["observe"][last])
    for events in [lab.native, *(e for run in lab.runs for e in run.values())]:
        events[last]["trace"][24][:2] = [1.0, 1.0]
        events[last].update(peak=1.0, secondary=1.0)
    assert lab.runs[0]["observe"][first]["clips"]
    root = _seal(lab, monkeypatch)
    exposures = TRAINING.copy()
    cases, waves, facts = hx.load(root, exposures)
    assert list(cases) == list(waves) == list(facts) == [first, last]
    assert exposures == TRAINING and cases == lab.cases
    assert waves == {key: _pcm(root, key) for key in cases}
    assert all(type(raw) is bytes for raw in waves.values())
    assert facts == {
        first: dict(pcm=sha(waves[first]), p12=13, published=False),
        last: dict(pcm=sha(waves[last]), p12=None, published=True),
    }
    assert type(facts[first]["p12"]) is int
    assert all(type(f["published"]) is bool for f in facts.values())


@pytest.mark.parametrize(
    ("frame", "value"),
    [(1, bits(0.9)), (11, bits(1.0)), (11, bits(0.9) - 1), (1, bits(-0.0))],
)
def test_every_wave_must_start_with_raw_p12_warmup(lab, monkeypatch, frame, value):
    # Even with a later valid hit and fresh seals, never skip a bad prefix.
    lab.bank["waves"][-1]["scores"][frame - 1]["probe"] = value
    with pytest.raises(Invalid, match="^hx877_warmup$"):
        hx.load(_seal(lab, monkeypatch), TRAINING)


def test_first_and_last_inclusive_with_one_based_frame_numbers(lab, monkeypatch):
    first, last = lab.bank["waves"]
    first["scores"][11]["probe"] = bits(0.9)
    last["scores"][24]["probe"] = bits(0.9) - 1
    last["scores"][-1]["probe"] = bits(0.9)
    _, _, facts = hx.load(_seal(lab, monkeypatch), TRAINING)
    assert [row["p12"] for row in facts.values()] == [12, tiny.N]


def _replace_last_wav(lab, monkeypatch, key, wav):
    raw = wav[44:]
    lab.cases[key]["sha256"] = sha(wav)
    manifest = b"".join(map(encode, lab.cases.values()))
    for folder in ("ba15-bank-a", "ba15-bank-b"):
        (lab.root / folder / (key + ".wav")).write_bytes(wav)
        (lab.root / folder / "manifest.jsonl").write_bytes(manifest)
    monkeypatch.setattr(hx.ba, "MANIFEST", sha(manifest))
    lab.bank["key"]["manifest"] = sha(manifest)
    decoded = (np.frombuffer(raw, "<i2").astype("<f4") / 32768).tobytes()
    signal = lab.bank["waves"][-1]["signal"]
    signal.update(wav=sha(wav), pcm=sha(decoded))
    signal["frames"][-1] = sha(decoded[-1280 * 4 :])
    for events in [lab.native, *(e for run in lab.runs for e in run.values())]:
        events[key]["sha256"] = sha(wav)


@pytest.mark.parametrize("bad", ["header", "samples"])
def test_ba15_rechecks_canonical_wav_even_when_resealed(lab, monkeypatch, bad):
    key = next(reversed(lab.cases))
    raw = _pcm(lab.root, key)
    wav = hx.ba.bank.io.to_wave(raw)
    if bad == "header":
        wav = wav[:22] + b"\x02" + wav[23:]  # Stereo declared over the same bytes.
    else:
        wav = hx.ba.bank.io.to_wave(raw[:-2])  # Valid WAV, one sample short.
    _replace_last_wav(lab, monkeypatch, key, wav)
    with pytest.raises(Invalid, match="^ba15_wav$"):
        hx.load(_seal(lab, monkeypatch), TRAINING)


@pytest.mark.parametrize(
    ("bad", "reason"),
    [("type", "bad_capture"), ("kind", "bad_clip"), ("end", "bad_clip")],
)
def test_publication_flag_requires_valid_current_clips(lab, monkeypatch, bad, reason):
    key = next(iter(lab.cases))
    for run in lab.runs:
        event = run["current"][key] = deepcopy(run["observe"][key])
        clip = event["clips"][0]
        if bad == "type":
            event["clips"] = clip
        elif bad == "kind":
            clip["kind"] = True
        else:
            clip["end"] = lab.cases[key]["samples"] + 1
    with pytest.raises(Invalid, match=f"^{reason}$"):
        hx.load(_seal(lab, monkeypatch), TRAINING)


@pytest.mark.parametrize("padded", [False, True])
def test_training_collision_covers_s16_and_frame_padding(lab, monkeypatch, padded):
    key = next(reversed(lab.cases))
    if padded:
        raw = _pcm(lab.root, key)[:-2] + bytes(2)
        _replace_last_wav(lab, monkeypatch, key, hx.ba.bank.io.to_wave(raw))
    root = _seal(lab, monkeypatch)
    raw = _pcm(root, key)
    training = raw[:-2] if padded else raw
    exposures = _hashes(training)
    assert sha(raw) in exposures
    if padded:
        assert sha(training) != sha(raw)
        assert hx.load(root, {sha(training)})[1][key] == raw
    with pytest.raises(Invalid, match="^hx877_exposure$"):
        hx.load(root, exposures)


@pytest.mark.parametrize("bad", [set(), [], None, {False}, {"0" * 63}, {"A" * 64}])
def test_exposure_contract_precedes_io(tmp_path, bad):
    with pytest.raises(Invalid, match="^hx877_input$"):
        hx.load(tmp_path, bad)


def test_current_replay_drift_cannot_choose_the_first_pass(lab, monkeypatch):
    next(iter(lab.runs[1]["current"].values()))["guard"] = 1
    with pytest.raises(Invalid, match="^hx877_repeat$"):
        hx.load(_seal(lab, monkeypatch), TRAINING)


def test_even_an_internally_consistent_archive_needs_the_fixed_pin(lab, monkeypatch):
    root = _seal(lab, monkeypatch)
    monkeypatch.setattr(hx, "CACHE", "0" * 64)
    with pytest.raises(Invalid, match="^hx877_seals$"):
        hx.load(root, TRAINING)


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ("wav", "file_identity"),
        ("cache", "file_identity"),
        ("order", "hx877_order"),
        ("duplicate", "hx877_duplicate"),
        ("id", "hx877_case"),
        ("clock", "cache_trace"),
        ("short", "hx877_case"),
    ],
)
def test_drift_after_first_validation(lab, monkeypatch, change, reason):
    root = _seal(lab, monkeypatch)
    read = hx.ba.load

    def drift(*args):
        cases, runs, info = read(*args)
        current = runs["current"]
        first, last = cases
        path = root / hx.ba.BANK / (last + ".wav")
        if change == "wav":
            path.write_bytes(b"X" + path.read_bytes()[1:])
        elif change == "cache":
            (root / hx.ba.NATIVE / (hx.ba.BANK + ".json")).write_bytes(b"{}")
        elif change == "order":
            runs["current"] = dict(reversed(current.items()))
        elif change == "duplicate":
            path.write_bytes((root / hx.ba.BANK / (first + ".wav")).read_bytes())
            cases[last]["sha256"] = current[last]["sha256"] = cases[first]["sha256"]
        elif change == "id":
            current[last]["id"] = first
        elif change == "clock":
            current[last]["trace"][-1][2] = 1.0
        else:
            current[last]["frames"] -= 1
        return cases, runs, info

    monkeypatch.setattr(hx.ba, "load", drift)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        hx.load(root, TRAINING)


def test_signal_is_checked_once_natively_and_once_against_current(lab, monkeypatch):
    root = _seal(lab, monkeypatch)
    seen = []
    signal = hx.evidence.signal

    def checked(record, event, raw):
        seen.append((event["id"], bool(event["clips"])))
        return signal(record, event, raw)

    monkeypatch.setattr(hx.evidence, "signal", checked)
    hx.load(root, TRAINING)
    assert seen == [
        (key, bool(events[key]["clips"]))
        for events in (lab.native, lab.runs[0]["current"])
        for key in lab.cases
    ]


def test_read_error_has_no_free_form_output(lab, monkeypatch, capsys):
    root = _seal(lab, monkeypatch)
    read = hx.ba.load

    def missing(*args):
        data = read(*args)

        def error(*args):
            raise OSError("synthetic sentinel")

        monkeypatch.setattr(hx.ba.cache, "read", error)
        return data

    monkeypatch.setattr(hx.ba, "load", missing)
    with pytest.raises(Invalid, match="^hx877_inputs$"):
        hx.load(root, TRAINING)
    assert capsys.readouterr() == ("", "")
