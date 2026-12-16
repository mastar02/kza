"""EA2-B. Offline checks with invented voices, never load a speech model."""

import hashlib
import io
import json
import math
import stat
import sys
import tempfile
import wave
from collections import Counter
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import boundary_bank as bank
from experiment import Invalid

PAUSES = (0, 240, 400, 480, 560, 640, 720, 800, 960)
PROFILES = ("natural", "soft_return", "far_echo")
FIELDS = set(
    "schema split id sha256 samples voice item profile pause_ms onset "
    "first_end second_start end request category".split()
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def synth(voice, text, scale):
    assert scale == (1.05, 0.92, 1.0, 1.05)[voice]
    seed = int(sha(f"{voice}/{text}".encode())[:8], 16)
    rng = np.random.default_rng(seed)
    x = rng.integers(1400, 7801, 5403 + seed % 1031).astype(np.float64) / 32768
    x[::2] *= -1
    x[:23], x[-37:] = 0.002, -0.002  # Exact ties must be trimmed.
    x[3011:3423] = 0  # Internal silence must survive.
    x.flags.writeable = False
    return x


def pcm(raw):
    with wave.open(io.BytesIO(raw)) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        n = w.getnframes()
        assert len(raw) == 44 + n * 2 and w.getcomptype() == "NONE"
        return np.frombuffer(w.readframes(n), dtype="<i2")


def test_preregistered_grid_and_control_meaning():
    raw = (bank.exp.LAB / "BOUNDARY_BANK.md").read_bytes()
    assert sha(raw) == bank.PROTOCOL
    table = [
        tuple(s.strip() for s in line.split("|")[2:5])
        for line in raw.decode().splitlines()
        if line.startswith("| ") and line[2].isdigit()
    ]
    assert tuple(table) == bank.ITEMS
    rows = list(bank.grid())
    assert len(rows) == len({r["id"] for r in rows}) == 1296
    assert len({s for left, right, _ in table for s in (left, right)}) == 15
    cells = product(range(4), range(12), PAUSES, PROFILES)
    for i, (case, identity) in enumerate(zip(rows, cells, strict=True)):
        voice, item, pause, profile = identity
        assert case == dict(
            schema="nexa-synthetic-v1",
            split="tune",
            id=f"tune-ea2-{i:04d}",
            voice=voice,
            item=item,
            profile=profile,
            pause_ms=pause,
            request=item < 6,
            category=table[item][2],
        )
    assert Counter(r["category"] for r in rows if not r["request"]) == {
        "quote": 108,
        "phonetic": 108,
        "negated": 108,
        "correction": 324,
    }


def independent_signal(case):
    v = case["voice"]
    parts = []
    for text in bank.ITEMS[case["item"]][:2]:
        x = synth(v, text, (1.05, 0.92, 1.0, 1.05)[v])[23:-37]
        parts.append(x * min(0.04 / math.sqrt(np.mean(x**2)), 0.4 / np.max(np.abs(x))))
    a, b = parts
    begin = 32 * 1280 + 113 + 320 * v
    second = begin + len(a) + 16 * case["pause_ms"]
    end = second + len(b)
    length = (math.ceil((end + 2192) / 1280) + 40) * 1280
    x = np.zeros(length)
    x[begin : begin + len(a)] = a
    if case["profile"] == "soft_return":
        b *= np.interp(np.arange(len(b)), [1920, 2560], [0.25, 1])
    x[second:end] = b
    far = case["profile"] == "far_echo"
    if far:
        direct = x * 0.32
        x = direct.copy()
        for samples, coeff in ((304, 0.3), (976, -0.16), (2192, 0.09)):
            x[samples:] += coeff * direct[:-samples]
    noise = np.random.Generator(np.random.PCG64([20261216, 3, v])).standard_normal(
        length
    )
    colored = noise.copy()
    for delay, weight in enumerate((0.73, 0.41, 0.2), start=1):
        colored[delay:] += weight * noise[:-delay]
    x += colored * (
        (0.0018 if far else 0.0005) / math.sqrt(1 + 0.73**2 + 0.41**2 + 0.2**2)
    )
    return np.rint(x * 32768).astype("<i2"), (begin, begin + len(a), second, end)


@pytest.mark.parametrize("voice,item", [(0, 0), (1, 2), (2, 7), (3, 9)])
def test_paired_silence_echo_and_return_against_independent_mix(voice, item):
    first, second, _ = bank.ITEMS[item]
    a, b = (bank._part(synth, voice, text) for text in (first, second))
    for case in bank.grid():
        if (case["voice"], case["item"]) != (voice, item):
            continue
        row, raw = bank._render(case, a, b)
        reference, bounds = independent_signal(case)
        assert (
            tuple(row[k] for k in ("onset", "first_end", "second_start", "end"))
            == bounds
        )
        samples = pcm(raw)
        np.testing.assert_array_equal(samples, reference)
        if case["profile"] == "natural":
            natural = samples
        if case["profile"] == "soft_return":
            j = row["second_start"]
            np.testing.assert_array_equal(natural[:j], samples[:j])
            np.testing.assert_array_equal(natural[j + 2560 :], samples[j + 2560 :])
            assert (
                np.linalg.norm(samples[j : j + 2560])
                < np.linalg.norm(natural[j : j + 2560]) * 0.6
            )


@pytest.fixture
def lab(monkeypatch):
    with tempfile.TemporaryDirectory(prefix="ea2-synthetic-") as directory:
        root = Path(directory).resolve()
        paths = root / "assets" / "voices"
        paths.mkdir(parents=True)
        for name in bank.bank.CONFIG:
            for suffix, pins in (
                (".onnx", bank.corpus.VOICE_HASHES),
                (".onnx.json", bank.bank.CONFIG),
            ):
                file = paths / (name + suffix)
                raw = file.name.encode()
                file.write_bytes(raw)
                monkeypatch.setitem(pins, name, sha(raw))
        monkeypatch.setattr(bank.exp, "source", lambda: {"git": "a" * 40})
        yield root


def test_full_bank_with_fake_synthesis_repeats_matches_rust_and_has_no_gaps(
    lab, monkeypatch, capsys
):
    calls = Counter()

    def factory(paths):
        assert len(paths) == 8 and all(
            p.parent == lab / "assets" / "voices" for p in paths.values()
        )

        def record(v, text, scale):
            calls[v, text] += 1
            return synth(v, text, scale)

        return record

    monkeypatch.setattr(bank, "_piper", factory)
    folder = lab / "ea2-synthetic-a"
    args = [str(lab), str(folder)]
    assert bank.main(args) == 0
    assert len(calls) == 60 and set(calls.values()) == {1}
    raw = (folder / "manifest.jsonl").read_bytes()
    assert capsys.readouterr() == (sha(raw) + "\n", "")
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    files = list(folder.iterdir())
    assert len(files) == 1297
    assert all(
        stat.S_IMODE(p.stat().st_mode) == 0o600 and p.stat().st_nlink == 1
        for p in files
    )
    pins = set()
    prefixes = {}
    for line, (repeat, wav) in zip(
        raw.splitlines(keepends=True), bank.waves(synth), strict=True
    ):
        row = json.loads(line)
        assert set(row) == FIELDS and row == repeat
        assert type(row["request"]) is bool
        assert all(
            type(row[k]) is int
            for k in FIELDS
            - {"request", "category", "schema", "split", "profile", "id", "sha256"}
        )
        assert (
            line
            == (json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n").encode()
        )
        assert (folder / (row["id"] + ".wav")).read_bytes() == wav
        assert sha(wav) == row["sha256"]
        pins.add(row["sha256"])
        x = pcm(wav)
        assert x.size == row["samples"] and x.size % 1280 == 0
        assert np.all(np.any(x.reshape(-1, 1280), axis=1))
        a, b, c, d = (row[k] for k in ("onset", "first_end", "second_start", "end"))
        assert 32 * 1280 <= a < b <= c < d <= x.size - 40 * 1280 - 2192
        assert c - b == row["pause_ms"] * 16
        if row["request"] or row["category"] == "negated":
            key = row["voice"], row["profile"] == "far_echo"
            prefix = sha(x[:b].tobytes())
            assert prefixes.setdefault(key, prefix) == prefix
        assert (a + 6400) // 1280 == 37 and ((a + 6400 + 1279) // 1280) * 1280 == 48640
        assert np.max(np.abs(x.astype(float))) < 0.94 * 32768
    assert len(pins) == 1296 and len(prefixes) == 8
    assert bank.main(args) == 1
    assert capsys.readouterr() == ("", "ea2_generation_failed\n")
    assert (folder / "manifest.jsonl").read_bytes() == raw


def test_local_voice_selection_and_offline_session(monkeypatch):
    import off_contrast_bank

    events = []
    runtime = SimpleNamespace(
        disable_telemetry_events=lambda: events.append("disabled")
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    paths = object()

    def fake(selected, spec):
        assert selected is paths
        events.append(spec)
        return lambda text: text

    monkeypatch.setattr(off_contrast_bank, "voice", fake)
    local = bank._piper(paths)
    for i, (_, _, scale) in enumerate(bank.fw.VOICES):
        assert local(i, "one", scale) == "one"
        assert local(i, "two", scale) == "two"
        with pytest.raises(Invalid, match="^ea2_scale$"):
            local(i, "three", scale + 0.1)
    assert events == ["disabled", *bank.fw.VOICES]


@pytest.mark.parametrize(
    "bad", [np.zeros(5000), np.ones(5000) * np.nan, np.ones((500, 2)), np.arange(1300)]
)
def test_corrupt_or_empty_synthesis_is_not_used(bad):
    with pytest.raises(Invalid, match="^hf2_(empty|synthesis)$"):
        next(bank.waves(lambda *_: bad))


def test_bad_return_saturation_and_digital_gaps_refuse_the_signal(monkeypatch):
    a = np.full(2560, 0.02)
    case = next(bank.grid())
    with pytest.raises(Invalid, match="^ea2_short_return$"):
        bank._render(case, a, a[:-1])
    with pytest.raises(Invalid, match="^ea2_peak$"):
        bank._render(case, a * 50, a)
    monkeypatch.setattr(bank.fw, "_noise", lambda _, n, rms: np.zeros(n))
    with pytest.raises(Invalid, match="^ea2_gap$"):
        bank._render(case, a, a)


@pytest.mark.parametrize(
    "fault", ["out", "root", "name", "nested", "voice", "config", "seal"]
)
def test_rejects_invalid_path_assets_and_protocol_before_inference(
    lab, monkeypatch, fault
):
    root = lab
    out = lab / "ea2-b"
    if fault == "out":
        out.symlink_to(lab / "absent")
    if fault == "root":
        root = lab / "wrong"
        root.symlink_to(lab, target_is_directory=True)
        out = root / out.name
    if fault == "name":
        out = lab / "tune"
    if fault == "nested":
        out = lab / "assets" / out.name
    if fault in ("voice", "config"):
        name = bank.fw.VOICES[0][0]
        path = lab / "assets" / "voices" / (name + ".onnx")
        if fault == "config":
            path.with_suffix(".onnx.json").write_bytes(b"changed")
        else:
            path.symlink_to(path.rename(lab / "renamed"))
    if fault == "seal":
        monkeypatch.setattr(bank, "PROTOCOL", "0" * 64)
    monkeypatch.setattr(bank, "_piper", lambda *_: pytest.fail("voice opened"))
    with pytest.raises(Invalid, match="^(ea2_location|hf2_voice_files|ea2_protocol)$"):
        bank.freeze(root, out)
    assert not out.exists()


@pytest.mark.parametrize("fault", ["source", "wave", "alias", "foreign", "short"])
def test_reject_changes_without_manifest(lab, monkeypatch, fault):
    out = lab / "ea2-test"
    monkeypatch.setattr(bank, "_piper", lambda paths: None)

    # Exercise final inventory and pins without writing a second large PCM bank.
    def save(path, data):
        path.write_bytes(data)
        path.chmod(0o600)

    monkeypatch.setattr(bank.bank, "publish", save)

    def substitute(_):
        for row in bank.grid():
            if fault == "short" and row["item"] == 1:
                return
            yield dict(**row, sha256=sha(b"wave")), b"wave"
        first = out / "tune-ea2-0000.wav"
        if fault == "wave":
            first.write_bytes(b"changed")
        elif fault == "alias":
            first.symlink_to(first.rename(lab / "outside"))
        elif fault == "foreign":
            (out / "extra").write_bytes(b"unexpected")
        else:
            monkeypatch.setattr(bank.exp, "source", lambda: {"git": "b" * 40})

    monkeypatch.setattr(bank, "waves", substitute)
    reason = "ea2_artifact" if fault in ("wave", "alias") else "ea2_drift"
    with pytest.raises(Invalid, match=f"^{reason}$"):
        bank.freeze(lab, out)
    assert not (out / "manifest.jsonl").exists()


def test_cli_does_not_expose_exceptions_or_paths(lab, monkeypatch, capsys):
    def fail(*_):
        raise RuntimeError("synthetic diagnostic")

    monkeypatch.setattr(bank, "freeze", fail)
    assert bank.main([str(lab), str(lab / "ea2-test")]) == 1
    assert capsys.readouterr() == ("", "ea2_generation_failed\n")
