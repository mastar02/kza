"""Synthetic doubles for the WN4-V holdout. No models or recorded speech."""

from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from itertools import product
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import measure
import wake_address_bank as bank
import wake_address_bank_signal as s

GIT = "a" * 40
ORDER = "4fb3fdcbc8a84c51a59c3db832e0aada916fe2a59d3934a4b78455b066843ee0"


def test_inventory_is_paired_and_contains_no_private_or_unseen_partition(monkeypatch):
    phrases = s.corpus.phrases

    def permitted(split):
        assert split in ("tune", "holdout", "guard")
        return phrases(split)

    monkeypatch.setattr(s.corpus, "phrases", permitted)
    prompts, counts = s.grid()
    assert counts == bank.INVENTORY
    assert len(prompts) == 192 and Counter(c.pause for c in prompts) == {
        0: 96,
        180: 48,
        420: 48,
    }
    assert [c.key for c in prompts] == sorted({c.key for c in prompts})
    assert len(set(c.text for c in prompts)) == 48
    assert len({c.start for c in prompts}) > 20
    for v, f in product(range(4), range(8)):
        group = sorted((x for x in prompts if x.v == v and x.f == f), key=lambda c: c.r)
        command, negative, cancel, quote, rival, bare = group
        assert len({(c.start, c.pause, len(c.parts)) for c in group}) == 1
        assert negative.right.startswith("no ")
        assert command.right == quote.right == rival.right == bare.text
        assert cancel.text.startswith(command.text + ", ")
        assert quote.text.endswith(" " + command.text)
        assert [measure.words(c.text)[0] == "nexa" for c in group] == [True] * 3 + [
            False
        ] * 3
        assert "nexa" not in measure.words(rival.left)
        assert all(
            measure.words(c.text) == measure.words(" ".join(c.parts)) for c in group
        )
    assert [x[0] for x in s.fw.VOICES] == list(bank.hf2.CONFIG)


def test_repeated_script_even_after_removing_accents_is_rejected(monkeypatch):
    groups = list(s._scripts())
    groups[0] = (("NEXA", "APAGA LA LUZ"), *groups[0][1:])
    monkeypatch.setattr(s, "_scripts", lambda: groups)
    with pytest.raises(Invalid, match="wn4_inventory"):
        s.grid()


def test_pause_preserves_both_whole_fragments_even_with_reused_scratch():
    c = next(x for x in s.grid()[0] if x.pause == 420)
    shared = np.empty(5000, dtype=np.float32)
    calls = []

    def synth(v, t, scale):
        assert v == c.v and scale == s.fw.VOICES[c.v][2]
        calls.append(t)
        shared.fill(0.3 if len(calls) == 1 else -0.3)
        return shared

    pcm = np.frombuffer(s.dry(c, synth), dtype="<i2")
    assert calls == [c.left, c.right]
    assert len(pcm) == 10000 + 420 * 16
    assert np.all(pcm[:5000] == 22937)
    assert not pcm[5000:-5000].any()
    assert np.all(pcm[-5000:] == -22937)


@pytest.mark.parametrize("p", [0, 1])
def test_full_last_echo_and_exact_native_edges(monkeypatch, p):
    # Independent sample-level construction at the longest permitted length
    # and latest phase, including both polarities on the threshold.
    c = max(s.grid()[0], key=lambda c: c.start)
    raw = np.zeros(320_000, dtype="<i2")
    raw[0:4] = [65, -65, 66, -66]
    raw[4:1200] = 1101
    raw[1200:1600] = -5000
    raw[-1] = 22937

    def noise(seed, n, rms):
        assert seed == [20261217, 4, c.v, c.f, p] and n == 409600
        assert rms == (0.00030, 0.00350)[p]
        return np.full(n, 3 / 32768)

    monkeypatch.setattr(s.fw, "_noise", noise)
    case, data = s.signal(c, raw.tobytes(), p)
    start = 32_000 + (127 + 211 * c.v + 293 * c.f) % 1280
    assert (case.onset, case.end) == (start + 2, start + len(raw))
    samples = np.frombuffer(data, dtype="<i2")
    reference = np.full(409600, 3.0)
    direct = raw.astype(np.float64) * (0.60, 0.18)[p]
    reference[start : case.end] += direct
    if p:
        for shift, k in ((304, 0.30), (976, -0.16), (2192, 0.09)):
            reference[start + shift : case.end + shift] += direct * k
    assert np.array_equal(samples, np.rint(reference))
    assert np.all(samples[:32000] == 3) and np.all(samples[-40000:] == 3)
    assert samples[case.end - 1 + (2192 if p else 0)] != 3
    assert case.original_samples == 320_000


@pytest.mark.parametrize("p", [0, 1])
def test_expansion_preserves_every_existing_prefix(monkeypatch, p):
    raw = np.full(128_000, s.PEAK, dtype="<i2").tobytes()
    c = max(s.grid()[0], key=lambda r: r.start)
    case, new = s.signal(c, raw, p)
    assert case.original_samples == 128_000 and len(new) == 819200
    monkeypatch.setattr(s, "SAMPLES", 204_800)
    prior, old = s.signal(c, raw, p)
    assert case == prior and len(old) == 409600 and new[: len(old)] == old


def test_real_noise_and_delays_do_not_depend_on_address_label():
    payload = np.full(10_000, 22937, dtype="<i2").tobytes()
    cell = [c for c in s.grid()[0] if c.v == 2 and c.f == 3]
    profiles = []
    for p in (0, 1):
        outputs = [s.signal(c, payload, p) for c in cell]
        assert len({case.key for case, _ in outputs}) == 6
        assert len({pcm for _, pcm in outputs}) == 1
        data = np.frombuffer(outputs[0][1], dtype="<i2")
        profiles.append(np.std(data[:32_000]) / 32768)
    assert profiles == pytest.approx((0.00030, 0.00350), rel=0.04)


def test_no_clipping_nonfinite_or_partial_synthesis(monkeypatch):
    c = next(q for q in s.grid()[0] if not q.pause)
    raw = np.full(10_000, s.PEAK, dtype="<i2").tobytes()
    for bad in (
        np.zeros(8_000),
        np.ones(320),
        np.ones(320_001),
        np.ones((9_000, 1)),
        np.ones(9000, dtype=int),
        np.full(9000, np.nan),
    ):
        with pytest.raises(Invalid):
            s.dry(c, lambda *_: bad)
    for data in (raw[:-1], raw[:6400], bytes(len(raw)), raw * 33, b"\x00\x80" * 8000):
        with pytest.raises(Invalid):
            s.signal(c, data, 0)
    for value in (np.inf, np.nan, 0.91):
        monkeypatch.setattr(s.fw, "_noise", lambda _, n, rms, x=value: np.full(n, x))
        with pytest.raises(Invalid, match="wn4_mix"):
            s.signal(c, raw, 1)


def doubles(root, monkeypatch):
    voices = root / "assets" / "voices"
    voices.mkdir(parents=True)
    pins, configs = {}, {}
    for name, _, _ in s.fw.VOICES:
        for suf, out in ((".onnx", pins), (".onnx.json", configs)):
            data = (name + suf).encode()
            (voices / (name + suf)).write_bytes(data)
            out[name] = sha(data)
    monkeypatch.setattr(bank.corpus, "VOICE_HASHES", pins)
    monkeypatch.setattr(bank.hf2, "CONFIG", configs)
    monkeypatch.setattr(
        bank.exp, "source", lambda: dict(git=GIT, dirty=False, runners={})
    )
    monkeypatch.setattr(
        bank.vp,
        "producer",
        lambda: dict(git=GIT, versions={**bank.vp.PINS, "scipy": "1.17.1"}),
    )
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(disable_telemetry_events=lambda: None),
    )
    monkeypatch.setenv("NEXA_LEAK", "test")
    calls = []

    def load(paths, spec):
        assert (
            os.environ["CUDA_VISIBLE_DEVICES"] == "" and "NEXA_LEAK" not in os.environ
        )
        assert {p.name for p in paths.values()} == set(bank._voices())
        assert spec in s.fw.VOICES

        def fake(text):
            calls.append((spec[0], text))
            tone = bytes.fromhex(sha((spec[0] + text).encode()))
            return (
                np.resize(np.frombuffer(tone, dtype="<i2"), 8000).astype(np.float32)
                / 32768
            )

        return fake

    monkeypatch.setattr(bank.vp.contrast, "voice", load)
    return calls


@pytest.fixture(scope="module")
def pair():
    with TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as monkeypatch:
        root = Path(tmp).resolve()
        calls = doubles(root, monkeypatch)
        pin = bank.run(root, 1)
        with pytest.raises(Invalid):
            bank.verified(root, pin, GIT)
        assert bank.run(root, 2) == pin
        assert calls[:288] == calls[288:] and len(calls) == 576
        assert os.environ["NEXA_LEAK"] == "test"
        # Evaluation must not depend on model files, libraries, or Git.
        (root / "assets").rename(root / "no-assets")
        monkeypatch.setattr(
            bank.vp, "producer", lambda: pytest.fail("producer accessed")
        )
        monkeypatch.setattr(bank.exp, "source", lambda: pytest.fail("git accessed"))
        yield root, pin


def test_full_paired_render_and_read_only_verification(pair):
    root, pin = pair
    clips = bank.verified(root, pin, GIT)
    obj = bank.stage.record(
        (root / bank.OUTPUTS[0] / bank.MANIFEST).read_bytes(), "mock"
    )
    assert len(clips) == 384 and sha(encode([c.key for c, _ in clips])) == ORDER
    assert obj["order_sha256"] == ORDER and obj["independent_validation"] is False
    assert Counter(c.addressed for c, _ in clips) == {True: 192, False: 192}
    assert len({(c.voice, c.profile, c.family, c.role) for c, _ in clips}) == 384
    assert len({sha(pcm) for _, pcm in clips}) == 384
    pairs = {}
    for row, (case, data) in zip(obj["waves"], clips, strict=True):
        assert asdict(case).items() <= row.items()
        assert row["pcm_sha256"] == sha(data)
        assert len(data) == 320 * 1280 * 2
        assert 32_000 <= case.onset < case.end <= 409600 - 40_000
        assert case.addressed is (case.role in ("direct", "negated", "cancel"))
        assert pairs.setdefault(row["dry"], (case.onset, case.end)) == (
            case.onset,
            case.end,
        )
    assert len(pairs) == 192
    assert obj["training_allowed"] is obj["production_authorized_by_report"] is False
    assert all(len(list((root / n).iterdir())) == 193 for n in bank.OUTPUTS)


def test_replica_and_pin_fail_closed(pair, capsys):
    root, pin = pair
    for digest, git in (
        (None, GIT),
        (False, GIT),
        ("e" * 64, GIT),
        (pin, None),
        (pin, "f" * 40),
    ):
        with pytest.raises(Invalid):
            bank.verified(root, digest, git)
    for replica in (True, 0, 1, 2, 3):
        with pytest.raises(Invalid):
            bank.run(root, replica)
    assert (
        bank.main(["--root", str(root), "--verify", "canary", "--producer", GIT]) == 2
    )
    assert capsys.readouterr() == ("", "wn4_invalid\n")


def test_reject_extra_permission_tamper_and_duplicate(pair):
    root, pin = pair
    first, second = (root / n for n in bank.OUTPUTS)
    name = min(p.name for p in first.glob("*.s16le"))
    raw = (first / name).read_bytes()
    for bad in ("extra", "permissions", "single", "both", "sym", "link"):
        path = second / name
        try:
            if bad == "extra":
                (second / "extra").touch()
            elif bad == "permissions":
                path.chmod(0o644)
            elif bad == "single":
                path.write_bytes(raw[:-4])
            elif bad == "both":
                for folder in (first, second):
                    (folder / name).write_bytes(bytes(len(raw)))
            else:
                path.unlink()
                if bad == "sym":
                    path.symlink_to(first / name)
                else:
                    os.link(first / name, path)
            with pytest.raises(Invalid):
                bank.verified(root, pin, GIT)
        finally:
            path.unlink()
            (first / name).write_bytes(raw)
            bank.stage.publish(path, raw)
            (second / "extra").unlink(missing_ok=True)


def test_even_matching_resealed_manifests_must_describe_exact_waves(pair):
    root, pin = pair
    reports = [root / n / bank.MANIFEST for n in bank.OUTPUTS]
    raw = reports[0].read_bytes()
    assert sha(raw) == pin
    obj = bank.stage.record(raw, "mock")
    try:
        for fault in ("schema", "frame", "extra", "bool", "order", "wave"):
            changed = deepcopy(obj)
            if fault == "schema":
                changed["schema"] = "older"
            elif fault == "frame":
                changed["signal"]["frame"] = 640
            elif fault == "extra":
                changed["training_allowed"] = True
            elif fault == "bool":
                changed["producer"]["versions"]["numpy"] = True
            elif fault == "order":
                changed["waves"].reverse()
            else:
                changed["waves"][0].update(onset=True, pcm_sha256="f" * 64)
            data = encode(changed)
            for path in reports:
                path.write_bytes(data)
            with pytest.raises(Invalid):
                bank.verified(root, sha(data), GIT)
    finally:
        for path in reports:
            path.write_bytes(raw)


def test_bad_asset_or_synthesis_cannot_publish(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    doubles(root, monkeypatch)
    voice = root / "assets" / "voices" / next(iter(bank._voices()))
    raw = voice.read_bytes()
    voice.write_bytes(b"changed")
    with pytest.raises(Invalid):
        bank.run(root, 1)
    voice.write_bytes(raw)
    monkeypatch.setattr(
        bank.vp.contrast, "voice", lambda *_: lambda t: np.full(16_000, np.nan)
    )
    with pytest.raises(Invalid):
        bank.run(root, 1)
    assert {p.name for p in root.iterdir()} == {"assets"}
    assert os.environ["NEXA_LEAK"] == "test"


def test_replacing_a_read_file_with_identical_bytes_is_detected(pair, monkeypatch):
    root, pin = pair
    rebuild = bank._rebuild

    def race(inputs, folders, meta, *, collect):
        result = rebuild(inputs, folders, meta, collect=False)
        report = folders[-1] / bank.MANIFEST
        new = folders[-1] / "new"
        bank.stage.publish(new, report.read_bytes())
        new.replace(report)
        return result

    monkeypatch.setattr(bank, "_rebuild", race)
    with pytest.raises(Invalid, match="wn4_drift"):
        bank.verified(root, pin, GIT)
