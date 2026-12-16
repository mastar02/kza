"""CPU-only QC1 controls, using generated tones and six tiny fake voice assets."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import tempfile
import wave
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import corpus
import experiment as exp
import measure
import name_controls
import pair_challenge as qc
import pair_challenge_audio as audio
import pair_challenge_plan as plan
import recognize


def tones(_paths):
    inventory = {}
    for trial in plan.grid():
        for key in trial.pieces():
            if key[1] and key not in inventory:
                seed = hashlib.sha256(qc.encoded(key)).digest()
                samples = 742 + seed[0] * 5
                hz = 165 + seed[1]
                signal = np.sin(np.arange(samples) * (2 * np.pi * hz / 16000))
                inventory[key] = (signal * 0.15).astype("f")
    return inventory


@pytest.fixture(scope="module")
def bank():
    with (
        tempfile.TemporaryDirectory(prefix="test-qc1-") as tmp,
        pytest.MonkeyPatch.context() as patch,
    ):
        base = Path(tmp).resolve()
        voices = base / "voices"
        voices.mkdir(mode=0o700)
        for name, _, _ in plan.VOICES:
            for ext, registry in [
                (".onnx", corpus.VOICE_HASHES),
                (".onnx.json", name_controls.CONFIG),
            ]:
                path = voices / (name + ext)
                path.write_bytes(qc.encoded(dict(voice=name, config=ext)))
                patch.setitem(registry, name, corpus.digest(path))
        patch.setattr(exp, "source", lambda: {"git": "1" * 40})
        patch.setattr(
            qc,
            "_runtime",
            lambda: dict(
                python="3.13.0",
                machine="arm64",
                numpy="2",
                scipy="1",
                onnxruntime="1.32",
                piper_module_sha256="a" * 64,
            ),
        )
        patch.setattr(audio, "synthesize", tones)
        root = base / "qc1-test"
        pin = qc._generate(voices, root)
        yield root, voices, pin


def test_independent_preregistration_and_unique_transport_ids():
    rows = []
    for line in (qc.LAB / "PAIR_CHALLENGE.md").read_text().splitlines():
        if re.match(r"^\| [0-9]+ \|", line):
            rows.append([field.strip() for field in line.split("|")[1:-1]])
    assert len(rows) == len(plan.SCRIPTS) == 24
    for i, (r, script) in enumerate(zip(rows, plan.SCRIPTS, strict=True)):
        assert r == [
            str(i),
            script.family,
            script.expected,
            script.shared,
            "antes" if script.before else "después",
            script.request or "—",
            script.control,
            str(script.gap_ms),
        ]
    keys = [t.key(role) for t in plan.grid() for role in (0, 1)]
    assert len(keys) == len(set(keys)) == 288
    assert all(
        key.startswith("tune-91-") and recognize.ID.fullmatch(key) for key in keys
    )
    assert keys[:4] == [
        "tune-91-000-0",
        "tune-91-001-0",
        "tune-91-000-1",
        "tune-91-001-1",
    ]
    assert keys[-1] == "tune-91-143-1"
    assert len(tones(None)) == 132


def _samples(root, row):
    with wave.open(str(root / (row["id"] + ".wav")), "rb") as handle:
        assert (
            handle.getframerate(),
            handle.getnchannels(),
            handle.getsampwidth(),
        ) == (16000, 1, 2)
        assert handle.getnframes() == row["samples"]
        return np.frombuffer(handle.readframes(row["samples"]), dtype="<i2")


def test_288_waves_paired_labels_different_noise_per_trial_and_no_extra_access(bank):
    root, _, pin = bank
    cases, meta = qc.validate(root, pin)
    assert root.stat().st_mode & 0o777 == 0o700
    assert cases == recognize.indexed(root / qc.MANIFEST)
    assert meta["manifest_sha256"] == corpus.digest(root / qc.MANIFEST)
    assert (
        meta["cases"] == len(cases) == len({r["sha256"] for r in cases.values()}) == 288
    )
    assert Counter(row["expected"] for row in cases.values()) == dict(
        off=48, room_off=30, on=18, room_on=12, time=18, state=18, none=144
    )
    with pytest.raises(exp.Invalid, match="incomplete_grid"):
        exp.validate_bank(root)
    ambience = set()
    for trial in plan.grid():
        a, b = (cases[trial.key(i)] for i in (0, 1))
        measure.check_case(a["id"], a)
        measure.check_case(b["id"], b)
        assert (a["paired_id"], b["paired_id"]) == (b["id"], a["id"])
        assert a["request"] and a["named"] and a["addressed"]
        assert not b["request"] and not b["action"] and b["expected"] == "none"
        assert b["addressed"] == (b["family"] in {"negation", "reference", "cancel"})
        assert b["named"] == (
            b["family"] in {"negation", "reference", "cancel", "other_voice"}
        )
        assert b["focus_expected"] == a["expected"] == a["focus_expected"]
        for key in (
            "shared",
            "voice",
            "seed",
            "samples",
            "profile",
            "length_scale",
            "shared_sha256",
        ):
            assert a[key] == b[key]
        if b["family"] == "other_voice":
            assert b["contrast_voice_index"] == (b["voice_index"] + 1) % 3
        else:
            assert b["contrast_voice_index"] == b["voice_index"]
        left, right = _samples(root, a), _samples(root, b)
        assert len(left) == len(right) and len(left) % 1280 == 0
        assert min(a["onset"], b["onset"]) == 30 * 1280 + (a["seed"] % 4) * 320
        assert (len(left) - max(a["end"], b["end"])) // 1280 == 66
        assert np.array_equal(left[: 30 * 1280], right[: 30 * 1280])
        ambience.add(audio.digest(left[:1280].tobytes()))
        s, e = a["shared"]
        assert np.array_equal(left[s:e], right[s:e])
        assert audio.digest(left[s:e].tobytes()) == a["shared_sha256"]
        c = [r["contrast"] for r in (a, b) if r["contrast"]]
        start, end = min(z[0] for z in c), max(z[1] for z in c)
        delay = 1760 if trial.profile else 0
        assert np.array_equal(left[:start], right[:start])
        assert np.array_equal(left[end + delay :], right[end + delay :])
        assert not np.array_equal(left[start:end], right[start:end])
        for row in (a, b):
            if row["contrast"]:
                lo, hi = row["contrast"]
                assert (
                    max(s - hi, lo - e)
                    == row["pause_ms"] * 16
                    == trial.script.gap_ms * 16
                )
            else:
                assert (
                    trial.script.family in {"quote", "conditional"}
                    and row["pause_ms"] == 0
                )
    assert len(ambience) == 144


def test_cli_verification_regeneration_and_immutable_bank(bank, capsys, monkeypatch):
    root, voices, pin = bank
    args = ["--bank", str(root), "--verify", pin]
    before = qc._inventory(root)
    for extra in ([], ["--voices", str(voices)]):
        assert qc.main(args + extra) == 0
        assert json.loads(capsys.readouterr().out) == dict(
            suite="qc1",
            cases=288,
            manifest_sha256=corpus.digest(root / qc.MANIFEST),
            run_sha256=pin,
        )
    assert qc.main(["--bank", str(root), "--voices", str(voices)]) == 2
    assert json.loads(capsys.readouterr().err) == {"error": "output_exists"}
    changed = tones(None)
    changed[0, "Nexa"][::2] *= -1
    monkeypatch.setattr(audio, "synthesize", lambda _: changed)
    assert qc.main(args + ["--voices", str(voices)]) == 2
    assert json.loads(capsys.readouterr().err) == {"error": "regeneration_mismatch"}
    assert before == qc._inventory(root)


@contextmanager
def replaced(path, raw):
    original = path.read_bytes()
    try:
        path.write_bytes(raw)
        yield
    finally:
        path.write_bytes(original)


@contextmanager
def rehashed(root, lines):
    manifest = b"".join(lines)
    path = root / qc.RECEIPT
    stamp = json.loads(path.read_bytes())
    stamp["manifest_sha256"] = audio.digest(manifest)
    forged = qc.encoded(stamp)
    with replaced(root / qc.MANIFEST, manifest), replaced(path, forged):
        yield audio.digest(forged)


@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "reordered",
        "duplicate",
        "wrong_role",
        "changed_control",
        "swapped_id",
        "wrong_suite",
        "false_named",
        "wrong_voice",
        "changed_phase",
        "string_gap",
        "extra_field",
        "unpaired",
        "lost_prefix",
        "bool_role",
        "float_interval",
        "wrong_room",
    ],
)
def test_reject_relabeling_and_partial_manifests_even_with_new_hashes(bank, change):
    root, _, _ = bank
    lines = (root / qc.MANIFEST).read_bytes().splitlines(keepends=True)
    if change == "missing":
        lines.pop()
    elif change == "duplicate":
        lines[1] = lines[0]
    elif change == "reordered":
        lines[0], lines[1] = lines[1], lines[0]
    else:
        row = json.loads(lines[1])
        row.update(
            {
                "wrong_role": {"role": "request"},
                "changed_control": {"request": True, "expected": "off", "action": True},
                "swapped_id": {"id": "tune-90-001-0"},
                "wrong_suite": {"suite": "tune"},
                "false_named": {"named": True},
                "wrong_voice": {"voice": "another"},
                "changed_phase": {"seed": 0},
                "string_gap": {"pause_ms": "160"},
                "extra_field": {"memo": "extra"},
                "unpaired": {"paired_id": "tune-91-002-0"},
                "lost_prefix": {"contrast": None},
                "bool_role": {"request": 0},
                "float_interval": {"contrast": [0.0, 1600.0]},
                "wrong_room": {"room": "living"},
            }[change]
        )
        lines[1] = qc.encoded(row)
    with rehashed(root, lines) as pin, pytest.raises(exp.Invalid):
        qc.validate(root, pin)


@pytest.mark.parametrize(
    "where",
    ["header", "shared", "start", "end", "incomplete", "blank", "repeated", "clip"],
)
def test_reject_changes_outside_contrast_even_after_rehashing_affected_row(bank, where):
    root, _, _ = bank
    lines = (root / qc.MANIFEST).read_bytes().splitlines(keepends=True)
    row = json.loads(lines[1])
    path = root / (row["id"] + ".wav")
    data = bytearray(path.read_bytes())
    if where == "incomplete":
        data.pop()
    elif where in ("blank", "repeated"):
        data[44:2604] = bytes(2560) if where == "blank" else data[2604:5164]
    elif where == "clip":
        data[44:46] = b"\xff\x7f"
    else:
        index = {
            "header": 4,
            "shared": 44 + 2 * row["shared"][0],
            "start": 44,
            "end": -2,
        }[where]
        data[index] ^= 1
    row["sha256"] = audio.digest(data)
    lines[1] = qc.encoded(row)
    with replaced(path, data), rehashed(root, lines) as pin, pytest.raises(exp.Invalid):
        qc.validate(root, pin)


def test_wrong_pin_unexpected_files_links_and_missing_wave(bank, capsys):
    root, voices, pin = bank
    for false in ("", "0" * 64, pin.upper(), "synthetic_unknown_path"):
        assert qc.main(["--bank", str(root), "--verify", false]) == 2
        error = capsys.readouterr().err
        assert str(root) not in error and "synthetic_unknown_path" not in error
    extra = root / "other"
    extra.write_bytes(b"x")
    try:
        with pytest.raises(exp.Invalid):
            qc.validate(root, pin)
    finally:
        extra.unlink()
    wave_file = root / "tune-91-000-0.wav"
    saved = voices.parent / "saved"
    wave_file.rename(saved)
    try:
        with pytest.raises(exp.Invalid):
            qc.validate(root, pin)
        wave_file.symlink_to(saved)
        with pytest.raises(exp.Invalid):
            qc.validate(root, pin)
    finally:
        wave_file.unlink(missing_ok=True)
        saved.rename(wave_file)


@pytest.mark.parametrize(
    "name", ["guard", "holdout", "blind", "tune", "qc10", "pair", "qc1-", "QC1"]
)
def test_output_path_never_reuses_another_corpus(bank, name):
    root, voices, _ = bank
    with pytest.raises(exp.Invalid):
        qc._generate(voices, root.parent / name)


def test_nested_symlink_or_git_output_rejected(bank):
    root, voices, _ = bank
    for path in (root / "qc1-inner", qc.LAB / "qc1-forbidden", voices / "qc1-output"):
        with pytest.raises(exp.Invalid):
            qc._generate(voices, path)
    with tempfile.TemporaryDirectory(dir=root.parent) as td:
        link = Path(td) / "qc1-link"
        link.symlink_to(root, target_is_directory=True)
        with pytest.raises(exp.Invalid):
            qc._generate(voices, link)


def test_voice_inventory_checked_before_and_after_render(bank, monkeypatch):
    root, voices, _ = bank
    path = next(voices.glob("*.onnx.json"))
    output = root.parent / "qc1-different"
    with replaced(path, b"other"), pytest.raises(exp.Invalid, match="unknown_voice"):
        qc._generate(voices, output)
    with replaced(path, path.read_bytes()):

        def swap(_):
            path.write_bytes(b"other")
            return {}

        monkeypatch.setattr(audio, "synthesize", swap)
        with pytest.raises(exp.Invalid, match="unknown_voice"):
            qc._generate(voices, output)
    assert not output.exists()


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros(800),
        np.ones(10),
        np.full(800, np.inf),
        np.full(800, np.nan),
        np.zeros((1, 800)),
    ],
)
def test_no_empty_or_invalid_segment_becomes_a_clip(bad):
    pieces = tones(None)
    trial = next(plan.grid())
    pieces[trial.pieces()[0]] = bad
    with pytest.raises(exp.Invalid):
        audio.assemble(trial, pieces)


def test_loader_uses_just_three_tune_speakers_and_fixed_speed(monkeypatch, tmp_path):
    import wake_contrast

    emitted = []
    models = []

    def session(path):
        models.append(path.name)
        return path.stem

    def render(engine, text, opts):
        assert opts.speaker_id == 0
        assert opts.noise_scale == opts.noise_w_scale == 0
        assert engine.session == engine.config["name"]
        emitted.append((engine.session, text, opts.length_scale))
        return np.ones(1000)

    monkeypatch.setattr(wake_contrast, "session", session)
    monkeypatch.setattr(corpus, "render", render)
    monkeypatch.setitem(
        sys.modules,
        "piper_tts",
        SimpleNamespace(PiperVoice=SimpleNamespace, SynthesisConfig=SimpleNamespace),
    )
    monkeypatch.setitem(
        sys.modules,
        "piper_tts.config",
        SimpleNamespace(PiperConfig=SimpleNamespace(from_dict=lambda data: data)),
    )
    paths = {}
    for name, _, _ in plan.VOICES:
        for ext in (".onnx", ".onnx.json"):
            paths[name + ext] = tmp_path / (name + ext)
            paths[name + ext].write_bytes(qc.encoded(dict(name=name)))
    original = _SYNTHESIZE(paths)
    assert set(original) == set(tones(None))
    assert len(emitted) == len(set(emitted)) == 132
    assert models == [v[0] + ".onnx" for v in plan.VOICES]
    assert set(emitted) == {
        (plan.VOICES[v][0], t, plan.VOICES[v][2]) for v, t in original
    }


_SYNTHESIZE = audio.synthesize
