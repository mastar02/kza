"""Synthetic WN2 controls. No Piper, ONNX, model assets or evaluation recordings."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from io import BytesIO
import json
import os
import sys
from types import SimpleNamespace

import pytest

import wake_sequence_pairs as wn
from experiment import Invalid
from hybrid_run import encode, sha

np = pytest.importorskip("numpy")
GIT = "b" * 40


@pytest.fixture(scope="module")
def grids():
    return wn.base._grid()[0], wn.grid()[0]


def test_all_groups_preserve_the_reference_and_match_the_background(grids):
    originals, rows = grids
    assert len(rows) == len({r.key for r in rows}) == 1080
    assert len({tuple(wn.measure.words(r.line.text)) for r in rows}) == 180
    assert Counter(r.line.role for r in rows) == dict(
        payment=360, retract_on=360, retract_off=360
    )
    by_cell = {(e.voice, e.line.group, e.line.role, e.profile): e for e in originals}
    roles = ("payment", "retract_on", "retract_off")
    for i, row in enumerate(rows):
        voice, remainder = divmod(i, 360)
        group, remainder = divmod(remainder, 6)
        role, p = divmod(remainder, 2)
        profile = ("near", "far")[p]
        assert (
            row.voice,
            row.line.group,
            row.line.role,
            row.profile,
            row.line.label,
        ) == (voice, group, roles[role], profile, "reject")
        ref = by_cell[voice, group, "on" if role == 1 else "off", profile]
        if not role:
            assert row.line.text.startswith(("Nexa, pagá ", "Nexa, pagame "))
            assert row.line.text.replace("Nexa, ", "Nexa, a") == ref.line.text
        else:
            assert row.line.text == ref.line.text + ", no, cancelá"
        left, right = row.line.parts()
        assert left == "Nexa" and left + ", " + right == row.line.text
        assert row.seed == ref.seed == 520000 + 2 * (60 * voice + group) + p
        assert (
            row.pause_ms
            == ref.pause_ms
            == (0, 0, 0, 160, 320, 480)[(group + 2 * voice) % 6]
        )


@pytest.mark.parametrize("fault", ["duplicate", "reference", "evaluation", "order"])
def test_lexical_exclusions_and_order_even_when_accent_or_case_changes(
    grids, monkeypatch, fault
):
    old, rows = grids
    scripts = list(wn._scripts(old))
    if fault == "order":
        scripts.reverse()
    else:
        text = {
            "duplicate": rows[2].line.text,
            "reference": old[0].line.text,
            "evaluation": next(wn.addressed_bank.grid())["text"],
        }[fault]
        scripts[0] = replace(scripts[0], text=text.upper().replace("Á", "A") + "!")
    monkeypatch.setattr(wn, "_scripts", lambda _: iter(scripts))
    with pytest.raises(
        Invalid, match="wn2_inventory" if fault == "order" else "wn2_text"
    ):
        wn.grid()


@pytest.fixture
def fake(monkeypatch):
    calls, loaded = [], []

    def loader(paths, spec):
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert "NEXA_NOT_FOR_TTS" not in os.environ
        loaded.append(spec)

        def speech(phrase):
            calls.append(phrase)
            data = bytes.fromhex(sha(encode([spec, phrase])))
            signal = np.zeros(5137, dtype="<f4")
            signal[:32] = np.frombuffer(data, dtype="u1") / 512
            return signal

        return speech

    def mix(spoken, background, seed, profile, pause_ms):
        assert background is None
        n = wn.vp.MARGIN
        signal = np.pad(spoken, n)
        signal[0] = (seed - 520000 + 1) / 32768
        return signal, dict(onset=n, end=n + len(spoken), pause_ms=pause_ms)

    monkeypatch.setattr(wn.vp.contrast, "voice", loader)
    monkeypatch.setattr(wn.vp.corpus, "mix", mix)
    monkeypatch.setenv("NEXA_NOT_FOR_TTS", "synthetic")
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(disable_telemetry_events=lambda: None),
    )
    return calls, loaded


def test_two_full_renders_are_identical_in_memory(fake, grids):
    rows = grids[1]

    class Memory:
        def __init__(self):
            self.hashes = {}

        def __truediv__(self, name):
            @contextmanager
            def writer(mode):
                assert mode == "xb" and name not in self.hashes
                with BytesIO() as stream:
                    yield stream
                    self.hashes[name] = sha(stream.getvalue())

            return SimpleNamespace(open=writer)

    first, second = Memory(), Memory()
    with wn.base._offline():
        a = wn.vp.synthesize(first, {}, rows, {})
        b = wn.vp.synthesize(second, {}, rows, {})
    assert first.hashes == second.hashes and a == b
    assert list(first.hashes) == [e.key + ".s16le" for e in rows]
    assert len(set(first.hashes.values())) == 1080
    assert len(fake[0]) == 2 * (270 + 2 * 270)
    assert fake[1] == list(wn.base.text.VOICES) * 2


@pytest.fixture
def trial(tmp_path, grids, fake, monkeypatch):
    # One whole group in both producers. Keep the real read, staging, digest,
    # privacy and pairing checks, with miniature authenticated inventories.
    root = tmp_path.resolve()
    root.chmod(0o700)
    voices = root / "assets" / "voices"
    voices.mkdir(parents=True, mode=0o700)
    pins = {}
    for name in wn.vp.name_controls.voice_hashes():
        path = voices / name
        path.write_bytes(name.encode())
        path.chmod(0o600)
        pins[name] = sha(name.encode())
    monkeypatch.setattr(wn.vp.name_controls, "voice_hashes", lambda: pins)
    monkeypatch.setattr(wn.vp, "VOICES", wn.vp.fingerprint(pins))
    monkeypatch.setattr(wn.vp, "version", lambda p: wn.vp.PINS.get(p, "1.17.0"))
    git = wn.ORIGIN
    monkeypatch.setattr(
        wn.exp, "version", lambda cmd: git if "rev-parse" in cmd else ""
    )
    old, new = (tuple(e for e in grid if e.line.group == 0) for grid in grids)
    checks = {"texts": 6}
    monkeypatch.setattr(wn.base.text, "grid", lambda: (old, checks))
    monkeypatch.setattr(wn.base.text, "ROWS", len(old))
    monkeypatch.setattr(wn.base, "GRID", sha(encode([e.identity() for e in old])))
    monkeypatch.setattr(wn.base, "CHECKS", sha(encode(checks)))
    first, second = (wn.base.run(root, voices, root / name) for name in wn.base.OUTPUTS)
    assert first == second
    monkeypatch.setattr(wn, "WLA2", first)
    git = GIT
    inventory = {"texts": 3, "grid_sha256": sha(encode([e.identity() for e in new]))}
    monkeypatch.setattr(wn, "_inventory", lambda: (new, inventory))
    monkeypatch.setattr(wn, "CHECKS", sha(encode(inventory)))
    return SimpleNamespace(
        root=root,
        examples=new,
        folders=tuple(root / n for n in wn.OUTPUTS),
        voices=voices,
    )


@pytest.fixture
def pair(trial):
    trial.pin = wn.run(trial.root, 1)
    assert wn.run(trial.root, 2) == trial.pin
    return trial


def test_cli_two_processes_and_readonly_verification_without_voices(
    trial, monkeypatch, capsys
):
    args = ["--root", str(trial.root)]
    before = os.environ.copy()
    assert wn.main(args + ["--replica", "1"]) == 0
    pin = capsys.readouterr().out.strip()
    assert os.environ.copy() == before
    with pytest.raises(Invalid):
        wn.verified(trial.root, pin)
    assert wn.main(args + ["--replica", "2"]) == 0
    assert capsys.readouterr().out == pin + "\n"
    assert wn.main(args + ["--replica", "1"]) == 2
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "wn2_invalid\n")
    trial.voices.rename(trial.root / "not_available")
    monkeypatch.setattr(wn.vp, "producer", lambda: pytest.fail("read runtime"))
    monkeypatch.setattr(wn.vp, "synthesize", lambda *_: pytest.fail("inference"))
    assert wn.main(args + ["--verify", pin]) == 0
    assert capsys.readouterr().out == pin + "\n"
    clips = wn.verified(trial.root, pin, GIT)
    assert wn.verified(trial.root) == clips
    assert tuple(e for e, _ in clips) == trial.examples
    for e, pcm in clips:
        assert type(pcm) is bytes
        assert int.from_bytes(pcm[:2], "little") == e.seed - 520000 + 1
        for path in trial.folders:
            assert (path / (e.key + ".s16le")).read_bytes() == pcm


def test_external_pins_and_invalid_replicas_fail_closed(pair, capsys):
    for pin, producer in [
        ("0" * 64, GIT),
        (pair.pin, "f" * 40),
        ("", GIT),
        (False, False),
    ]:
        with pytest.raises(Invalid):
            wn.verified(pair.root, pin, producer)
    assert wn.main(["--root", str(pair.root), "--verify", "0" * 64]) == 2
    result = capsys.readouterr()
    assert result.out == "" and result.err == "wn2_invalid\n"
    for index in (True, 0, 3, "1", None):
        with pytest.raises(Invalid, match="wn2_replica"):
            wn.run(pair.root, index)


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "foreign",
        "mode",
        "link",
        "changed_pcm",
        "changed_meta",
        "reference_pcm",
    ],
)
def test_reject_one_bad_replica_even_if_the_other_is_sound(pair, fault):
    folder = pair.folders[1]
    target = folder / (pair.examples[0].key + ".s16le")
    if fault == "missing":
        target.unlink()
    elif fault == "foreign":
        (folder / "extra").touch()
    elif fault == "mode":
        target.chmod(0o640)
    elif fault == "link":
        os.link(target, pair.root / "more")
    elif fault == "changed_pcm":
        target.write_bytes(b"\0\0" + target.read_bytes()[2:])
    elif fault == "changed_meta":
        (folder / "run.json").write_bytes(b"{}\n")
    elif fault == "reference_pcm":
        old = next((pair.root / wn.base.OUTPUTS[1]).glob("*.s16le"))
        old.write_bytes(b"\0\0" + old.read_bytes()[2:])
    with pytest.raises(Invalid):
        wn.verified(pair.root)


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "label",
        "profile",
        "phrase",
        "source",
        "version",
        "incomplete",
        "normalized",
    ],
)
def test_even_two_equally_resealed_manifests_cannot_rewrite_the_contract(pair, fault):
    body = json.loads((pair.folders[0] / "run.json").read_bytes())
    rows = body["rows"]
    if fault == "order":
        rows[0], rows[1] = rows[1], rows[0]
    elif fault == "label":
        rows[0]["label"] = "off"
    elif fault == "profile":
        rows[0]["profile"] = "far"
    elif fault == "phrase":
        rows[0]["text_sha256"] = rows[2]["text_sha256"]
    elif fault == "source":
        body["source"]["plan_sha256"] = "1" * 64
    elif fault == "version":
        body["producer"]["versions"]["scipy"] = "1.18.0"
    elif fault == "incomplete":
        rows.pop()
    elif fault == "normalized":
        body["inventory"]["normalized_sha256"] = "0" * 64
    raw = encode(body)
    for folder in pair.folders:
        (folder / "run.json").write_bytes(raw)
    with pytest.raises(
        Invalid, match="wn2_versions" if fault == "version" else "wn2_changed"
    ):
        wn.verified(pair.root, sha(raw), GIT)


@pytest.mark.parametrize(
    "fault", ["wla2", "padded_wla2", "other", "padded_other", "duration"]
)
def test_no_duplicate_pcm_or_asymmetric_duration_under_matching_reports(pair, fault):
    # Forge consistent bytes AND the new external digest so that the failure
    # must come from the independent collision / matching-length checks.
    e = pair.examples[0]
    if fault.endswith("wla2"):
        path = next((pair.root / wn.base.OUTPUTS[0]).glob("*.s16le"))
    elif fault.endswith("other"):
        path = pair.folders[0] / (pair.examples[2].key + ".s16le")
    else:
        path = pair.folders[0] / (e.key + ".s16le")
    pcm = path.read_bytes()
    if fault.startswith("padded"):
        assert len(pcm) % 2560 not in (0, 2558)
        pcm += b"\0\0"
    elif fault == "duration":
        pcm += b"\1\0"
    body = json.loads((pair.folders[0] / "run.json").read_bytes())
    # Change both mixes of the first phrase for collisions inside the bank,
    # so their lengths are still a matched pair.
    forged = [(e, pcm)]
    if fault.endswith("other"):
        far = pair.folders[0] / (pair.examples[3].key + ".s16le")
        forged.append(
            (
                pair.examples[1],
                far.read_bytes() + (b"\0\0" if fault.startswith("padded") else b""),
            )
        )
    for i, (example, wave) in enumerate(forged):
        body["rows"][i] = wn.vp.record(example, wave)
    manifest = encode(body)
    for folder in pair.folders:
        (folder / "run.json").write_bytes(manifest)
        for example, wave in forged:
            (folder / (example.key + ".s16le")).write_bytes(wave)
    with pytest.raises(
        Invalid, match="wn2_duration" if fault == "duration" else "wn2_duplicate"
    ):
        wn.verified(pair.root, sha(manifest), GIT)


def test_asset_drift_prevents_publication_and_restores_environment(trial, monkeypatch):
    before = os.environ.copy()
    synthesize = wn.vp.synthesize

    def corrupt(*args):
        rows = synthesize(*args)
        next(trial.voices.glob("*.onnx")).write_bytes(b"changed")
        return rows

    monkeypatch.setattr(wn.vp, "synthesize", corrupt)
    with pytest.raises(Invalid, match="wrong_voice"):
        wn.run(trial.root, 1)
    assert os.environ.copy() == before
    assert not trial.folders[0].exists()
    assert not list(trial.root.glob(".ac7-*"))
