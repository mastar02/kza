"""Synthetic WLA2 inputs only. No voice weights, Piper, ORT or evaluation bank."""

from contextlib import contextmanager
from io import BytesIO
import json
import os
import stat
import sys
from collections import Counter
from types import SimpleNamespace

import pytest

import whisper_contrast_bank as bank
from experiment import Invalid
from hybrid_run import encode, sha

np = pytest.importorskip("numpy")
GIT = "a" * 40


@pytest.fixture(scope="module")
def full():
    return bank._grid()


def test_frozen_grid_has_the_six_contrasts_in_every_cell(full, monkeypatch):
    examples, checks = full
    assert len(examples) == 2160
    assert checks["texts"] == 360
    assert Counter(e.line.label for e in examples) == dict(on=360, off=360, reject=1440)
    assert (
        len({(e.voice, e.line.group, e.line.role, e.profile) for e in examples}) == 2160
    )
    for e in examples:
        assert e.pause_ms == (0, 0, 0, 160, 320, 480)[(e.line.group + 2 * e.voice) % 6]
        assert e.seed == 520000 + 2 * (60 * e.voice + e.line.group) + int(
            e.profile == "far"
        )
    monkeypatch.setattr(bank.text, "grid", lambda: (examples[::-1], checks))
    with pytest.raises(Invalid, match="wla2_grid"):
        bank._grid()


@pytest.fixture
def trial(tmp_path, monkeypatch, full):
    # One complete group, all voices and pauses dictated by that group.
    examples = tuple(e for e in full[0] if e.line.group == 0)
    checks = {"texts": 6}
    monkeypatch.setattr(bank.text, "grid", lambda: (examples, checks))
    monkeypatch.setattr(bank.text, "ROWS", len(examples))
    monkeypatch.setattr(bank, "GRID", sha(encode([e.identity() for e in examples])))
    monkeypatch.setattr(bank, "CHECKS", sha(encode(checks)))
    root = tmp_path.resolve()
    root.chmod(0o700)
    voices = root / "assets" / "voices"
    voices.mkdir(mode=0o700, parents=True)
    vp = bank.vp
    pins = {}
    for name in vp.name_controls.voice_hashes():
        raw = name.encode()
        path = voices / name
        path.write_bytes(raw)
        path.chmod(0o600)
        pins[name] = sha(raw)
    monkeypatch.setattr(vp.name_controls, "voice_hashes", lambda: pins)
    monkeypatch.setattr(vp, "VOICES", vp.fingerprint(pins))
    monkeypatch.setattr(
        bank.exp, "version", lambda cmd: GIT if "rev-parse" in cmd else ""
    )
    monkeypatch.setattr(vp, "version", lambda key: vp.PINS.get(key, "1.18.1"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    monkeypatch.setenv("NEXA_SYNTH_TEST", "hidden")
    state = SimpleNamespace(
        root=root,
        voices=voices,
        out=root / "wla2-pcm1",
        examples=examples,
        loaded=[],
        calls=[],
    )

    def loader(paths, spec):
        assert set(paths) == set(pins) and spec in bank.text.VOICES
        assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
        assert os.environ["HF_HUB_OFFLINE"] == "1"
        assert "NEXA_SYNTH_TEST" not in os.environ
        state.loaded.append(spec)
        voice = bank.text.VOICES.index(spec)

        def render(phrase):
            state.calls.append((voice, phrase))
            dry = np.zeros(5120 + len(phrase), dtype="f4")
            dry[:64] = (
                np.frombuffer(sha(encode([voice, phrase])).encode(), dtype="u1") / 1024
            )
            return dry

        return render

    def mix(spoken, background, seed, profile, pause):
        assert background is None
        signal = np.pad(spoken, vp.MARGIN)
        signal[0] = (seed - 520000 + 1) / 32768
        return signal, dict(
            onset=vp.MARGIN, end=vp.MARGIN + len(spoken), pause_ms=pause
        )

    monkeypatch.setattr(vp.contrast, "voice", loader)
    monkeypatch.setattr(vp.corpus, "mix", mix)
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(disable_telemetry_events=lambda: None),
    )
    state.args = ["--root", str(root), "--voices", str(voices), "--out", str(state.out)]
    return state


def test_all_2160_pairs_match_in_memory(trial, full):
    examples, _ = full
    first = {}

    class Replica:
        def __truediv__(self, name):
            @contextmanager
            def writer(mode):
                assert mode == "xb"
                with BytesIO() as stream:
                    yield stream
                    if self.compare:
                        assert first.pop(name) == stream.getvalue()
                    else:
                        assert name not in first
                        first[name] = stream.getvalue()

            return SimpleNamespace(open=writer)

    replica = Replica()
    with bank._offline():
        paths, _ = bank._assets(trial.voices)
        replica.compare = False
        rows = bank.vp.synthesize(replica, paths, examples, {})
        assert len(first) == len(set(first.values())) == 2160
        assert list(first) == [e.key + ".s16le" for e in examples]
        assert rows == [
            bank.vp.record(e, body)
            for e, body in zip(examples, first.values(), strict=True)
        ]
        replica.compare = True
        assert bank.vp.synthesize(replica, paths, examples, {}) == rows
    assert not first and len(trial.calls) == 3240


def test_exact_replicas_and_reader_without_synthesis(trial, monkeypatch, capsys):
    t = trial
    old = os.environ.copy()
    assert bank.main(t.args) == 0
    assert old == os.environ
    first = capsys.readouterr().out.strip()
    assert first == sha((t.out / "run.json").read_bytes())
    second = t.root / "wla2-pcm2"
    assert bank.run(t.root, t.voices, second) == first
    assert t.loaded == list(bank.text.VOICES) * 2
    assert len(t.calls) == 2 * sum(1 + bool(e.pause_ms) for e in t.examples[::2])
    assert len(list(t.out.iterdir())) == 37
    for folder in (t.out, second):
        assert stat.S_IMODE(folder.stat().st_mode) == 0o700
        for file in folder.iterdir():
            assert stat.S_IMODE(file.stat().st_mode) == 0o600
            assert file.read_bytes() == (t.out / file.name).read_bytes()
    t.voices.rename(t.voices.with_name("unavailable"))
    monkeypatch.setattr(bank.vp, "producer", lambda: pytest.fail("queried packages"))
    monkeypatch.setattr(bank.vp, "synthesize", lambda *a: pytest.fail("synthesized"))
    assert bank.main(t.args + ["--verify", first]) == 0
    assert capsys.readouterr().out.strip() == first
    # A downstream consumer can use the sealed bank under its own commit.
    monkeypatch.setattr(
        bank.exp, "version", lambda *_: pytest.fail("required reader Git")
    )
    clips = bank.verified(t.root, t.out, first, GIT)
    assert type(clips) is tuple
    assert [e for e, _ in clips] == sorted(t.examples, key=lambda e: e.key)
    assert len(set(pcm for _, pcm in clips)) == 36
    for e, pcm in clips:
        assert type(pcm) is bytes and pcm == (t.out / (e.key + ".s16le")).read_bytes()
        assert int.from_bytes(pcm[:2], "little") == e.seed - 520000 + 1


@pytest.fixture
def saved(trial):
    t = trial
    t.pin = bank.run(t.root, t.voices, t.out)
    t.report = t.out / "run.json"
    t.body = json.loads(t.report.read_bytes())
    t.clip = t.out / (t.body["rows"][0]["id"] + ".s16le")
    return t


@pytest.mark.parametrize(
    "fault",
    ["seal", "git", "foreign", "missing", "link", "mode", "extra", "flip", "overlong"],
)
def test_reject_wrong_replica_or_pcm(saved, fault):
    t = saved
    producer = GIT
    if fault == "seal":
        t.pin = "0" * 64
    elif fault == "git":
        producer = "f" * 40
    elif fault == "foreign":
        t.out = t.out.rename(t.root / "wla2-pcm3")
    elif fault == "missing":
        t.clip.unlink()
    elif fault == "link":
        os.link(t.clip, t.root / "alias")
    elif fault == "mode":
        t.clip.chmod(0o644)
    elif fault == "extra":
        (t.out / "aux").touch()
    elif fault == "flip":
        t.clip.write_bytes(b"\0\0" + t.clip.read_bytes()[2:])
    elif fault == "overlong":
        t.clip.write_bytes(bytes(2 * bank.vp.HIGH + 2))
    with pytest.raises(Invalid):
        bank.verified(t.root, t.out, t.pin, producer)


@pytest.mark.parametrize(
    "fault",
    [
        "source",
        "scope",
        "mix",
        "label",
        "order",
        "type",
        "voice",
        "field",
        "version",
        "identical",
        "length",
    ],
)
def test_reject_resealed_inconsistent_rows(saved, fault):
    t = saved
    body = t.body
    rows = body["rows"]
    row = rows[0]
    if fault == "source":
        body["source"]["runners"]["polarity_corpus.py"] = "0" * 64
    elif fault == "scope":
        body["production_authorized"] = True
    elif fault == "mix":
        row["seed"] += 1
    elif fault == "label":
        row["label"] = "off" if row["label"] != "off" else "on"
    elif fault == "order":
        rows.reverse()
    elif fault == "type":
        row["samples"] = float(row["samples"])
    elif fault == "voice":
        body["voices"].clear()
    elif fault == "field":
        row["unused"] = True
    elif fault == "version":
        body["producer"]["versions"]["onnxruntime"] = "0.0.1"
    elif fault in ("identical", "length"):
        sibling = next(
            r
            for r in rows[1:]
            if r["role"] == row["role"] and r["voice"] == row["voice"]
        )
        pcm = (t.out / (sibling["id"] + ".s16le")).read_bytes()
        if fault == "length":
            pcm += b"\0\0"
        t.clip.write_bytes(pcm)
        row.update(samples=len(pcm) // 2, pcm_s16le_sha256=sha(pcm))
    raw = encode(body)
    t.report.write_bytes(raw)
    expected = {
        "identical": "wla2_unique",
        "length": "wla2_pair",
        "version": "unexpected_producer",
    }
    with pytest.raises(Invalid, match=expected.get(fault, "wla2_changed")):
        bank.verified(t.root, t.out, sha(raw), GIT)


@pytest.mark.parametrize(
    "fault", ["voice", "perms", "protocol", "occupied", "drift", "failed"]
)
def test_no_partial_or_disclosing_publication(trial, monkeypatch, capsys, fault):
    t = trial
    asset = next(t.voices.iterdir())
    if fault == "voice":
        asset.write_bytes(b"altered")
    elif fault == "perms":
        asset.chmod(0o644)
    elif fault == "protocol":
        monkeypatch.setattr(bank, "PLAN", "0" * 64)
    elif fault == "occupied":
        t.out.mkdir(mode=0o700)
    else:
        original = bank.vp.synthesize

        def alter(*args):
            result = original(*args)
            if fault == "failed":
                raise RuntimeError("synthetic_detail")
            instant = asset.stat().st_mtime_ns + 2_000_000_000
            os.utime(asset, ns=(instant, instant))
            return result

        monkeypatch.setattr(bank.vp, "synthesize", alter)
    before = os.environ.copy()
    assert bank.main(t.args) == 2
    assert os.environ == before
    captured = capsys.readouterr()
    assert captured.err == "wla2_invalid\n" and not captured.out
    assert not list(t.root.glob(".ac7-*"))
    if fault == "occupied":
        assert t.out.is_dir() and not list(t.out.iterdir())
    else:
        assert not t.out.exists()
    assert bool(t.loaded) == (fault in ("drift", "failed"))


def test_reader_checks_exact_sha_and_shape_before_consumption(saved):
    t = saved
    for bad_pin in (None, "", "0" * 63, t.pin.upper()):
        with pytest.raises(Invalid, match="wla2_pins"):
            bank.verified(t.root, t.out, bad_pin, GIT)
    for body in (b"{}", b'{"producer":null}', b'{"x":1,"x":2}'):
        t.report.write_bytes(body)
        with pytest.raises(Invalid, match="wla2_report"):
            bank.run(t.root, t.voices, t.out, sha(body))


def test_no_alternative_voice_directory(trial):
    with pytest.raises(Invalid, match="wla2_voice_location"):
        bank.run(trial.root, trial.root / "other", trial.out)
    assert not trial.loaded and not trial.out.exists()
