"""WN5-X2. Public grids, deterministic doubles and isolated temporary outputs."""

from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
from io import BytesIO
from itertools import groupby
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import wake_complete_bank as bank
import wake_complete_bank_text as text


GIT = "b" * 40


@pytest.fixture(scope="module")
def grid():
    return text.grid()[0]


def test_group_order_pairs_and_audio_parameters_cannot_encode_the_label(grid):
    assert len(grid) == len({e.key for e in grid}) == 1728
    assert len({tuple(text.measure.words(e.line.text)) for e in grid}) == 864
    assert Counter(e.label for e in grid) == dict(on=288, off=288, reject=1152)
    assert Counter(
        (e.voice, e.role, e.profile, e.length_scale, e.pause_ms) for e in grid
    ) == {
        (v, role, p, rate, pause): 2
        for v in range(3)
        for role in text.ROLES
        for p in ("near", "far")
        for rate in (0.88, 1.0, 1.1)
        for pause in (0, 160, 320, 480)
    }
    rivals = Counter()
    for index, (_, rows) in enumerate(groupby(grid, key=lambda e: (e.voice, e.group))):
        v, g = divmod(index, 24)
        group = tuple(rows)
        near, far = group[::2], group[1::2]
        assert tuple(e.role for e in near) == text.ROLES
        assert Counter(e.direction for e in near[4:]) == {"on": 4, "off": 4}
        for a, b in zip(near, far, strict=True):
            assert a.line == b.line
            assert (a.profile, b.profile) == ("near", "far")
            assert a.voice == v and a.group == g
            assert (a.length_scale, a.pause_ms) == (
                (0.88, 1.0, 1.1)[(g // 4 + v) % 3],
                (0, 160, 320, 480)[(g + v) % 4],
            )
            assert (a.seed, b.seed) == (530000 + 2 * index, 530001 + 2 * index)
            assert a.label == (a.direction if a.role in text.ROLES[:4] else "reject")
            assert a.line.text == ", ".join(a.line.parts())
        by_role = {r.role: r for r in near}
        body = {r.role: r.line.text for r in near}
        assert body["payment"].replace("Nexa, ", "Nexa, a") == body["off"]
        name, other = body["rival"].split(", ", 1)
        ref = by_role["rival"].direction
        assert "Nexa, " + other == body[ref + "_polite"]
        rivals[v, name, ref] += 1
        assert body["quote"].endswith("“" + body[by_role["quote"].direction] + "”")
        assert body["negative"].startswith("Nexa, no ")
        assert body["state"].startswith("Nexa, ¿") and body["state"].endswith("?")
        for j, key in enumerate(
            ("past", "state", "negative", "retract", "continuation")
        ):
            assert by_role[key].direction == (
                "on" if (j + g + 2 * v) % 5 < 3 else "off"
            )
        if g == 2:
            # Check plural agreement in all three state templates.
            assert "las luces del cerco" in body["state"]
            assert any(s in body["state"] for s in ("están ", "quedaron "))
            assert any(
                s in body["state"] for s in ("prendidas", "encendidas", "apagadas")
            )
        assert any(w in body["past"].split() for w in ("apagó", "prendió", "encendió"))
        assert body["retract"].startswith(body[by_role["retract"].direction] + ", ")
        assert body["continuation"].startswith(
            body[by_role["continuation"].direction] + " "
        )
        assert body["continuation"].endswith("…")
    assert rivals == {
        (v, name, d): 2
        for v in range(3)
        for name in text.wla.RIVALS
        for d in ("on", "off")
    }


@pytest.mark.parametrize(
    "fault", ["prior", "accent", "reverse", "destination", "direction"]
)
def test_grid_rejects_reused_forms_or_drift(monkeypatch, fault):
    original = text._scripts
    if fault == "destination":
        targets, patterns = text._table()
        old = text.vp.contrasts.PAIRS[14][3]
        monkeypatch.setattr(text, "_table", lambda: ((old, *targets[1:]), patterns))
    else:

        def broken(*args):
            lines = list(original(*args))
            if args[:2] != (0, 0):
                yield from lines
                return
            if fault == "prior":
                lines[0] = replace(lines[0], text="NEXA, PRENDE LA LUZ!")
            elif fault == "accent":
                lines[0] = replace(
                    lines[0], text=lines[1].text.upper().replace("Á", "A")
                )
            elif fault == "reverse":
                lines.reverse()
            else:
                lines[4] = replace(lines[4], direction="off")
            yield from lines

        monkeypatch.setattr(text, "_scripts", broken)
    with pytest.raises(
        Invalid,
        match={
            "reverse": "wn5_inventory",
            "direction": "wn5_inventory",
            "destination": "wn5_destinations",
        }.get(fault, "wn5_text"),
    ):
        text.grid()


@pytest.fixture
def fake(monkeypatch):
    loads, calls = [], []

    def voice(paths, spec):
        assert (
            os.environ["CUDA_VISIBLE_DEVICES"] == ""
            and os.environ["HF_HUB_OFFLINE"] == "1"
        )
        assert "NEXA_TEST_PRIVATE" not in os.environ
        loads.append(spec)

        def speak(phrase):
            calls.append(sha(phrase.encode()))
            x = np.zeros(5167, dtype="<f4")
            x[:32] = (
                np.frombuffer(bytes.fromhex(sha(encode([phrase, spec]))), dtype="u1")
                / 512
            )
            return x

        return speak

    def mix(speech, background, seed, profile, pause_ms):
        assert background is None and profile in ("near", "far")
        x = np.pad(speech, 3840)
        x[0] = (seed - 530000 + 1) / 32768
        return x, dict(onset=3840, end=3840 + len(speech), pause_ms=pause_ms)

    monkeypatch.setattr(bank.vp.contrast, "voice", voice)
    monkeypatch.setattr(bank.vp.corpus, "mix", mix)
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(disable_telemetry_events=lambda: None),
    )
    monkeypatch.setenv("NEXA_TEST_PRIVATE", "private")
    return loads, calls


def test_every_signal_twice_with_the_same_order_and_no_saved_audio(fake, grid):
    class Memory:
        def __init__(self):
            self.pins = {}

        def __truediv__(self, name):
            @contextmanager
            def writer(mode):
                assert name not in self.pins and mode == "xb"
                with BytesIO() as f:
                    yield f
                    self.pins[name] = sha(f.getvalue())

            return SimpleNamespace(open=writer)

    a, b = Memory(), Memory()
    with bank.base._offline():
        left = bank._synthesize(a, {}, grid)
        right = bank._synthesize(b, {}, grid)
    assert left == right and a.pins == b.pins and len(set(a.pins.values())) == 1728
    assert list(a.pins) == [e.key + ".s16le" for e in grid]
    assert [r["pcm_s16le_sha256"] for r in left] == list(a.pins.values())
    loads, calls = fake
    assert (
        loads
        == [
            (*text.wla.VOICES[v][:2], (0.88, 1.0, 1.1)[(block + v) % 3])
            for v in range(3)
            for block in range(6)
        ]
        * 2
    )
    assert len(calls) == 2 * (216 + 648 * 2)
    assert all(
        "text" not in r
        and r["samples"]
        == 7680 + (5167 if not e.pause_ms else 2 * 5167 + e.pause_ms * 16)
        for r, e in zip(left, grid, strict=True)
    )


@pytest.fixture
def lab(tmp_path, grid, fake, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    voices = root / "assets" / "voices"
    voices.mkdir(mode=0o700, parents=True)
    pins = {}
    for name in bank.vp.name_controls.voice_hashes():
        p = voices / name
        p.write_bytes(name.encode())
        p.chmod(0o600)
        pins[name] = sha(name.encode())
    monkeypatch.setattr(bank.vp.name_controls, "voice_hashes", lambda: pins)
    monkeypatch.setattr(bank.vp, "VOICES", bank.vp.fingerprint(pins))
    monkeypatch.setattr(
        bank.vp, "version", lambda pkg: bank.vp.PINS.get(pkg, bank.SCIPY)
    )
    monkeypatch.setattr(
        bank.exp, "version", lambda cmd: GIT if "rev-parse" in cmd else ""
    )
    subset = grid[24:28]
    monkeypatch.setattr(text, "grid", lambda: (subset, dict(texts=2)))
    return SimpleNamespace(
        root=root,
        folders=tuple(root / n for n in bank.OUTPUTS),
        voices=voices,
        rows=subset,
    )


@pytest.fixture
def pair(lab):
    lab.pin = bank.run(lab.root, 1)
    assert bank.run(lab.root, 2) == lab.pin
    return lab


def test_verification_requires_both_copies_no_voice_and_no_external_banks(
    lab, capsys, monkeypatch
):
    args = ["--root", str(lab.root)]
    before = os.environ.copy()
    assert bank.main(args + ["--replica", "1"]) == 0
    pin = capsys.readouterr().out.strip()
    assert os.environ.copy() == before
    with pytest.raises(Invalid):
        bank.verified(lab.root, pin, GIT)
    assert bank.main(args + ["--replica", "2"]) == 0
    assert capsys.readouterr().out == pin + "\n"
    for opts in (
        ["--replica", "1"],
        ["--verify", pin],
        ["--verify", pin, "--producer", "secret"],
    ):
        assert bank.main(args + opts) == 2
        captured = capsys.readouterr()
        assert (captured.out, captured.err) == ("", "wn5_invalid\n")
    lab.voices.rename(lab.root / "unavailable")
    for obj, name in [
        (bank.vp, "producer"),
        (bank.wn2, "verified"),
        (bank.base, "verified"),
        (bank, "_synthesize"),
    ]:
        monkeypatch.setattr(obj, name, lambda *_: pytest.fail("unexpected access"))
    assert bank.main(args + ["--verify", pin, "--producer", GIT]) == 0
    assert capsys.readouterr().out == pin + "\n"
    clips = bank.verified(lab.root, pin, GIT)
    assert tuple(e for e, _ in clips) == lab.rows
    for e, pcm in clips:
        assert (
            type(pcm) is bytes
            and int.from_bytes(pcm[:2], "little") == e.seed - 530000 + 1
        )


def test_external_identity_and_replica_are_strict(pair):
    for pin, producer in [
        (None, GIT),
        (pair.pin, None),
        (False, GIT),
        ("a" * 64, GIT),
        (pair.pin, "c" * 40),
    ]:
        with pytest.raises(Invalid):
            bank.verified(pair.root, pin, producer)
    for replica in [True, False, 0, 3, 1.0, "2"]:
        with pytest.raises(Invalid, match="wn5_replica"):
            bank.run(pair.root, replica)


@pytest.mark.parametrize(
    "fault", ["link", "hardlink", "missing", "extra", "mode", "pcm", "report"]
)
def test_reject_one_damaged_replica(pair, fault):
    folder = pair.folders[1]
    p = folder / (pair.rows[0].key + ".s16le")
    if fault == "link":
        p.unlink()
        p.symlink_to(pair.folders[0] / p.name)
    elif fault == "hardlink":
        os.link(p, pair.root / "other")
    elif fault == "missing":
        p.unlink()
    elif fault == "extra":
        (folder / "foreign").touch()
    elif fault == "mode":
        p.chmod(0o644)
    elif fault == "pcm":
        p.write_bytes(b"x" + p.read_bytes()[1:])
    else:
        (folder / "run.json").write_bytes(b"{}\n")
    with pytest.raises(Invalid):
        bank.verified(pair.root, pair.pin, GIT)


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "producer",
        "pause",
        "speed",
        "role",
        "index_type",
        "source",
        "row",
        "duplicate",
        "padded",
        "length",
    ],
)
def test_even_two_resealed_replicas_must_match_the_recipe(pair, fault):
    manifest = json.loads((pair.folders[0] / "run.json").read_bytes())
    rows = manifest["rows"]
    if fault == "order":
        rows.reverse()
    elif fault == "producer":
        manifest["producer"]["versions"]["scipy"] = "1.18.0"
    elif fault == "pause":
        rows[0]["pause_ms"] = 0
    elif fault == "speed":
        rows[0]["length_scale"] = 1
    elif fault == "role":
        rows[0]["role"] = "negative"
    elif fault == "index_type":
        assert rows[0]["voice"] == 0
        rows[0]["voice"] = False
    elif fault == "source":
        manifest["source"]["plan_sha256"] = "c" * 64
    elif fault == "row":
        rows.pop()
    else:
        for i in range(1 if fault == "length" else 2):
            src = pair.rows[i if fault == "length" else i + 2]
            pcm = (pair.folders[0] / (src.key + ".s16le")).read_bytes()
            if fault != "duplicate":
                assert len(pcm) % 2560 not in (0, 2558)
                pcm += bytes(2)
            for folder in pair.folders:
                (folder / (pair.rows[i].key + ".s16le")).write_bytes(pcm)
            rows[i] = bank.vp.record(pair.rows[i], pcm)
    raw = encode(manifest)
    for folder in pair.folders:
        (folder / "run.json").write_bytes(raw)
    code = {
        "producer": "wn5_scipy",
        "duplicate": "wn5_duplicate",
        "padded": "wn5_duplicate",
        "length": "wn5_duration",
    }.get(fault, "wn5_changed")
    with pytest.raises(Invalid, match=code):
        bank.verified(pair.root, sha(raw), GIT)


def test_generation_failure_never_retries_a_voice_or_publishes_partial_output(
    lab, monkeypatch, capsys
):
    attempts = []

    def broken(paths, spec):
        attempts.append(spec)
        raise RuntimeError("private-provider-failure")

    monkeypatch.setattr(bank.vp.contrast, "voice", broken)
    assert bank.main(["--root", str(lab.root), "--replica", "1"]) == 2
    output = capsys.readouterr()
    assert (output.out, output.err) == ("", "wn5_invalid\n")
    assert len(attempts) == 1 and list(lab.root.iterdir()) == [lab.root / "assets"]


def test_a_bad_utterance_aborts_without_retry_even_after_a_complete_pair(
    lab, monkeypatch
):
    calls = []

    def broken(paths, spec):
        def speak(phrase):
            calls.append(sha(phrase.encode()))
            if len(calls) > 2:
                return np.zeros(5200, dtype="<f4")
            return np.full(5200, 0.1, dtype="<f4")

        return speak

    monkeypatch.setattr(bank.vp.contrast, "voice", broken)
    with pytest.raises(Invalid, match="invalid_speech"):
        bank.run(lab.root, 1)
    expected = (*lab.rows[0].line.parts(), lab.rows[2].line.parts()[0])
    assert calls == [sha(phrase.encode()) for phrase in expected]
    assert list(lab.root.iterdir()) == [lab.root / "assets"]
