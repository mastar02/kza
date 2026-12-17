"""BA15 fixtures use synthetic constants instead of a microphone or Piper models."""

from collections import Counter
from itertools import product
import json
import os
import stat
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import addressed_bank as a
import measure
import test_endpoint_reserve as toy
from experiment import Invalid
from hybrid_run import encode, sha

lab = toy.lab  # EA3 synthetic model files and strict CPU session doubles


def test_closed_grid_preserves_the_registered_script_for_every_voice_and_profile():
    assert sha(a.DOC.read_bytes()) == a.PROTOCOL
    assert sha(encode(a.recipe())) == a.RECIPE
    table = [
        [v.strip() for v in line.strip("|").split("|")]
        for line in a.DOC.read_text().splitlines()
        if line.startswith("| ") and line[2].isdigit()
    ]
    kinds = "request negated cancelled quoted confusable omitted".split()
    cases = list(a.grid())
    assert len(cases) == len({r["id"] for r in cases}) == 1152
    assert len({r["text"] for r in cases}) == 72
    assert Counter(r["category"] for r in cases) == dict.fromkeys(kinds, 192)
    assert Counter(r["expected"] for r in cases) == dict(
        off=64,
        on=32,
        room_off=16,
        room_on=16,
        yellow=16,
        forty=16,
        time=16,
        state=16,
        none=960,
    )
    for r, (v, i, p) in zip(cases, product(range(4), range(72), range(4)), strict=True):
        g, k = divmod(i, 12)
        key, label, request, negated = table[k]
        assert int(key) == k
        assert r["id"] == f"blind-{40 + v}-{i:03d}-{p}"
        assert (r["suite"], r["split"], r["room"]) == ("ba15", "blind", "escritorio")
        assert (r["voice_index"], r["item"], r["pair"]) == (v, i, k)
        assert (r["voice"], r["speaker"], r["length_scale"]) == a.ea.VOICES[v]
        assert r["voice_sha256"] == a.ea.pins()[r["voice"] + ".onnx"]
        assert r["voice_config_sha256"] == a.ea.pins()[r["voice"] + ".onnx.json"]
        assert r["recipe_sha256"] == a.RECIPE
        assert r["profile"] == ("near", "far", "pause", "overlap")[p]
        assert r["pause_ms"] == (560 if p == 2 and g != 5 else 0)
        assert r["seed"] == 202612171000 + v * 1000 + k * 10 + p
        assert r["category"] == kinds[g]
        assert r["expected"] == (label if not g else "none")
        assert r["request"] is (g == 0)
        assert r["action"] is (g == 0 and k < 10)
        assert r["named"] is (g < 3)
        assert (
            r["text"]
            == (
                "Nexa, " + request,
                "Nexa, " + negated,
                "Nexa, " + request + ", no, cancelá",
                "En la tele se escucha Nexa, " + request,
                ("Nexo, " if k % 2 else "Nexia, ") + request,
                request,
            )[g]
        )


@pytest.fixture
def synthetic(lab, monkeypatch):
    # The Mac test environment can lack SciPy. Keep corpus.mix and its
    # signal geometry, replacing only the noise color in that environment.
    try:
        __import__("scipy.signal")
    except ModuleNotFoundError:

        def identity(b, d, x):
            assert b == [1] and d == [1, -0.82]
            return x

        monkeypatch.setitem(
            sys.modules, "scipy.signal", SimpleNamespace(lfilter=identity)
        )
    monkeypatch.setattr(a, "RECIPE", sha(encode(a.recipe())))
    lab.out = lab.root / "ba15-bank-a"
    return lab


def test_every_wave_is_repeatable_with_the_same_synthetic_callbacks(synthetic):
    paths, _, _ = a._inputs(synthetic.root)
    expected = tuple(a.grid())

    def run():
        digests = []
        for case, (row, wav) in zip(expected, a.waves(paths), strict=True):
            a._check_row(case, row)
            a._check_wav(row, wav)
            measure.check_case(row["id"], row)
            digests.append((sha(encode(row)), sha(wav)))
        assert len({wav for _, wav in digests}) == len(expected)
        return digests

    first = run()
    assert synthetic.models == [a.VOICES[v][0] for v in (1, 0, 2, 1, 3, 2, 0, 3)]
    # 72 sentences + 4 prefixes + 24 additional suffixes + 1 program.
    assert len(synthetic.calls) == 4 * 101 and set(synthetic.calls.values()) == {1}
    assert first == run()
    assert set(synthetic.calls.values()) == {2}


def test_overlap_rotates_and_pause_does_not_split_a_cancellation(
    synthetic, monkeypatch
):
    paths, _, _ = a._inputs(synthetic.root)
    cases = tuple(c for c in a.grid() if c["item"] in (26, 62))
    monkeypatch.setattr(a, "_cases", lambda: cases)
    observed = []

    def capture(case, speech, media):
        v = case["voice_index"]

        def piece(i, text):
            return a.ea._piece(lambda x: toy.synth(i, x), text)

        main = "¿podés apagar la luz?"
        suffix = main + ", no, cancelá"
        if case["profile"] == "pause" and case["item"] == 26:
            left, right = piece(v, "Nexa"), piece(v, suffix)
            assert np.array_equal(speech, np.concatenate([left, np.zeros(8960), right]))
        else:
            text = main if case["item"] == 62 else "Nexa, " + suffix
            assert np.array_equal(speech, piece(v, text))
        if case["profile"] == "overlap":
            assert np.array_equal(media, piece((v + 1) % 4, a.PROGRAM))
        else:
            assert media is None
        observed.append(case["id"])

    monkeypatch.setattr(a, "_mix", capture)
    list(a.waves(paths))
    assert observed == [c["id"] for c in cases]


def test_little_endian_ties_and_prequantization_saturation_count(monkeypatch):
    levels = np.array(
        [-32768, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 32767.75, 32768], dtype=np.float32
    )
    marks = dict(onset=0, end=len(levels), samples=len(levels), clipped=2)
    monkeypatch.setattr(a.corpus, "mix", lambda *args: (levels / 32768, marks))
    case = next(a.grid())
    row, wav = a._mix(case, levels, None)
    assert row["clipped"] == 2
    assert np.frombuffer(wav, "<i2", offset=44).tolist() == [
        -32768,
        -2,
        -2,
        0,
        0,
        2,
        2,
        32767,
        32767,
    ]
    marks["clipped"] = 3
    with pytest.raises(Invalid, match="ba15_mix"):
        a._mix(case, levels, None)
    marks["clipped"] = 2
    levels[2] = np.nan
    with pytest.raises(Invalid, match="ba15_mix"):
        a._mix(case, levels, None)


@pytest.fixture
def small(synthetic, monkeypatch):
    # Exercise staging on a small slice. The complete 1,152-case contract
    # and both generations are checked separately in memory.
    original = a._cases

    def sample():
        return tuple(
            c for c in original() if c["voice_index"] == 3 and c["item"] in (26, 62)
        )

    monkeypatch.setattr(a, "_cases", sample)
    return synthetic


def test_cli_reopens_without_voices_or_synthesis_and_never_replaces(
    small, monkeypatch, capsys
):
    root, out = small.root, small.out
    pin = a.freeze(root, out)
    second = root / "ba15-bank-b"
    assert a.main([str(root), str(second)]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert stat.S_IMODE(out.stat().st_mode) == 0o700
    assert set(p.name for p in out.iterdir()) == set(p.name for p in second.iterdir())
    for p in out.iterdir():
        assert p.read_bytes() == (second / p.name).read_bytes()
        assert p.stat().st_nlink == 1 and stat.S_IMODE(p.stat().st_mode) == 0o600
    assert sha((out / "manifest.jsonl").read_bytes()) == pin
    monkeypatch.setattr(a, "_inputs", lambda *a: pytest.fail("reopened models"))
    monkeypatch.setattr(a, "waves", lambda *a: pytest.fail("regenerated"))
    args = [str(root), str(out)]
    assert a.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    for bad in (args, [*args, "--verify", "invalid"]):
        assert a.main(bad) == 1
        assert capsys.readouterr() == ("", "ba15_bank_failed\n")
    assert a.verify(root, out, pin) == pin


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("omission", "count"),
        ("repeat", "case"),
        ("omitted_pause", "case"),
        ("text", "case"),
        ("bool", "case"),
        ("order", "case"),
        ("onset", "geometry"),
        ("duration", "geometry"),
        ("shift", "span"),
        ("duplicate", "duplicate"),
        ("clip", "pcm"),
        ("extra", "case"),
        ("whitespace", "encoding"),
    ],
)
def test_resealed_mutation_fails_independently_of_manifest_pin(small, fault, reason):
    a.freeze(small.root, small.out)
    path = small.out / "manifest.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    if fault == "omission":
        rows.pop()
    elif fault == "repeat":
        rows[1] = rows[0]
    elif fault == "omitted_pause":
        rows[-2]["pause_ms"] = 560
    elif fault == "text":
        rows[0]["text"] = rows[0]["text"].removesuffix(", no, cancelá")
    elif fault == "bool":
        rows[0]["request"] = 0
    elif fault == "order":
        rows[1], rows[2] = rows[2], rows[1]
    elif fault == "onset":
        rows[0]["onset"] += 1
    elif fault == "duration":
        rows[0]["samples"] += 1280
    elif fault == "shift":
        # Keep the same frame count and the original waveform.
        rows[1]["end"] += -1 if rows[1]["end"] % 1280 == 0 else 1
    elif fault == "duplicate":
        rows[1]["sha256"] = rows[0]["sha256"]
    elif fault == "clip":
        rows[0]["clipped"] = 100
    elif fault == "extra":
        rows[0]["annotation"] = "unregistered"
    raw = b"".join(map(encode, rows))
    if fault == "whitespace":
        raw = b" " + raw
    path.write_bytes(raw)
    with pytest.raises(Invalid, match="ba15_" + reason):
        a.verify(small.root, small.out, sha(raw))


@pytest.mark.parametrize(
    "fault",
    ["extra", "missing", "drift", "link", "symlink", "mode", "header", "silent"],
)
def test_reject_changed_inventory_or_noncanonical_wave(small, fault):
    root, out = small.root, small.out
    pin = a.freeze(root, out)
    path = out / "manifest.jsonl"
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    p = out / (rows[0]["id"] + ".wav")
    if fault == "extra":
        (out / "extra.wav").write_bytes(b"")
    elif fault == "missing":
        p.unlink()
    elif fault == "link":
        os.link(p, root / "copy")
    elif fault == "symlink":
        p.rename(root / "wav")
        p.symlink_to(root / "wav")
    elif fault == "mode":
        p.chmod(0o644)
    elif fault == "drift":
        raw = p.read_bytes()
        p.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    else:
        data = bytearray(p.read_bytes())
        if fault == "header":
            data[24:28] = (8000).to_bytes(4, "little")
        else:
            data[44 : 44 + 2560] = bytes(2560)
        rows[0]["sha256"] = sha(data)
        p.write_bytes(data)
        raw = b"".join(map(encode, rows))
        path.write_bytes(raw)
        pin = sha(raw)
    with pytest.raises(Invalid):
        a.verify(root, out, pin)


@pytest.mark.parametrize(
    "fault", ["source", "plan", "assets", "partial", "rebind", "target", "path"]
)
def test_never_publish_failed_or_external_cases(small, monkeypatch, fault, capsys):
    root, out = small.root, small.out
    sentinel = root / "unrelated"
    sentinel.write_bytes(b"keep")
    if fault == "source":
        monkeypatch.setattr(a, "RECIPE", "b" * 64)
    elif fault == "plan":
        monkeypatch.setattr(a, "PROTOCOL", "c" * 64)
    elif fault == "assets":
        (root / "assets" / "voices" / next(iter(a.ea.pins()))).write_bytes(b"other")
    elif fault == "partial":
        original = a.waves

        def incomplete(paths):
            yield next(original(paths))
            raise RuntimeError("sensitive diagnostic")

        monkeypatch.setattr(a, "waves", incomplete)
    elif fault == "rebind":
        states = iter(["a", "b"])
        monkeypatch.setattr(a.exp, "source", lambda: next(states))
    elif fault == "target":
        out.symlink_to(sentinel)
    elif fault == "path":
        out = root / "other-folder"
    assert a.main([str(root), str(out)]) == 1
    assert capsys.readouterr() == ("", "ba15_bank_failed\n")
    assert sentinel.read_bytes() == b"keep"
    assert not list(root.glob(".ac7-*"))
    assert out.is_symlink() if fault == "target" else not out.exists()
