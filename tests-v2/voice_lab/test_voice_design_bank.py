"""VD54-D. Fabricated native ledgers and numeric arrays only."""

import json
import os
import wave

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import voice_design_bank as bank
import voice_design_mix as mixer
import voice_design_run as native


def _write(path, body):
    path.write_bytes(body)
    path.chmod(0o600)
    return sha(body)


def _make(root, order, *, varied=False):
    folder = native._path(root, order)
    folder.mkdir(mode=0o700)
    reverse = order == "reverse"
    rows = []
    for c in native.assignments(order):
        raw, stop = b"", [1, native.EOS]
        if c["id"] == "vd54-v0-00" or (varied and c["id"] <= "vd54-v0-06"):
            i = int(c["id"][-2:])
            frames = 119 if i in (4, 5) else 1
            x = np.full(frames * native.STEP, 0.125, dtype="<f4")
            stop = [frames + 1, native.EOS]
            if i == 1 and reverse:
                x[:400] *= -1
            if i == 2 and reverse:
                x.fill(0)
            if i == 3:
                x.fill(0.00001)
            if i == 4:
                stop[1] = 123 + int(reverse)
            if i == 6 and reverse:
                x *= 2
            raw = x.tobytes()
            _write(folder / (c["id"] + ".f32"), raw)
        cost = dict(wall_ns=10 + int(reverse), cpu_ns=20, peak_kib=128)
        rows.append(native._row(c, raw, stop, cost))
    body = encode(dict(**native.recipe(order), load_ns=100, rows=rows))
    return _write(folder / bank.INDEX, body)


@pytest.fixture
def root(tmp_path):
    path = tmp_path.resolve()
    path.chmod(0o700)
    return path


@pytest.fixture
def pins(root):
    return tuple(_make(root, order) for order in native.PASSES)


def test_two_passes_canonical_pcm_and_all_failures(root):
    pins = tuple(_make(root, k, varied=True) for k in native.PASSES)
    pin = bank.build(root, *pins)
    folder = root / bank.FOLDER
    raw = (folder / bank.INDEX).read_bytes()
    assert sha(raw) == pin
    doc = json.loads(raw)
    assert doc["native_indices"] == dict(zip(native.PASSES, pins, strict=True))
    assert b'"text"' not in raw and b'"instruction"' not in raw
    assert doc["counts"] == dict(
        slots=480,
        native_diverged=4,
        pairs=dict(both=8, one=2, neither=230, pcm_diverged=2, status_changed=2),
        status=dict(ok=18, truncated=4, vd54_no_activity=4, silent=454),
        tail_shortened=4,
    )
    rows = bank.load(root, *pins, pin)
    assert len(rows) == len(doc["rows"]) == 480
    inputs = {
        order: native.load(root, p, order)
        for order, p in zip(native.PASSES, pins, strict=True)
    }
    for i, (case, order, profile, samples, marks) in enumerate(rows):
        assert order == native.PASSES[i // 240] and profile == mixer.PROFILES[i % 2]
        c, x = inputs[order][i % 240 // 2]
        assert c == case
        assert doc["rows"][i] == dict(id=c["id"], order=order, marks=marks)
        if marks["status"] != "ok":
            assert samples is marks["wav"] is marks["sha256"] is None
            assert marks["pcm_diverged"] is marks["tail_shortened"] is None
            continue
        expected, info = mixer.mix(c, x, profile)
        assert info.items() <= marks.items()
        assert samples.dtype == np.float32 and np.array_equal(expected, samples)
        path = folder / marks["wav"]
        assert path.name == f"{order}-{c['id']}-{profile}.wav"
        assert sha(path.read_bytes()) == marks["sha256"]
        with wave.open(str(path), "rb") as reader:
            assert reader.getparams()[:4] == (1, 2, 16000, len(samples))
            assert sha(reader.readframes(len(samples))) == marks["pcm_sha256"]
    assert rows[0][-1]["native_diverged"] is False  # Cost alone changed.
    assert rows[2][-1]["pcm_diverged"] is rows[242][-1]["pcm_diverged"] is True
    assert rows[4][-1]["status_changed"] and rows[4][-1]["pcm_diverged"] is None
    assert rows[244][-1]["raw_samples"] == native.STEP and rows[244][3] is None
    assert rows[6][-1]["native_status"] == "ok" and rows[6][3] is None
    assert rows[8][-1]["native_diverged"]  # Same bytes, different stop token.
    assert rows[12][-1]["native_diverged"] and not rows[12][-1]["pcm_diverged"]
    rows[0][0].clear()
    rows[0][-1]["stop"].clear()
    assert rows[1][0] and rows[1][-1]["stop"] and rows[240][0]


def test_create_once_verify_read_only_and_cli(root, pins, capsys):
    args = [str(root), "--forward", pins[0], "--reverse", pins[1]]
    assert bank.main(args) == 0
    folder = root / bank.FOLDER
    before = bank._snapshot(folder)
    pin = sha((folder / bank.INDEX).read_bytes())
    assert capsys.readouterr() == (pin + "\n", "")
    assert bank.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert bank.main(args) == 2
    assert capsys.readouterr() == ("", "VD54-D invalid\n")
    with pytest.raises(Invalid):
        bank.load(root, *pins, "1" * 64)
    with pytest.raises(Invalid):
        bank.load(root, *pins, None)
    assert before == bank._snapshot(folder)


def test_both_inputs_must_close_before_mixing(root, pins, monkeypatch):
    def forbidden(*_):
        pytest.fail("mix before checking both inputs")

    monkeypatch.setattr(mixer, "mix", forbidden)
    with pytest.raises(Invalid):
        bank.build(root, *pins, verify="f" * 64)
    for first, second in (pins[::-1], (pins[0], "0" * 64), (pins[0], "invalid")):
        with pytest.raises(Invalid):
            bank.build(root, first, second)
    index = native._path(root, "reverse") / bank.INDEX
    doc = json.loads(index.read_bytes())
    del doc["rows"][-1]["status"]
    with pytest.raises(Invalid):
        bank.build(root, pins[0], _write(index, encode(doc)))
    assert not (root / bank.FOLDER).exists()


@pytest.mark.parametrize("reason", ["vd54_no_baseband", "vd54_saturation"])
def test_closed_mix_failures_stay_in_denominator(root, pins, monkeypatch, reason):
    def fail(case, raw, profile):
        assert set(case) == {"seed"} and not raw.flags.writeable
        raise ValueError(reason)

    monkeypatch.setattr(mixer, "mix", fail)
    pin = bank.build(root, *pins)
    rows = bank.load(root, *pins, pin)
    assert len(rows) == 480 and all(x[3] is None for x in rows)
    assert sum(x[-1]["status"] == reason for x in rows) == 4


@pytest.mark.parametrize("damage", ["unknown", "fraction"])
def test_mix_integrity_is_not_a_generation_failure(root, pins, monkeypatch, damage):
    original = mixer.mix

    def damaged(*args):
        if damage == "unknown":
            raise ValueError("not an expected failure")
        x, marks = original(*args)
        i = np.argmax(x)
        x[i] = np.nextafter(x[i], np.float32(1))
        return x, marks

    monkeypatch.setattr(mixer, "mix", damaged)
    with pytest.raises(Invalid, match="vd54d_(unexpected_mix|pcm)"):
        bank.build(root, *pins)
    assert not (root / bank.FOLDER).exists()


@pytest.mark.parametrize(
    "damage",
    [
        "body",
        "header",
        "missing",
        "extra",
        "mode",
        "symlink",
        "hardlink",
        "source",
        "reversed",
        "marks",
        "counts",
        "inputs",
        "repinned",
    ],
)
def test_rebuild_catches_drift_even_if_repinned(root, pins, damage):
    pin = bank.build(root, *pins)
    folder = root / bank.FOLDER
    index = folder / bank.INDEX
    doc = json.loads(index.read_bytes())
    marks = doc["rows"][0]["marks"]
    path = folder / marks["wav"]
    if damage == "body":
        path.write_bytes(path.read_bytes()[:-2])
    elif damage == "header":
        path.write_bytes(b"XXXX" + path.read_bytes()[4:])
    elif damage == "missing":
        path.unlink()
    elif damage == "extra":
        _write(folder / "extra", b"extra")
    elif damage == "mode":
        path.chmod(0o644)
    elif damage in ("symlink", "hardlink"):
        target = root / "other"
        path.rename(target)
        (os.symlink if damage == "symlink" else os.link)(target, path)
    elif damage == "source":
        _write(native._path(root, "reverse") / "vd54-v0-00.f32", bytes(native.STEP * 4))
    else:
        if damage == "reversed":
            doc["rows"].reverse()
        elif damage == "counts":
            doc["counts"]["native_diverged"] = 1
        elif damage == "marks":
            marks["onset"] += 1
        elif damage == "inputs":
            doc["native_indices"]["reverse"] = pins[0]
        elif damage == "repinned":
            marks["sha256"] = _write(path, path.read_bytes()[:-2])
        pin = _write(index, encode(doc))
    with pytest.raises(Invalid):
        bank.load(root, *pins, pin)


@pytest.mark.parametrize("source", [True, False])
def test_same_byte_replacement_during_read_is_detected(root, pins, monkeypatch, source):
    pin = bank.build(root, *pins)
    folder = root / bank.FOLDER
    target = (
        native._path(root, "forward") / "vd54-v0-00.f32"
        if source
        else folder / "forward-vd54-v0-00-near.wav"
    )
    locked = bank.stage.locked
    replaced = False

    def replace(path, seal=None):
        nonlocal replaced
        data = locked(path, seal)
        if path == target and not replaced:
            replacement = root / "new"
            _write(replacement, data)
            replacement.replace(target)
            replaced = True
        return data

    monkeypatch.setattr(bank.stage, "locked", replace)
    with pytest.raises(Invalid, match="vd54d_changed"):
        bank.load(root, *pins, pin)
    assert replaced


def test_bank_pin_binds_native_receipt_even_when_pcm_is_identical(root, pins):
    pin = bank.build(root, *pins)
    index = native._path(root, "reverse") / bank.INDEX
    doc = json.loads(index.read_bytes())
    doc["load_ns"] += 1
    replacement = _write(index, encode(doc))
    with pytest.raises(Invalid, match="vd54d_rebuild"):
        bank.load(root, pins[0], replacement, pin)


def test_competing_publication_is_not_overwritten(root, pins, monkeypatch):
    original = bank.stage.store_new
    folder = root / bank.FOLDER

    def competing(base, out, files):
        out.mkdir(mode=0o700)
        _write(out / "existing", b"keep")
        original(base, out, files)

    monkeypatch.setattr(bank.stage, "store_new", competing)
    with pytest.raises(Invalid):
        bank.build(root, *pins)
    assert list(folder.iterdir()) == [folder / "existing"]
    assert (folder / "existing").read_bytes() == b"keep"
