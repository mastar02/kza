"""VD54-E. Numeric fixtures only, with the actual D bank and no Rust process."""

import json
import os
import wave

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from test_voice_design_bank import _make, _write
import voice_design_adapter as adapter
import voice_design_bank as bank
import voice_design_run as native


@pytest.fixture
def root(tmp_path):
    path = tmp_path.resolve()
    path.chmod(0o700)
    return path


def _bank(root, varied=False):
    pins = tuple(_make(root, order, varied=varied) for order in native.PASSES)
    return *pins, bank.build(root, *pins)


@pytest.fixture
def ready(root):
    pins = _bank(root)
    return *pins, adapter.prepare(root, *pins)


def test_exact_blind_contract_in_both_orders_including_gaps(root):
    pins = _bank(root, varied=True)
    original = bank.load(root, *pins)
    pin = adapter.prepare(root, *pins)
    folder = root / adapter.FOLDER
    blob = (folder / adapter.INDEX).read_bytes()
    assert pin == sha(blob)
    index = json.loads(blob)
    assert index["native_indices"] == dict(forward=pins[0], reverse=pins[1])
    assert index["bank"] == pins[2]
    assert index["counts"] == dict(
        slots=480,
        readable=18,
        skipped=462,
        status=dict(ok=18, truncated=4, vd54_no_activity=4, silent=454),
    )
    assert len(index["rows"]) == 480
    aliases = [f"blind-vd54-{i:03d}" for i in range(480)]
    assert [adapter.label(i) for i in range(480)] == aliases
    for order in ("forward", "reverse"):
        path = folder / order
        manifest = (path / "manifest.jsonl").read_bytes()
        assert sha(manifest) == index["manifests"][order]
        rows = adapter.load(root, *pins, pin, order)
        assert len(rows) == 480
        lines = []
        for j, (case, synthesis, profile, x, marks) in enumerate(rows):
            i = j if order == "forward" else 479 - j
            c, s, p, expected, m = original[i]
            assert (case, synthesis, profile, marks) == (c, s, p, m)
            assert index["rows"][i] == dict(
                slot=i,
                id=aliases[i],
                status=m["status"],
                native_status=m["native_status"],
                samples=m["samples"],
                sha256=m["sha256"],
                pcm_sha256=m["pcm_sha256"],
            )
            wav = path / (aliases[i] + ".wav")
            if expected is None:
                assert x is None and not wav.exists()
                continue
            assert np.array_equal(x, expected)
            assert wav.read_bytes() == (root / bank.FOLDER / m["wav"]).read_bytes()
            with wave.open(str(wav), "rb") as stream:
                assert stream.getparams()[:4] == (1, 2, 16000, x.size)
                pcm = stream.readframes(x.size)
            assert x.size % 1280 == 0 and sha(pcm) == m["pcm_sha256"]
            assert np.array_equal(np.frombuffer(pcm, "<i2") / 32768, x)
            lines.append(
                encode(
                    dict(
                        schema="nexa-synthetic-v1",
                        split="blind",
                        id=aliases[i],
                        samples=x.size,
                        sha256=sha(wav.read_bytes()),
                    )
                )
            )
        assert manifest == b"".join(lines)
        assert len(list(path.iterdir())) == 19
    assert (folder / "reverse/manifest.jsonl").read_bytes() == b"".join(
        reversed(
            (folder / "forward/manifest.jsonl").read_bytes().splitlines(keepends=True)
        )
    )


@pytest.mark.parametrize("i", [-1, 480, 1.0, True, "0", None])
def test_slot_is_a_bounded_integer(i):
    with pytest.raises(Invalid):
        adapter.label(i)


def test_missing_output_in_verify_never_creates_d_or_e(root):
    pins = tuple(_make(root, order) for order in native.PASSES)
    seal = "1" * 64
    with pytest.raises(Invalid):
        bank.build(root, *pins, verify=seal)
    with pytest.raises(Invalid):
        bank.load(root, *pins, seal)
    assert not (root / bank.FOLDER).exists()
    b = bank.build(root, *pins)
    with pytest.raises(Invalid):
        adapter.prepare(root, *pins, b, verify=seal)
    for pin in (seal, None):
        with pytest.raises(Invalid):
            adapter.load(root, *pins, b, pin)
    assert not (root / adapter.FOLDER).exists()


def test_all_failed_preserves_positions_with_two_empty_manifests(root):
    pins = []
    for order in native.PASSES:
        folder = native._path(root, order)
        folder.mkdir(mode=0o700)
        rows = [
            native._row(c, b"", [1, native.EOS], dict(wall_ns=1, cpu_ns=1, peak_kib=1))
            for c in native.assignments(order)
        ]
        pins.append(
            _write(
                folder / bank.INDEX,
                encode(dict(**native.recipe(order), load_ns=1, rows=rows)),
            )
        )
    b = bank.build(root, *pins)
    e = adapter.prepare(root, *pins, b)
    rows = adapter.load(root, *pins, b, e)
    assert len(rows) == 480 and all(
        x is None and m["status"] == "silent" for *_, x, m in rows
    )
    for order in adapter.ORDERS:
        d = root / adapter.FOLDER / order
        assert list(d.iterdir()) == [d / adapter.MANIFEST]
        assert (d / adapter.MANIFEST).read_bytes() == b""
    (d / adapter.MANIFEST).write_bytes(b"\n")
    with pytest.raises(Invalid, match="vd54e_empty"):
        adapter.load(root, *pins, b, e)


def test_prepare_verify_cli_and_all_external_pins(root, capsys):
    f, r, b = _bank(root)
    args = [str(root), "--forward", f, "--reverse", r, "--bank", b]
    assert adapter.main(args) == 0
    out = root / adapter.FOLDER
    before = adapter._snapshot(out)
    e = sha((out / adapter.INDEX).read_bytes())
    assert capsys.readouterr() == (e + "\n", "")
    assert adapter.main([*args, "--verify", e]) == 0
    assert capsys.readouterr() == (e + "\n", "")
    assert adapter.main(args) == 2
    assert capsys.readouterr() == ("", "VD54-E invalid\n")
    for pins in ((r, f, b, e), (f, f, b, e), (f, r, e, e), (f, r, b, b), (f, r, b, "")):
        with pytest.raises(Invalid):
            adapter.load(root, *pins)
    for order in ("inverse", False, None):
        with pytest.raises(Invalid):
            adapter.load(root, f, r, b, e, order)
    assert before == adapter._snapshot(out)


@pytest.mark.parametrize(
    "damage",
    [
        "pcm",
        "header",
        "same_pcm_link",
        "symlink",
        "file_mode",
        "directory_mode",
        "extra",
        "extra_order",
        "missing",
        "missing_order",
        "reordered",
        "duplicate",
        "semantic",
        "drop",
        "counts",
        "status",
        "repinned",
        "upstream",
        "native",
    ],
)
def test_reading_forward_still_authenticates_both_orders_and_sources(
    root, ready, damage
):
    f, r, b, e = ready
    folder = root / adapter.FOLDER
    index = folder / adapter.INDEX
    doc = json.loads(index.read_bytes())
    reverse = folder / "reverse"
    path = reverse / "blind-vd54-000.wav"
    manifest = reverse / adapter.MANIFEST
    if damage == "pcm":
        path.write_bytes(path.read_bytes()[:-2])
    elif damage == "header":
        path.write_bytes(b"xxxx" + path.read_bytes()[4:])
    elif damage in ("same_pcm_link", "symlink"):
        path.unlink()
        other = folder / "forward" / path.name
        (os.symlink if damage == "symlink" else os.link)(other, path)
    elif damage == "file_mode":
        manifest.chmod(0o644)
    elif damage == "directory_mode":
        reverse.chmod(0o755)
    elif damage == "extra":
        _write(reverse / "extra", b"extra")
    elif damage == "extra_order":
        (folder / "extra").mkdir(mode=0o700)
    elif damage == "missing":
        path.unlink()
    elif damage == "missing_order":
        reverse.rename(root / "moved")
    elif damage == "upstream":
        next((root / bank.FOLDER).glob("*.wav")).write_bytes(b"other")
    elif damage == "native":
        next(native._path(root, "reverse").glob("*.f32")).write_bytes(b"other")
    elif damage in ("counts", "status"):
        if damage == "counts":
            doc["counts"]["skipped"] -= 1
        else:
            doc["rows"][2]["status"] = "ok"
        e = _write(index, encode(doc))
    else:
        rows = [json.loads(line) for line in manifest.read_bytes().splitlines()]
        if damage == "reordered":
            rows.reverse()
        elif damage == "duplicate":
            rows[1] = rows[0]
        elif damage == "semantic":
            rows[-1]["expected"] = "forbidden"
        elif damage == "drop":
            rows.pop()
        elif damage == "repinned":
            digest = _write(path, path.read_bytes()[:-2])
            doc["rows"][0]["sha256"] = rows[-1]["sha256"] = digest
        body = b"".join(map(encode, rows))
        _write(manifest, body)
        if damage == "repinned":
            doc["manifests"]["reverse"] = sha(body)
            e = _write(index, encode(doc))
    with pytest.raises(Invalid):
        adapter.load(root, f, r, b, e)


@pytest.mark.parametrize("change", ["slots", "order", "samples", "missing"])
def test_no_partial_publication_from_damaged_return_value(root, monkeypatch, change):
    pins = _bank(root)
    original = bank.load
    before = set(root.iterdir())

    def corrupt(*args):
        rows = original(*args)
        if change == "slots":
            rows.pop()
        elif change == "order":
            rows.reverse()
        elif change == "samples":
            x = rows[0][3]
            x[0] = np.nextafter(x[0], np.float32(1))
        elif change == "missing":
            rows[0] = (*rows[0][:3], None, rows[0][-1])
        return rows

    monkeypatch.setattr(bank, "load", corrupt)
    with pytest.raises(Invalid):
        adapter.prepare(root, *pins)
    assert set(root.iterdir()) == before


@pytest.mark.parametrize("directory", ["forward", "reverse", "bank"])
def test_same_byte_replacement_is_detected_during_read(
    root, ready, monkeypatch, directory
):
    folder = root / adapter.FOLDER
    target = (
        next((root / bank.FOLDER).glob("*.wav"))
        if directory == "bank"
        else folder / directory / "blind-vd54-000.wav"
    )
    locked = adapter.stage.locked
    changed = False

    def replace(path, seal=None):
        nonlocal changed
        data = locked(path, seal)
        if path == target and not changed:
            tmp = root / "other"
            _write(tmp, data)
            tmp.replace(target)
            changed = True
        return data

    monkeypatch.setattr(adapter.stage, "locked", replace)
    with pytest.raises(Invalid, match="changed"):
        adapter.load(root, *ready)
    assert changed


def test_source_replaced_after_d_closes_cannot_publish_e(root, monkeypatch):
    pins = _bank(root)
    before = set(root.iterdir())
    source = native._path(root, "reverse") / bank.INDEX
    publish = adapter.stage.publish

    def replace(path, data):
        publish(path, data)
        if path.name == adapter.MANIFEST and path.parent.name == "reverse":
            replacement = root / "new"
            _write(replacement, source.read_bytes())
            replacement.replace(source)

    monkeypatch.setattr(adapter.stage, "publish", replace)
    with pytest.raises(Invalid, match="vd54e_changed"):
        adapter.prepare(root, *pins)
    assert set(root.iterdir()) == before
