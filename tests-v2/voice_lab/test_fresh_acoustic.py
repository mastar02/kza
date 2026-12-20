"""VD86-A. Use tiny artificial arrays and the full 384-row source contracts."""

import json
import os

import numpy as np
import pytest

from experiment import Invalid
import fresh_acoustic as lab
import fresh_synthesis as native
from hybrid_run import encode, sha
import profile_stage as store


@pytest.fixture
def root(tmp_path):
    path = tmp_path.resolve()
    path.chmod(0o700)
    return path


def _inputs(root, ids=("vd86-v0-00", "vd86-v1-63")):
    pins = []
    for k in lab.ORDERS:
        meta, cases = native._setup(k)
        dst = native._path(root, k)
        dst.mkdir(mode=0o700)
        rows = []
        for case in cases:
            raw = b""
            if case["id"] in ids:
                level = 0.08 if case["id"].endswith("-00") else 0.04
                raw = np.full(2 * native.vd.STEP, level, dtype="<f4").tobytes()
                store.publish(dst / (case["id"] + ".f32"), raw)
            rows.append(
                native.vd._row(
                    case,
                    raw,
                    [3 if raw else 1, native.vd.EOS],
                    dict(wall_ns=1, cpu_ns=2, peak_kib=3),
                )
            )
        blob = encode(dict(**meta, load_ns=1, rows=rows))
        store.publish(dst / lab.INDEX, blob)
        pins.append(sha(blob))
    return pins


@pytest.fixture
def installed(root):
    pins = _inputs(root)
    return (*pins, lab.prepare(root, *pins))


def test_both_schedules_have_no_answers_and_include_gaps(root, installed):
    out = root / lab.FOLDER
    index = json.loads(store.locked(out / lab.INDEX, installed[2]))
    rows = lab.load(root, *installed)
    assert len(rows) == index["counts"]["slots"] == 1536
    assert index["synthetic_only"] and not index["production_authorized_by_report"]
    assert not index["physical_actions_measured"]
    assert index["paired"] == native.paired(root, *installed[:2])[1]
    assert index["counts"]["status"] == {
        "ok": 7,
        "background_unavailable": 1,
        "native_unavailable": 1528,
    }
    ok = [0, 1, 2, 3, 508, 509, 511]
    assert [i for i, (_, _, a) in enumerate(rows) if a is not None] == ok
    assert index["counts"]["readable"] == len(ok)
    assert index["counts"]["skipped"] == 1536 - len(ok)
    assert index["rows"][510]["marks"]["status"] == "background_unavailable"
    assert index["rows"][2]["marks"]["background_id"] == "vd86-v1-63"
    for k, order in zip(lab.ORDERS, (ok, ok[::-1]), strict=True):
        body = store.locked(out / k / lab.MANIFEST, index["manifests"][k])
        assert len(body.splitlines()) == len(ok)
        for i, line in zip(order, body.splitlines(), strict=True):
            name = f"blind-vd86-{i:04d}"
            case, marks, pcm = rows[i]
            data = store.locked(out / k / (name + ".wav"), marks["sha256"])
            assert data[44:] == (pcm * 32768).astype("<i2").tobytes()
            assert not pcm.flags.writeable
            assert index["rows"][i] == dict(source=case["id"], id=name, marks=marks)
            assert json.loads(line) == dict(
                schema="nexa-synthetic-v1",
                split="blind",
                id=name,
                sha256=sha(data),
                samples=pcm.size,
            )
    assert lab.prepare(root, *installed) == installed[2]
    with pytest.raises(Invalid):
        lab.prepare(root, *installed[:2])


@pytest.mark.parametrize("bad", [-1, True, 1536, 3.0, "0", None])
def test_alias(bad):
    with pytest.raises(Invalid):
        lab.label(bad)


@pytest.mark.parametrize("where", ["first", "second", "pin", "order", "none"])
def test_no_creation_from_missing_or_untrusted_receipts(root, where):
    pins = _inputs(root)
    args = [*pins, "0" * 64]
    if where == "order":
        args = [*pins[::-1]]
    if where in ("first", "second"):
        args = pins[:]
        args[int(where == "second")] = "0" * 64
    if where == "none":
        args[-1] = None
    with pytest.raises(Invalid):
        (lab.load if where == "none" else lab.prepare)(root, *args)
    assert not (root / lab.FOLDER).exists()


@pytest.mark.parametrize(
    "change",
    [
        "forward",
        "reverse",
        "mode",
        "link",
        "hardlink",
        "manifest",
        "inventory",
        "source",
        "source_index",
        "pin",
        "resealed",
        "crossed",
        "race",
    ],
)
def test_every_file_is_bound_even_when_collecting_only_one_order(
    root, installed, monkeypatch, change
):
    out = root / lab.FOLDER
    folder = out / "reverse"
    wav = "blind-vd86-0000.wav"
    path = folder / wav
    first, second, pin = installed
    if change in lab.ORDERS:
        p = out / change / wav
        p.write_bytes(p.read_bytes()[:-1] + b"x")
    if change == "mode":
        path.chmod(0o640)
    if change in ("link", "hardlink"):
        path.unlink()
        if change == "link":
            path.symlink_to(out / "forward" / wav)
        else:
            os.link(out / "forward" / wav, path)
    if change == "manifest":
        (folder / lab.MANIFEST).write_bytes(
            (out / "forward" / lab.MANIFEST).read_bytes()
        )
    if change == "inventory":
        store.publish(out / "forward" / "extra", b"x")
    if change == "source":
        (native._path(root, "reverse") / "vd86-v0-00.f32").write_bytes(b"x")
    if change == "source_index":
        (native._path(root, "forward") / lab.INDEX).write_bytes(b"{}")
    if change == "pin":
        pin = "1" * 64
    if change == "resealed":
        obj = json.loads((out / lab.INDEX).read_bytes())
        obj["rows"][2]["marks"]["onset"] += 1
        data = encode(obj)
        (out / lab.INDEX).write_bytes(data)
        pin = sha(data)
    if change == "crossed":
        first, second = second, first
    if change == "race":
        orig = lab._materialize

        def replaced(*args):
            result = orig(*args)
            other = folder / "other"
            store.publish(other, path.read_bytes())
            other.replace(path)
            return result

        monkeypatch.setattr(lab, "_materialize", replaced)
    with pytest.raises(Invalid):
        lab.load(root, first, second, pin)


def test_recheck_early_outputs_before_publication(root, monkeypatch):
    pins = _inputs(root)
    orig = store.publish

    def stale(path, body):
        orig(path, body)
        if path.name == lab.INDEX:
            (path.parent / "forward" / "blind-vd86-0000.wav").write_bytes(b"x")

    monkeypatch.setattr(store, "publish", stale)
    with pytest.raises(Invalid):
        lab.prepare(root, *pins)
    assert not (root / lab.FOLDER).exists()
    assert not list(root.glob(".ac7-*"))


def test_all_failures_are_retained_and_cli_checks_both_inputs(root, capsys):
    f, r = _inputs(root, ())
    args = [str(root), "--forward", f, "--reverse", r]
    assert lab.main(args) == 0
    pin = capsys.readouterr().out.strip()
    assert native.vd.PIN.fullmatch(pin)
    assert lab.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr().out.strip() == pin
    slots = lab.load(root, f, r, pin)
    assert len(slots) == 1536 and all(s[-1] is None for s in slots)
    for k in lab.ORDERS:
        assert store.private(root / lab.FOLDER / k / lab.MANIFEST).st_size == 0
    assert lab.main([*args, "--verify", "0" * 64]) == 2
    assert capsys.readouterr().err.strip() == "VD86-A invalid"
