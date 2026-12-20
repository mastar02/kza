"""Synthetic data only. No model or network in these tests."""

import json
import os

import numpy as np
import pytest

from experiment import Invalid
import fresh_synthesis as lab


def _audio(c):
    samples = np.zeros(lab.vd.STEP, dtype="<f4")
    samples[0] = (c["seed"] % 100 + 1) / 128
    return samples.tobytes(), [2, lab.vd.EOS]


def test_no_resampling_or_retry_after_truncation(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    # Exercise the staging/publish boundary with the genuine full schedule.
    calls = []

    def fake(c):
        calls.append(c["id"])
        if c["id"] == "vd86-v0-00":
            return b"", [1, lab.vd.EOS]
        if c["id"] == "vd86-v5-63":
            return _audio(c)[0] * (lab.vd.LIMIT - 1), [lab.vd.LIMIT, 17]
        return _audio(c)

    monkeypatch.setattr(lab.vd, "_model", lambda p: fake)
    monkeypatch.setattr(lab.vd, "check_files", lambda p: p)
    path = root / "qvd54-cpu.lock"
    path.write_bytes(b"test")
    path.chmod(0o600)
    monkeypatch.setattr(lab.vd, "ENV", lab.sha(b"test"))
    first, second = [lab.create(root, o) for o in lab.vd.PASSES]
    cases = lab.matrix.cases()
    ids = [c["id"] for c in cases]
    assert calls == ids + ids[::-1] and len(ids) == 384
    tape, pin = lab.paired(root, first, second)
    assert lab.vd.PIN.fullmatch(pin)
    assert [c for c, _ in tape] == cases
    assert [c["id"] for c, x in tape if x is None] == [ids[0], ids[-1]]
    assert all(
        x is None or not x.flags.writeable and x.tobytes() == _audio(c)[0]
        for c, x in tape
    )
    with pytest.raises(Invalid):
        lab.create(root, "forward")
    assert len(calls) == 768
    with pytest.raises(Invalid):
        lab.paired(root, second, first)


def _small(monkeypatch, root):
    root.chmod(0o700)
    cases = lab.matrix.cases()[:3]
    monkeypatch.setattr(lab, "ROWS", len(cases))
    monkeypatch.setattr(lab.matrix, "cases", lambda: cases)
    pin = lab.sha(lab.encode(cases))
    monkeypatch.setattr(lab.matrix, "MATRIX_SHA256", pin)
    monkeypatch.setattr(lab, "MATRIX", pin)
    for order in lab.vd.PASSES:
        recipe, series = lab._setup(order)
        out = lab._path(root, order)
        out.mkdir(mode=0o700)
        rows = []
        for c in series:
            raw, stop = _audio(c)
            rows.append(
                lab.vd._row(c, raw, stop, dict(wall_ns=1, cpu_ns=2, peak_kib=3))
            )
            lab.store.publish(out / (c["id"] + ".f32"), raw)
        blob = lab.encode(dict(**recipe, load_ns=5, rows=rows))
        lab.store.publish(out / "index.json", blob)
        yield out, lab.sha(blob)


@pytest.mark.parametrize(
    "variant",
    [
        "altered",
        "missing",
        "extra",
        "link",
        "changed_stop",
        "clock",
        "wrong_order",
        "recipe",
        "number",
        "silence",
        "cost",
        "foreign",
    ],
)
def test_receipts_are_bound_to_bytes_and_recipe(tmp_path, monkeypatch, variant):
    root = tmp_path.resolve()
    (out, first), (_, second) = _small(monkeypatch, root)
    assert len(lab.paired(root, first, second)[0]) == 3
    path = out / "vd86-v0-00.f32"
    index = out / "index.json"
    if variant == "altered":
        path.write_bytes(b"x")
    elif variant == "missing":
        path.unlink()
    elif variant == "extra":
        (out / "x").touch()
    elif variant == "link":
        os.link(path, root / "linked")
    else:
        doc = json.loads(index.read_bytes())
        row = doc["rows"][0]
        if variant == "wrong_order":
            doc["rows"].reverse()
        elif variant == "recipe":
            doc["matrix"] = "1" * 64
        elif variant == "number":
            row["samples"] = True
        elif variant == "clock":
            doc["load_ns"] = 0
        elif variant == "cost":
            row["cost"]["wall_ns"] = False
        elif variant == "changed_stop":
            row["stop"][0] += 1
        elif variant == "silence":
            row["status"] = "silent"
        elif variant == "foreign":
            # Internally consistent replacement. Only the other arm detects it.
            raw, stop = _audio({"seed": 40})
            path.write_bytes(raw)
            doc["rows"][0] = lab.vd._row(row, raw, stop, row["cost"])
        data = lab.encode(doc)
        index.write_bytes(data)
        first = lab.sha(data)
    with pytest.raises(
        Invalid, match="vd86_disagreement" if variant == "foreign" else None
    ):
        lab.paired(root, first, second)


def test_no_extra_assignments(tmp_path, monkeypatch):
    with pytest.raises(Invalid):
        lab._setup("forward/..")
    monkeypatch.setattr(lab.matrix, "cases", lambda: [])
    with pytest.raises(Invalid):
        lab._setup("forward")
