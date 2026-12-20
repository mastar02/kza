"""VD54-B. No network, generator or voice data in these tests."""

import json
import os

import numpy as np
import pytest

import voice_design_run as run
from experiment import Invalid


def _signal(i):
    out = np.zeros(run.STEP, dtype="<f4")
    out[1] = (i + 1) / 128
    return out.tobytes()


def test_clock_and_stop():
    x = _signal(0)
    assert run.measure(x, [2, run.EOS])["status"] == "ok"
    assert run.measure(bytes(len(x)), [2, run.EOS])["status"] == "silent"
    raw = x * (run.LIMIT - 1)
    assert run.measure(raw, [run.LIMIT, 127])["status"] == "truncated"
    assert run.measure(raw, [run.LIMIT, run.EOS])["status"] == "ok"


@pytest.mark.parametrize(
    "stop", [[1, run.EOS], [2, -1], [2, False], [2, 1], [2, 3072], None]
)
def test_invalid_generation(stop):
    with pytest.raises(Invalid):
        run.measure(_signal(0), stop)


@pytest.mark.parametrize(
    "raw", [b"bad", np.full(run.STEP, np.inf, dtype="<f4").tobytes()]
)
def test_bad_audio(raw):
    with pytest.raises(Invalid):
        run.measure(raw, [2, run.EOS])


def _make(tmp, order):
    folder = run._path(tmp, order)
    folder.mkdir(mode=0o700)
    rows = []
    for c in run.assignments(order):
        raw = _signal(c["seed"] % 100)
        code = [2, run.EOS]
        if c["id"] == "vd54-v1-01":
            raw = b""
            code = [1, run.EOS]
        else:
            path = folder / (c["id"] + ".f32")
            path.write_bytes(raw)
            path.chmod(0o600)
        rows.append(run._row(c, raw, code, dict(wall_ns=10, cpu_ns=20, peak_kib=128)))
    blob = run.encode(dict(**run.recipe(order), load_ns=100, rows=rows))
    f = folder / "index.json"
    f.write_bytes(blob)
    f.chmod(0o600)
    return folder, run.sha(blob)


def test_anchor_to_first_pass_and_keep_failed_slots(tmp_path):
    tmp_path.chmod(0o700)
    for order in run.PASSES:
        _, pin = _make(tmp_path, order)
        rows = run.load(tmp_path, pin, order)
        assert len(rows) == 120 and rows[41][1] is None
        for c, (r, signal) in zip(run.assignments("forward"), rows, strict=True):
            assert c == r
            if c["id"] != "vd54-v1-01":
                assert signal.tobytes() == _signal(c["seed"] % 100)


@pytest.mark.parametrize(
    "case",
    ["extra", "wav", "link", "metadata", "order", "pin", "status", "cost", "swap"],
)
def test_no_silent_substitution(tmp_path, case):
    tmp_path.chmod(0o700)
    d, pin = _make(tmp_path, "forward")
    path = d / "vd54-v0-00.f32"
    f = d / "index.json"
    if case == "extra":
        (d / "x").touch()
    elif case == "wav":
        path.write_bytes(_signal(1))
    elif case == "link":
        link = tmp_path / "other"
        os.rename(path, link)
        path.symlink_to(link)
    elif case == "pin":
        pin = "0" * 64
    else:
        doc = json.loads(f.read_bytes())
        if case == "metadata":
            doc["synthetic_only"] = False
        if case == "order":
            doc["order"] = "reverse"
        if case == "status":
            doc["rows"][0]["status"] = "truncated"
        if case == "cost":
            doc["rows"][0]["cost"]["cpu_ns"] = True
        if case == "swap":
            doc["rows"].reverse()
        f.write_bytes(run.encode(doc))
        pin = run.sha(f.read_bytes())
    with pytest.raises(Invalid):
        run.load(tmp_path, pin)
