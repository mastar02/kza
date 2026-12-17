"""WLA3. Reject incomplete feature schedules and stale or replaced matrices."""

import os
from unittest.mock import Mock

import numpy as np
import pytest

import whisper_lateral_cache as enc
from experiment import Invalid
from hybrid_run import encode, sha


@pytest.fixture
def receipt(monkeypatch):
    monkeypatch.setattr(enc, "N", 2)
    monkeypatch.setattr(enc.cache, "SHAPE", (2, 2))
    monkeypatch.setattr(enc.cache, "SIZE", 8)
    data = [np.full(4, i, dtype="<f2").tobytes() for i in range(2)]
    before = [5555, 65, 6]
    after = [3150, 68, 50]
    expected = dict(synthetic_only=True, shape=(2, 2), acquisition="a" * 40)
    body = dict(
        **expected,
        pins=list(map(sha, data)),
        latency_ns=[150, 170],
        load=dict(before=before, ready=after, load_ms=1.5),
        samples=[[0, after], [2, after]],
        resources=dict(wall_ns=326, cpu_ns=96, peak_rss_kib=8),
    )
    return expected, body, data


def _install(root, header, data):
    root.chmod(0o700)
    raw = encode(header)
    enc.publish(root / enc.cache.HEADER, raw)
    for i, b in enumerate(data):
        enc.publish(root / enc.cache._key(i), b)
    return sha(raw)


@pytest.mark.parametrize("full", [False, True])
def test_private_sealed_schedule(tmp_path, receipt, full):
    meta, body, data = receipt
    root = tmp_path.resolve()
    pin = _install(root, body, data)
    assert enc._inspect(root, pin, meta, full=full) == body["pins"]


@pytest.mark.parametrize(
    "issue",
    [
        "file",
        "wrong_count",
        "duplicate",
        "extra",
        "wrong_header",
        "no_pin",
        "bool_time",
        "sum",
        "empty",
        "telemetry",
        "load",
        "short",
        "nonfinite",
        "synthetic",
        "rows",
        "symlink",
        "wrong_file",
        "permissions",
        "cache_key",
    ],
)
def test_resealed_receipt_cannot_hide_bad_evidence(tmp_path, receipt, issue):
    meta, body, data = receipt
    root = tmp_path.resolve()
    if issue == "wrong_count":
        body["latency_ns"].pop()
    elif issue == "duplicate":
        data[1] = data[0]
    elif issue == "extra":
        body["extra"] = 1
    elif issue == "bool_time":
        body["latency_ns"][0] = True
    elif issue == "sum":
        body["resources"]["wall_ns"] = 319
    elif issue == "empty":
        body["resources"]["peak_rss_kib"] = 0
    elif issue == "telemetry":
        body["samples"][1][0] = 1
    elif issue == "load":
        body["load"]["before"][0] = 4040
    elif issue == "short":
        data[1] = data[1][:-2]
    elif issue == "nonfinite":
        data[1] = np.array([1, 2, 3, np.nan], dtype="<f2").tobytes()
    elif issue == "synthetic":
        body["synthetic_only"] = 1
    elif issue == "rows":
        body.pop("pins")
    if issue != "rows":
        body["pins"] = list(map(sha, data))
    if issue == "no_pin":
        body["pins"][0] = "0" * 63
    pin = _install(root, body, data)
    f = root / enc.cache._key(0)
    if issue == "file":
        (root / "extra").touch()
    elif issue == "wrong_header":
        pin = "0" * 64
    elif issue == "permissions":
        f.chmod(0o640)
    elif issue == "wrong_file":
        f.write_bytes(data[1])
    elif issue == "symlink":
        f.unlink()
        f.symlink_to(root / enc.cache._key(1))
    elif issue == "cache_key":
        os.rename(f, root / "other")
    with pytest.raises(Invalid):
        enc._inspect(root, pin, meta, full=True)


def test_cache_changes_between_the_two_scans(tmp_path, monkeypatch, receipt):
    meta, body, data = receipt
    root = tmp_path.resolve()
    pin = _install(root, body, data)
    orig = enc.cache.fetch

    def replace(folder, pins, i):
        value = orig(folder, pins, i)
        if i == 1:
            f = folder / enc.cache._key(0)
            f.unlink()
            enc.publish(f, data[0])
        return value

    monkeypatch.setattr(enc.cache, "fetch", replace)
    with pytest.raises(Invalid, match="wla3_changed"):
        enc._inspect(root, pin, meta, full=True)


def test_catalog_refuses_changed_acquisition(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    raw = b"example"
    monkeypatch.setattr(enc.gr, "source", Mock(side_effect=[{"n": 1}, {"n": 2}]))
    monkeypatch.setattr(enc.gr, "inventory", Mock())
    monkeypatch.setattr(enc.gr, "INTERVALS", sha(raw))
    monkeypatch.setattr(enc.inputs, "catalog", Mock(return_value=raw))
    with pytest.raises(Invalid, match="wla3_catalog"):
        enc.extract(root)
    assert not (root / enc.CATALOG).exists()


def test_catalog_check_never_recreates_inputs(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    raw = b"intervals"
    monkeypatch.setattr(enc.gr, "source", Mock(return_value={"n": 1}))
    monkeypatch.setattr(enc.gr, "inventory", Mock())
    monkeypatch.setattr(enc.gr, "INTERVALS", sha(raw))
    monkeypatch.setattr(enc.inputs, "catalog", Mock(return_value=raw))
    with pytest.raises(Invalid):
        enc.extract(root, verify=True)
    assert enc.extract(root) == sha(raw)
    assert enc.extract(root, verify=True) == sha(raw)
    with pytest.raises(FileExistsError):
        enc.extract(root)
