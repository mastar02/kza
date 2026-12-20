"""VN99-E. Exercise the real cache writer and verifier on tiny synthetic matrices."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from experiment import Invalid
import fresh_encoder as lab
from hybrid_run import encode, sha
import test_fresh_intervals as intervals

BASE = "1" * 64
F = 1280


def _inventory():
    def wave(v, n):
        raw = np.full(n * F, v / 32768, dtype="<f4").tobytes()
        return np.frombuffer(raw, dtype="<f4")

    x, y = wave(1, 16), wave(-5, 6)
    a, b = sha(x), sha(y)
    rows = [
        dict(slot=i, key=None, native=None, short=None, pause=None) for i in range(1536)
    ]
    rows[0].update(
        key=sha(np.concatenate((y, x))),
        native=dict(key=a, start=6 * F, end=22 * F, closed=None),
        short=dict(key=b, start=0, end=6 * F, closed=False),
    )
    rows[-1].update(key=b, pause=dict(key=b, start=0, end=6 * F, closed=True))
    overlap = dict(
        scheduled=1536,
        present=dict(native=1, short=1, pause=1),
        missing_positions=list(range(1, 1535)),
        activity_source="ft97_native_silero",
        independent_validation=False,
        wla2=dict(training=4320),
    )
    return {a: x, b: y}, rows, overlap


@pytest.fixture
def backend(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(lab.project, "_source", lambda: {"git": "a" * 40})
    monkeypatch.setattr(lab.gpu, "_packages", lambda: {"versions": {"test": "1"}})
    monkeypatch.setattr(lab.gpu, "_environment", lambda: None)
    monkeypatch.setattr(lab.gpu.si, "weights", Mock(return_value={"file": 5}))
    monkeypatch.setattr(
        lab.shutil, "disk_usage", lambda _: SimpleNamespace(free=30 << 30)
    )
    model = SimpleNamespace(
        model=SimpleNamespace(n_mels=128),
        feature_extractor=SimpleNamespace(hop_length=160),
    )
    sample = [3000, 62, 18]
    state = dict(before=[6100, 60, 0], ready=sample, load_ms=10.1)
    monkeypatch.setattr(lab.gpu, "_model", Mock(return_value=(model, state)))
    monkeypatch.setattr(lab.gpu, "_sample", Mock(return_value=sample))
    monkeypatch.setattr(lab.cache, "SIZE", 8)
    monkeypatch.setattr(lab.cache, "SHAPE", (2, 2))
    features = np.full((2, 2), 0.25, dtype="<f2").tobytes()
    monkeypatch.setattr(lab.cache, "matrix", Mock(return_value=features))
    return root


@pytest.fixture
def device(backend, monkeypatch):
    load = Mock(side_effect=lambda root, pin: _inventory())
    monkeypatch.setattr(lab.inputs, "load", load)
    return backend


bank = intervals.bank
inventory = intervals.inventory


def test_from_ft97_sparse_receipt_to_immutable_matrices(backend, inventory):
    root, baseline, scope = inventory
    pcm, rows, overlap = lab.inputs.inputs(root, scope)
    assert rows[1]["native"]["end"] == 80000 + F
    assert len(pcm) < sum(overlap["present"].values())
    seal = lab.run(root, baseline)
    keys, pins, spec = lab.authenticated(root, baseline, seal)
    assert keys == list(pcm)
    assert spec["unique"] == len(pcm) == len(pins)
    assert spec["layout"] == sha(encode(rows)) and spec["overlap"] == overlap
    assert len(overlap["missing_positions"]) == 1529
    assert lab.cache.matrix.call_count == len(keys)


@pytest.mark.parametrize("count", [1, 10, 11, 4279])
def test_inventory_dependent_telemetry(count):
    stats = [3200, 65, 0]
    obj = dict(
        unique=count,
        load=dict(before=[6000, 60, 0], ready=stats, load_ms=1),
        samples=[[i, stats] for i in (*range(0, count, 10), count)],
        pins=[BASE] * count,
        latency_ns=[1] * count,
        resources=dict(wall_ns=count, cpu_ns=1, peak_rss_kib=1),
    )
    assert lab._check(obj, dict(unique=count)) == obj["pins"]
    obj["samples"].pop()
    with pytest.raises(Invalid, match="vn99e_measurements"):
        lab._check(obj, dict(unique=count))


def test_encode_and_cpu_verification_of_every_position(device, capsys, monkeypatch):
    root = device
    folder = root / lab.ASSETS
    header = folder / lab.cache.HEADER
    real = lab.cache._rows

    def noisy(*a):
        print("progress")
        return real(*a)

    monkeypatch.setattr(lab.cache, "_rows", noisy)
    assert lab.main([str(root), BASE]) == 0
    raw = header.read_bytes()
    pin = sha(raw)
    assert capsys.readouterr() == (pin + "\n", "")
    assert lab.inputs.load.call_count == 2
    assert all(a.args == (root, BASE) for a in lab.inputs.load.call_args_list)
    pcm, rows, overlap = _inventory()
    assert [sha(c.args[1]) for c in lab.cache.matrix.call_args_list] == list(pcm)
    assert lab.gpu.si.weights.call_count == 2 and lab.gpu._sample.call_count == 2
    before = lab.bank._snapshot(folder)
    for fn in (lab.gpu._model, lab.gpu.si.weights, lab.gpu._sample, lab.cache.matrix):
        fn.side_effect = AssertionError("unexpected GPU or encoder access")
    keys, pins, expected = lab.authenticated(root, BASE, pin)
    assert keys == list(pcm) and pins == [sha(lab.cache.matrix.return_value)] * 2
    assert expected["schema"] == "vn99-encoder-v1" and expected["unique"] == 2
    assert expected["baseline"] == BASE and expected["source"] == {"git": "a" * 40}
    assert expected["layout"] == sha(encode(rows)) and expected["order"] == sha(
        encode(keys)
    )
    assert expected["overlap"] == overlap and b"slot" not in raw
    assert (
        expected["synthetic_only"] and not expected["production_authorized_by_report"]
    )
    assert (
        not expected["independent_validation"]
        and not expected["physical_actions_measured"]
    )
    assert lab.inputs.load.call_count == 4
    assert lab.main([str(root), BASE, "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    for args in (
        [],
        ["--verify", pin, "--verify", pin],
        ["--verify", "2" * 64],
        ["--verify", "bad"],
    ):
        assert lab.main([str(root), BASE, *args]) == 1
        assert capsys.readouterr() == ("", "")
    assert lab.bank._snapshot(folder) == before and header.read_bytes() == raw


@pytest.mark.parametrize(
    "fault",
    [
        "order",
        "slot",
        "length",
        "missing",
        "mutable",
        "hash",
        "extra",
        "blank",
        "over_limit",
        "raw_id",
        "borrowed",
        "closure",
        "absent",
        "profile",
        "count",
        "source",
        "independence",
        "duplicate",
    ],
)
def test_inventory_rejected_before_gpu(device, fault):
    pcm, rows, overlap = _inventory()
    a, b = pcm
    if fault == "order":
        pcm[a] = pcm.pop(a)
    elif fault == "slot":
        rows[0]["slot"] = False
    elif fault == "length":
        rows[0]["native"]["end"] += F
    elif fault == "missing":
        del pcm[b]
    elif fault == "mutable":
        pcm[b] = pcm[b].copy()
    elif fault == "hash":
        pcm[a] = pcm[b]
    elif fault == "extra":
        pcm["9" * 64] = pcm[b]
    elif fault == "blank":
        pcm.clear()
    elif fault == "over_limit":
        pcm = {sha(encode(i)): pcm[b] for i in range(4280)}
    elif fault == "raw_id":
        rows[0]["id"] = "not-allowed"
    elif fault == "borrowed":
        rows[1]["pause"] = rows[-1]["pause"]
    elif fault == "closure":
        rows[0]["short"]["closed"] = 0
    elif fault == "absent":
        overlap["missing_positions"].pop()
    elif fault == "profile":
        rows[-1]["pause"] = None
    elif fault == "count":
        rows.pop()
    elif fault == "source":
        overlap["activity_source"] = "test"
    elif fault == "independence":
        overlap["independent_validation"] = True
    else:
        rows[1]["slot"] = 0
    lab.inputs.load.side_effect = [(pcm, rows, overlap)]
    with pytest.raises(Invalid):
        lab.run(device, BASE)
    lab.gpu._model.assert_not_called()
    assert not list(device.iterdir())


@pytest.mark.parametrize(
    "fault",
    [
        "header",
        "wrong_input",
        "authority",
        "order",
        "layout",
        "overlap",
        "extra",
        "missing",
        "mode",
        "symlink",
        "corrupt",
        "truncated",
        "nan",
        "thermal",
        "telemetry",
        "timing",
        "pin",
        "length",
        "budget",
        "source",
        "baseline",
    ],
)
def test_signed_tampering(device, fault):
    seal = lab.run(device, BASE)
    folder = device / lab.ASSETS
    header = folder / lab.cache.HEADER
    path = folder / lab.cache._key(1)
    raw = header.read_bytes()
    obj = json.loads(raw)
    baseline = BASE
    if fault == "extra":
        lab.publish(folder / "extra.bin", b"x")
    elif fault == "missing":
        path.unlink()
    elif fault == "mode":
        path.chmod(0o644)
    elif fault == "symlink":
        path.unlink()
        path.symlink_to(folder / lab.cache._key(0))
    elif fault == "corrupt":
        path.write_bytes(b"X" * 8)
    elif fault in ("nan", "truncated"):
        path.write_bytes(
            np.full((2, 2), np.nan, dtype="<f2").tobytes() if fault == "nan" else b"0"
        )
        obj["pins"][1] = sha(path.read_bytes())
    elif fault == "wrong_input":
        baseline = "2" * 64
    elif fault == "authority":
        obj["independent_validation"] = True
    elif fault in ("order", "layout", "baseline"):
        obj[fault] = "c" * 64
    elif fault == "source":
        obj["source"]["git"] = "b" * 40
    elif fault == "overlap":
        obj["overlap"]["wla2"]["training"] -= 1
    elif fault == "thermal":
        obj["samples"][-1][1][1] = 79
    elif fault == "telemetry":
        obj["samples"][0][0] = False
    elif fault == "timing":
        obj["resources"]["wall_ns"] = 1
    elif fault == "budget":
        obj["load"]["before"][0] = 4095
    elif fault == "pin":
        obj["pins"][1] = "z" * 64
    elif fault == "length":
        obj["latency_ns"].pop()
    blob = encode(obj) + (b" " if fault == "header" else b"")
    if blob != raw:
        header.write_bytes(blob)
        seal = sha(blob)
    with pytest.raises(Invalid):
        lab.authenticated(device, baseline, seal)


@pytest.mark.parametrize(
    "fault",
    [
        "reserve",
        "late_reserve",
        "source",
        "layout",
        "overlap",
        "weights",
        "mel",
        "failure",
    ],
)
def test_no_partial_commit_on_drift(device, monkeypatch, fault):
    if fault in ("reserve", "late_reserve"):
        free = lab.RESERVE + 2 * lab.cache.SIZE
        monkeypatch.setattr(
            lab.shutil,
            "disk_usage",
            Mock(
                side_effect=[
                    SimpleNamespace(free=free + int(fault == "late_reserve")),
                    SimpleNamespace(free=lab.RESERVE),
                ]
            ),
        )
    elif fault == "source":
        monkeypatch.setattr(
            lab.project, "_source", Mock(side_effect=[{"git": x * 40} for x in "aabb"])
        )
    elif fault in ("layout", "overlap"):
        again = _inventory()
        if fault == "layout":
            again[1][-1]["pause"]["closed"] = False
        else:
            again[2]["wla2"]["training"] -= 1
        lab.inputs.load.side_effect = [_inventory(), again]
    elif fault == "weights":
        lab.gpu.si.weights.side_effect = [{"file": 5}, {"file": 9}]
    elif fault == "mel":
        lab.gpu._model.return_value[0].model.n_mels = 80
    else:
        lab.cache.matrix.side_effect = [
            lab.cache.matrix.return_value,
            Invalid("synthetic_failure"),
        ]
    with pytest.raises(Invalid):
        lab.run(device, BASE)
    if fault == "reserve":
        lab.gpu._model.assert_not_called()
    assert not list(device.iterdir())


def test_replacing_checked_features_during_second_inventory_is_detected(device):
    seal = lab.run(device, BASE)
    folder = device / lab.ASSETS
    path = folder / lab.cache._key(0)
    calls = 0

    def restore(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            spare = folder / "spare"
            lab.publish(spare, path.read_bytes())
            spare.replace(path)
        return _inventory()

    lab.inputs.load.side_effect = restore
    with pytest.raises(Invalid, match="vn99e_drift"):
        lab.authenticated(device, BASE, seal)
