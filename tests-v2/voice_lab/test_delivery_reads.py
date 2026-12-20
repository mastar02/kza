"""Offline FT59 reader controls with fabricated data and reader receipts."""

from copy import deepcopy
import json
from unittest.mock import patch

import numpy as np
import pytest

import delivery_reads as runner
from experiment import Invalid
from hybrid_run import encode, sha
from test_boundary_trace import _manifest
from test_causal_reads import measure


@pytest.fixture
def demo(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    s = runner.scorer
    cases, info = s.fj._matrix([c for k in s.fj.SPLITS for c in _manifest(k)])
    monkeypatch.setattr(s.journey, "MATRIX", info["matrix_sha256"])
    pcm = {}
    ledger = dict.fromkeys(cases)
    baseline = {k: dict(first="test") for k in cases}
    monkeypatch.setattr(runner, "BASELINE", sha(encode(baseline)))
    for i in (0, 1, 2):
        key = runner.vd._add(pcm, np.full(1280 * (1 + i % 2), i % 2, dtype="<f4"))
        ledger[list(cases)[i]] = dict(
            key=key, begin=0, end=pcm[key].size, complete=False
        )
    data = cases, pcm, ledger, baseline
    monkeypatch.setattr(runner.bank, "load", lambda *_: data)
    engine = {"test": True}
    monkeypatch.setattr(runner, "CONTEXT", {"rnnte": sha(encode(engine))})
    monkeypatch.setattr(runner, "_source", lambda: {"version": 1})
    monkeypatch.setattr(runner.vd, "_runtime", lambda *_: engine)
    monkeypatch.setattr(runner.vd, "_infer", lambda *args: measure(args[-1]))
    return root, data


def test_fixed_schedule_is_not_a_list_of_real_requests():
    assert list(map(len, runner.SPECS)) == [1, 2, 13]
    assert len(set(p.split("=")[1] for g in runner.SPECS for p in g)) == 16
    for group in runner.SPECS:
        for item in group:
            name, digest = item.split("=")
            assert name.isalnum() and runner.vd.PINS.fullmatch(digest)


def test_preserves_every_wave_even_when_two_waves_use_one_clip(demo):
    root, (_, pcm, _, _) = demo
    run = measure(pcm)
    run["passes"][1][1]["read"].update(status="ok", text="Nexa, apagá la luz")
    with patch.object(runner.vd, "_infer", return_value=run) as infer:
        pin = runner.run(root, "rnnte")
        infer.assert_called_once_with(root, "rnnte", pcm)
    out = root / "ft59r-rnnte"
    index = json.loads((out / "index.json").read_bytes())
    assert index["count"] == 2 and index["delivered"] == 3
    assert index["summary"]["divergent"] == 1
    assert index["physical_actions_measured"] is False
    assert index["production_authorized_by_report"] is False

    def report(name):
        raw = (out / name).read_bytes()
        assert b"Nexa" not in raw
        return json.loads(raw)

    a, b = map(report, ("forward.json", "reverse.json"))
    assert a != b
    for x in a, b:
        assert x["request"]["scheduled"] == 222
        assert x["control"]["scheduled"] == 982
        assert x["reference"]["published"] == 3
        assert x["reference"]["published_score"]["n"] == 3
        assert x["off_literal"]["scheduled"] == 6
    with (
        patch.object(runner.vd, "_infer") as read,
        patch.object(runner.vd, "_runtime") as loader,
    ):
        assert runner.run(root, "rnnte", pin) == pin
        with pytest.raises(Invalid):
            runner.run(root, "rnnte")
        (out / "forward.json").write_bytes(b"{}")
        with pytest.raises(Invalid):
            runner.run(root, "rnnte", pin)
        read.assert_not_called()
        loader.assert_not_called()


@pytest.mark.parametrize(
    "flaw",
    [
        "shape",
        "writable",
        "bytes",
        "hash",
        "order",
        "ledger",
        "baseline",
        "source",
        "engine",
    ],
)
def test_invalid_inputs_never_publish(demo, monkeypatch, flaw):
    root, (_, pcm, ledger, base) = demo
    first, second = list(pcm)
    if flaw == "shape":
        pcm[first] = pcm[first].reshape(1, -1)
    if flaw == "writable":
        pcm[first].flags.writeable = True
    if flaw == "bytes":
        pcm[first].flags.writeable = True
        pcm[first][0] = 0.25
        pcm[first].flags.writeable = False
    if flaw == "hash":
        pcm[second] = pcm[first]
    if flaw == "order":
        pcm[first] = pcm.pop(first)
    if flaw == "ledger":
        ledger.pop(next(iter(ledger)))
    if flaw == "baseline":
        base.clear()
    if flaw == "source":
        versions = iter([{"version": 1}, {"version": 2}])
        monkeypatch.setattr(runner, "_source", lambda: next(versions))
    if flaw == "engine":
        monkeypatch.setattr(runner.vd, "_runtime", lambda *_: {"test": False})
    with pytest.raises(Invalid):
        runner.run(root, "rnnte")
    assert not (root / "ft59r-rnnte").exists()


def test_after_decode_drift_rejected_even_when_pcm_inventory_does_not_change(demo):
    root, data = demo
    changed = deepcopy(data[2])
    changed[next(iter(changed))]["complete"] = True
    with (
        patch.object(
            runner.bank, "load", side_effect=[data, (*data[:2], changed, data[-1])]
        ),
        pytest.raises(Invalid),
    ):
        runner.run(root, "rnnte")
    assert not (root / "ft59r-rnnte").exists()


@pytest.mark.parametrize(
    "field", ["engine", "source", "name", "ledger", "baseline", "files"]
)
def test_consistent_index_pin_does_not_authorize_changed_inputs(demo, field):
    root, _ = demo
    runner.run(root, "rnnte")
    out = root / "ft59r-rnnte"
    index = out / "index.json"
    before = json.loads(index.read_bytes())
    # Even an internally consistent digest cannot replace the fixed identity.
    before[field] = (
        dict(test=False)
        if field in ("engine", "source")
        else ({"passes.json": "b" * 64} if field == "files" else "b" * 64)
    )
    raw = encode(before)
    index.write_bytes(raw)
    with (
        patch.object(runner.vd, "_infer") as infer,
        patch.object(runner.vd, "_runtime") as runtime,
    ):
        with pytest.raises(Invalid):
            runner.run(root, "rnnte", sha(raw))
        infer.assert_not_called()
        runtime.assert_not_called()
    assert index.read_bytes() == raw


def test_failure_does_not_dump_inputs_or_load_model(demo, capsys):
    root, _ = demo
    with patch.object(runner.vd, "_runtime") as load:
        assert (
            runner.main([str(root), "--name", "rnnte", "--verify", "private text"]) == 2
        )
        load.assert_not_called()
    output = capsys.readouterr()
    assert not output.out and output.err.strip() == '{"error":"ft59r_invalid"}'
