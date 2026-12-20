"""FT57-BR doubles. Use fake scores and sealed local files only."""

from copy import deepcopy
import json
from unittest.mock import patch

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from test_boundary_trace import _manifest
from test_causal_reads import measure
import transfer_pass as b


@pytest.fixture
def lab(tmp_path, monkeypatch):
    cases, proof = b.bank.fj._matrix(
        [row for split in b.bank.fj.SPLITS for row in _manifest(split)]
    )
    monkeypatch.setattr(b.bank.journey, "MATRIX", proof["matrix_sha256"])
    engine = {"name": "rnnte"}
    monkeypatch.setattr(b, "CONTEXT", {"rnnte": sha(encode(engine))})
    pcm = {}
    cols = {}
    for i, (k, n) in enumerate((("short", 7), ("pause", 24))):
        key = b.vd._add(pcm, np.zeros(n * 1280, dtype="<f4"))
        view = [[] for _ in cases]
        view[i] = [dict(start=0, end=n * 1280, closed=not i, key=key)]
        cols[k] = view
    data = cases, pcm, cols
    monkeypatch.setattr(b.vd, "_runtime", lambda *_: engine)
    monkeypatch.setattr(b.vd, "_infer", lambda root, name, waves: measure(waves))
    monkeypatch.setattr(b, "_source", lambda: {"inventory": {"git": b.PRODUCER}})
    return tmp_path.resolve(), data


def test_full_pass_and_reverse_preserve_the_first_read(lab, monkeypatch):
    root, data = lab
    monkeypatch.setattr(b, "_rebuild", lambda *_: data)
    run = measure(data[1])
    run["passes"][1][1]["read"].update(status="ok", text="Nexa, apagá la luz")
    with patch.object(b.vd, "_infer", return_value=run) as infer:
        seal = b.run(root, "rnnte")
        infer.assert_called_once_with(root, "rnnte", data[1])
    with (
        patch.object(b.vd, "_infer") as decoder,
        patch.object(b.vd, "_runtime") as model,
    ):
        assert seal == b.run(root, "rnnte", seal)
        decoder.assert_not_called()
        model.assert_not_called()
    out = root / "ft57br-rnnte"
    index = json.loads((out / "index.json").read_bytes())
    assert index["summary"]["divergent"] == 1
    assert not index["physical_actions_measured"]
    assert not index["production_authorized_by_report"]
    assert index["count"] == 2
    assert len(index["files"]) == 5
    assert (out / "forward-short.json").read_bytes() != (
        out / "reverse-short.json"
    ).read_bytes()
    (out / "reverse-pause.json").write_bytes(b"{}")
    with pytest.raises(Invalid):
        b.run(root, "rnnte", seal)


@pytest.mark.parametrize(
    "flaw", ["order", "drop", "unknown", "write", "hash", "timing"]
)
def test_input_and_measurement_are_bound_together(lab, flaw):
    _, data = lab
    pcm, cols = data[1:]
    m = measure(pcm)
    if flaw == "order":
        m["passes"][1].reverse()
    if flaw == "drop":
        cols["short"][0].clear()
    if flaw == "unknown":
        cols["pause"][1][0]["key"] = "0" * 64
    if flaw == "write":
        next(iter(pcm.values())).flags.writeable = True
    if flaw == "hash":
        arr = next(iter(pcm.values()))
        arr.flags.writeable = True
        arr[0] = 0.5
        arr.flags.writeable = False
    if flaw == "timing":
        m["passes"][1][0]["wall_ns"] = False
    with pytest.raises(Invalid):
        b._outputs({}, "rnnte", {}, data, m)


def test_recomputed_columns_include_every_closure_flag(lab, monkeypatch):
    root, data = lab
    cases, pcm, columns = data
    ledger = b.bank._ledger(cases)
    scores = [[] for _ in cases]
    source = b._source()
    files = b.bank._files(cases, scores, pcm, columns, source["inventory"], ledger)
    b.stage.store_new(root, root / b.bank.FOLDER, files)
    monkeypatch.setattr(b, "INVENTORY", sha(files["index.json"]))
    monkeypatch.setattr(b.bank.journey, "bank", lambda root: cases)
    monkeypatch.setattr(b.bank, "_views", lambda *_: (scores, pcm, columns))
    assert b._rebuild(root, source)[2] == columns
    changed = deepcopy(source)
    changed["inventory"]["git"] = "0" * 40
    with pytest.raises(Invalid):
        b._rebuild(root, changed)
    columns["pause"][1][0]["closed"] = True
    with pytest.raises(Invalid):
        b._rebuild(root, source)


def test_no_publication_on_drift_or_engine_mismatch(lab, monkeypatch):
    root, data = lab
    monkeypatch.setattr(b, "_rebuild", lambda *_: data)
    with (
        patch.object(b.vd, "_runtime", return_value={}),
        patch.object(b.vd, "_infer") as infer,
        pytest.raises(Invalid),
    ):
        b.run(root, "rnnte")
    infer.assert_not_called()
    with (
        patch.object(b, "_source", side_effect=[{"one": 1}, {"two": 2}]),
        pytest.raises(Invalid),
    ):
        b.run(root, "rnnte")
    assert not (root / "ft57br-rnnte").exists()


def test_no_fallback_to_inference_on_bad_receipt(lab, capsys):
    root, _ = lab
    with patch.object(b.vd, "_infer") as infer:
        assert b.main([str(root), "--name", "rnnte", "--verify", "invalid"]) == 2
        infer.assert_not_called()
    result = capsys.readouterr()
    assert result.out == "" and result.err == '{"error":"ft57br_invalid"}\n'
