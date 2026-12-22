"""Adversarial synthetic histories. No device, actual model, daemon or service."""

from copy import deepcopy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from test_continuity_twins import _voices, _workers
import continuity_twins as c
import warm_restart_twins as w
import warm_restart_run as r


def _set(monkeypatch, all_cases=False):
    workers = _workers(monkeypatch)[1]
    if all_cases:
        cases = c.validate(list(_voices()))
    else:
        cases = dict(list(c.waves(list(_voices())))[:3])
    cells, old = c.measure(cases, False, workers=workers)
    return (cases, cells, old), workers[1:]


def test_both_intervals_and_eight_frame_tail(monkeypatch):
    source, lane = _set(monkeypatch)
    cases, old, _ = source
    before = r.encode(old)
    cells, rows, counts = w.traverse(*source, False, workers=lane)
    assert before == r.encode(old)
    assert w.traverse(*source, True, workers=lane) == (cells, rows[::-1], counts)
    assert w.traverse(*source, True, saved=rows[::-1]) == (cells, rows[::-1], counts)
    assert w.traverse(*source, False, saved=rows) == (cells, rows, counts)
    assert len(rows[0]["26"]) == 2 and len(rows[1]["26"]) == 1
    assert counts["26"]["primary"] == dict(scored=44, crossed=44)
    assert counts["15"]["primary"] == dict(scored=0, crossed=0)
    assert counts["15"]["probe"] == dict(scored=16, crossed=0)
    for cell, ref, pcm in zip(cells, old, cases.values(), strict=True):
        assert "15" not in ref and "26" not in ref
        for h in ("primary", "probe"):
            for prefix in ("15", "26"):
                x = cell[prefix][h]
                assert len(x) == pcm.size // c.FRAME and x[:76] == ref["reset"][h][:76]
                assert x[76:151] == [0.5] * 75
                assert x[151:] == (
                    [None] + [0.5] * 8
                    if cell["voice"] is None
                    else [0.5] * (len(x) - 151)
                )


def test_reject_index_loss_reorder_and_cold_drift(monkeypatch):
    source, lane = _set(monkeypatch)
    _, rows, _ = w.traverse(*source, False, workers=lane)
    for field, value in (
        ("index", False),
        ("pcm", "1" * 64),
        ("0", []),
        ("15", [{}]),
        ("ignored", 1),
    ):
        bad = deepcopy(rows)
        bad[0][field] = value
        with pytest.raises(Invalid):
            w.traverse(*source, False, saved=bad)
    with pytest.raises(Invalid):
        w.traverse(*source, True, saved=rows)
    with pytest.raises(Invalid):
        w.traverse(*source, False, saved=rows[:-1])
    rows[0]["0"][0]["primary"] = rows[0]["0"][0]["primary"].replace(
        "0000003f", "0000803f", 1
    )
    with pytest.raises(Invalid, match="cold"):
        w.traverse(*source, False, saved=rows)


@pytest.mark.parametrize("bad", [True, 1 / 3, 1.5, float("nan"), None])
def test_no_hidden_rounding_of_malformed_head(monkeypatch, bad):
    source, lane = _set(monkeypatch)
    original = w.t.q.qf.scan

    def inject(*args):
        values = original(*args)
        values["probe"][11] = bad
        return values

    monkeypatch.setattr(w.t.q.qf, "scan", inject)
    with pytest.raises(Invalid, match="probability"):
        w.traverse(*source, False, workers=lane)


def test_audit_prefix_and_overlap_bytes(monkeypatch):
    source, lane = _set(monkeypatch)
    original = w.t.q.qf.scan

    def inspect(pcm, *args):
        corrupted = pcm.copy()
        corrupted[0] = np.float32(-0.25)
        return original(corrupted, *args)

    monkeypatch.setattr(w.t.q.qf, "scan", inspect)
    with pytest.raises(Invalid, match="alignment"):
        w.observe(next(iter(source[0].values())), 26, lane)


def test_source_requires_cpu_and_documented_files(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(Invalid, match="cpu"):
        r._source()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(k, "1")
    assert r._source()[r.FILES[0]] == r.PLAN
    monkeypatch.setattr(r, "PLAN", "0" * 64)
    with pytest.raises(Invalid, match="plan"):
        r._source()


def test_rebuild_source_without_replacing_provenance(monkeypatch, tmp_path):
    folder = tmp_path.resolve() / "hf402-first"
    folder.mkdir(mode=0o700)
    identity = {"source": {"git": "1" * 40, "runners": {"once": "2" * 64}}}
    past = deepcopy(identity)
    past["source"]["git"] = r.SOURCE
    data = [{"k": 0}, {"k": 1}]

    def doc(cases, meta, direction, *, saved):
        return dict(
            identity=meta,
            rows=saved,
            order=direction,
            reports={"veto": []},
            normalized_sha256=r.NORM,
        )

    monkeypatch.setattr(r.prior, "document", doc)
    monkeypatch.setattr(c, "measure", lambda *_, saved: ([], saved))
    pins = []
    for d, records in zip(r.prior.ORDERS, (data, data[::-1]), strict=True):
        arr = r.encode(doc(None, past, d, saved=records))
        pins.append(r.sha(arr))
        r.store.publish(folder / (d + ".json"), arr)
    monkeypatch.setattr(r, "PINS", pins)
    assert r.baseline(folder.parent, None, identity) == ([], data)
    assert identity["source"]["git"] == "1" * 40
    identity["source"]["runners"]["once"] = "3" * 64
    with pytest.raises(Invalid, match="prior"):
        r.baseline(folder.parent, None, identity)


def test_complete_document_and_counter_drift(monkeypatch):
    source, lane = _set(monkeypatch, True)

    def scorer(cells):
        assert len(cells) == 104
        return dict(n=104, pairs=52, arms={name: {"veto": []} for name in ("15", "26")})

    monkeypatch.setitem(
        sys.modules, "warm_restart_score", SimpleNamespace(report=scorer)
    )
    context = ({}, *source)
    doc = r.document(context, "forward", workers=lane)
    assert doc["synthetic_only"] and not doc["production_authorized_by_report"]
    assert doc["artificial"]["26"]["probe"]["scored"] == 128 * 15
    assert r.verify(context, "forward", r.encode(doc)) == doc
    doc["artificial"]["26"]["probe"]["scored"] += 1
    with pytest.raises(Invalid, match="verify"):
        r.verify(context, "forward", r.encode(doc))
