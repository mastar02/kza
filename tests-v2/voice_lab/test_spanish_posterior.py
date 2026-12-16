"""Artificial transports and generated samples only."""

import hashlib
from types import SimpleNamespace

import pytest

import spanish_posterior as sc
from experiment import Invalid


def example():
    pytest.importorskip("numpy")

    def cut(n):
        return sc.inputs.Cut(1280 * n, 1280 * (n + 1), bytes([n + 1, 0]) * 1280)

    cuts = {"a": (cut(0), cut(2)), "b": (), "c": (cut(3),)}
    rows = {
        (k, i): dict(
            start=t.start,
            end=t.end,
            pcm_f32le_sha256=sc.recognize.pcm_digest(sc.front.samples(t.pcm)),
            reads=[{"text": "synthetic"}],
        )
        for k, group in cuts.items()
        for i, t in enumerate(group)
    }
    return cuts, rows


@pytest.mark.parametrize("field", ["start", "end", "pcm_f32le_sha256", "extra"])
def test_no_shifted_evidence_or_extras(field):
    cuts, rows = example()
    if field == "extra":
        rows["z", 0] = rows["a", 0]
    else:
        rows["a", 0][field] = rows["c", 0][field]
    with pytest.raises(Invalid):
        sc.bind(cuts, rows)


def test_order_equality_does_not_require_identical_timing(monkeypatch):
    cuts, rows = example()
    calls = []

    def fake(clock, model, pcm):
        value = int(pcm[0] * 32768)
        calls.append(value)
        return dict(greedy=str(value), sherpa=model, mass={"name": 0.25})

    monkeypatch.setattr(sc, "both", fake)
    a = sc.observe("1", cuts, rows, False)
    b = sc.observe("1", cuts, rows, True)
    assert calls == [1, 3, 4, 4, 3, 1]
    assert a[:2] == b[:2]
    assert list(a[0]) == ["a", "b", "c"] and a[0]["b"] == []
    assert sc.observe("2", cuts, rows, True)[1] != a[1]
    rows["a", 1]["reads"][0]["text"] = "different"
    assert sc.observe("1", cuts, rows, True)[1] != a[1]


def test_forbid_model_mutation(monkeypatch):
    cuts, rows = example()

    def corrupt(clock, model, pcm):
        pcm.flags.writeable = True
        pcm[0] = 0
        pcm.flags.writeable = False
        return {}

    monkeypatch.setattr(sc, "both", corrupt)
    with pytest.raises(Invalid):
        sc.observe(None, cuts, rows, False)


def test_real_evaluation_keeps_decoded_hypotheses_in_memory(tmp_path, monkeypatch):
    from test_spanish_score import grid, mass

    pytest.importorskip("numpy")
    cases, cuts = grid()
    k = "tune-0-001-0"
    first, synthetic = example()
    cuts[k] = first["a"]
    rows = {(k, i): synthetic["a", i] for i in range(2)}
    for row in rows.values():
        row["reads"][0]["text"] = "synthetic_input_sentinel"
    pins = dict(segments_sha256="1" * 64, sequence_sha256="2" * 64)
    monkeypatch.setitem(sc.COUNTS, "tune", len(rows))
    monkeypatch.setattr(sc.inputs, "load", lambda *args: (cases, cuts, pins))
    monkeypatch.setattr(sc.si, "restore", lambda *args: (cases, None, None, rows))
    calls = []

    def decode(clock, model, pcm):
        calls.append(int(pcm[0] * 32768))
        return dict(greedy="greedy_sentinel", sherpa="sherpa_sentinel", mass=mass())

    monkeypatch.setattr(sc, "both", decode)
    prior = dict(pins={"segments.jsonl": pins["segments_sha256"]})
    args = (tmp_path, tmp_path, "tune", prior, None)
    direct, timing = sc.evaluate(*args, False)
    reverse, _ = sc.evaluate(*args, True)
    assert calls == [1, 3, 3, 1] and direct == reverse
    assert b"sentinel" not in sc.encoded([direct, timing])
    assert k.encode() not in sc.encoded(direct)
    rows[k, 0]["reads"][0]["text"] = "different_sentinel"
    changed, _ = sc.evaluate(*args, False)
    assert changed["readings_sha256"] != direct["readings_sha256"]


def test_no_raw_hypotheses_in_output(tmp_path, monkeypatch):
    pytest.importorskip("numpy")
    folder = tmp_path / "si1-ref"
    folder.mkdir()
    out = tmp_path / "sc1-test.json"
    monkeypatch.setattr(sc.front, "identity", lambda: {"version": 1})
    model = SimpleNamespace(verify=lambda: {"model": "test"})
    monkeypatch.setattr(sc.front, "Spanish", lambda root: model)
    monkeypatch.setattr(sc, "both", lambda *args: {"text": "must not persist"})
    monkeypatch.setattr(
        sc.si, "bound_report", lambda p: ({}, dict(groups=dict.fromkeys(sc.COUNTS)))
    )
    history = []

    def fake(root, si1, split, prior, loaded, reverse):
        assert loaded is model and si1 == folder
        history.append((split, reverse))
        return dict(
            n=sc.COUNTS[split],
            results={"parity": {"attribution_blocked": False}, "blockers": {"ctc": []}},
        ), dict(wall=1 + int(reverse))

    monkeypatch.setattr(sc, "evaluate", fake)
    sc.run(tmp_path, folder, out, None)
    data = out.read_bytes()
    assert b"must not persist" not in data
    pin = hashlib.sha256(data).hexdigest()
    sc.run(tmp_path, folder, out, pin)
    assert history == [(s, r) for r in (False, True) for s in sc.COUNTS]
    assert data == out.read_bytes()
    with pytest.raises(Invalid):
        sc.run(tmp_path, folder, out, None)
    with pytest.raises(Invalid):
        sc.run(tmp_path, folder, out, "1" * 64)

    def drift(*a):
        g, perf = fake(*a)
        g["results"]["blockers"]["ctc"] = ["regression"]
        return g, perf

    monkeypatch.setattr(sc, "evaluate", drift)
    with pytest.raises(Invalid):
        sc.run(tmp_path, folder, out, pin)
    assert data == out.read_bytes()


def test_verdict_pools_reasons_and_is_strict_about_method_coverage():
    groups = {
        k: dict(
            n=n,
            results={
                "parity": {"attribution_blocked": k == "holdout"},
                "blockers": {"ctc": [k], "sherpa": []},
            },
        )
        for k, n in sc.COUNTS.items()
    }
    assert sc.verdict(groups) == {
        "attribution_blocked": True,
        "blockers": {"ctc": sorted(sc.COUNTS), "sherpa": []},
    }
    del groups["guard"]["results"]["blockers"]["ctc"]
    with pytest.raises(Invalid):
        sc.verdict(groups)


def test_no_nested_write_or_link(tmp_path):
    folder = tmp_path / "si1-ref"
    folder.mkdir()
    bad = tmp_path / "sc1-link.json"
    bad.symlink_to(tmp_path / "x")
    for p in (bad, folder / "sc1-nested.json", tmp_path / "other.json"):
        with pytest.raises(Invalid):
            sc.destination(tmp_path, folder, p, None)


def test_report_pin_does_not_admit_duplicate_keys(tmp_path):
    folder = tmp_path / "si1-ref"
    folder.mkdir()
    out = tmp_path / "sc1-test.json"
    data = b'{"evidence":{},"evidence":{},"performance":{}}'
    out.write_bytes(data)
    with pytest.raises(Invalid):
        sc.destination(tmp_path, folder, out, hashlib.sha256(data).hexdigest())
