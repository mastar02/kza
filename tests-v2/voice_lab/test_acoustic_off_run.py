"""AP976. Synthetic, offline probes for ordering, omissions and reproducibility."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import acoustic_off_run as lab
from experiment import Invalid
import function_journey as fj
from test_boundary_trace import _manifest

OFF = "tune-0-001-0"
OTHER = "tune-0-004-0"
ROOM = "tune-0-007-0"


def pcm(v):
    return v.to_bytes(2, "little") * 2640


@pytest.fixture
def setup(monkeypatch):
    cases = {
        c["id"]: c | fj._annotation(c)
        for c in _manifest("tune")
        if c["id"] in {OFF, OTHER, ROOM}
    }
    book = SimpleNamespace(
        binding=lambda: lab._BINDING,
        rows=[dict(id=k) for k in ("x", "y")],
        off={"x": pcm(1), "y": pcm(2)},
        cases=cases,
        waves={k: pcm(v) for k, v in zip(cases, (3, 4, 5), strict=True)},
        clips={OFF: (pcm(99)[:-2], pcm(6)), OTHER: (), ROOM: (pcm(7), pcm(8))},
    )
    seen, reads, probes = [], [], []

    def prepare(root):
        reads.append(root)
        return book

    class Fake:
        def __init__(self, root):
            self.pass_id = len(seen)
            seen.append([])

        def check(self):
            return dict(tones=["tone"], load_ns=99 + self.pass_id, prepare_ns=131)

        def extract(self, raw):
            v = raw[0]
            seen[-1].append(v)
            return lab.net.Observation(
                lab.sha(raw),
                lab.net.pool(np.full((8, 768), v, np.float32)),
                v * 10 + self.pass_id,
                v * 20,
            )

    def learn(name, x, rows, transfer):
        assert not x.flags.writeable and not transfer.flags.writeable
        assert rows == book.rows
        assert list(x[:, 0]) == [1, 2]
        assert list(transfer[:, 0]) == [3, 4, 5, 6, 7, 8]
        probes.append(name)
        return (
            dict(view=name),
            np.array([0.2, -0.2, -1, 0.9, 0.7, 0.8], np.float64),
            0.5,
        )

    monkeypatch.setattr(lab, "_COUNTS", (2, 3, 4))
    monkeypatch.setattr(lab.bank, "prepare", prepare)
    monkeypatch.setattr(lab.net, "Extractor", Fake)
    monkeypatch.setattr(lab.probe, "evaluate", learn)
    return SimpleNamespace(
        book=book, reads=reads, seen=seen, probes=probes, engine=Fake
    )


def test_true_reversal_restores_whole_and_partial_series(tmp_path, setup):
    events = []
    out = lab.evaluate(tmp_path, progress=lambda *row: events.append(row))
    assert events == [(False, 8, 8), (True, 8, 8)]
    assert setup.reads == [tmp_path] * 4
    assert setup.seen == [list(range(1, 9)), list(range(8, 0, -1))]
    assert setup.probes == list(lab.net.WIDTHS) * 2
    assert out["reverse_equal"] and out["prior_vetoes_retained"]
    assert out["synthetic_only"] and not out["production_authorized_by_report"]
    assert not out["independent_validation"] and not out["physical_actions_measured"]
    assert out["short_clips"] == [(OFF, 0)] and out["signals"] == 8
    t, u = out["timings"]
    assert (
        t["load_ns"] == 99 and u["load_ns"] == 100 and t["traversal"] != u["traversal"]
    )
    assert t["latency"]["waves"]["wall_ns"] == dict(total=120, p50=40, p95=50, p99=50)
    assert u["latency"]["clips"]["cpu_ns"]["total"] == 420
    assert u["latency"]["clips"]["rtf"] == pytest.approx(213 / 1e9 / (3 * 2640 / 16000))
    for key, result in out["results"].items():
        assert result["off"] == dict(view=key)
        total = result["transfer"]["total"]
        assert total["all"]["short_clips"] == 1 and total["all"]["n"] == 3
        assert total["all"]["publications"] == 4 and total["all"]["multiple"] == 2
        assert total["all"]["unpublished"] == 1
        assert (
            total["f02"]["strict"]["first"] == 0 and total["f02"]["strict"]["any"] == 1
        )
        assert (
            total["f02"]["strict"]["wave"] == 0 and total["f02"]["margin"]["wave"] == 1
        )
        assert total["f04"]["strict"]["duplicate"] == 1
    assert not list(tmp_path.iterdir())
    assert lab.encode(out)


@pytest.mark.parametrize(
    "fault",
    ["states", "pooled", "margin", "off", "encoder", "source", "assets", "changing"],
)
def test_hidden_drift_must_not_pass_even_if_every_decision_is_equal(
    tmp_path, setup, monkeypatch, fault
):
    engine = setup.engine
    extract, check, fit, source, prepare = (
        engine.extract,
        engine.check,
        lab.probe.evaluate,
        lab._source,
        lab.bank.prepare,
    )

    def run(self, raw):
        value = extract(self, raw)
        if self.pass_id and raw[0] == 8:
            if fault == "states":
                return replace(value, states="0" * 64)
            if fault == "pooled":
                v = value.views["thirds"].copy()
                v[1] = -1
                v.setflags(write=False)
                value.views["thirds"] = v
        return value

    def inspect(self):
        cfg = check(self)
        if self.pass_id and (
            fault == "encoder" or (fault == "changing" and setup.seen[-1])
        ):
            cfg["tones"] = ["modified"]
        return cfg

    def score(*args):
        off, margins, cutoff = fit(*args)
        if len(setup.seen) == 2:
            if fault == "margin":
                margins[-1] = np.nextafter(margins[-1], 1)
            if fault == "off":
                off["score_digests"] = {"x": "changed"}
        return off, margins, cutoff

    def reopen(root):
        bank = prepare(root)
        if fault == "assets" and len(setup.reads) == 4:
            bank.binding = lambda: "0" * 64
        return bank

    monkeypatch.setattr(engine, "extract", run)
    monkeypatch.setattr(engine, "check", inspect)
    monkeypatch.setattr(lab.probe, "evaluate", score)
    monkeypatch.setattr(
        lab, "_source", lambda: {} if fault == "source" and setup.seen else source()
    )
    monkeypatch.setattr(lab.bank, "prepare", reopen)
    expected = {"source": "source", "assets": "changed", "changing": "encoder"}.get(
        fault, "order"
    )
    with pytest.raises(Invalid, match=f"^ap976_{expected}$"):
        lab.evaluate(tmp_path)


@pytest.mark.parametrize(
    "fault", ["rows", "off", "wave", "clips", "hash", "count", "too_short", "missing"]
)
def test_inventory_precedes_model_load(tmp_path, setup, fault):
    m = setup.book
    if fault == "rows":
        m.rows.reverse()
    if fault == "off":
        m.off.pop("y")
    if fault == "wave":
        m.waves = dict(reversed(m.waves.items()))
    if fault == "clips":
        m.clips = dict(reversed(m.clips.items()))
    if fault == "hash":
        m.binding = lambda: "0" * 64
    if fault == "count":
        m.clips[OTHER] = (pcm(5),)
    if fault == "too_short":
        m.waves[OTHER] = pcm(4)[:-2]
    if fault == "missing":
        m.rows.pop()
    with pytest.raises(
        Invalid, match="^ap976_short$" if fault == "too_short" else "^ap976_bank$"
    ):
        lab.evaluate(tmp_path)
    assert setup.seen == []


@pytest.mark.parametrize(
    "fault", ["one_less", "extra", "nan", "inf", "matrix", "dtype", "list"]
)
def test_reject_invalid_transfer_vector(setup, fault):
    rows, _ = lab._ordered(setup.book)
    scores = np.zeros(6, dtype=np.float64)
    if fault == "one_less":
        scores = scores[:-1]
    if fault == "extra":
        scores = np.zeros(7)
    if fault == "nan":
        scores[0] = np.nan
    if fault == "inf":
        scores[1] = np.inf
    if fault == "matrix":
        scores = scores.reshape((-1, 1))
    if fault == "dtype":
        scores = scores.astype(np.float32)
    if fault == "list":
        scores = scores.tolist()
    with pytest.raises(Invalid, match="^ap976_margins$"):
        lab._transfer(setup.book, rows[2:], scores, 0.0)


def test_nearest_rank_and_empty_clip_group():
    assert lab._times(list(reversed(range(1, 101)))) == dict(
        total=5050, p50=50, p95=95, p99=99
    )
    results = lab._speeds({k: [] for k in lab._GROUPS})
    assert results["clips"] == dict(
        signals=0, seconds=0, wall_ns=None, cpu_ns=None, rtf=None
    )
