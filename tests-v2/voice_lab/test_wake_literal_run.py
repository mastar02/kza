"""WN9-R. Verify order, prior observations and receipts using generated matrices."""

from copy import deepcopy
import os
from types import SimpleNamespace as NS

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import wake_literal_run as run

PINS = ("1" * 64, "2" * 64)


def test_identity(tmp_path, monkeypatch):
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3, **run.lexicon._ID}
    monkeypatch.setattr(
        run.cache.front, "paths", lambda root: {"vocab.json": root / "vocab"}
    )
    monkeypatch.setattr(run.cache.front.char, "checked_bytes", lambda *_: encode(vocab))
    assert run.source(tmp_path)["cache"] == run.cache.source()
    vocab["<pad>"], vocab["<s>"] = 1, 0
    with pytest.raises(Invalid, match="wn9r_vocabulary"):
        run.source(tmp_path)
    monkeypatch.setattr(run, "SCORE", PINS[0])
    with pytest.raises(Invalid, match="wn9r_source"):
        run.source(tmp_path)


@pytest.fixture
def example(monkeypatch):
    monkeypatch.setattr(run.cache, "SIZE", 2)
    slots = []
    values = []
    for i, part in enumerate(("ba15", "fj1")):
        clip = np.full((i + 2) * 1280, i / 32768, dtype="<f4")
        x = np.zeros(
            (run.cache.front.char.steps(len(clip)), run.cache.front.WIDTH), dtype="<f4"
        )
        x[:, i] = 1
        x.setflags(write=False)
        values.append(x)
        slots.append((part, 0, run.inputs.key(clip), clip))
    bank = NS(
        slots=slots,
        before={"ba15": [{"id": "a"}]},
        journey_rows=[{"name": "b"}],
        cases=["b"],
    )
    calls = []

    def classify(_, model, x):
        assert model == "net" and not x.flags.writeable
        calls.append(("wn6", len(x)))
        return (float(x[0, 0]), float(x[0, 1]))

    real = run.lexicon.masses

    def literal(x):
        calls.append(("literal", len(x)))
        return real(x)

    def baseline(_, model, clip, times):
        assert model == "mel" and clip is slots[1][-1]
        times["baseline"].append(13)
        times["mel"].append(5)
        return (0.5, 0.5)

    monkeypatch.setattr(run.prior.fit.model, "classify", classify)
    monkeypatch.setattr(run.lexicon, "masses", literal)
    monkeypatch.setattr(run.journey, "_baseline", baseline)
    monkeypatch.setattr(run.prior.pairs, "compare", lambda old, new: [old, new])
    monkeypatch.setattr(
        run.journey.score, "summarize", lambda cases, rows: dict(journey=[cases, rows])
    )
    monkeypatch.setattr(run.score, "summarize", lambda _, m, v: [m, v])

    def read(reverse=False):
        calls.clear()
        return run._predictions(None, ("mel", ("net",)), bank, values, reverse)

    rows, groups, fj, _ = read()
    sig = sha(encode(run.cache._blocks(slots, values)[1]))
    a = deepcopy(dict(observations=groups, pairs=[bank.before, groups]))
    b = deepcopy(dict(journey=[bank.cases, fj]))
    args = [bank, values, sig, rows, (groups, a), (fj, b)]
    return NS(read=read, calls=calls, args=args, bank=bank, values=values)


def test_order_and_coordinates(example):
    e = example
    rows, groups, fj, cost = e.read()
    assert e.calls == [("literal", 7), ("wn6", 7), ("literal", 11), ("wn6", 11)]
    assert e.read(True)[:3] == (rows, groups, fj)
    assert e.calls == [("wn6", 11), ("literal", 11), ("wn6", 7), ("literal", 7)]
    assert e.bank.before == {"ba15": [{"id": "a"}]} and e.bank.journey_rows == [
        {"name": "b"}
    ]
    assert [cost[k]["n"] for k in ("mel", "baseline", "literal", "wn6")] == [1, 1, 2, 2]
    m, v = run._bind(*e.args)
    assert m == [(0.0,) * 4] * 2 and v == [(1.0, 0.0), (0.0, 1.0)]


@pytest.mark.parametrize(
    "fault,why",
    [
        ("length", "length"),
        ("position", "binding"),
        ("columns", "binding"),
        ("extension", "binding"),
        ("seal", "binding"),
        ("prior", "prior"),
        ("pair", "pair"),
        ("observations", "pair"),
        ("fj", "journey"),
        ("vote", "vote"),
        ("vote_fj", "vote"),
    ],
)
def test_reject_alignment_drift(example, fault, why):
    args = example.args
    _, _, _, rows, (_, a), (_, b) = args
    if fault == "length":
        rows.pop()
    elif fault == "position":
        rows.reverse()
    elif fault == "columns":
        rows[0] = rows[0][:5]
    elif fault == "extension":
        rows[1].append(1)
    elif fault == "seal":
        args[2] = PINS[1]
    elif fault == "prior":
        args[4] = (a,)
    elif fault == "pair":
        a["pairs"] = []
    elif fault == "observations":
        a["observations"] = {}
    elif fault == "fj":
        b["journey"] = []
    else:
        rows[int(fault == "vote_fj")][6] = (0.5, 0.5)
    with pytest.raises(Invalid, match="wn9r_" + why):
        run._bind(*args)


def test_matrix_must_remain_frozen(example, monkeypatch):
    x = example.values[0]
    x.setflags(write=True)
    with pytest.raises(Invalid, match="wn9r_window"):
        example.read()
    x.setflags(write=False)

    def mutate(m):
        m.setflags(write=True)
        m[0, 0] = 0.0
        m.setflags(write=False)

    monkeypatch.setattr(run.lexicon, "masses", mutate)
    with pytest.raises(Invalid, match="wn9r_changed"):
        example.read()


def costs():
    return {
        k: dict(
            n=1099 if k in ("mel", "baseline") else run.cache.SIZE, p50=1, p95=2, p99=3
        )
        for k in ("mel", "baseline", "literal", "wn6")
    }


def report(i):
    return dict(
        replica=i,
        performance=costs(),
        rss_kib=i,
        metrics={"v": False},
        synthetic_only=True,
    )


@pytest.mark.parametrize(
    "field,bad",
    [
        ("p50", True),
        ("p95", 8),
        ("p99", float("inf")),
        ("n", 1),
        ("p50", -0.001),
        ("p50", float("nan")),
    ],
)
def test_time_uncertainties_are_bounded(field, bad):
    rows = [report(1), report(2)]
    rows[1]["performance"]["literal"]["p99"] = 7
    assert run._compare(rows) == sha(
        encode(dict(metrics={"v": False}, synthetic_only=True))
    )
    rows[1]["performance"]["literal"][field] = bad
    with pytest.raises(Invalid, match="wn9r_cost"):
        run._compare(rows)


@pytest.mark.parametrize(
    "fault,why",
    [
        ("repeat", "replica"),
        ("reverse", "replica"),
        ("rss", "cost"),
        ("denial", "diverged"),
        ("metric", "diverged"),
        ("pool", "length"),
    ],
)
def test_order_divergence(fault, why):
    rows = [report(1), report(2)]
    if fault == "repeat":
        rows[1]["replica"] = 1
    if fault == "reverse":
        rows.reverse()
    if fault == "rss":
        rows[0]["rss_kib"] = 0
    if fault == "denial":
        rows[0]["synthetic_only"] = False
    if fault == "metric":
        rows[0]["metrics"]["v"] = 0
    if fault == "pool":
        rows.pop()
    with pytest.raises(Invalid, match="wn9r_" + why):
        run._compare(rows)


@pytest.mark.parametrize("field", ["rss_kib", "performance"])
def test_incomplete_receipts(field):
    bad = report(1)
    del bad[field]
    with pytest.raises(Invalid, match="wn9r_record"):
        run._compare([bad, report(2)])


def test_rebuild(tmp_path, monkeypatch, capsys):
    root = tmp_path.resolve()
    root.chmod(0o700)
    calls = []

    def rebuild(path, torch, i, pins):
        assert path == root and torch == "test" and pins == PINS
        calls.append(i)
        return report(i)

    monkeypatch.setattr(run.prior.old.fit.base, "runtime", lambda: "test")
    monkeypatch.setattr(run, "result", rebuild)
    args = [str(root), "--cache", *PINS]
    old = os.umask(0o077)
    try:
        proofs = []
        for i in (1, 2):
            assert run.main([*args, "--replica", str(i)]) == 0
            proofs.append(capsys.readouterr().out.strip())
            assert run.store.locked(root / run.OUTPUTS[i - 1], proofs[-1]) == encode(
                report(i)
            )
        assert run.main([*args, "--replica", "1"]) == 2
        assert capsys.readouterr().err.strip() == "wn9r_occupied"
        assert run.main([*args, "--verify", *proofs]) == 0
        assert capsys.readouterr().out.strip() == run._compare([report(1), report(2)])
        assert calls == [1, 2, 1, 2]
        assert run.main([*args, "--verify", *reversed(proofs)]) == 2
        assert capsys.readouterr().err.strip() == "wn9r_failed"
        bad = report(2)
        bad["metrics"]["v"] = True
        raw = encode(bad)
        (root / run.OUTPUTS[1]).write_bytes(raw)
        with pytest.raises(Invalid, match="wn9r_rebuild"):
            run.verify(root, "test", PINS, [proofs[0], sha(raw)])
    finally:
        os.umask(old)
