"""SC2. Offline fit, order stability, report provenance and disclosure."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

import spanish_adapter as run
from experiment import Invalid
from hybrid_run import encode, sha

OUT = "sc2-report-test.json"
CANARY = "invented-phrase-must-stay-private"
TRAINING = (0, 1, 2) * 720
EVALUATION = (8,) + (9,) * 2118


class Encoder:
    tokens = ("a", "b")
    base = SimpleNamespace(verify=lambda: {"model": "pinned"})

    def __init__(self, root):
        self.seen = []

    def observe(self, clip):
        self.seen.append(clip)
        return clip, 10 + clip, clip / 100


@pytest.fixture
def setup(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    net = Encoder(root)
    training = (
        TRAINING,
        (CANARY,) * len(TRAINING),
        (0, 1, 0) * 720,
        {"train": len(TRAINING)},
    )
    data = SimpleNamespace(
        pcm=EVALUATION,
        rows=("r1",) + ("r2",) * (len(EVALUATION) - 1),
        meta={"n": len(EVALUATION)},
    )
    fits = []
    monkeypatch.setattr(run, "source", lambda: {"code": "ref"})
    monkeypatch.setattr(run.model.sc, "identity", lambda: {"engine": "cpu"})
    monkeypatch.setattr(run.model, "runtime", lambda: SimpleNamespace(__version__="v"))
    monkeypatch.setitem(sys.modules, "onnx", SimpleNamespace(__version__="fixture"))
    monkeypatch.setattr(run.signals, "training", lambda path: training)
    monkeypatch.setattr(run.signals, "evaluation", lambda path: data)
    monkeypatch.setattr(run.signals, "overlaps", lambda a, b: {"pcm": 0})
    monkeypatch.setattr(run.model, "Encoder", lambda path: net)
    monkeypatch.setattr(run.model, "targets", lambda text, tokens: [[1, 0]] * len(text))

    def fit(torch, steps, labels, neg):
        assert tuple(steps) == TRAINING and neg == training[2]
        assert labels == [[1, 0]] * len(TRAINING)
        fits.append(len(fits))
        return (CANARY, CANARY), {"weights_sha256": [sha(b"a"), sha(b"b")]}

    def predict(torch, step, weights, tokens):
        assert weights == (CANARY, CANARY)
        return CANARY + str(step), CANARY + str(step + int(step == 8))

    def summarize(rows, base, adapted):
        assert rows == data.rows
        assert base == tuple(CANARY + str(i) for i in EVALUATION)
        assert adapted == (CANARY + "9",) * len(EVALUATION)
        return {"production_authorized_by_report": False}

    monkeypatch.setattr(run.model, "fit", fit)
    monkeypatch.setattr(run.model, "predict", predict)
    monkeypatch.setattr(run.score, "summarize", summarize)
    return root, net, fits


def test_recompute_everything_except_exact_clock_values(setup):
    root, net, fits = setup
    out = root / OUT
    pin = run.run(root, out)
    raw = out.read_bytes()
    assert sha(raw) == pin and out.stat().st_mode & 0o777 == 0o600
    assert CANARY.encode() not in raw and b"r1" not in raw
    report = json.loads(raw)
    assert report["synthetic_only"] and not report["production_authorized_by_report"]
    assert not report["independent_validation"]
    assert report["evidence"]["observed"]["changed_between_engines"] == 1
    assert report["evidence"]["observed"]["max_absolute_delta"] == 0.09
    assert report["evidence"]["fit"]["max_absolute_delta"] == 0.02
    assert report["measurements"]["reverse"]["encoder"]["n"] == len(EVALUATION)
    assert run.run(root, out, pin) == pin and out.read_bytes() == raw
    assert tuple(net.seen) == (TRAINING + EVALUATION + EVALUATION[::-1]) * 2
    assert len(fits) == 4
    with pytest.raises(Invalid, match="q17_existing"):
        run.run(root, out)
    with pytest.raises(Invalid, match="q17_pin"):
        run.run(root, out, "1" * 64)
    assert len(fits) == 4


@pytest.mark.parametrize(
    "edge",
    ("order", "metadata", "code", "fit", "adapter", "overlap", "count", "approval"),
)
def test_any_mismatch_prevents_publication(setup, edge, monkeypatch):
    root, net, _ = setup
    out = root / OUT
    if edge == "order":
        predict = run.model.predict
        monkeypatch.setattr(
            run.model,
            "predict",
            lambda *a: predict(*a)
            if len(net.seen) <= len(TRAINING) + len(EVALUATION)
            else ("", ""),
        )
    elif edge == "metadata":
        data = run.signals.evaluation(root)
        monkeypatch.setattr(
            run.signals,
            "evaluation",
            lambda p: SimpleNamespace(
                pcm=data.pcm, rows=data.rows, meta={"serial": len(net.seen)}
            ),
        )
    elif edge == "code":
        monkeypatch.setattr(run, "source", lambda: {"version": len(net.seen)})
    elif edge == "fit":
        seq = iter((1, 2))
        monkeypatch.setattr(run.model, "fit", lambda *a: (None, {"hash": next(seq)}))
    elif edge == "adapter":
        monkeypatch.setattr(run.model.sc, "identity", lambda: {"model": len(net.seen)})
    elif edge == "overlap":
        monkeypatch.setattr(run.signals, "overlaps", lambda *a: {"pcm": 1})
    elif edge == "count":
        monkeypatch.setattr(run, "EVAL", 3)
    else:
        monkeypatch.setattr(
            run.score, "summarize", lambda *a: {"production_authorized_by_report": True}
        )
    with pytest.raises(Invalid, match="sc2_"):
        run.run(root, out)
    assert not out.exists()


@pytest.mark.parametrize(
    "mutation", ("extra", "semantic", "missing_cost", "noncanonical", "mode", "link")
)
def test_rejects_resealed_or_nonprivate_report(setup, mutation):
    root, _, _ = setup
    path = root / OUT
    run.run(root, path)
    old = json.loads(path.read_bytes())
    if mutation == "extra":
        old["transcript"] = CANARY
    elif mutation == "semantic":
        old["evidence"]["fit"]["fits"] = 3
    elif mutation == "missing_cost":
        del old["measurements"]
    path.write_bytes(encode(old) + (b" " if mutation == "noncanonical" else b""))
    if mutation == "mode":
        path.chmod(0o640)
    if mutation == "link":
        path.rename(root / "target")
        path.symlink_to(root / "target")
    with pytest.raises(Invalid):
        run.run(root, path, sha(path.read_bytes()))


@pytest.mark.parametrize("values", ([], [0], [-1], [False], [1.0]))
def test_bad_latencies(values):
    with pytest.raises(Invalid, match="sc2_time"):
        run.stats(values)


def test_rank_and_cli_sanitization(monkeypatch, capsys):
    assert run.stats(list(range(101, 0, -1))) == dict(
        n=101, total_ns=5151, p50_ns=51, p95_ns=96, p99_ns=100, max_ns=101
    )
    monkeypatch.setattr(run.resource, "setrlimit", lambda *a: None)

    def fail(*args):
        raise Invalid(CANARY)

    monkeypatch.setattr(run, "run", fail)
    assert run.main([".", "test"]) == 2
    captured = capsys.readouterr()
    assert captured.out == "sc2_rejected\n" and not captured.err


def test_cli_flushes_progress_only_to_stderr(setup, monkeypatch, capsys):
    root, _, _ = setup
    progress = Mock(wraps=print)
    monkeypatch.setattr(run, "print", progress, raising=False)
    monkeypatch.setattr(run.resource, "setrlimit", lambda *args: None)
    assert run.main([str(root), OUT.removesuffix(".json")]) == 0
    lines = [
        *(("features", n) for n in range(0, len(TRAINING), 500)),
        ("fit_0", 0),
        ("fit_1", 0),
        *(
            (order, n)
            for order in ("forward", "reverse")
            for n in range(0, len(EVALUATION), 500)
        ),
    ]
    captured = capsys.readouterr()
    assert captured.out == sha((root / OUT).read_bytes()) + "\n"
    assert captured.err == "".join(f"{order} {n}\n" for order, n in lines)
    assert progress.call_args_list[:-1] == [
        call(order, n, file=run.sys.stderr, flush=True) for order, n in lines
    ]
