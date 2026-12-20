"""WN14-F. Rebuild both fits in an isolated synthetic file store."""

import json
from types import SimpleNamespace as NS

import pytest

from experiment import Invalid
import test_wake_events_fit as events_tests
import wake_fusion_fit as fit

PRODUCER = "a" * 40
targets = events_tests.targets


def test_pinned_interfaces(monkeypatch):
    value = fit.source()
    assert value["network"] == fit.MODEL
    assert value["inputs"] == fit.inputs.source()
    assert value["events"] == fit.events.source()
    monkeypatch.setattr(fit.inputs, "source", lambda: {})
    with pytest.raises(Invalid, match="wn14f_protocol"):
        fit.source()


@pytest.fixture
def sample(tmp_path, monkeypatch, targets):
    root = tmp_path.resolve()
    root.chmod(0o700)
    train, held, meta = targets
    out = {(1, 4, 8): "on", (1, 5, 8): "off"}
    data = NS(
        root=root,
        checked=[],
        calls=[],
        updates=[],
        reload=[],
        sources=[],
        raw=bytes(fit.model.SIZE),
        history=[[0.5, 0.75] for _ in range(18)],
        seals=dict(turbo="1" * 64, ctc="2" * 64, paired="3" * 64),
    )

    def training(path, i):
        assert path == root
        data.calls.append(i)
        a = [((i, j), out.get(y, "reject")) for j, y in enumerate(train)]
        b = [((i, 7344 + j), out.get(y, "reject")) for j, y in enumerate(held)]
        diag = [(*row, b[j][0]) for j, row in enumerate(meta)]
        return fit.base.data.Split(
            train=a,
            held=b,
            diagnostics=diag,
            inventory={},
            exposures={"seen"},
            windows={"window"},
        ), data.seals

    def learn(torch, xs, ys, *, progress):
        i = data.calls[-1]
        assert torch == "cpu" and progress is fit.base.base.progress
        assert xs == [((i, j), y) for j, y in enumerate(train)]
        assert ys == [((i, 7344 + j), y) for j, y in enumerate(held)]
        data.updates.append(i)
        return data.raw, data.history

    def restore(torch, raw):
        assert torch == "cpu" and raw == data.raw
        data.reload.append(data.calls[-1])
        return ("net", "params")

    def classify(torch, net, params, x):
        assert (torch, net, params) == ("cpu", "net", "params")
        data.checked.append(x)
        return dict(
            direction=(0.99, 0.01, 0.0),
            events=(0.005, 0.995, 0.0),
            both=(0.005, 0.01, 0.985),
        )

    def unchanged(path, what):
        assert (path, what) == (root, "fit")
        data.sources.append(data.calls[-1])

    monkeypatch.setattr(fit.inputs, "training", training)
    monkeypatch.setattr(fit.inputs, "unchanged", unchanged)
    monkeypatch.setattr(fit.exp, "source", lambda: {"git": PRODUCER})
    monkeypatch.setattr(fit.model, "learn", learn)
    monkeypatch.setattr(fit.model, "restore", restore)
    monkeypatch.setattr(
        fit.model,
        "dump",
        lambda a, b: data.raw if (a, b) == ("params", "net") else None,
    )
    monkeypatch.setattr(fit.model, "classify", classify)
    return data


def _pair(s):
    pin = fit.run("cpu", s.root, 1)
    assert pin == fit.run("cpu", s.root, 2)
    return pin


def test_rebuild_from_either_order_and_score_once_per_row(sample):
    s = sample
    pin = _pair(s)
    report = json.loads(fit.files(s.root, 2, pin)[fit.REPORT])
    assert report["inputs"]["seals"] == s.seals
    assert report["primary"] == "both" and report["threshold"] == 0.99
    assert report["production_authorized"] is False
    assert report["source"]["fit"] == fit.source()["fit"]
    totals = {name: r["total"] for name, r in report["diagnostic"].items()}
    assert totals["direction"]["exposed"] == 396 == totals["events"]["exposed"]
    assert totals["both"]["refused_request"] == 144
    assert totals["both"]["refused_control"] == 396
    for i in (2, 1):
        assert fit.verified("cpu", s.root, pin, PRODUCER, replica=i) == (
            ("net", "params"),
            {"seen"},
            {"window"},
        )
    assert s.calls == s.sources == s.reload == [1, 2, 2, 1]
    assert s.updates == [1, 2]
    assert s.checked == [(i, 7344 + j) for i in s.calls for j in range(540)]
    with pytest.raises(Invalid, match="wn14f_occupied"):
        fit.run("cpu", s.root, 1)


@pytest.mark.parametrize("rep", [0, 3, True, 1.0, "1", None])
def test_invalid_order_never_reads(sample, rep):
    with pytest.raises(Invalid, match="wn14f_replica"):
        fit.run("cpu", sample.root, rep)
    assert not sample.calls


@pytest.mark.parametrize(
    "fault", ["weights", "files", "report", "seal", "producer", "diagnosis"]
)
def test_rejects_drift_in_either_copy(sample, monkeypatch, fault):
    s = sample
    pin = _pair(s)
    folder = fit.directory(s.root, 2)
    if fault == "weights":
        (folder / fit.BLOB).write_bytes(b"x" * fit.model.SIZE)
    elif fault == "files":
        (folder / "other").touch()
    elif fault == "report":
        (folder / fit.REPORT).write_bytes(fit.encode({}))
    elif fault == "seal":
        s.seals["paired"] = "b" * 64
    elif fault == "diagnosis":
        bad = {k: (0.0, 0.0, 1.0) for k in fit.model.RULES}
        monkeypatch.setattr(fit.model, "classify", lambda *_: bad)
    with pytest.raises(Invalid):
        fit.verified("cpu", s.root, pin, "b" * 40 if fault == "producer" else PRODUCER)
    assert s.updates == [1, 2]


@pytest.mark.parametrize(
    "fault", ["history", "loss", "blob", "seals", "changed", "order", "reload"]
)
def test_no_partial_or_misleading_fit(sample, monkeypatch, fault):
    s = sample
    if fault == "history":
        s.history.pop()
    elif fault == "loss":
        s.history[-1][0] = float("nan")
    elif fault == "blob":
        s.raw = s.raw[:-1]
    elif fault == "seals":
        s.seals["ctc"] = s.seals["paired"]
    elif fault == "changed":
        monkeypatch.setattr(
            fit.inputs,
            "unchanged",
            lambda *_: setattr(fit.exp, "source", lambda: {"git": "b" * 40}),
        )
    elif fault == "order":

        def reorder(split, judge):
            return judge(split.held[1][0])

        monkeypatch.setattr(fit.base.data, "diagnostic", reorder)
    elif fault == "reload":
        monkeypatch.setattr(fit.model, "dump", lambda *_: b"")
    with pytest.raises(Invalid):
        fit.run("cpu", s.root, 1)
    assert not fit.directory(s.root, 1).exists()


def test_cli_does_not_leak_paths(sample, monkeypatch, capsys):
    monkeypatch.setattr(fit.base.base, "runtime", lambda: "cpu")

    def crash(*args):
        raise RuntimeError("PRIVATE_PATH")

    monkeypatch.setattr(fit.inputs, "training", crash)
    prev = fit.os.umask(0o077)
    try:
        assert fit.main([str(sample.root), "--replica", "1"]) == 2
        assert capsys.readouterr().err == "wn14f_failed\n"
        assert (
            fit.main([str(sample.root), "--replica", "1", "--producer", PRODUCER]) == 2
        )
        assert capsys.readouterr().err == "wn14f_args\n"
    finally:
        fit.os.umask(prev)
