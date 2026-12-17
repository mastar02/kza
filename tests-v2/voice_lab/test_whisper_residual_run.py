"""Sealing and abstention on synthetic doubles without a network or model."""

from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import sha
import whisper_residual_run as run
import whisper_residual_score as score


def test_zero_and_initial_weight_endpoints_are_distinct(monkeypatch):
    a = SimpleNamespace(value=b"old")
    a.export = lambda: a.value
    a.restore = lambda _, v: setattr(a, "value", v)
    net = SimpleNamespace(adapter=a, torch=None)
    seen = []

    def decode(_, x, z, variant):
        seen.append((a.value, x, z, variant))
        return [x]

    monkeypatch.setattr(run.reader, "greedy", decode)
    assert all(run._anchor_identities(net, 30, 0, b"old", b"new").values())
    assert seen == [
        (state, i, 0, arm)
        for state, i in ((b"old", 30), (b"new", 0))
        for arm in ("base", "residual")
    ]
    monkeypatch.setattr(run.reader, "greedy", lambda n, x, z, v: [v])
    with pytest.raises(Invalid, match="wla4_identity_weights"):
        run._anchor_identities(net, 30, 0, b"new", b"new")


@pytest.mark.parametrize("invalid", [None, "load", "score", "tape", "verify"])
def test_synthetic_receipt_roundtrip_without_relaunch(tmp_path, monkeypatch, invalid):
    tmp_path = tmp_path.resolve()
    tmp_path.chmod(0o700)
    calls = []

    def inputs(root):
        calls.append(root)
        signal = 2 if len(calls) % 2 == 0 and invalid == "load" else 1
        return ["z"], [signal], [], b"wb", b"ref", dict(training=dict(), **run.SCOPE)

    cost = dict(wall_ns=9, cpu_ns=10, peak_rss_kib=5)
    monkeypatch.setattr(run, "_inputs", inputs)
    monkeypatch.setattr(run.previous.prior, "_lexicon", lambda root: ())
    monkeypatch.setattr(run, "_predict", lambda *args: (b"abc", cost, cost))
    monkeypatch.setattr(run.ledger, "decode", lambda *args: ({}, dict(paired=True)))
    if invalid == "load":
        with pytest.raises(Invalid, match="wla4_input_drift"):
            run.run(tmp_path)
        assert not (tmp_path / run.READS).exists()
        return
    seal = run.run(tmp_path)
    folder = tmp_path / run.READS
    monkeypatch.setattr(run, "_predict", lambda *args: pytest.fail("replayed"))
    assert sha((folder / run.INDEX).read_bytes()) == seal
    assert run.run(tmp_path, seal) == seal
    if invalid == "score":
        monkeypatch.setattr(run.ledger, "decode", lambda *args: ({}, dict(paired=1)))
    if invalid == "tape":
        (folder / run.TAPE).write_bytes(b"123")
    if invalid == "verify":
        seal = "d" * 64
    if invalid:
        with pytest.raises(Invalid):
            run.run(tmp_path, seal)


def test_blockers_common_and_specific_by_order(monkeypatch):
    def result(names):
        return dict(
            blocked_by={
                a: ["changed_control"] if a in names else []
                for a in (*run.reader.ARMS, score.GUARDED)
            }
        )

    monkeypatch.setattr(score, "summarize", lambda bank, data: result(data))
    cases = dict(forward=["wla2"], reverse=["residual"])
    d = run._contrast(None, cases, dict(blocked_by=["token_limit"]))
    assert d["blocked_by"] == dict(
        base=["order_metrics", "token_limit"],
        guarded=["order_metrics", "token_limit"],
        wla2=["changed_control", "order_metrics", "token_limit"],
        residual=["changed_control", "order_metrics", "token_limit"],
    )
    cases["forward"] = ["residual"]
    d = run._contrast(None, cases, dict(blocked_by=[]))
    assert d["blocked_by"] == result(["residual"])["blocked_by"]
    with pytest.raises(Invalid, match="wla4_orders"):
        run._contrast(None, dict(forward=[]), dict(blocked_by=[]))
