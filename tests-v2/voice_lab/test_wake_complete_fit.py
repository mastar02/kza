"""WN5. Proof of origin, forward/reload order and publication on synthetic fixtures."""

from types import SimpleNamespace as NS

import pytest

from experiment import Invalid
from hybrid_run import sha
import wake_complete_fit as w

GIT = "d" * 40
PIN = "e" * 64


def _history():
    return [[0.1, 0.2] for _ in range(w.model.EPOCHS)]


def _setup(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    raw = bytes(w.model.SIZE)

    def restore(t, x):
        assert t == "cpu" and x == raw
        return "network", "params"

    def classify(t, net, params, x):
        assert (t, net, params, x) == ("cpu", "network", "params", "x")
        return (0.0, 1.0, 0.0)

    split = NS(
        inventory={"test": True},
        train=[1],
        held=[2],
        diagnostics=[("wn2", "off", "off", "x")],
        exposures={"sample"},
        windows={"clip"},
    )

    def prepare(r, p, g):
        assert (r, p, g) == (root, PIN, w.GENERATOR)
        return split

    def learn(t, tr, held, *, progress):
        assert tr == [1] and held == [2] and t == "cpu"
        return raw, _history()

    monkeypatch.setattr(w.data, "prepare", prepare)
    monkeypatch.setattr(w.model, "restore", restore)
    monkeypatch.setattr(w.model, "classify", classify)
    monkeypatch.setattr(
        w.model,
        "dump",
        lambda params, net: raw if (params, net) == ("params", "network") else b"bad",
    )
    monkeypatch.setattr(w.model, "learn", learn)
    monkeypatch.setattr(w.base, "runtime", lambda: "cpu")
    monkeypatch.setattr(w.base, "bank", lambda r: None)
    monkeypatch.setattr(w.bank, "verified", lambda *a: None)
    monkeypatch.setattr(w.exp, "source", lambda: dict(git=GIT))
    monkeypatch.setattr(w, "_unchanged", lambda *a: None)
    return root


def test_rebuild_both_replicas_and_every_derived_result(tmp_path, monkeypatch):
    root = _setup(tmp_path, monkeypatch)
    p = w.run("cpu", root, 1, PIN)
    with pytest.raises(Invalid, match="wn5_occupied"):
        w.run("cpu", root, 1, PIN)
    with pytest.raises(Invalid):
        w.verified("cpu", root, p, GIT, PIN)
    assert w.run("cpu", root, 2, PIN) == p
    r = w.store.record(w.files(root, 2, p)[w.REPORT], "bad")
    assert (
        r["synthetic_only"]
        and not r["production_authorized"]
        and not r["independent_validation"]
    )
    assert r["diagnostic"]["total"]["correct_direction"] == 1
    assert r["weights"] == sha(bytes(w.model.SIZE))
    for i in (1, 2):
        assert w.verified("cpu", root, p, GIT, PIN, replica=i) == (
            ("network", "params"),
            {"sample"},
            {"clip"},
        )
    with pytest.raises(Invalid, match="wn5_mismatch"):
        w.verified("cpu", root, p, "c" * 40, PIN)
    with pytest.raises(Invalid):
        w.files(root, 2, "c" * 64)
    with monkeypatch.context() as m:
        m.setattr(w.model, "classify", lambda *a: (0.0, 0.0, 1.0))
        with pytest.raises(Invalid, match="wn5_mismatch"):
            w.verified("cpu", root, p, GIT, PIN)
    extra = root / "wn5-fit1" / "extra"
    extra.touch()
    with pytest.raises(Invalid, match="wn5_layout"):
        w.verified("cpu", root, p, GIT, PIN)
    extra.unlink()
    (root / "wn5-fit2" / w.BLOB).write_bytes(b"different")
    with pytest.raises(Invalid):
        w.verified("cpu", root, p, GIT, PIN)


@pytest.mark.parametrize("x", [0, True, 1.0, 3, -1])
def test_invalid_replica_index(x):
    with pytest.raises(Invalid):
        w.directory(None, x)


@pytest.mark.parametrize("x", [True, 1, -1.0, float("nan"), float("inf"), "word"])
def test_loss_is_not_unchecked_metadata(x):
    history = _history()
    history[-1][1] = x
    with pytest.raises(Invalid, match="wn5_fit"):
        w._report(GIT, {}, PIN, {}, bytes(w.model.SIZE), history, {})


def test_changed_source_aborts_before_publish(tmp_path, monkeypatch):
    root = _setup(tmp_path, monkeypatch)
    it = iter((GIT, "5" * 40))
    monkeypatch.setattr(w.exp, "source", lambda: dict(git=next(it)))
    with pytest.raises(Invalid, match="wn5_source"):
        w.run("cpu", root, 1, PIN)
    assert not list(root.iterdir())


def test_cli_sanitizes_error_and_rejects_mixed_provenance(
    tmp_path, monkeypatch, capsys
):
    root = _setup(tmp_path, monkeypatch)

    def broken(*a):
        raise OSError("not-for-output")

    monkeypatch.setattr(w.data, "prepare", broken)
    for opts, why in (
        (["--preflight"], "wn5_failed"),
        (["--replica", "1", "--producer", GIT], "wn5_args"),
        (["--verify", PIN], "wn5_args"),
    ):
        assert w.main([str(root), "--bank", PIN, *opts]) == 2
        assert capsys.readouterr() == ("", why + "\n")
    assert not list(root.iterdir())
