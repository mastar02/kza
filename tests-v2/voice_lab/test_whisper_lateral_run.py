"""WLA3. Bind adapter identity, token ledger and both grounded score passes."""

from types import SimpleNamespace
from unittest.mock import Mock
import json

import pytest
from experiment import Invalid
from hybrid_run import encode, sha
import whisper_lateral_run as w

SOURCE = "a" * 40
CLOCK = dict(wall_ns=12, cpu_ns=15, peak_rss_kib=33)
ORDERS = {name: {"base": [("ejemplo", True)]} for name in ("forward", "reverse")}


def _new(root, path, files):
    assert path.parent == root
    path.mkdir(mode=0o700)
    for name, raw in files.items():
        w.enc.publish(path / name, raw)


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    keys = ["a" * 64]
    pins = ["b" * 64]
    raw = b"catalog"
    header = encode(
        dict(
            catalog=sha(raw),
            keys=sha(encode(keys)),
            source=dict(git=SOURCE),
            overlap={"n": 0},
        )
    )
    pin = sha(header)
    _new(root, root / w.enc.ASSETS, {w.enc.cache.HEADER: header})
    w.enc.publish(root / w.enc.CATALOG, raw)
    monkeypatch.setattr(w.gr, "INTERVALS", sha(raw))
    monkeypatch.setattr(w.exp, "source", lambda: dict(git=SOURCE))
    monkeypatch.setattr(w.gr, "source", lambda: dict(analysis=SOURCE))
    monkeypatch.setattr(
        w.gr,
        "inventory",
        lambda folder: SimpleNamespace(keys=keys, identity=lambda: dict(n=1)),
    )
    monkeypatch.setattr(w.enc.inputs, "catalog", lambda bank: raw)
    monkeypatch.setattr(
        w.enc, "authenticated", lambda r, s: (keys, pins, dict(overlap={"n": 0}))
    )
    receipts = {m: dict(initial="s" * 64) for m in w.TRAINED}
    monkeypatch.setattr(
        w, "_adapters", Mock(return_value=(receipts, {"wla1": b"x", "wla2": b"y"}))
    )
    monkeypatch.setattr(w.stage, "store_new", _new)
    monkeypatch.setattr(
        w, "_predict", Mock(return_value=(b"ledger", CLOCK, CLOCK, (1, 2, 3)))
    )
    monkeypatch.setattr(w.prior, "_lexicon", lambda r: (1, 2, 3))
    monkeypatch.setattr(
        w.decoder,
        "decode",
        Mock(return_value=(ORDERS, {"blocked_by": ["decoder_order"]})),
    )
    return root, pin


def test_ledger_and_clock_reconstructed_without_reprediction(trial):
    root, pin = trial
    result = w.run(root, pin)
    assert w.run(root, pin, result) == result
    w._predict.assert_called_once()
    w._adapters.assert_any_call(root)
    w.decoder.decode.assert_called_with(b"ledger", ["a" * 64], 1, 2, 3)
    with pytest.raises(Invalid, match="wla3_new"):
        w.run(root, pin)


@pytest.mark.parametrize(
    "field",
    [
        "metrics",
        "ledger",
        "production_authorized_by_report",
        "training",
        "dependencies",
        "origin",
        "encoder",
        "overlap",
        "extra",
        "load",
        "resources",
    ],
)
def test_verification_rebuilds_report_with_authoritative_inputs(trial, field):
    root, pin = trial
    w.run(root, pin)
    where = root / w.TRIAL / w.INDEX
    obj = json.loads(where.read_bytes())
    if field == "load":
        obj[field]["peak_rss_kib"] += 1
    elif field == "resources":
        obj[field]["wall_ns"] = True
    elif field == "ledger":
        obj[field] = "f" * 64
    else:
        obj[field] = {}
    tampered = encode(obj)
    where.write_bytes(tampered)
    with pytest.raises(Invalid):
        w.run(root, pin, sha(tampered))
    assert where.read_bytes() == tampered


@pytest.mark.parametrize("what", ["tape", "file", "sha", "source", "decoder"])
def test_reading_tape_requires_the_external_pin(trial, what, monkeypatch):
    root, pin = trial
    seal = w.run(root, pin)
    folder = root / w.TRIAL
    if what == "tape":
        (folder / w.TAPE).write_bytes(b"new")
    elif what == "file":
        (folder / "unexpected").touch()
    elif what == "sha":
        seal = "1" * 64
    elif what == "source":
        monkeypatch.setattr(w.exp, "source", lambda: dict(git="a" * 39 + "c"))
    else:
        w.decoder.decode.return_value = ({}, {"other": True})
    with pytest.raises(Invalid):
        w.run(root, pin, seal)
    w._predict.assert_called_once()


def test_prediction_uses_two_distinct_pinned_adapters(monkeypatch, tmp_path):
    origins = ["e" * 64, "e" * 64]
    tensors = [b"one", b"two"]
    for j, trainer in enumerate((w.first, w.second)):
        monkeypatch.setattr(trainer, "_identity", Mock(return_value={"j": j}))

        def read(root, path, pin, metadata):
            index = metadata["j"]
            return {"passes": [{"origin": origins[index]}]}, tensors[index]

        monkeypatch.setattr(trainer, "read", read)
    _, a = w._adapters(tmp_path)
    assert a == dict(wla1=b"one", wla2=b"two")
    origins[1] = "d" * 64
    with pytest.raises(Invalid):
        w._adapters(tmp_path)
    origins.reverse()
    origins[0] = origins[1]
    tensors[0] = tensors[1]
    with pytest.raises(Invalid):
        w._adapters(tmp_path)


@pytest.mark.parametrize("fault", ["source", "tensor", "encoder"])
def test_never_publish_if_inputs_changed_during_inference(trial, monkeypatch, fault):
    root, pin = trial
    if fault == "source":
        monkeypatch.setattr(
            w.exp, "source", Mock(side_effect=[dict(git=SOURCE), dict(git="b" * 40)])
        )
    elif fault == "tensor":
        w._adapters.side_effect = [w._adapters.return_value, ({}, {})]
    else:
        monkeypatch.setattr(
            w.enc,
            "authenticated",
            Mock(side_effect=[w.enc.authenticated(root, pin), ([], [], {})]),
        )
    with pytest.raises(Invalid):
        w.run(root, pin)
    assert not (root / w.TRIAL).exists()


def test_scorer_preserves_primary_and_unions_blockers(trial, monkeypatch):
    import whisper_lateral_score as score

    root, pin = trial
    seal = w.run(root, pin)
    forward = {"blocked_by": dict(position=["first"], evidence=[]), "n": 5}
    reverse = {"blocked_by": dict(position=["second"], evidence=["risk"]), "n": 3}
    monkeypatch.setattr(score, "summarize", Mock(side_effect=[forward, reverse] * 2))
    result = w.evaluate(root, pin, seal)
    assert w.evaluate(root, pin, seal, result) == result
    _, doc, _ = w._open(root, w.REPORT, result, ledger=False)
    assert doc["passes"] == dict(forward=forward, reverse=reverse)
    assert doc["blocked_by"] == dict(
        position=["decoder_order", "first", "order_metrics", "second"],
        evidence=["decoder_order", "order_metrics", "risk"],
    )
    assert doc["production_authorized_by_report"] is False


def test_evaluation_refuses_different_catalog(trial, monkeypatch):
    root, pin = trial
    seal = w.run(root, pin)
    monkeypatch.setattr(w.enc.inputs, "catalog", lambda bank: b"different")
    with pytest.raises(Invalid):
        w.evaluate(root, pin, seal)
    assert not (root / w.REPORT).exists()


def test_cli_suppresses_private_details(trial, monkeypatch, capsys):
    root, pin = trial
    monkeypatch.setattr(w, "run", Mock(side_effect=OSError("do not log")))
    assert w.main([str(root), pin]) == 1
    assert tuple(capsys.readouterr()) == ("", "")
