"""WLA6. No regenerated receipts or silent changes across inference and replay."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import whisper_edges_run as w

COST = dict(wall_ns=100, cpu_ns=190, peak_rss_kib=210)
PIN = "a" * 64
KEYS = ["b" * 64]
WEIGHTS = dict(wla1=b"a", wla2=b"b")
READINGS = {"forward": {"base": [("x", True)]}}
PROOF = {name: dict(initial="f" * 64, sha256=sha(raw)) for name, raw in WEIGHTS.items()}


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)

    def inputs(r, encoder):
        assert r == root and encoder == PIN
        return KEYS[:], ["5" * 64], dict(source={"git": "1" * 40}, overlap={"n": 0})

    monkeypatch.setattr(w.enc, "authenticated", Mock(side_effect=inputs))
    monkeypatch.setattr(w, "RECEIPTS", sha(encode(PROOF)))
    monkeypatch.setattr(
        w, "_adapters", Mock(side_effect=lambda root: (deepcopy(PROOF), WEIGHTS.copy()))
    )
    monkeypatch.setattr(
        w,
        "_predict",
        Mock(return_value=(b"ledger", COST.copy(), COST.copy(), (1, 2, 3))),
    )
    monkeypatch.setattr(w.greedy, "_lexicon", Mock(return_value=(1, 2, 3)))
    monkeypatch.setattr(
        w.decoder,
        "decode",
        Mock(return_value=(READINGS, {"blocked_by": ["decoder_order"]})),
    )
    return root


def test_authenticate_twice_without_rerunning_the_predictor_on_verify(trial):
    pin = w.run(trial, PIN)
    assert w.enc.authenticated.call_count == 2
    assert w._adapters.call_count == 2
    out, keys, readings, data = w._flight(trial, PIN, pin)
    assert (pin, KEYS, READINGS) == (out, keys, readings)
    assert not data["physical_actions_measured"] and not data["independent_validation"]
    assert not data["production_authorized_by_report"] and data["synthetic_only"]
    assert data["metrics"]["blocked_by"] == ["decoder_order"]
    assert data["ledger"] == sha(b"ledger") and data["training"] == PROOF
    assert w.enc.authenticated.call_count == 4
    assert w._adapters.call_count == 4
    w._predict.assert_called_once_with(
        trial, ["5" * 64], KEYS, WEIGHTS, PROOF["wla1"]["initial"]
    )
    w.decoder.decode.assert_called_with(b"ledger", KEYS, 1, 2, 3)
    w.greedy._lexicon.assert_called_once_with(trial)
    with pytest.raises(Invalid, match="wla6_new"):
        w.run(trial, PIN)


@pytest.mark.parametrize(
    "fault",
    [
        "unknown",
        "order",
        "keys",
        "pins",
        "weights",
        "clock",
        "peak",
        "decode",
        "startup",
    ],
)
def test_publish_nothing_after_fault(trial, monkeypatch, fault):
    if fault == "unknown":
        monkeypatch.setattr(w, "RECEIPTS", "a" * 64)
    elif fault == "clock":
        w._predict.return_value[1]["wall_ns"] = True
    elif fault == "peak":
        w._predict.return_value[1]["peak_rss_kib"] += 1
    elif fault == "decode":
        w.decoder.decode.side_effect = Invalid("tokens")
    elif fault == "startup":
        w._predict.side_effect = Invalid("init")
    else:
        raw, load, cost, lex = w._predict.return_value

        def change(root, pins, keys, adapters, initial):
            if fault == "keys":
                keys[0] = "c" * 64
            elif fault == "pins":
                pins.clear()
            elif fault == "weights":
                adapters["wla1"] = b"diff"
            else:
                monkeypatch.setattr(w.enc, "ORDER", "d" * 64)
            return raw, load, cost, lex

        w._predict.side_effect = change
    with pytest.raises(Invalid):
        w.run(trial, PIN)
    assert not list(trial.iterdir())


@pytest.mark.parametrize(
    "fault", ["ledger", "extra", "seal", "info", "recipe", "source", "metrics"]
)
def test_replay_is_bound_to_pins_and_current_checkout(trial, monkeypatch, fault):
    pin = w.run(trial, PIN)
    folder = trial / w.TRIAL
    if fault == "ledger":
        (folder / w.prior.TAPE).write_bytes(b"different")
    elif fault == "extra":
        w.enc.publish(folder / "extra", b"junk")
    elif fault == "seal":
        pin = "6" * 64
    elif fault == "info":
        p = folder / w.prior.INDEX
        value = w.stage.record(p.read_bytes(), "fixture")
        value["production_authorized_by_report"] = True
        p.write_bytes(encode(value))
        pin = sha(p.read_bytes())
    elif fault == "recipe":
        monkeypatch.setattr(w.decoder, "RECIPE", "a" * 64)
    elif fault == "source":
        w.enc.authenticated.side_effect = lambda r, e: (
            KEYS,
            ["5" * 64],
            dict(source={"git": "2" * 40}, overlap={"n": 0}),
        )
    else:
        w.decoder.decode.return_value = (READINGS, {"blocked_by": []})
    with pytest.raises(Invalid):
        w.run(trial, PIN, pin)
    w._predict.assert_called_once()


@pytest.mark.parametrize("issue", ["ok", "origin", "duplicate"])
def test_training_receipts_keep_separate_historical_sources(tmp_path, issue):
    trial = tmp_path.resolve()
    with pytest.MonkeyPatch.context() as m:
        t, folder, pin, producer, fit, seal, code = w.prior.TRAINED["wla1"]
        ident = Mock(return_value={"valid": True})
        read = Mock(return_value=(dict(passes=[dict(origin=PIN)]), WEIGHTS["wla1"]))
        other = WEIGHTS["wla1" if issue == "duplicate" else "wla2"]
        receipt = dict(
            sha256=sha(other), initial="c" * 64 if issue == "origin" else PIN
        )
        legacy = Mock(return_value=(receipt, other))
        m.setattr(t, "_identity", ident)
        m.setattr(t, "read", read)
        m.setattr(w.residual, "adapter", legacy)
        if issue == "ok":
            details, weights = w._adapters(trial)
            assert weights == WEIGHTS and details["wla2"] == receipt
            assert details["wla1"] == dict(
                source=code, seal=seal, sha256=sha(WEIGHTS["wla1"]), initial=PIN
            )
        else:
            with pytest.raises(Invalid, match="wla6_adapters"):
                w._adapters(trial)
        ident.assert_called_once_with(trial, trial / folder, pin, producer, code)
        read.assert_called_once_with(trial, trial / fit, seal, ident.return_value)
        legacy.assert_called_once_with(trial)


@pytest.mark.parametrize("fault", ["ok", "initial", "decode", "restore"])
def test_predict_always_removes_adapter_hooks(tmp_path, monkeypatch, fault):
    raw = b"origin"
    hooks = SimpleNamespace(export=Mock(return_value=raw), remove=Mock())
    net = SimpleNamespace(adapter=hooks, tokenizer=1, suppressed=2, begin=3)
    monkeypatch.setattr(w.prior.model, "runtime", lambda: None)
    monkeypatch.setattr(w.prior.model, "Decoder", lambda *args: net)

    def predict(n, folder, pins, keys, adapters):
        assert folder == tmp_path / w.enc.ASSETS
        if fault == "restore":
            hooks.export.return_value = b"wrong"
        if fault == "decode":
            raise Invalid("tokens")
        return b"ledger", COST

    monkeypatch.setattr(w.decoder, "predict", predict)
    args = (tmp_path, [], KEYS, WEIGHTS, PIN if fault == "initial" else sha(raw))
    if fault == "ok":
        tape, load, cost, lex = w._predict(*args)
        assert tape == b"ledger" and lex == (1, 2, 3) and cost == COST
        assert w.prior._times(load)
    else:
        with pytest.raises(Invalid):
            w._predict(*args)
    hooks.remove.assert_called_once()


def test_cli_does_not_print_sensitive_error(trial, capsys):
    w._predict.side_effect = RuntimeError("test value")
    assert w.main([str(trial), PIN]) == 1
    assert capsys.readouterr() == ("", "")
    assert not list(trial.iterdir())
