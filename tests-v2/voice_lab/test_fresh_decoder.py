"""VN99-D. Two artificial matrices, WLA6 greedy traversal and ledger checks."""

from copy import deepcopy
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from experiment import Invalid
import fresh_decoder as read
from hybrid_run import encode, sha
import test_whisper_lateral_decode as toy


BASELINE = "a" * 64
ENCODER = "b" * 64
LAYOUT = "c" * 64
SOURCE = dict(reader=dict(reader=dict(git="d" * 40)), files={"module.py": "e" * 64})
RECEIPTS = {
    name: dict(initial=sha(b"initial"), sha256=sha(raw))
    for name, raw in toy.ADAPTERS.items()
}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    keys = toy.KEYS[:2]
    pins = toy.PINS.copy()
    expected = dict(
        schema="vn99-encoder-v1",
        **read.project.POLICY,
        baseline=BASELINE,
        order=sha(encode(keys)),
        layout=LAYOUT,
        source=deepcopy(SOURCE),
        overlap={"independent_validation": False, "duplicate": 0},
        unique=len(keys),
    )
    enc = SimpleNamespace(
        __file__=str(read.exp.LAB / "fresh_encoder.py"),
        ASSETS="vn99-enc1",
        authenticated=Mock(return_value=(keys, pins, expected)),
    )
    monkeypatch.setitem(sys.modules, "fresh_encoder", enc)
    monkeypatch.setattr(read.project, "_source", lambda: deepcopy(SOURCE))
    monkeypatch.setattr(read.wla, "RECEIPTS", sha(encode(RECEIPTS)))
    fits = Mock(return_value=(deepcopy(RECEIPTS), toy.ADAPTERS.copy()))
    monkeypatch.setattr(read.wla, "_adapters", fits)

    # Keep WLA6's two loads of each matrix and its real greedy loop. The tiny
    # decoder distinguishes all (position, adapter) pairs without any weights.
    net = toy.Net()
    net.adapter.remove = Mock()
    net.tokenizer = SimpleNamespace(decode=toy.text)

    def hidden(folder, manifest, indices):
        assert folder == root / "vn99-enc1"
        assert manifest == pins
        return toy.Net.hidden(net, None, toy.PINS, indices)

    net.hidden = hidden
    clock = SimpleNamespace(
        perf_counter_ns=lambda: net.ns, process_time_ns=lambda: 2 * net.ns
    )
    monkeypatch.setattr(read.decoder, "time", clock)
    monkeypatch.setattr(read.prior.model, "runtime", Mock(return_value=net.torch))
    monkeypatch.setattr(read.prior.model, "Decoder", Mock(return_value=net))
    lexicon = Mock(return_value=(net.tokenizer, net.suppressed, net.begin))
    monkeypatch.setattr(read.wla.greedy, "_lexicon", lexicon)
    return SimpleNamespace(
        root=root,
        args=(root, BASELINE, ENCODER),
        enc=enc,
        keys=keys,
        pins=pins,
        expected=expected,
        net=net,
        fits=fits,
        lexicon=lexicon,
        out=root / "vn99-read1",
        index=root / "vn99-read1/index.json",
        tape=root / "vn99-read1/tokens.jsonl",
    )


def _run(lab):
    return read._flight(*lab.args, None)[0]


def test_real_two_order_traversal_and_reopening_do_not_rerun_inference(lab, capsys):
    argv = [str(lab.root), BASELINE, ENCODER]
    assert read.main(argv) == 0
    seal = sha(lab.index.read_bytes())
    assert capsys.readouterr() == (seal + "\n", "")
    assert read.TRIAL == lab.out.name
    assert set(lab.out.iterdir()) == {lab.index, lab.tape}
    assert lab.tape.read_bytes() == b"".join(map(encode, toy.slots(2)))
    assert lab.enc.authenticated.call_count == lab.fits.call_count == 2
    lab.enc.authenticated.assert_called_with(*lab.args)
    lab.fits.assert_called_with(lab.root)
    assert lab.net.loaded == [0, 1, 1, 0]
    order = [(i, arm) for i in range(2) for arm in toy.ARMS]
    assert lab.net.started == order + order[::-1]
    assert lab.net.raw == b"initial" and not lab.net.adapter.active
    lab.net.adapter.remove.assert_called_once_with()

    stamp = read.exp.stamps({"index": lab.index, "tokens": lab.tape})
    keys, readings, data = read.verified(*lab.args, seal)
    assert keys == lab.keys
    assert readings["forward"] == readings["reverse"]
    assert list(readings) == ["forward", "reverse"]
    assert list(readings["forward"]) == list(toy.ARMS)
    for j, arm in enumerate(toy.ARMS):
        assert readings["forward"][arm] == [
            (f"synthetic-{1000 + i * 3 + j}", True) for i in range(2)
        ]
    assert encode(data) == lab.index.read_bytes()
    assert b"synthetic-" not in lab.index.read_bytes()
    assert data["schema"] == "vn99-reads-v1"
    assert data["baseline"] == BASELINE and data["encoder"] == ENCODER
    assert data["expected_sha256"] == sha(encode(lab.expected))
    assert data["matrices_sha256"] == sha(encode(lab.pins))
    assert data["order"] == sha(encode(keys)) and data["layout"] == LAYOUT
    assert data["overlap"] == sha(encode(lab.expected["overlap"]))
    assert data["training"] == RECEIPTS and data["source"] == SOURCE
    assert data["recipe"] == read.decoder.RECIPE and data["batch"] == 1
    assert data["config"] == read.prior.model.CONFIG
    assert data["ledger"] == data["metrics"]["ledger"] == sha(lab.tape.read_bytes())
    assert data["metrics"]["rows"] == 12 and data["metrics"]["signals"] == 2
    assert data["metrics"]["blocked_by"] == []
    assert data["synthetic_only"] and not data["physical_actions_measured"]
    assert (
        not data["production_authorized_by_report"]
        and not data["independent_validation"]
    )

    assert read.main([*argv, "--verify", seal]) == 0
    assert capsys.readouterr() == (seal + "\n", "")
    assert stamp == read.exp.stamps({"index": lab.index, "tokens": lab.tape})
    assert lab.enc.authenticated.call_count == lab.fits.call_count == 6
    assert lab.lexicon.call_count == 2
    read.prior.model.runtime.assert_called_once_with()
    read.prior.model.Decoder.assert_called_once_with(lab.net.torch, lab.root)
    with pytest.raises(Invalid):
        _run(lab)


def test_different_pcm_may_share_matrix_bytes(lab):
    lab.pins[1] = lab.pins[0]
    seal = _run(lab)
    keys, _, data = read.verified(*lab.args, seal)
    assert len(set(keys)) == 2
    assert data["matrices_sha256"] == sha(encode(lab.pins))
    assert lab.net.loaded == [0, 1, 1, 0]


def test_preserve_truncated_and_disagreeing_passes(lab, monkeypatch):
    predict = read.decoder.predict

    def unequal(*args):
        raw, cost = predict(*args)
        rows = [json.loads(line) for line in raw.splitlines()]
        assert rows[-1]["order"] == "reverse" and rows[-1]["arm"] == "base"
        rows[-1]["tokens"] = [330] * 48
        return b"".join(map(encode, rows)), cost

    monkeypatch.setattr(read.decoder, "predict", unequal)
    _, passes, data = read.verified(*lab.args, _run(lab))
    assert passes["forward"]["base"][0] == ("synthetic-1000", True)
    assert passes["reverse"]["base"][0] == ("synthetic-330", False)
    assert data["metrics"]["blocked_by"] == ["decoder_order", "token_limit"]
    assert data["metrics"]["between_orders"]["base"] == dict(tokens=1, text=1, ended=1)
    assert data["metrics"]["cost"]["reverse"]["base"]["limit"] == 1


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "module",
        "folder",
        "reference",
        "encoder",
        "schema",
        "permission",
        "baseline",
        "keys",
        "empty",
        "hash",
        "duplicate",
        "order",
        "layout",
        "count",
        "pins",
        "stale_source",
        "receipts",
        "adapter",
        "recipe",
        "limit",
    ],
)
def test_bad_inputs_never_launch_decoder(lab, monkeypatch, capsys, fault):
    argv = [str(lab.root), BASELINE, ENCODER]
    if fault == "missing":
        lab.enc.authenticated.side_effect = Invalid("missing-cache")
    elif fault == "module":
        monkeypatch.setitem(sys.modules, "fresh_encoder", None)
    elif fault == "folder":
        lab.enc.ASSETS = "wla6-enc1"
    elif fault == "reference":
        argv[1] = BASELINE.upper()
    elif fault == "encoder":
        argv[2] = ENCODER[:-1]
    elif fault == "schema":
        lab.expected["schema"] = "wla6-encoder-v1"
    elif fault == "permission":
        lab.expected["production_authorized_by_report"] = True
    elif fault == "baseline":
        lab.expected["baseline"] = ENCODER
    elif fault == "keys":
        lab.keys.reverse()
    elif fault == "empty":
        lab.keys.clear()
        lab.pins.clear()
        lab.expected.update(unique=0, order=sha(encode(lab.keys)))
    elif fault == "hash":
        lab.pins[0] = False
    elif fault == "duplicate":
        lab.keys[0] = lab.keys[1]
        lab.expected["order"] = sha(encode(lab.keys))
    elif fault == "order":
        lab.expected["order"] = LAYOUT
    elif fault == "layout":
        lab.expected["layout"] = None
    elif fault == "count":
        lab.expected["unique"] = 2.0
    elif fault == "pins":
        lab.pins.pop()
    elif fault == "stale_source":
        lab.expected["source"]["reader"]["reader"]["git"] = "0" * 40
    elif fault == "receipts":
        lab.fits.return_value[0]["wla1"]["sha256"] = BASELINE
    elif fault == "adapter":
        lab.fits.return_value[1]["wla2"] = b"replacement"
    elif fault == "recipe":
        monkeypatch.setattr(read.decoder, "RECIPE", "f" * 64)
    elif fault == "limit":
        lab.keys[:] = [sha(encode(i)) for i in range(4280)]
        lab.pins[:] = [BASELINE] * len(lab.keys)
        lab.expected.update(unique=len(lab.keys), order=sha(encode(lab.keys)))
    assert read.main(argv) == 1
    assert capsys.readouterr() == ("", "")
    assert not list(lab.root.iterdir())
    read.prior.model.runtime.assert_not_called()
    read.prior.model.Decoder.assert_not_called()


@pytest.mark.parametrize(
    "fault",
    ["keys", "pins", "training", "weights", "layout", "overlap", "hidden", "missing"],
)
@pytest.mark.parametrize("replay", [False, True])
def test_authenticate_all_inputs_again_after_decode(lab, monkeypatch, fault, replay):
    seal = _run(lab) if replay else None
    decode = read.decoder.decode

    def change(*args):
        result = decode(*args)
        if fault == "keys":
            lab.keys.reverse()
        elif fault == "pins":
            lab.pins.reverse()
        elif fault == "training":
            lab.fits.return_value[0]["wla2"]["initial"] = BASELINE
        elif fault == "weights":
            lab.fits.return_value[1]["wla1"] = b"late"
        elif fault == "layout":
            lab.expected["layout"] = BASELINE
        elif fault == "overlap":
            lab.expected["overlap"]["duplicate"] += 1
        elif fault == "hidden":
            # Even unprojected fields of the complete encoder context are bound.
            lab.expected["packages"] = {"other": 1}
        elif fault == "missing":
            lab.enc.authenticated.side_effect = Invalid("matrix unavailable")
        return result

    monkeypatch.setattr(read.decoder, "decode", change)
    with pytest.raises(Invalid):
        if replay:
            read.verified(*lab.args, seal)
        else:
            _run(lab)
    if replay:
        assert sha(lab.index.read_bytes()) == seal
    else:
        assert not lab.out.exists()
    read.prior.model.runtime.assert_called_once_with()


@pytest.mark.parametrize("fault", ["origin", "prediction", "restore"])
def test_always_remove_hooks_and_never_leave_partial_output(
    lab, monkeypatch, fault, capsys
):
    predict = read.decoder.predict

    def fail(*args):
        if fault == "prediction":
            raise RuntimeError("synthetic-private-sentinel")
        result = predict(*args)
        lab.net.raw = b"changed"
        return result

    if fault == "origin":
        lab.net.raw = b"changed"
    monkeypatch.setattr(read.decoder, "predict", fail)
    assert read.main([str(lab.root), BASELINE, ENCODER]) == 1
    assert capsys.readouterr() == ("", "")
    lab.net.adapter.remove.assert_called_once_with()
    assert not list(lab.root.iterdir())


@pytest.mark.parametrize(
    "fault",
    [
        "no_pin",
        "wrong_pin",
        "baseline",
        "encoder",
        "schema",
        "expected",
        "receipt",
        "source",
        "pins",
        "ledger",
        "ledger_omitted",
        "extra_file",
        "extra_field",
        "permission",
        "cost",
        "peak",
        "metrics",
        "order",
        "missing",
        "extra_row",
        "token",
        "noncanonical",
        "nonprivate",
    ],
)
def test_verify_fails_closed_even_if_index_resealed(lab, fault):
    seal = _run(lab)
    doc = json.loads(lab.index.read_bytes())
    args = lab.args
    if fault == "no_pin":
        seal = None
    elif fault == "wrong_pin":
        seal = ENCODER
    elif fault == "baseline":
        args = (lab.root, LAYOUT, ENCODER)
    elif fault == "encoder":
        args = (lab.root, BASELINE, LAYOUT)
    elif fault == "extra_file":
        (lab.out / "extra").touch()
    elif fault == "ledger":
        lab.tape.write_bytes(b"invalid\n")
    elif fault == "nonprivate":
        lab.tape.chmod(0o644)
    elif fault == "noncanonical":
        lab.index.write_bytes(encode(doc).rstrip())
        seal = sha(lab.index.read_bytes())
    else:
        if fault == "schema":
            doc["schema"] = "wla6-reads-v1"
        elif fault == "expected":
            doc["expected_sha256"] = ENCODER
        elif fault == "receipt":
            doc["training"]["wla2"]["initial"] = LAYOUT
        elif fault == "source":
            doc["source"]["files"].clear()
        elif fault == "pins":
            doc["matrices_sha256"] = sha(encode(lab.pins[::-1]))
        elif fault == "ledger_omitted":
            del doc["ledger"]
        elif fault == "extra_field":
            doc["extra"] = False
        elif fault == "permission":
            doc["production_authorized_by_report"] = True
        elif fault == "cost":
            doc["resources"]["wall_ns"] = True
        elif fault == "peak":
            doc["load"]["peak_rss_kib"] = doc["resources"]["peak_rss_kib"] + 1
        elif fault == "metrics":
            doc["metrics"]["rows"] -= 1
        else:
            rows = [json.loads(line) for line in lab.tape.read_bytes().splitlines()]
            if fault == "order":
                rows[-1], rows[-2] = rows[-2], rows[-1]
            elif fault == "missing":
                rows.pop()
            elif fault == "extra_row":
                rows.append(rows[0])
            elif fault == "token":
                rows[-1]["tokens"] = [1, toy.EOS]
            raw = b"".join(map(encode, rows))
            lab.tape.write_bytes(raw)
            doc["ledger"] = doc["metrics"]["ledger"] = sha(raw)
        lab.index.write_bytes(encode(doc))
        seal = sha(lab.index.read_bytes())
    with pytest.raises(Invalid):
        read.verified(*args, seal)
    read.prior.model.runtime.assert_called_once_with()


@pytest.mark.parametrize("target", ["ledger", "index"])
def test_reopen_sealed_bytes_after_verification(lab, monkeypatch, target):
    seal = _run(lab)
    decode = read.decoder.decode

    def substitute(*args):
        result = decode(*args)
        (lab.tape if target == "ledger" else lab.index).write_bytes(b"substitute")
        return result

    monkeypatch.setattr(read.decoder, "decode", substitute)
    with pytest.raises(Invalid):
        read.verified(*lab.args, seal)
    read.prior.model.runtime.assert_called_once_with()


def test_concurrent_publisher_is_preserved(lab, monkeypatch):
    decode = read.decoder.decode

    def publish_first(*args):
        result = decode(*args)
        lab.out.mkdir(mode=0o700)
        lab.index.write_bytes(b"already-here")
        return result

    monkeypatch.setattr(read.decoder, "decode", publish_first)
    with pytest.raises(Invalid):
        _run(lab)
    assert lab.index.read_bytes() == b"already-here"
    assert not lab.tape.exists()


def test_verified_never_falls_back_to_publication(lab):
    for pin in (None, "", 1, "b" * 64):
        with pytest.raises(Invalid):
            read.verified(*lab.args, pin)
    assert not list(lab.root.iterdir())
    lab.enc.authenticated.assert_not_called()
    read.prior.model.runtime.assert_not_called()


def test_reauthentication_cannot_reorder_the_original_live_keys(lab):
    def authenticate(*args):
        if lab.enc.authenticated.call_count == 2:
            snapshot = deepcopy(lab.enc.authenticated.return_value)
            lab.keys.reverse()
            return snapshot
        return lab.enc.authenticated.return_value

    lab.enc.authenticated.side_effect = authenticate
    with pytest.raises(Invalid):
        _run(lab)
    assert not lab.out.exists()


def test_cli_exposes_only_the_pin_even_if_a_dependency_prints(lab, capsys):
    def noisy(*args):
        print("fixture-local-value")
        print("fixture-local-warning", file=sys.stderr)
        return lab.enc.authenticated.return_value

    lab.enc.authenticated.side_effect = noisy
    assert read.main([str(lab.root), BASELINE, ENCODER]) == 0
    assert capsys.readouterr() == (sha(lab.index.read_bytes()) + "\n", "")
