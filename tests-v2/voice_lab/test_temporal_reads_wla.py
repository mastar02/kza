"""HX905. Exercise the WT102 CPU traversal and CP216 receipts without weights."""

from copy import deepcopy
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import temporal_reads_wla as lab


def _pcm():
    pcm = {}
    for n in (1, 2561, 112000):
        x = np.zeros(n, dtype="<f4")
        x[0], x[-1] = -1, 32767 / 32768
        x.flags.writeable = False
        pcm[sha(x)] = x
    return pcm


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    binary = root / "synthetic-fixture"
    binary.write_bytes(b"fixture")
    pcm = _pcm()
    args = (root, binary, pcm, "d" * 64)
    spec = dict(
        reader=lab.READER,
        runner="a" * 40,
        binaries=dict(base="1" * 64, wla1="2" * 64, wla2="3" * 64),
        engine=dict(
            device="cpu",
            device_index=0,
            cpu_threads=4,
            local_files_only=True,
            num_workers=1,
            compute_type="int8_float32",
        ),
        targets=(("synthetic", "hash"),),
    )
    calls = []
    model = object()

    def source(directory, path):
        assert (directory, path) == (root, binary)
        calls.append("source")
        return lab.exp.stamps({"fixture": path}), spec

    def load(path, compute, *, threads):
        calls.append("load")
        assert path == root / lab.cap.cpu.ct.export.OUT / "wla1"
        assert (compute, threads) == ("int8_float32", 4)
        return model

    def read(actual, batch, order, compute):
        assert actual is model and batch is pcm and compute == "int8_float32"
        calls.append(order)
        keys = list(pcm)
        if order == "reverse":
            keys.reverse()
        return [
            dict(
                key=k,
                samples=pcm[k].size,
                text="" if i == 0 else f"lectura {i}",
                avg_logprob=-0.25,
                compression_ratio=1.25,
                no_speech_prob=0.0,
                wall_ns=(i + 1) * 1_000_000,
                cpu_ns=(i + 1) * 2_000_000,
                worker_ms=i,
            )
            for i, k in enumerate(keys)
        ]

    monkeypatch.setattr(lab.engine, "_source", source)
    monkeypatch.setattr(lab.cap.cpu.cpu, "open_model", load)
    monkeypatch.setattr(lab.cap.cpu.cpu, "read", read)
    return SimpleNamespace(args=args, pcm=pcm, spec=spec, calls=calls, binary=binary)


@pytest.mark.parametrize("order", ["forward", "reverse"])
def test_one_acquisition_and_replay_in_effective_order(trial, order):
    schedule = list(trial.pcm)
    doc = lab.acquire(*trial.args, order)
    assert trial.calls == ["source", "load", order, "source"]
    assert doc == json.loads(encode(doc))
    assert doc["binding"] == trial.args[-1] and doc["order"] == order
    assert doc["inventory_sha256"] == sha(
        encode([[k, trial.pcm[k].size] for k in schedule])
    )
    assert doc["arm"] == "wla1" and doc["model_sha256"] == "2" * 64
    assert (
        doc["synthetic_only"] is True
        and doc["production_authorized_by_report"] is False
    )
    assert doc["code"]["TEMPORAL_READS.md"] == lab.PLAN
    assert doc["all"]["n"] == 3 and doc["rest"]["n"] == 2
    assert doc["first"]["samples"] == (1 if order == "forward" else 112000)
    assert doc["all"]["wall_ns"]["total"] == 6_000_000
    assert doc["all"]["milli_cores"] == 2000
    reopened = json.loads(encode(doc))
    index = lab.verify(*trial.args, order, reopened)
    assert list(index) == (schedule if order == "forward" else schedule[::-1])
    assert all(index[r["key"]] is r for r in reopened["payload"]["rows"])
    assert [r["text"] for r in index.values()] == ["", "lectura 1", "lectura 2"]
    assert trial.calls == ["source", "load", order, "source", "source", "source"]
    assert reopened == doc and list(trial.pcm) == schedule


def test_two_cuts_and_every_s16_code_are_accepted_without_padding(trial):
    x = np.arange(-32768, 32768, dtype="<i2").astype("<f4") / 32768
    x.flags.writeable = False
    trial.pcm.clear()
    trial.pcm[sha(x)] = x
    trial.pcm.update(list(_pcm().items())[:1])
    doc = lab.acquire(*trial.args, "forward")
    assert doc["rest"]["n"] == 1 and doc["rest"]["samples"] == 1
    assert doc["all"]["samples"] == 65537
    assert list(lab.verify(*trial.args, "forward", doc)) == list(trial.pcm)


def test_maximum_inventory_and_one_extra_valid_cut(trial):
    signals = np.arange(4609, dtype="<f4").reshape(-1, 1) / 32768
    signals.flags.writeable = False
    trial.pcm.clear()
    trial.pcm.update((sha(x), x) for x in signals[:-1])
    assert len(trial.pcm) == 4608
    doc = lab.acquire(*trial.args, "reverse")
    assert doc["all"]["n"] == 4608
    assert list(lab.verify(*trial.args, "reverse", doc)) == list(reversed(trial.pcm))
    trial.pcm[sha(signals[-1])] = signals[-1]
    with pytest.raises(Invalid, match="^wt102_inventory$"):
        lab.acquire(*trial.args, "reverse")
    assert trial.calls.count("load") == 1


def test_receipt_binds_schedule_and_direction_even_if_both_are_swapped(trial):
    root, binary, pcm, pin = trial.args
    doc = lab.acquire(*trial.args, "forward")
    reversed_pcm = dict(reversed(pcm.items()))
    with pytest.raises(Invalid, match="wt102_row"):
        lab.verify(*trial.args, "reverse", doc)
    with pytest.raises(Invalid, match="hx905_receipt"):
        lab.verify(
            root, binary, reversed_pcm, pin, "reverse", dict(doc, order="reverse")
        )
    with pytest.raises(Invalid, match="hx905_receipt"):
        lab.verify(root, binary, pcm, "a" * 64, "forward", doc)
    assert trial.calls.count("load") == 1


def test_receipt_requires_original_payload_and_rebuilt_statistics(trial):
    original = lab.acquire(*trial.args, "reverse")
    for edit in (
        lambda d: d.update(order="forward"),
        lambda d: d.update(inventory_sha256=sha(encode(list(trial.pcm)))),
        lambda d: d.update(threads=4.0),
        lambda d: d.update(arm="base"),
        lambda d: d.update(model_sha256="1" * 64),
        lambda d: d.update(independent_validation=0),
        lambda d: d.update(extra=True),
        lambda d: d.update(code={}),
        lambda d: d["source"].update(reader="f" * 40),
        lambda d: d["first"].update(n=True),
        lambda d: d["all"]["cpu_ns"].update(total=0),
        lambda d: d["payload"]["rows"][0].update(text="sustituido"),
        lambda d: d["payload"]["rows"][0].update(avg_logprob=-0.5),
        lambda d: d["payload"].update(rss_kib=d["payload"]["rss_kib"] + 1),
    ):
        corrupt = deepcopy(original)
        edit(corrupt)
        with pytest.raises(Invalid, match="hx905_receipt"):
            lab.verify(*trial.args, "reverse", corrupt)
    for missing in (None, True, {}, {"payload": None}):
        with pytest.raises(Invalid):
            lab.verify(*trial.args, "reverse", missing)
    assert trial.calls.count("load") == 1


def test_even_rehashed_rows_must_pass_the_historical_validator(trial):
    original = lab.acquire(*trial.args, "forward")
    for edit, code in (
        (lambda p: p.update(load_ns=True), "cr195_clock"),
        (lambda p: p["rows"].pop(), "wt102_count"),
        (lambda p: p["rows"].reverse(), "wt102_row"),
        (lambda p: p["rows"][0].update(samples=True), "wt102_row"),
        (lambda p: p["rows"][1].update(text="\0"), "wt102_row"),
        (lambda p: p["rows"][1].update(worker_ms=50), "wt102_clock"),
        (lambda p: p["rows"][1].update(avg_logprob=-0.1), "wt102_wire"),
        (lambda p: p["rows"][1].update(no_speech_prob=True), "fa1_float"),
    ):
        altered = deepcopy(original)
        edit(altered["payload"])
        altered["payload_sha256"] = sha(encode(altered["payload"]))
        with pytest.raises(Invalid, match=f"^{code}$"):
            lab.verify(*trial.args, "forward", altered)


@pytest.mark.parametrize(
    "value,code",
    [
        (-0.0, "hx905_s16"),
        (0.5 / 32768, "hx905_s16"),
        (1.0, "hx905_s16"),
        (-1 - 1 / 32768, "wt102_pcm"),
        (np.nan, "wt102_pcm"),
        (np.inf, "wt102_pcm"),
        (-np.inf, "wt102_pcm"),
    ],
)
def test_even_rehashed_signals_must_preserve_exact_s16(trial, value, code):
    x = np.array([value], dtype="<f4")
    x.flags.writeable = False
    trial.pcm[sha(x)] = x
    with np.errstate(all="raise"), pytest.raises(Invalid, match=f"^{code}$"):
        lab.acquire(*trial.args, "forward")
    assert not trial.calls


def test_invalid_inventory_and_arguments_precede_loading(trial):
    root, binary, pcm, pin = trial.args
    for order in ("forward ", "backwards", True, None):
        with pytest.raises(Invalid, match="wt102_order"):
            lab.acquire(*trial.args, order)
    for wrong in (pin.upper(), "", 1234, pin + "\n"):
        with pytest.raises(Invalid, match="hx905_args"):
            lab.acquire(root, binary, pcm, wrong, "forward")
    first = next(iter(pcm))
    for invalid, code in (
        ({}, "wt102_inventory"),
        ({first: pcm[first]}, "hx905_count"),
        ({**pcm, "a" * 64: pcm[first]}, "wt102_pcm"),
    ):
        with pytest.raises(Invalid, match=f"^{code}$"):
            lab.acquire(root, binary, invalid, pin, "forward")
    writable = np.zeros(1, dtype="<f4")
    for x in (
        writable,
        np.zeros(1),
        np.zeros((1, 1), dtype="<f4"),
        np.zeros(0, dtype="<f4"),
        np.zeros(112001, dtype="<f4"),
        np.zeros(4, dtype="<f4")[::2],
    ):
        if x is not writable:
            x.flags.writeable = False
        with pytest.raises(Invalid, match="wt102_pcm"):
            lab.acquire(root, binary, {**pcm, sha(x.tobytes()): x}, pin, "forward")
    assert not trial.calls


@pytest.mark.parametrize(
    "mode", ["missing", "module", "plan", "threads", "reader", "model", "gpu"]
)
def test_missing_or_mixed_sources_precede_loading(trial, monkeypatch, mode):
    if mode == "missing":
        trial.binary.unlink()
    elif mode == "module":
        monkeypatch.setattr(lab.cap, "__file__", str(trial.binary))
    elif mode == "plan":
        monkeypatch.setattr(lab, "PLAN", "a" * 64)
    elif mode == "threads":
        trial.spec["engine"]["cpu_threads"] = 4.0
    elif mode == "reader":
        trial.spec["reader"] = "b" * 40
    elif mode == "model":
        del trial.spec["binaries"]["wla1"]
    else:
        trial.spec["engine"]["device"] = "cuda"
    with pytest.raises(Invalid, match="hx905_(source|modules|plan|reader)"):
        lab.acquire(*trial.args, "forward")
    assert "load" not in trial.calls


@pytest.mark.parametrize("module", [lab, lab.engine, lab.engine.inventory, lab.cap])
def test_missing_module_origin_precedes_loading(trial, monkeypatch, module):
    monkeypatch.setattr(module, "__file__", None)
    with pytest.raises(Invalid, match="^hx905_modules$"):
        lab.acquire(*trial.args, "forward")
    assert not trial.calls


def test_unreadable_input_is_closed_without_hiding_a_programming_error(
    trial, monkeypatch
):
    def unreadable(_):
        raise PermissionError("synthetic-file")

    def defect(*_):
        raise TypeError("internal")

    with monkeypatch.context() as patch:
        patch.setattr(lab.exp, "digest", unreadable)
        with pytest.raises(Invalid, match="^hx905_source$") as exc:
            lab.acquire(*trial.args, "forward")
        assert exc.value.__suppress_context__ and exc.value.__cause__ is None
    monkeypatch.setattr(lab.engine, "_source", defect)
    with pytest.raises(TypeError, match="^internal$"):
        lab.acquire(*trial.args, "forward")
    assert not trial.calls


@pytest.mark.parametrize("verify", [False, True])
@pytest.mark.parametrize("mode", ["binary", "model", "order", "wave"])
def test_cannot_accept_drift_while_measuring_or_replaying(
    trial, monkeypatch, verify, mode
):
    doc = lab.acquire(*trial.args, "forward") if verify else None
    original = lab.cap._receipt

    def change(*args):
        raw = original(*args)
        if mode == "binary":
            trial.binary.write_bytes(b"different fixture")
        elif mode == "model":
            trial.spec["binaries"]["wla1"] = "f" * 64
        elif mode == "order":
            first = next(iter(trial.pcm))
            trial.pcm[first] = trial.pcm.pop(first)
        else:
            next(iter(trial.pcm.values())).flags.writeable = True
        return raw

    monkeypatch.setattr(lab.cap, "_receipt", change)
    with pytest.raises(
        Invalid, match="wt102_pcm" if mode == "wave" else "hx905_changed"
    ):
        if verify:
            lab.verify(*trial.args, "forward", doc)
        else:
            lab.acquire(*trial.args, "forward")
