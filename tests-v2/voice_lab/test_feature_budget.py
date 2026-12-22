"""CP223. Test the complete replay contract without importing real weights."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import feature_budget as budget
from experiment import Invalid
from hybrid_run import encode, sha
from test_ct2_outcome import _row
import test_read_capacity as cp216

trial = cp216.trial


@pytest.fixture
def lab(trial, monkeypatch):
    root, _, grid = trial
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(key, "1")
    meta = dict(
        runner="0" * 40,
        ct2=dict(binaries={"stock": "1" * 64}, source={"block": 32}),
        modules={"edge_reads.py": "2" * 64, "feature_pass.py": "3" * 64},
        cpu={"cpu_threads": 4},
    )
    monkeypatch.setattr(budget, "_scope", lambda path: ((path, 3), meta))
    monkeypatch.setattr(budget.ct.factor, "_environment", lambda: None)
    pcm = budget.cap._eligible(*budget.bank.inventory(root))
    source = dict(
        runner=budget.CP216,
        binaries=meta["ct2"]["binaries"],
        stock=meta["ct2"]["source"],
        engine={"cpu_threads": 4},
        modules={"edge_reads.py": "2" * 64},
    )
    refs = {}
    for order in budget.cap.ORDERS:
        refs[order] = {}
        for arm in budget.cap.ARMS:
            data = budget.cap._measure(root, pcm, arm, 4, order)
            header = dict(
                schema=budget.cap.SCHEMA,
                **budget.cap.FLAGS,
                source=source,
                arm=arm,
                threads=4,
                inventory=grid,
                order=order,
            )
            raw = budget.cap._receipt(header, pcm, data)
            budget.ct.store.store_new(
                root, root / f"cp216-{arm}-4-{order}", {"summary.json": raw}
            )
            refs[order][arm] = sha(raw)
    monkeypatch.setattr(budget, "REFERENCE", refs)
    calls = []

    def rows(pcm, order):
        return [
            _row(key, pcm, "Nexa, qué hora es")
            for key, _ in budget.ct.reads._plan(pcm, order)
        ]

    def native(path, pcm, order, mode):
        calls.append((path, mode, order))
        return rows(pcm, order), dict(
            before=[6000, 40, 0],
            load_ns=9,
            process_maxrss_kib=1024,
            samples=[[2100, 42, 1], [2200, 42, 2]],
        )

    def paired(path, pcm, order, pair=None):
        cpu = pair is None
        assert cpu or pair is budget.feature_pass.run
        calls.append((path, "cpu" if cpu else "mixed", order))
        a, b = rows(pcm, order), rows(pcm, order)
        b[0]["text"] = "Nexa, qué hora era"
        t = (
            None
            if cpu
            else dict(before=[6000, 40, 0], ready=[2100, 42, 1], after=[2200, 42, 2])
        )
        return dict(
            primary=a,
            candidate=b,
            rss_kib=1032,
            load_ns=17,
            telemetry=t,
            timers=[
                dict(encode_ns=3, transfer_ns=2, pair_ns=10 + i)
                for i in range(len(pcm))
            ],
        )

    monkeypatch.setattr(budget.ct, "_acquire", native)
    monkeypatch.setattr(budget.feature_gpu, "acquire", paired)
    monkeypatch.setattr(budget, "_cpu_pair", paired)
    return root, calls, meta


@pytest.mark.parametrize("mode", budget.MODES)
@pytest.mark.parametrize("order", budget.cap.ORDERS)
def test_separate_process_measurement_and_offline_replay(lab, mode, order, monkeypatch):
    root, calls, _ = lab
    args = (root, mode, order)
    pin = budget.run(*args)
    file = root / f"cp223-{mode}-{order}" / "summary.json"
    raw = file.read_bytes()
    assert sha(raw) == pin
    report = json.loads(raw)
    assert report["references"] == budget.REFERENCE[order]
    assert (
        report["production_authorized_by_report"] is False
        and report["synthetic_only"] is True
    )
    assert report["independent_encoders"] is False
    assert report["readers"][0] == (
        "base:cpu" if mode == "cpu" else "wla2:gpu" if mode == "wla2" else "base:gpu"
    )
    result = report["result"]
    if mode in ("mixed", "cpu"):
        assert result["vs_cpu"]["primary"]["any_changed"] == 0
        assert result["vs_cpu"]["candidate"]["words_changed"] == 1
        assert result["timed_ns"]["pair_ns"] == dict(p50=20, p95=30, p99=31)
    else:
        assert result["standalone"]["n"] == 22 and result["vs_cpu"]["any_changed"] == 0
    monkeypatch.setattr(
        budget.ct.factor, "_environment", lambda: pytest.fail("GPU used")
    )
    assert budget.run(*args, pin) == pin
    with pytest.raises(Invalid):
        budget.run(*args, "0" * 64)
    assert calls == [args]


@pytest.mark.parametrize(
    "key,value",
    [
        ("load_ns", False),
        ("load_ns", 0),
        ("rss_kib", 1.0),
        ("rss_kib", 2**63),
        ("encode_ns", True),
        ("encode_ns", 0),
        ("encode_ns", 6),
        ("transfer_ns", 0),
        ("transfer_ns", 6),
        ("transfer_ns", -1),
        ("pair_ns", 9),
        ("pair_ns", 2**63),
        ("pair_ns", False),
        ("other", 1),
        ("timers", []),
        ("primary", []),
        ("candidate", None),
        ("telemetry", {}),
    ],
)
def test_bad_clocks_and_shapes_rejected(lab, key, value):
    root, _, _ = lab
    args = (root, "cpu", "forward")
    budget.run(*args)
    path = root / "cp223-cpu-forward" / "summary.json"
    report = json.loads(path.read_bytes())
    payload = report["payload"]
    entry = payload if key in payload else payload["timers"][0]
    entry[key] = value
    raw = encode(report)
    path.write_bytes(raw)
    with pytest.raises(Invalid):
        budget.run(*args, sha(raw))


@pytest.mark.parametrize(
    "bad",
    [
        "arm",
        "reader",
        "reference",
        "clock",
        "grid",
        "result",
        "gpu",
        "flags",
        "extra",
        "order",
        "sha",
        "scores",
    ],
)
def test_all_seals_are_reconstructed(lab, bad):
    root, calls, _ = lab
    args = (root, "mixed", "reverse")
    budget.run(*args)
    path = root / "cp223-mixed-reverse" / "summary.json"
    d = json.loads(path.read_bytes())
    if bad == "arm":
        d["mode"] = "base"
    elif bad == "reader":
        d["readers"].reverse()
    elif bad == "reference":
        d["references"]["base"] = "4" * 64
    elif bad == "clock":
        d["payload"]["candidate"][1]["wall_ns"] = False
    elif bad == "grid":
        d["inventory"]["order"].reverse()
    elif bad == "result":
        d["result"]["candidate"]["n"] = 24
    elif bad == "gpu":
        d["payload"]["telemetry"]["before"][0] = 300
    elif bad == "flags":
        d["production_authorized_by_report"] = True
    elif bad == "extra":
        d["pcm"] = None
    elif bad == "order":
        d["payload"]["primary"].reverse()
    elif bad == "sha":
        d["payload"]["candidate"][1]["key"] = "a" * 64
    else:
        d["payload"]["primary"][1]["avg_logprob"] = 0.5
    raw = encode(d)
    path.write_bytes(raw)
    with pytest.raises(Invalid):
        budget.run(*args, sha(raw))
    assert calls == [args]


@pytest.mark.parametrize(
    "field",
    ["binaries", "stock", "engine", "runner", "modules", "payload", "original_hash"],
)
def test_drift_in_baseline_fails_before_loading(lab, field):
    root, calls, _ = lab
    path = root / "cp216-base-4-forward" / "summary.json"
    d = json.loads(path.read_bytes())
    if field in ("payload", "original_hash"):
        d["payload"]["rows"].reverse()
    else:
        d["source"][field] = {}
    raw = encode(d)
    path.write_bytes(raw)
    if field != "original_hash":
        budget.REFERENCE["forward"]["base"] = sha(raw)
    with pytest.raises(Invalid):
        budget.run(root, "cpu", "forward")
    assert not calls


def test_never_overwrite_or_finish_when_changed(lab, monkeypatch):
    root, calls, info = lab
    args = (root, "cpu", "forward")
    budget.run(*args)
    with pytest.raises(Invalid, match="cp223_exists"):
        budget.run(*args)
    assert calls == [args]
    seq = iter([0, 1])
    monkeypatch.setattr(budget, "_scope", lambda _: (next(seq), info))
    with pytest.raises(Invalid, match="cp223_changed"):
        budget.run(root, "cpu", "reverse")
    assert not (root / "cp223-cpu-reverse").exists()


@pytest.mark.parametrize(
    "mode,order,verify",
    [
        ("gpu", "forward", None),
        ("mixed", "bad", None),
        (1, "forward", None),
        ("base", None, None),
        ("cpu", "reverse", "ff"),
    ],
)
def test_invalid_arguments_before_inference(lab, mode, order, verify):
    root, calls, _ = lab
    with pytest.raises(Invalid):
        budget.run(root, mode, order, verify)
    assert not calls


def test_cli_and_environment(lab, capsys, monkeypatch):
    root, calls, _ = lab
    args = [str(root), "cpu", "forward"]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert budget.main(args) == 1
    assert capsys.readouterr() == ("", "cp223_invalid\n")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "2")
    assert budget.main(args) == 1
    assert capsys.readouterr() == ("", "cp223_invalid\n")
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "1")
    assert budget.main(args) == 0
    pin = capsys.readouterr().out.strip()
    assert len(pin) == 64 and budget.main([*args, "--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert budget.main([*args, "--verify", pin, "--verify", pin]) == 1
    assert capsys.readouterr() == ("", "cp223_invalid\n")
    assert len(calls) == 1


@pytest.mark.parametrize(
    "bad", ["shape", "device", "index", "dtype", "nan", "none", None]
)
def test_storage_view_on_cpu_only(bad, monkeypatch):
    class View:
        shape = [1, 1500, 1280]
        device = "cpu"
        device_index = 0
        dtype = "float32"

        def __array__(self, dtype=None, copy=None):
            return np.full(self.shape, np.nan if bad == "nan" else 0, dtype=np.float32)

    view = View()
    monkeypatch.setitem(
        sys.modules,
        "ctranslate2",
        SimpleNamespace(StorageView=View, DataType=SimpleNamespace(float32="float32")),
    )
    if bad == "shape":
        view.shape = [1, 1400, 1280]
    elif bad == "device":
        view.device = "cuda"
    elif bad == "index":
        view.device_index = False
    elif bad == "dtype":
        view.dtype = "float16"
    elif bad == "none":
        view = None
    if bad is None:
        assert budget._transfer_cpu(view) is view
    else:
        with pytest.raises(Invalid):
            budget._transfer_cpu(view)


@pytest.mark.parametrize("bad", [None, "same", "skip", "crossed"])
def test_cpu_loop_uses_distinct_backends_and_single_transfer(trial, monkeypatch, bad):
    root, _, _ = trial
    pcm = budget.cap._eligible(*budget.bank.inventory(root))
    a, b = object(), object()
    holder = object()
    ids = []

    def load(path, compute, *, threads):
        assert compute == "int8_float32" and threads == 4 and isinstance(path, Path)
        ids.append(path)
        return SimpleNamespace(model=a if bad == "same" or len(ids) == 1 else b)

    monkeypatch.setattr(budget.reader, "open_model", load)
    monkeypatch.setattr(budget.reader, "_context", lambda **_: (None, holder))
    monkeypatch.setattr(budget.reader, "_engine", lambda m, c, o: m.model)
    monkeypatch.setattr(
        budget.feature_gpu, "_engine", lambda m, g: m.model if not g else None
    )

    def decoder(model, slot):
        assert slot is holder

        def decode(x):
            key = sha(x.tobytes())
            row = _row(key, pcm, "Nexa, qué hora es")
            del row["key"], row["samples"]
            return row

        return decode

    monkeypatch.setattr(budget.reader, "_decoder", decoder)
    transfers = []
    monkeypatch.setattr(budget, "_transfer_cpu", lambda t: transfers.append(t) or t)

    def pair(one, two, read, x, *, transfer):
        first = read(two if bad == "crossed" else one, x)
        if bad != "skip":
            transfer(holder)
        return first, read(two, x), dict(encode_ns=1, transfer_ns=1, pair_ns=15)

    monkeypatch.setattr(budget.feature_pass, "run", pair)
    if bad is not None:
        with pytest.raises(Invalid):
            budget._cpu_pair(root, pcm, "reverse")
        return
    d = budget._cpu_pair(root, pcm, "reverse")
    assert len(transfers) == 22 and d["primary"] == d["candidate"]
    assert d["primary"][0]["samples"] == 64000
    assert len(ids) == 2 and ids[0].name == "whisper-v3-turbo" and ids[1].name == "wla2"
