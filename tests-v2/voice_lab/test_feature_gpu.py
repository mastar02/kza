"""CP223-G. Synthetic worker calls and in-memory CT2 doubles only."""

from copy import copy
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from experiment import Invalid
import feature_gpu as lab
from test_ct2_reads import Model, OPTIONS, _pcm, _segment


class View:
    def __init__(self, device="cuda", dtype="f16", value=0.5):
        self.device = device
        self.device_index = 0
        self.dtype = dtype
        self.shape = [1, 1500, 1280]
        self.value = value

    def to_device(self, device):
        assert (self.device, self.dtype, device) == ("cuda", "f16", "cpu")
        return View(device, self.dtype, self.value)

    def to(self, dtype):
        assert (self.device, self.dtype, dtype) == ("cpu", "f16", "f32")
        return View(self.device, dtype, self.value)

    def __array__(self, dtype=None, copy=None):
        assert (self.device, self.dtype) == ("cpu", "f32")
        return np.broadcast_to(np.float32(self.value), self.shape)


def pair(primary, candidate, read, x, *, transfer):
    first = read(copy(primary), x)
    memory = transfer(View())
    assert type(memory) is View and memory.dtype == "f32" and memory.device == "cpu"
    second = read(copy(candidate), x)
    timers = dict(
        encode_ns=1, transfer_ns=2, pair_ns=first["wall_ns"] + second["wall_ns"] + 3
    )
    return first, second, timers


@pytest.fixture
def trial(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    base, adapted = root / "assets/models/whisper-v3-turbo", root / "wt102-ct2/wla2"
    for folder in (base, adapted):
        folder.mkdir(mode=0o700, parents=True)
        for name in lab.run.export.STOCK:
            (folder / name).touch(mode=0o600)
    for k, v in lab.factor.ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(lab.factor, "sys", NS(platform="linux", path=sys.path))
    monkeypatch.setitem(
        sys.modules, "huggingface_hub.constants", NS(HF_HUB_OFFLINE=True)
    )
    monkeypatch.setitem(
        sys.modules,
        "ctranslate2",
        NS(
            StorageView=View,
            Device=NS(cpu="cpu"),
            DataType=NS(float16="f16", float32="f32"),
        ),
    )
    pcm = _pcm(
        *(np.full(n, i / 32, "<f4") for i, n in enumerate([5120] * 21 + [64000]))
    )
    models, log = [], []
    samples = [[4096, 76, 29], [1350, 78, 100], [2000, 63, 40]]

    def query(cmd, **kw):
        assert "--id=0" in cmd and cmd[0] == "nvidia-smi"
        log.append("sample")
        return ", ".join(map(str, samples.pop(0)))

    def load(path, **kwargs):
        log.append((path, kwargs))
        m = Model()
        m.model.device = kwargs["device"]
        m.model.compute_type = kwargs["compute_type"]
        m.model.model_is_loaded = True
        m.model.num_workers = 1
        m.model.n_mels = 128
        m.segments = lambda x: [_segment(m.model.device)] if x[0] else []
        models.append(m)
        return m

    def digest(path):
        assert path == Path(__file__).parent / "assets/silero_vad_v6.onnx"
        return lab.factor.VAD

    monkeypatch.setattr(lab.factor, "subprocess", NS(check_output=query, DEVNULL=-3))
    monkeypatch.setattr(lab.run.exp, "digest", digest)
    monkeypatch.setitem(
        sys.modules, "faster_whisper", NS(__file__=__file__, WhisperModel=load)
    )
    monkeypatch.setattr(
        lab, "resource", NS(RUSAGE_SELF=0, getrusage=lambda _: NS(ru_maxrss=8192))
    )
    return NS(
        root=root,
        base=base,
        adapted=adapted,
        pcm=pcm,
        models=models,
        log=log,
        samples=samples,
    )


@pytest.mark.parametrize("order", ["forward", "reverse"])
def test_both_real_slot_decoders_short_and_long_in_effective_order(
    trial, order, capsys
):
    telemetry = dict(zip(("before", "ready", "after"), trial.samples, strict=True))
    result = lab.acquire(trial.root, trial.pcm, order, pair)
    assert result.keys() == {
        "primary",
        "candidate",
        "timers",
        "load_ns",
        "rss_kib",
        "telemetry",
    }
    assert result["telemetry"] == telemetry
    assert result["rss_kib"] == 8192 and result["load_ns"] > 0
    common = dict(device_index=0, num_workers=1, local_files_only=True)
    assert trial.log == [
        "sample",
        (
            str(trial.base),
            dict(**common, device="cuda", compute_type="float16", cpu_threads=2),
        ),
        (
            str(trial.adapted),
            dict(**common, device="cpu", compute_type="int8_float32", cpu_threads=4),
        ),
        "sample",
        "sample",
    ]
    assert len(result["timers"]) == 22
    assert all(s["encode_ns"] == 1 and s["transfer_ns"] == 2 for s in result["timers"])
    keys = list(trial.pcm)
    if order == "reverse":
        keys.reverse()
    for arm, backend, model in zip(
        ("primary", "candidate"), ("cuda", "cpu"), trial.models, strict=True
    ):
        rows = result[arm]
        assert lab.reads.validate(rows, trial.pcm, order) is rows
        assert [r["key"] for r in rows] == keys
        for k, row, (x, without, opts) in zip(keys, rows, model.calls, strict=True):
            assert x is trial.pcm[k] and without is False and opts == OPTIONS
            assert row["text"] == (backend if x[0] else "")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    with pytest.raises(Invalid, match="^cr195_device$"):
        lab.cpu._cpu("int8_float32")
    assert capsys.readouterr() == ("", "")


def rejected(trial, callback=pair, order="forward"):
    with pytest.raises(Invalid, match="^cp223_acquire$") as exc:
        lab.acquire(trial.root, trial.pcm, order, callback)
    assert exc.value.__context__ is exc.value.__cause__ is None


@pytest.mark.parametrize(
    "fault",
    [
        "few",
        "many",
        "short",
        "long",
        "writable",
        "bad-key",
        "order",
        "alias",
        "missing",
        "online",
        "gpu",
    ],
)
def test_preflight_rejects_before_loading(trial, fault, monkeypatch):
    if fault in ("few", "short", "long", "writable", "bad-key"):
        k, x = trial.pcm.popitem()
        if fault in ("short", "long"):
            trial.pcm.update(
                _pcm(np.ones(5119 if fault == "short" else 64001, dtype="<f4"))
            )
        elif fault == "writable":
            trial.pcm[k] = x.copy()
        elif fault == "bad-key":
            trial.pcm["0" * 64] = x
    elif fault == "many":
        trial.pcm.update(_pcm(np.ones(5120, "<f4")))
    elif fault == "alias":
        tmp = trial.adapted.with_name("alias")
        trial.adapted.rename(tmp)
        trial.adapted.symlink_to(tmp, target_is_directory=True)
    elif fault == "missing":
        (trial.base / "model.bin").unlink()
    elif fault == "online":
        monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    elif fault == "gpu":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    rejected(trial, order="back" if fault == "order" else "forward")
    assert not trial.models


@pytest.mark.parametrize(
    ("stage", "bad"),
    [
        ("before", [4095, 20, 0]),
        ("before", [4096, 77, 0]),
        ("before", [4096, 20, 30]),
        ("ready", [1349, 20, 0]),
        ("ready", [1350, 79, 0]),
        ("after", [1350, 78, 101]),
        ("after", [1350, False, 1]),
        ("ready", [1350, 78]),
        ("before", (4096, 30, 0)),
    ],
)
def test_telemetry_reopen_replays_loading_budget_only_before(stage, bad):
    valid = dict(before=[4096, 76, 29], ready=[1350, 78, 100], after=[1350, 0, 0])
    lab.validate_telemetry(valid)
    with pytest.raises(Invalid):
        lab.validate_telemetry(valid | {stage: bad})
    with pytest.raises(Invalid, match="cp223_telemetry"):
        lab.validate_telemetry({k: v for k, v in valid.items() if k != stage})


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_exhausted_budget_stops_acquisition(trial, stage):
    trial.samples[stage] = [34, 50, 0]
    rejected(trial)
    assert trial.log.count("sample") == stage + 1
    assert sum(len(m.calls) for m in trial.models) == (44 if stage == 2 else 0)


@pytest.mark.parametrize(
    ("attr", "bad"),
    [
        ("shape", [1, 1501, 1280]),
        ("shape", [True, 1500, 1280]),
        ("dtype", "f32"),
        ("device", "cpu"),
        ("device_index", False),
        ("device_index", 1),
        ("value", np.nan),
        ("value", np.inf),
        ("value", -np.inf),
    ],
)
def test_invalid_transfer_cannot_reach_candidate(trial, attr, bad):
    def callback(a, b, read, x, *, transfer):
        view = View()
        setattr(view, attr, bad)
        return pair(a, b, read, x, transfer=lambda _: transfer(view))

    rejected(trial, callback)
    assert not trial.models[1].calls


@pytest.mark.parametrize("fault", ["host", "wrong_type", "cpu_dtype", "cpu_shape"])
def test_host_and_float_conversion_verified(trial, fault, monkeypatch):
    if fault == "host":
        monkeypatch.setattr(View, "to_device", lambda self, _: self)
    elif fault == "wrong_type":
        monkeypatch.setattr(View, "to", lambda self, _: self)
    else:
        dtype = np.float16 if fault == "cpu_dtype" else np.float32
        shape = [1, 1500, 1280] if fault == "cpu_dtype" else [1, 1499, 1280]
        monkeypatch.setattr(
            View,
            "__array__",
            lambda self, dtype_=None, copy=None: np.zeros(shape, dtype),
        )
    with pytest.raises(Invalid):
        lab._transfer(View())


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("device", "cuda"),
        ("device_index", [1]),
        ("device_index", [False]),
        ("compute_type", "int8"),
        ("model_is_loaded", False),
        ("num_workers", True),
        ("n_mels", 80),
        ("is_multilingual", False),
    ],
)
def test_cpu_never_falls_back(trial, name, value, monkeypatch):
    fw = sys.modules["faster_whisper"]
    original = fw.WhisperModel

    def load(path, **options):
        m = original(path, **options)
        if options["device"] == "cpu":
            setattr(m.model, name, value)
        return m

    monkeypatch.setattr(fw, "WhisperModel", load)
    rejected(trial)
    assert len(trial.models) == 2 and all(not m.calls for m in trial.models)


@pytest.mark.parametrize(
    "fault",
    [
        "backend",
        "device",
        "unload",
        "changed_pcm",
        "copied_pcm",
        "signal",
        "missing_read",
        "repeat_read",
        "skip_transfer",
        "repeat_transfer",
        "swapped",
        "replacement",
        "extra",
        "negative",
        "duration",
        "exception",
        "files",
    ],
)
def test_no_partial_or_substituted_result(trial, fault, capsys):
    def bad(a, b, read, x, *, transfer):
        if fault == "missing_read":
            return {}, {}, {}
        if fault == "repeat_read":
            read(a, x)
        if fault == "copied_pcm":
            read(a, x.copy())
        if fault == "exception":
            raise Invalid("untrusted diagnostic")
        if fault == "repeat_transfer":
            transfer(View())
        tx = (lambda _: View("cpu", "f32")) if fault == "skip_transfer" else transfer
        r, s, t = pair(a, b, read, x, transfer=tx)
        if fault == "backend":
            b.model = copy(b.model)
        elif fault == "device":
            a.model.device_index = [False]
        elif fault == "unload":
            a.model.model_is_loaded = False
        elif fault == "changed_pcm":
            x.setflags(write=True)
            x[0] = 1
            x.setflags(write=False)
        elif fault == "signal":
            trial.pcm[next(iter(trial.pcm))] = x.copy()
        elif fault == "swapped":
            return s, r, t
        elif fault == "replacement":
            r["text"] = "injected"
        elif fault == "extra":
            t["tag"] = "arbitrary"
        elif fault == "negative":
            t["encode_ns"] = False
        elif fault == "duration":
            t["pair_ns"] = 1
        elif fault == "files":
            (trial.adapted / "model.bin").touch()
        return r, s, t

    rejected(trial, bad)
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    "fault", ["retry", "masked_transfer", "late_retry", "interval_type"]
)
def test_pair_cannot_swallow_errors_or_change_integer_clock_type(trial, fault):
    def bad(a, b, read, x, *, transfer):
        if fault == "retry":
            with pytest.raises(Invalid):
                read(a, x.copy())
        if fault == "masked_transfer":
            with pytest.raises(Invalid):
                transfer(View("cpu"))
            return pair(a, b, read, x, transfer=lambda _: View("cpu", "f32"))
        first, second, stats = pair(a, b, read, x, transfer=transfer)
        if fault == "late_retry":
            with pytest.raises(Invalid):
                read(b, x)
        if fault == "interval_type":
            first["cpu_ns"] = float(first["cpu_ns"])
        return first, second, stats

    rejected(trial, bad)
