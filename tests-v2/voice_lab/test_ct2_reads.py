"""WT102-D. Exercise the ordinary KZA worker with an inert in-memory engine."""

from dataclasses import replace
from hashlib import sha256
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

import ct2_reads as lab
from experiment import Invalid

OPTIONS = dict(
    language="es",
    beam_size=5,
    best_of=1,
    temperature=0.0,
    compression_ratio_threshold=2.0,
    log_prob_threshold=-3.0,
    repetition_penalty=1.05,
    no_repeat_ngram_size=4,
    initial_prompt=None,
    condition_on_previous_text=False,
    vad_filter=False,
)


def _pcm(*arrays):
    pcm = {}
    for x in arrays:
        x.setflags(write=False)
        pcm[sha256(x.tobytes()).hexdigest()] = x
    return pcm


def _segment(text=" palabra ", ratio=1.3, prob=-0.3, silence=0.12):
    return NS(
        text=text, compression_ratio=ratio, avg_logprob=prob, no_speech_prob=silence
    )


class Model:
    def __init__(self):
        self.model = NS(
            device="cuda",
            device_index=[0],
            compute_type="float16",
            is_multilingual=True,
        )
        self.calls = []
        self.segments = lambda x: []
        self.info = NS(
            language="es", transcription_options=NS(without_timestamps=False)
        )

    def transcribe(self, audio, *, without_timestamps=False, **kwargs):
        self.calls.append((audio, without_timestamps, kwargs))
        return iter(self.segments(audio)), self.info


@pytest.mark.parametrize("order", ["forward", "reverse"])
def test_real_worker_with_inert_model_has_no_hints_or_padding(order, capsys):
    model = Model()
    pcm = _pcm(
        np.array([-1.0, 0.0, 1.0], dtype="<f4"),
        np.zeros(112000, dtype="<f4"),
        np.array([0.31], dtype="<f4"),
    )
    model.segments = (
        lambda x: [
            _segment(" Primer  tramo, ", 1.2, -0.2, 0.1),
            _segment(" ¡ÁRBOL! ", 1.3, -0.3, 0.3),
        ]
        if x.size == 3
        else []
    )
    rows = lab.read(model, pcm, order)
    keys = list(pcm)[:: 1 if order == "forward" else -1]
    assert [r["key"] for r in rows] == keys
    for k, call, row in zip(keys, model.calls, rows, strict=True):
        audio, timestamps, options = call
        assert audio is pcm[k] and not audio.flags.writeable and not timestamps
        assert options == OPTIONS
        assert row["samples"] == audio.size
        if audio.size == 3:
            assert row["text"] == "Primer  tramo, ¡ÁRBOL!"
            assert row["compression_ratio"] == float(np.float32(1.3)) != 1.3
            assert row["avg_logprob"] == -0.25
            assert row["no_speech_prob"] == float(np.float32(0.2)) != 0.2
        else:
            assert row["text"] == ""
            assert row["avg_logprob"] == row["compression_ratio"] == 0.0
            assert row["no_speech_prob"] == 1.0
        assert row.keys() == {
            "key",
            "samples",
            "text",
            "compression_ratio",
            "avg_logprob",
            "no_speech_prob",
            "wall_ns",
            "cpu_ns",
            "worker_ms",
        }
    decoded = json.loads(json.dumps(rows, allow_nan=False))
    assert lab.validate(decoded, pcm, order) is decoded
    assert capsys.readouterr() == ("", "")


def test_clocks_enclose_only_slot_and_lazy_iteration(monkeypatch):
    model = Model()
    pcm = _pcm(np.zeros(2, dtype="<f4"))
    events = []

    def timed(name, steps):
        ns = iter(steps)

        def stamp():
            events.append(name)
            return next(ns)

        return stamp

    def stream(x):
        events.append("first")
        yield _segment()
        events.append("done")

    model.segments = stream
    slot = lab.factor._worker()
    monkeypatch.setattr(slot, "time", NS(perf_counter=timed("worker", [0.0, 0.125])))
    monkeypatch.setattr(
        lab,
        "time",
        NS(
            perf_counter_ns=timed("wall", [10, 125_000_104]),
            process_time_ns=timed("cpu", [50, 175_000_100]),
        ),
    )
    (row,) = lab.read(model, pcm, "forward")
    assert (row["wall_ns"], row["cpu_ns"], row["worker_ms"]) == (
        125_000_094,
        175_000_050,
        125,
    )
    assert events == ["wall", "cpu", "worker", "first", "done", "worker", "cpu", "wall"]


@pytest.mark.parametrize(
    ("attr", "bad"),
    [
        ("device", "cpu"),
        ("device_index", [1]),
        ("device_index", [False]),
        ("device_index", [0, 1]),
        ("compute_type", "int8"),
        ("is_multilingual", False),
    ],
)
def test_no_call_on_runtime_mismatch(attr, bad):
    model = Model()
    setattr(model.model, attr, bad)
    with pytest.raises(Invalid, match="^wt102_engine$"):
        lab.read(model, _pcm(np.zeros(1, dtype="<f4")), "forward")
    assert not model.calls


@pytest.mark.parametrize(
    "bad",
    [
        "recipe",
        "default",
        "kwargs",
        "twice",
        "skipped",
        "identity",
        "language",
        "timestamps",
        "model_id",
    ],
)
def test_ordinary_options_and_call_count(monkeypatch, bad):
    model = Model()
    pcm = _pcm(np.zeros(4, dtype="<f4"))
    slot = lab.factor._worker()
    original = slot.transcribe_blocking
    if bad == "recipe":
        monkeypatch.setitem(lab.dt.WORKER, "best_of", 2)
    elif bad == "default":
        model.transcribe = lambda audio, without_timestamps=True: None
    elif bad == "language":
        model.info.language = "en"
    elif bad == "timestamps":
        model.info.transcription_options.without_timestamps = True
    else:

        def drift(proxy, x, opts, model_id):
            if bad == "kwargs":
                opts = replace(opts, beam_size=4)
            if bad == "identity":
                x = x.copy()
            if bad == "twice":
                original(proxy, x, opts, model_id)
            if bad == "skipped":
                return slot.Transcription("", 0.0, 0.0, 1.0, 0, model_id)
            result = original(proxy, x, opts, model_id)
            return replace(result, model_id="other") if bad == "model_id" else result

        monkeypatch.setattr(slot, "transcribe_blocking", drift)
    code = {
        "recipe": "wt102_options",
        "default": "unexpected_runtime",
        "model_id": "wt102_worker",
    }.get(bad, "wt102_call")
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.read(model, pcm, "forward")
    assert len(model.calls) == int(
        bad in ("twice", "language", "timestamps", "model_id")
    )


def test_failed_call_cannot_be_retried_on_the_same_signal(monkeypatch):
    calls = []
    slot = lab.factor._worker()

    def fail(*args):
        calls.append(1)
        raise RuntimeError

    def twice(model, proxy):
        def decode(x):
            with pytest.raises(RuntimeError):
                proxy.transcribe_blocking()
            proxy.transcribe_blocking()

        return {"A": decode}

    monkeypatch.setattr(slot, "transcribe_blocking", fail)
    monkeypatch.setattr(lab.dt, "decoders", twice)
    with pytest.raises(Invalid, match="^wt102_call$"):
        lab.read(Model(), _pcm(np.zeros(1, dtype="<f4")), "forward")
    assert calls == [1]


@pytest.mark.parametrize("failure", [RuntimeError, Invalid])
def test_late_iteration_failure_aborts_without_disclosing_exception(failure, capsys):
    model = Model()

    def broken(x):
        yield _segment("private segment")
        if x.size == 2:
            raise failure("private exception")

    model.segments = broken
    pcm = _pcm(*(np.zeros(n, dtype="<f4") for n in (1, 2, 3)))
    with pytest.raises(Invalid, match="^wt102_call$") as err:
        lab.read(model, pcm, "forward")
    assert err.value.__suppress_context__ and len(model.calls) == 2
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    ("segment", "reason"),
    [
        (_segment("ñ" * 2049), "row"),
        (_segment("a\x00b"), "row"),
        (_segment("\ud800"), "row"),
        (_segment(ratio=float("nan")), "call"),
        (_segment(prob=-float("inf")), "call"),
        (_segment(prob=1e100), "call"),
        (_segment(silence=1.00000001), "scores"),
    ],
)
def test_invalid_text_scores_and_nonfinite_segment(segment, reason):
    model = Model()
    model.segments = lambda x: [_segment(silence=1.0), segment]
    with pytest.raises(Invalid, match=f"^wt102_{reason}$"):
        lab.read(model, _pcm(np.zeros(1, dtype="<f4")), "forward")


def test_validate_full_capacity_without_loading_worker(monkeypatch):
    monkeypatch.setattr(lab.factor, "_worker", lambda: pytest.fail("unexpected worker"))
    pcm = _pcm(*(np.array([i / 4608], dtype="<f4") for i in range(4608)))
    rows = [
        dict(
            key=k,
            samples=1,
            text="ñ" * 2048 if i == 0 else "",
            compression_ratio=0.0,
            avg_logprob=0.0,
            no_speech_prob=1.0,
            wall_ns=999_000,
            cpu_ns=0,
            worker_ms=1,
        )
        for i, k in enumerate(reversed(pcm))
    ]
    assert len(lab.validate(rows, pcm, "reverse")) == 4608
    pcm.update(_pcm(np.array([-1.0], dtype="<f4")))
    with pytest.raises(Invalid, match="^wt102_inventory$"):
        lab.validate(rows, pcm, "reverse")


@pytest.mark.parametrize(
    "bad",
    [
        np.array([], dtype="<f4"),
        np.zeros(112001, dtype="<f4"),
        np.zeros((3, 1), dtype="<f4"),
        np.zeros(1, dtype=">f4"),
        np.zeros(1, dtype="<f8"),
        np.zeros(6, dtype="<f4")[::2],
        np.zeros(1, dtype=np.dtype("<f4", metadata={"a": 1})),
        *(np.array([k], dtype="<f4") for k in (np.nan, np.inf, -np.inf, 1.001, -1.001)),
    ],
)
def test_entire_catalog_checked_before_inference(bad):
    model = Model()
    with pytest.raises(Invalid, match="^wt102_pcm$"):
        lab.read(model, _pcm(np.ones(9, dtype="<f4"), bad), "forward")
    assert not model.calls


@pytest.mark.parametrize(
    "bad", ["writable", "digest", "order", "empty", "other", "nontext_key"]
)
def test_wrong_schedule(bad):
    model = Model()
    x = np.zeros(1, dtype="<f4")
    pcm = _pcm(x)
    if bad == "writable":
        x.setflags(write=True)
    if bad == "digest":
        pcm = {"f" * 64: x}
    if bad == "nontext_key":
        pcm = {next(iter(pcm)).encode(): x}
    if bad == "empty":
        pcm = {}
    if bad == "other":
        pcm = list(pcm)
    reason = {"order": "order", "empty": "inventory", "other": "inventory"}.get(
        bad, "pcm"
    )
    with pytest.raises(Invalid, match=f"^wt102_{reason}$"):
        lab.read(model, pcm, "forward " if bad == "order" else "reverse")
    assert not model.calls


@pytest.mark.parametrize(
    "bad", ["current", "previous", "later", "unlocked", "reorder", "replace", "device"]
)
def test_recheck_inputs_and_model_after_work(bad):
    model = Model()
    x, y, z = (np.zeros(n, dtype="<f4") for n in (1, 2, 3))
    pcm = _pcm(x, y, z)

    def mutate(audio):
        if audio is y:
            if bad in ("previous", "later", "current", "unlocked"):
                v = {"previous": x, "later": z}.get(bad, y)
                v.setflags(write=True)
                if bad != "unlocked":
                    v[0] = 1
                    v.setflags(write=False)
            elif bad == "reorder":
                k = next(iter(pcm))
                pcm[k] = pcm.pop(k)
            elif bad == "replace":
                pcm.update(_pcm(x.copy()))
            else:
                model.model.device_index = [1]
        return []

    model.segments = mutate
    reason = {"device": "engine", "replace": "changed", "reorder": "row"}.get(
        bad, "pcm"
    )
    with pytest.raises(Invalid, match=f"^wt102_{reason}$"):
        lab.read(model, pcm, "forward")
    if bad in ("current", "later", "unlocked", "device"):
        assert len(model.calls) == 2


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("samples", True, "wt102_row"),
        ("samples", 2, "wt102_row"),
        ("key", "1" * 64, "wt102_row"),
        ("text", None, "wt102_row"),
        ("text", "\x00", "wt102_row"),
        ("text", "ñ" * 2049, "wt102_row"),
        ("eos", True, "wt102_row"),
        ("worker_ms", 1.0, "wt102_clock"),
        ("worker_ms", -1, "wt102_clock"),
        ("worker_ms", 2**32, "wt102_clock"),
        ("worker_ms", 1, "wt102_clock"),
        ("wall_ns", 0, "wt102_clock"),
        ("wall_ns", 2**63, "wt102_clock"),
        ("cpu_ns", False, "wt102_clock"),
        ("cpu_ns", 2**63, "wt102_clock"),
        ("cpu_ns", -1, "wt102_clock"),
        ("avg_logprob", -0.1, "wt102_wire"),
        ("avg_logprob", 0.5, "wt102_scores"),
        ("compression_ratio", True, "fa1_float"),
        ("no_speech_prob", 1.1, "wt102_scores"),
        ("avg_logprob", float("nan"), "fa1_float"),
        ("compression_ratio", -0.5, "wt102_scores"),
        ("no_speech_prob", -1.0, "wt102_scores"),
    ],
)
def test_reject_malformed_replay(field, value, code):
    pcm = _pcm(np.zeros(1, dtype="<f4"))
    row = dict(
        key=next(iter(pcm)),
        samples=1,
        text="",
        compression_ratio=0.0,
        avg_logprob=0.0,
        no_speech_prob=1.0,
        wall_ns=998_999,
        cpu_ns=0,
        worker_ms=0,
    )
    lab.validate([row], pcm, "forward")
    if field == "worker_ms" and value == 2**32:
        row["wall_ns"] = 2**32 * 1_000_000
    row[field] = value
    with pytest.raises(Invalid, match=f"^{code}$"):
        lab.validate([row], pcm, "forward")


def test_replay_preserves_insertion_order_and_completeness():
    pcm = _pcm(np.ones(9, dtype="<f4"), np.zeros(7, dtype="<f4"))
    rows = lab.read(Model(), pcm, "forward")
    for changed in (rows[::-1], rows[:1], rows + [rows[1]], [rows[0]] * 2, tuple(rows)):
        reason = (
            "row" if type(changed) is list and len(changed) == len(rows) else "count"
        )
        with pytest.raises(Invalid, match=f"^wt102_{reason}$"):
            lab.validate(changed, pcm, "forward")
    with pytest.raises(Invalid, match="^wt102_row$"):
        lab.validate(rows, pcm, "reverse")
