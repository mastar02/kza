"""AC8. Only artificial signals and doubles. Never open a model or device."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import tempo_run as t
from experiment import Invalid
from hybrid_run import encode, sha

R = t.rec
N = 29 * 1280
LABEL = "ac8-synthetic-test"


def signal(i=1, samples=N):
    return np.frombuffer(np.full(samples, i / 16, "<f4").tobytes(), dtype="<f4")


@pytest.fixture
def bank(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    indices = {2: "dos", 0: "cero", 3: "tres"}
    data = SimpleNamespace(
        pcm=tuple(signal(i + 1) for i in range(4)), rows=["fixture"], keys=list(indices)
    )
    inputs, calls = {}, []

    def view(profile):
        def render(x):
            n = x.size * 9 // 8 if profile == "expand" else x.size
            y = signal(-int(x[0] * 16), n)
            return y, int(profile == "late")

        return render

    for name in ("late", "expand"):
        monkeypatch.setitem(
            sys.modules, "tempo_" + name, SimpleNamespace(render=view(name))
        )
    for i in indices:
        for p in R.PROFILES:
            y, _ = R.render(data.pcm[i], p)
            inputs[sha(y)] = (i, p)

    def recognize(y):
        key = inputs[sha(y)]
        calls.append(key)
        return indices[key[0]] if key[1] == "neutral" else key[1]

    def compare(rows, readings):
        assert rows == data.rows and list(readings) == [0, 2, 3]
        for i, expected in indices.items():
            assert readings[i] == dict(neutral=expected, expand="expand", late="late")
        return dict(
            production_authorized_by_report=False,
            synthetic_only=True,
            independent_validation=False,
            n=len(rows),
        )

    monkeypatch.setattr(t, "source", lambda _: {"test": True})
    monkeypatch.setattr(t.fa.si, "weights", lambda _: {"weights": True})
    monkeypatch.setattr(t.inputs, "evaluation", lambda _: data)
    monkeypatch.setattr(t.pcm, "inventory", lambda _: indices)
    monkeypatch.setattr(t, "decoder", lambda _: recognize)
    monkeypatch.setattr(t, "comparison", compare)
    monkeypatch.setattr(t.ac5, "sample", lambda n: [n, 3000, 62, 7, 2056])
    monkeypatch.setattr(t.resource, "setrlimit", lambda *_: None)
    pin = t.run(root, LABEL, preflight=True)
    assert not calls and not list(root.iterdir())
    return SimpleNamespace(
        root=root,
        path=root / (LABEL + ".json"),
        indices=indices,
        data=data,
        calls=calls,
        pin=pin,
    )


def test_rotation_mirrored_records_and_blind_verification(bank, monkeypatch):
    f = [
        (0, "neutral"),
        (0, "expand"),
        (0, "late"),
        (2, "expand"),
        (2, "late"),
        (2, "neutral"),
        (3, "late"),
        (3, "neutral"),
        (3, "expand"),
    ]
    stamp = t.run(bank.root, LABEL, signals=bank.pin)
    assert f + f[::-1] == bank.calls
    raw = bank.path.read_bytes()
    assert sha(raw) == stamp
    record = json.loads(raw)
    assert record["signals_sha256"] == bank.pin
    assert record["production_authorized_by_report"] is False
    assert record["independent_validation"] is False
    assert record["synthetic_only"] is True
    assert record["measurements"]["gpu"]["samples"] == 3
    for order in t.tape.PASSES:
        v = record["measurements"]["passes"][order]
        assert v["late"]["limited"] == v["late"]["clips_limited"] == 3
        assert v["expand"]["samples"] == N * 3 * 9 // 8
        assert v["neutral"]["decode_ns"]["n"] == 3
    monkeypatch.setattr(
        t, "decoder", lambda _: pytest.fail("verification opened decoder")
    )
    monkeypatch.setattr(t.ac5, "sample", lambda _: pytest.fail("GPU opened"))
    assert t.run(bank.root, LABEL, signals=bank.pin, verify=stamp) == stamp
    with pytest.raises(Invalid, match="q17_existing"):
        t.run(bank.root, LABEL, signals=bank.pin)


def test_percentile_upper_rank():
    assert R._percentiles(range(103, 0, -1)) == dict(
        n=103, p50=52, p95=98, p99=102, total=5356, maximum=103
    )


@pytest.mark.parametrize(
    "col,bad,code",
    [
        (0, False, "ac8_schedule"),
        (0, 2, "ac8_schedule"),
        (1, "peak", "ac8_schedule"),
        (2, N + 1, "ac8_length"),
        (2, float(N), "ac8_length"),
        (3, True, "ac8_length"),
        (3, -1, "ac8_length"),
        (3, 1, "ac8_length"),
        (4, "0" * 63, "ac8_digest"),
        (4, "0" * 64, "ac8_repeat"),
        (5, "otro", "ac8_identity"),
        (5, False, "ac8_text"),
        (5, "\0", "ac8_text"),
        (5, "ñ" * 2049, "ac8_text"),
        (6, 0, "ac5_measurement"),
        (7, False, "ac5_measurement"),
        (8, -3, "ac5_measurement"),
    ],
)
def test_tampered_measurement_even_after_resigning(bank, col, bad, code):
    t.run(bank.root, LABEL, signals=bank.pin)
    doc = json.loads(bank.path.read_bytes())
    doc["observations"]["forward"][0][col] = bad
    raw = encode(doc)
    bank.path.write_bytes(raw)
    with pytest.raises(Invalid, match=code):
        t.run(bank.root, LABEL, signals=bank.pin, verify=sha(raw))


@pytest.mark.parametrize(
    "fault,code",
    [
        ("reuse", "ac8_signals"),
        ("inverted", "ac8_schedule"),
        ("missing", "ac8_size"),
        ("changed", "ac8_repeat"),
        ("counts", "ac8_recompute"),
        ("report", "ac8_recompute"),
        ("wall", "ac8_usage"),
        ("cpu", "ac8_usage"),
        ("sensor", "ac5_samples"),
        ("too_hot", "fa1_gpu_budget"),
        ("pass", "ac8_passes"),
        ("row", "ac8_row"),
    ],
)
def test_anomalies(bank, fault, code):
    t.run(bank.root, LABEL, signals=bank.pin)
    d = json.loads(bank.path.read_bytes())
    f = d["observations"]["forward"]
    r = d["observations"]["reverse"]
    if fault == "reuse":
        r[-2][4] = f[1][4] = f[0][4]
    elif fault == "inverted":
        r.reverse()
    elif fault == "changed":
        r[-2][5] = "sin coincidencia"
    elif fault == "missing":
        f.pop()
    elif fault == "counts":
        d["measurements"]["passes"]["forward"]["expand"]["limited"] = 42
    elif fault == "report":
        d["production_authorized_by_report"] = True
    elif fault == "wall":
        d["usage"]["wall_ns"] = d["usage"]["load_ns"]
    elif fault == "cpu":
        d["usage"]["process_ns"] = 1
        r[0][8] = 2
    elif fault == "sensor":
        d["samples"].pop()
    elif fault == "too_hot":
        d["samples"][1][2] = 80
    elif fault == "pass":
        d["observations"]["other"] = []
    elif fault == "row":
        f[1].append("extra")
    else:
        pytest.fail()
    raw = encode(d)
    bank.path.write_bytes(raw)
    with pytest.raises(Invalid, match=code):
        t.run(bank.root, LABEL, signals=bank.pin, verify=sha(raw))


@pytest.mark.parametrize(
    "how,expected",
    [
        ("gpu", "ac8_failed"),
        ("approval", "ac8_verdict"),
        ("claims", "ac8_verdict"),
        ("late", "ac8_copy"),
        ("error", "ac8_failed"),
        ("foreign", "ac8_target"),
        ("prior", "ac8_signals"),
        ("mode", "ac8_mode"),
        ("changed", "ac8_drift"),
    ],
)
def test_closed_and_opaque_failure(bank, monkeypatch, capsys, how, expected):
    a = [str(bank.root), LABEL, "--signals", bank.pin]

    def boom(*_):
        print("private-canary")
        print("private-canary", file=sys.stderr)
        raise SystemExit("private-canary")

    if how == "gpu":
        monkeypatch.setattr(t, "decoder", boom)
    if how == "approval":
        monkeypatch.setattr(
            t,
            "comparison",
            lambda *_: dict(
                production_authorized_by_report=True,
                synthetic_only=True,
                independent_validation=False,
            ),
        )
    if how == "claims":
        monkeypatch.setattr(
            t, "comparison", lambda *_: dict(production_authorized_by_report=False)
        )
    if how == "late":
        monkeypatch.setattr(sys.modules["tempo_late"], "render", lambda x: (x, 0))
    if how == "error":

        def invalid(*_):
            raise Invalid("ac8_signals", "private-canary")

        monkeypatch.setattr(t, "decoder", invalid)
    if how == "changed":
        n = iter((1, 2))
        monkeypatch.setattr(t, "source", lambda _: next(n))
    if how == "foreign":
        a[1] = "../" + LABEL
    if how == "prior":
        a[-1] = "0" * 64
    if how == "mode":
        a += ["--preflight"]
    assert t.main(a) == 1
    out, err = capsys.readouterr()
    lines = err.splitlines()
    assert lines[:-1] in ([], ["forward 0"])
    assert out == "" and lines[-1] == expected
    assert not list(bank.root.iterdir())
    if how in ("foreign", "mode", "prior", "late"):
        assert not bank.calls


def test_verify_requires_recomputable_pcm(bank, monkeypatch):
    digest = t.run(bank.root, LABEL, signals=bank.pin)
    monkeypatch.setattr(sys.modules["tempo_late"], "render", lambda x: (signal(1), 0))
    with pytest.raises(Invalid, match="ac8_signals"):
        t.run(bank.root, LABEL, signals=bank.pin, verify=digest)


@pytest.mark.parametrize(
    "fault,code",
    [
        ("mutable", "ac8_pcm"),
        ("negative_zero", "ac8_pcm"),
        ("short", "ac8_length"),
        ("subview", "ac8_pcm"),
        ("out_of_range", "invalid_input_pcm"),
        ("rounding", "not_pcm16"),
    ],
)
def test_worker_signal_is_canonical_before_any_inference(
    bank, monkeypatch, fault, code
):
    raw = signal().copy()
    if fault == "negative_zero":
        raw[0] = -0.0
    elif fault == "out_of_range":
        raw[0] = 1.0
    elif fault == "rounding":
        raw[0] = 0.1
    elif fault == "short":
        raw = raw[1:]
    if fault == "subview":
        raw = np.frombuffer(b"\0" + raw.tobytes(), "<f4", offset=1)
    elif fault != "mutable":
        raw = np.frombuffer(raw.tobytes(), "<f4")
    monkeypatch.setattr(sys.modules["tempo_late"], "render", lambda x: (raw, 0))
    with pytest.raises(Invalid, match=f"^{code}$"):
        t.run(bank.root, LABEL, signals=bank.pin)
    assert not bank.calls and not bank.path.exists()
