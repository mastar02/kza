"""TD1. Independent reverse order, sealed recomputation and private output."""

import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

import tdt_run as run
from experiment import Invalid
from hybrid_run import encode, sha

SENTINEL = "fake-td1-reading-not-for-disclosure"
LABEL = "td1-report-test.json"


@pytest.fixture
def fixture(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    expected = {i: SENTINEL + str(i) for i in range(637)}
    data = SimpleNamespace(
        rows=("row-one",), keys=tuple(expected), pcm=tuple(expected), meta={"n": 637}
    )
    seen = []

    class Network:
        origin = {"cpu": True}

        def __init__(self, path):
            assert path == root

        def features(self, pcm, pin):
            assert pcm == pin
            return [pcm], 11

        def recognize(self, matrix, wide):
            i = matrix[0]
            seen.append((i, wide))
            return (
                expected[i] + ("!" if wide and i % 2 == 0 else ""),
                dict(calls=3 if wide else 1, steps_sha256="0" * 64),
                2 if wide else 1,
            )

    def scores(rows, items):
        assert rows == data.rows and len(items) == 637 and items[2] == expected[2] + "!"
        return {"production_authorized_by_report": False, "blocked_by": []}

    monkeypatch.setattr(run, "source", lambda: dict(protocol="dummy"))
    monkeypatch.setattr(run.model, "Network", Network)
    monkeypatch.setattr(run.model, "identity", lambda path: Network.origin)
    monkeypatch.setattr(run.model, "inventory", lambda obj: expected)
    monkeypatch.setattr(run.inputs, "evaluation", lambda path: data)
    monkeypatch.setattr(run.tdt_score, "summarize", scores)
    return root, seen


def test_all_rechecked_and_timing_separate(fixture):
    root, seen = fixture
    out = root / LABEL
    pin = run.run(root, out)
    raw = out.read_bytes()
    assert sha(raw) == pin and out.stat().st_mode & 0o777 == 0o600
    assert SENTINEL.encode() not in raw and b"row-one" not in raw
    report = json.loads(raw)
    assert (
        report["production_authorized_by_report"] is False
        and report["independent_validation"] is False
    )
    assert report["result"]["changed"] == 319 and not report["result"]["drift"]
    assert report["result"]["queries"] == dict(base=637, alternative=1911)
    assert report["measurements"]["forward"]["base_total"]["p95_ns"] == 12
    assert report["measurements"]["reverse"]["alternative_total"]["p95_ns"] == 13
    direct = [(i, wide) for i in range(637) for wide in (False, True)]
    assert seen == direct + direct[::-1]
    with pytest.raises(Invalid, match="q17_existing"):
        run.run(root, out)
    with pytest.raises(Invalid, match="q17_pin"):
        run.run(root, out, "1" * 64)
    assert len(seen) == len(direct) * 2
    assert run.run(root, out, pin) == pin and out.read_bytes() == raw
    assert len(seen) == len(direct) * 4
    report["result"]["changed"] += 1
    out.write_bytes(encode(report))
    with pytest.raises(Invalid, match="td1_recompute"):
        run.run(root, out, sha(out.read_bytes()))


@pytest.mark.parametrize(
    "fault", ("reference", "text", "signature", "code", "model", "metadata", "approval")
)
def test_never_publish_unstable_or_mismatched_readings(fixture, monkeypatch, fault):
    root, seen = fixture
    base = run.model.Network
    recognize = base.recognize

    def faulty(self, matrix, wide):
        value, sig, ns = recognize(self, matrix, wide)
        if fault == "reference" and not wide:
            return value + " ", sig, ns
        if wide and len(seen) > 1274:
            if fault == "text":
                value += "."
            if fault == "signature":
                sig.update(calls=2)
        return value, sig, ns

    monkeypatch.setattr(base, "recognize", faulty)
    if fault == "code":
        monkeypatch.setattr(run, "source", lambda: dict(serial=len(seen)))
    if fault == "model":
        monkeypatch.setattr(run.model, "identity", lambda path: dict(cpu=False))
    if fault == "metadata":
        data = run.inputs.evaluation(root)
        monkeypatch.setattr(
            run.inputs,
            "evaluation",
            lambda path: SimpleNamespace(**dict(vars(data), meta={"size": len(seen)})),
        )
    if fault == "approval":
        monkeypatch.setattr(
            run.tdt_score,
            "summarize",
            lambda *a: dict(production_authorized_by_report=True),
        )
    with pytest.raises(Invalid, match="td1_"):
        run.run(root, root / LABEL)
    assert not (root / LABEL).exists()


@pytest.mark.parametrize(
    "exc,reason,status",
    [
        (Invalid(SENTINEL), "td1_rejected", 2),
        (OSError(SENTINEL), "td1_unavailable", 3),
        (ValueError(SENTINEL), "td1_internal", 4),
    ],
)
def test_cannot_emit_error_input(exc, reason, status, monkeypatch, capsys):
    def fail(*a):
        raise exc

    monkeypatch.setattr(run, "run", fail)
    monkeypatch.setattr(run.resource, "setrlimit", lambda *a: None)
    assert run.main([".", "tag"]) == status
    captured = capsys.readouterr()
    assert captured.out == reason + "\n" and not captured.err


def test_cli_flushes_progress_only_to_stderr(fixture, monkeypatch, capsys):
    root, _ = fixture
    progress = Mock(wraps=print)
    monkeypatch.setattr(run, "print", progress, raising=False)
    monkeypatch.setattr(run.resource, "setrlimit", lambda *args: None)
    assert run.main([str(root), LABEL.removesuffix(".json")]) == 0
    lines = [(order, n) for order in ("forward", "reverse") for n in range(0, 637, 50)]
    captured = capsys.readouterr()
    assert captured.out == sha((root / LABEL).read_bytes()) + "\n"
    assert captured.err == "".join(f"{order} {n}\n" for order, n in lines)
    assert progress.call_args_list[:-1] == [
        call(order, n, file=run.sys.stderr, flush=True) for order, n in lines
    ]
