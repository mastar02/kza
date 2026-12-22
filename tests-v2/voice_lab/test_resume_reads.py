"""Exercise all six synthetic columns, restart, source checks and route replay."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import resume_reads as runner
import test_ct2_outcome as ct
import test_resume_catalog as cases
from test_transfer_router import _row
from transfer_router import key

grid = cases.grid


@pytest.fixture
def study(tmp_path, grid, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    _, pcm, items = grid
    rows = {"vd54": items}
    signature = runner.catalog.fingerprint(rows, pcm)
    monkeypatch.setattr(runner, "GRID", sha(encode(signature)))
    monkeypatch.setattr(
        runner.catalog, "inventory", lambda path: (rows, pcm, signature)
    )

    def source(path, binary, compute):
        assert path == root and binary == Path("router")
        return ((1, 2), dict(engine=dict(compute_type=compute), runner="0" * 40))

    monkeypatch.setattr(runner, "_source", source)
    text = "Nexa apaga la luz"
    tapes = ct._tapes(pcm, text)
    calls = []

    def read(path, waves, compute, order, arm):
        assert path == root and waves is pcm and compute == "float32"
        calls.append((order, arm))
        return dict(rows=tapes[order][arm], load_ns=12, rss_kib=42)

    monkeypatch.setattr(runner, "_read", read)

    def inspect(folder, binary, seal, waves, readings):
        assert seal == runner.base.cs.BINARY and (waves is pcm) and readings == tapes
        return {key(text): _row(key(text))}

    monkeypatch.setattr(runner.base.cs.prior.link, "inspect", inspect)
    return (root, Path("router"), "float32"), calls, signature


def _path(root, suffix=""):
    return root / ("cr195-float32" + suffix) / "summary.json"


def test_replay_is_not_a_second_inference_and_counts_controls(study):
    args, calls, _ = study
    root = args[0]
    seal = runner.run(*args)
    assert runner.run(*args, seal) == seal
    assert calls == list(runner.SCHEDULE) and len(calls) == 6
    raw = runner.base.store.locked(_path(root), seal)
    assert b"Nexa apaga" not in raw
    d = runner.base.store.record(raw, "bad")
    assert d["synthetic_only"] and d["physical_actions_measured"] is False
    assert not d["independent_validation"] and not d["production_authorized_by_report"]
    assert d["distinct_texts"] == 1 and d["cost"]["distinct_pcm"] == 2
    for order, arm in runner.SCHEDULE:
        a = d["panels"]["vd54"][order][arm]["groups"]
        assert a["request"]["pause"]["partial_proposal"] == 1
        assert a["control"]["retain"]["control_proposal"] == 1
        assert a["control"]["resume"]["proposal_without_address"] == 1
        assert a["request"]["retain"]["closed_exact_full"] == 1
        assert (
            sha(_path(root, f"-{order}-{arm}").read_bytes())
            == d["seals"][f"{order}-{arm}"]
        )
    with pytest.raises(Invalid, match="^cr195_exists$"):
        runner.run(*args)


def test_resume_requires_matching_columns_in_original_execution_order(
    study, monkeypatch
):
    args, calls, _ = study
    read = runner._read

    def stop(*a):
        if len(calls) == 2:
            raise Invalid("halt")
        return read(*a)

    monkeypatch.setattr(runner, "_read", stop)
    with pytest.raises(Invalid, match="^halt$"):
        runner.run(*args)
    assert not _path(args[0]).exists()
    pins = tuple(
        sha(_path(args[0], f"-{o}-{a}").read_bytes()) for o, a in runner.SCHEDULE[:2]
    )
    monkeypatch.setattr(runner, "_read", read)
    with pytest.raises(Invalid):
        runner.run(*args, prefix=pins[::-1])
    with pytest.raises(Invalid, match="^cr195_exists$"):
        runner.run(*args)
    seal = runner.run(*args, prefix=pins)
    assert runner.run(*args, seal) == seal and calls == list(runner.SCHEDULE)


@pytest.mark.parametrize(
    "fault", ["source", "inventory", "receipt", "grid", "order", "cost", "digest"]
)
def test_no_aggregate_survives_an_inconsistent_replay(study, monkeypatch, fault):
    args, calls, signature = study
    read = runner._read
    if fault == "source":
        first = runner._source(*args)
        results = iter((first, ((2, 1), first[1])))
        monkeypatch.setattr(runner, "_source", lambda *a: next(results))
    if fault == "grid":
        signature["unique"] += 1
    if fault == "inventory":
        monkeypatch.setattr(runner.catalog, "fingerprint", lambda *a: {})
    if fault == "receipt":
        monkeypatch.setattr(runner.base.cs.prior.link, "inspect", lambda *a: {})
    if fault in {"order", "cost", "digest"}:

        def change(*a):
            obs = read(*a)
            if len(calls) == 6:
                if fault == "order":
                    obs["rows"].reverse()
                if fault == "cost":
                    obs["load_ns"] = True
                if fault == "digest":
                    _path(args[0], "-forward-base").write_bytes(b"invalid")
            return obs

        monkeypatch.setattr(runner, "_read", change)
    with pytest.raises(Invalid):
        runner.run(*args)
    if fault == "grid":
        assert not calls
    assert not _path(args[0]).exists()


@pytest.mark.parametrize("fault", ["model", "options", "corrupt", "missing", "overlap"])
def test_a_failed_verification_never_reissues_a_column(study, monkeypatch, fault):
    args, calls, _ = study
    seal = runner.run(*args)
    root = args[0]
    if fault == "model":
        prior = runner._source(*args)
        monkeypatch.setattr(
            runner, "_source", lambda *a: (prior[0], dict(prior[1], runner="a" * 40))
        )
    if fault == "options":
        args = (*args[:2], "int8_float32")
    if fault == "corrupt":
        _path(root, "-reverse-base").write_bytes(b"overwritten")
    if fault == "missing":
        _path(root, "-forward-wla2").unlink()
    with pytest.raises((Invalid, OSError)):
        runner.run(*args, verify=seal, prefix=(seal,) if fault == "overlap" else ())
    assert len(calls) == 6 and sha(_path(root).read_bytes()) == seal


@pytest.mark.parametrize(
    "exception,code",
    [
        (Invalid("untrusted"), "cr195_input"),
        (Invalid("cr195_read bad"), "cr195_input"),
        (Invalid("cr195_read"), "cr195_read"),
        (RuntimeError("bad"), "cr195_failure"),
    ],
)
def test_public_error_is_closed(monkeypatch, capsys, exception, code):
    monkeypatch.setattr(runner, "run", lambda *a: (_ for _ in ()).throw(exception))
    assert runner.main([".", "router", "float32"]) == 1
    captured = capsys.readouterr()
    assert captured.err == code + "\n" and not captured.out


def test_late_collision_does_not_publish_an_earlier_column(study):
    args, calls, _ = study
    late = _path(args[0], "-reverse-base").parent
    late.mkdir(mode=0o700)
    with pytest.raises(Invalid, match="^cr195_exists$"):
        runner.run(*args)
    assert not calls and not _path(args[0], "-forward-base").exists()


@pytest.mark.parametrize("order", ["forward", "reverse"])
@pytest.mark.parametrize(
    "platform,peaks",
    [("darwin", (2, 2, 4)), ("linux", (1025, 1025, 3073))],
)
def test_model_source_and_cumulative_rss(tmp_path, order, platform, peaks, monkeypatch):
    pcm = {}
    events = []
    clock = iter([21, 35, 56, 71, 82, 98])
    # The same process can retain a previous peak across two different models.
    high_water = iter([1025, 1025, 3073])
    process = object()

    def now():
        events.append("clock")
        return next(clock)

    def load(where, compute):
        events.append("load")
        assert where == expected and compute == "float32"
        return model

    def read(engine, signals, traversal, compute):
        events.append("read")
        assert engine is model and signals is pcm
        assert traversal == order and compute == "float32"
        return [signals]

    def usage(who):
        events.append("rss")
        assert who is process
        return SimpleNamespace(ru_maxrss=next(high_water))

    monkeypatch.setattr(runner, "cpu", SimpleNamespace(open_model=load, read=read))
    monkeypatch.setattr(runner, "time", SimpleNamespace(perf_counter_ns=now))
    monkeypatch.setattr(runner, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(
        runner, "resource", SimpleNamespace(RUSAGE_SELF=process, getrusage=usage)
    )
    monkeypatch.setattr(
        runner, "gc", SimpleNamespace(collect=lambda: events.append("gc"))
    )
    arms = ("base", "wla1", "wla2")
    if order == "reverse":
        arms = arms[::-1]
    for arm, peak, duration in zip(arms, peaks, (14, 15, 16), strict=True):
        model = object()
        expected = tmp_path / (
            "assets/models/whisper-v3-turbo"
            if arm == "base"
            else runner.ct.export.OUT + "/" + arm
        )
        obs = runner._read(tmp_path, pcm, "float32", order, arm)
        assert obs == dict(load_ns=duration, rss_kib=peak, rows=[pcm])
    assert events == ["clock", "load", "clock", "read", "rss", "gc"] * 3


def test_only_explicit_cpu_budget_before_any_inventory(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    with pytest.raises(Invalid, match="^cr195_threads$"):
        runner._source(tmp_path, Path("router"), "float32")


def test_telemetry_unit_conversion():
    assert runner._kib(1025, "darwin") == 2
    assert runner._kib(1025, "linux") == 1025
    with pytest.raises(Invalid, match="^cr195_platform$"):
        runner._kib(1025, "other")


@pytest.mark.parametrize("data", [b"null", b"{}", b"[]", b"true"])
def test_missing_fields_are_reported_as_a_bad_record(data):
    with pytest.raises(Invalid, match="^cr195_record$"):
        runner._field(data, "payload")
