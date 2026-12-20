"""WT102-R. Real slot and file boundaries, fake model, inventory and GPU."""

from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

import ct2_run as lab
from experiment import Invalid
from hybrid_run import encode, sha
import test_ct2_export as images
from test_ct2_reads import Model, _pcm, _segment

trial = images.trial


@pytest.fixture
def setup(trial, monkeypatch):
    t = trial
    t.exported = lab.export.run(t.root)
    t.baseline = sha(b"fixture")
    lab.store.store_new(t.root, t.root / "ft97-ba1", {lab.ft97.SUMMARY: b"fixture"})
    t.pcm = _pcm(*(np.array([i / 128], dtype="<f4") for i in range(1, 70)))
    t.slots = [
        ({"id": i}, x, {"samples": x.size}) for i, x in enumerate(t.pcm.values())
    ]
    t.layout = [dict(key=k) for k in t.pcm]
    t.overlap = {"fixture": True}
    t.inputs = (t.slots, t.pcm, t.layout, t.overlap)
    t.model = Model()
    t.model.segments = lambda x: [_segment(str(int(x[0] * 128)))]
    t.directories = []
    t.sampled = []
    t.metadata = dict(source="local")

    def opened(path):
        t.directories.append(path)
        return t.model

    def sample(loading=False):
        t.sampled.append(loading)
        return [5200, 61, 0] if loading else [1600, 78, 97]

    monkeypatch.setattr(lab, "_source", lambda: t.metadata.copy())
    monkeypatch.setattr(lab, "_open", opened)
    monkeypatch.setattr(lab.factor, "_sample", sample)
    monkeypatch.setitem(lab.ft97.COUNTS, "ba1", len(t.pcm))
    monkeypatch.setattr(lab.catalog, "load", lambda *x: t.inputs)
    t.args = (t.root, "ba1", t.baseline, t.exported)
    t.path = lambda o, a: lab.destination(t.root, "ba1", o, a) / lab.ft97.SUMMARY
    return t


@pytest.mark.parametrize(("order", "arm"), lab.SCHEDULE)
def test_full_tape_order_partial_block_and_cpu_only_verification(
    setup, monkeypatch, order, arm
):
    t = setup
    args = (*t.args, order, arm)
    seal = lab.run(*args)
    assert t.directories == [t.source if arm == "base" else t.out / arm]
    assert t.sampled == [True] + [False] * 4
    path = t.path(order, arm)
    raw = path.read_bytes()
    doc = lab.store.record(raw, "test")
    assert seal == sha(raw)
    expected = list(t.pcm)
    if order == "reverse":
        expected.reverse()
    assert [r["key"] for r in doc["rows"]] == expected
    assert [r["text"] for r in doc["rows"]] == [
        str(int(t.pcm[k][0] * 128)) for k in expected
    ]
    assert all(t.pcm[k] is x[0] for k, x in zip(expected, t.model.calls, strict=True))
    assert not doc["eos_observed"] and not doc["physical_actions_measured"]
    assert doc["model"] == sha((t.directories[0] / "model.bin").read_bytes())
    monkeypatch.setattr(lab.factor, "_sample", lambda *a, **k: pytest.fail())
    monkeypatch.setattr(lab, "_open", lambda *a: pytest.fail())
    assert lab.run(*args, verify=seal) == seal
    with pytest.raises(Invalid, match="wt102r_exists"):
        lab.run(*args)


@pytest.mark.parametrize(
    "fault",
    "row order arm stamp model source clock before busy free length room extra flags nonce swapped".split(),
)
def test_recomputed_receipt_cannot_substitute_configuration_or_inconsistent_rows(
    setup, fault
):
    t = setup
    args = (*t.args, "forward", "wla2")
    pin = lab.run(*args)
    path = t.path("forward", "wla2")
    doc = lab.store.record(path.read_bytes(), "test")
    stats = doc["telemetry"]
    if fault == "row":
        doc["rows"].pop()
    elif fault == "order":
        doc["order"] = "reverse"
    elif fault == "arm":
        doc["arm"] = "wla1"
    elif fault == "stamp":
        doc["baseline"] = t.exported
    elif fault == "model":
        doc["model"] = doc["binaries"]["base"]
    elif fault == "source":
        t.metadata["source"] = "new"
    elif fault == "clock":
        stats["load_ns"] = True
    elif fault == "before":
        stats["before"][0] = 4095
    elif fault == "busy":
        stats["before"][2] = 30
    elif fault == "free":
        stats["samples"][2][0] = 1349
    elif fault == "length":
        stats["samples"].pop()
    elif fault == "room":
        doc["room"] = "fake"
    elif fault == "extra":
        stats["other"] = 0
    elif fault == "flags":
        doc["eos_observed"] = True
    elif fault == "swapped":
        doc["rows"].reverse()
    raw = encode(doc)
    path.write_bytes(raw)
    with pytest.raises(Invalid):
        lab.run(*args, verify="0" * 64 if fault == "nonce" else sha(raw))
    assert len(t.directories) == 1
    assert pin != sha(raw) or fault in ("nonce", "source")


@pytest.mark.parametrize(
    "fault",
    "baseline exported stock plan layout inventory load_busy final_heat attempt".split(),
)
def test_abort_never_publishes_partial_tape(setup, monkeypatch, fault):
    t = setup
    real = lab.reads.read

    def change(*args):
        rows = real(*args)
        if len(t.model.calls) == 64:
            if fault == "baseline":
                (t.root / "ft97-ba1" / lab.ft97.SUMMARY).write_bytes(b"error")
            elif fault == "exported":
                (t.out / "wla2" / "config.json").chmod(0o644)
            elif fault == "stock":
                (t.source / "model.bin").write_bytes(b"x")
            elif fault == "plan":
                t.metadata["source"] = "new"
            elif fault == "inventory":
                t.pcm.pop(next(iter(t.pcm)))
            elif fault == "attempt":
                raise Invalid("fixture")
        return rows

    monkeypatch.setattr(lab.reads, "read", change)
    if fault == "layout":
        t.layout.pop()
    if fault == "load_busy":
        monkeypatch.setattr(
            lab.factor, "_sample", lambda **k: lab.factor._budget([7000, 35, 50], True)
        )
    if fault == "final_heat":
        real_sample = lab.factor._sample

        def final(**kw):
            return [2000, 79, 0] if len(t.model.calls) == 69 else real_sample(**kw)

        monkeypatch.setattr(lab.factor, "_sample", final)
    with pytest.raises(Invalid):
        lab.run(*t.args, "reverse", "base")
    assert not t.path("reverse", "base").parent.exists()


@pytest.mark.parametrize("fault", ["start", "hot", "environment"])
def test_live_sampler_stops_before_next_block(setup, monkeypatch, fault):
    t = setup
    # Restore FA1's real sampler. Its subprocess is the only simulated part.
    monkeypatch.setattr(lab.factor, "_sample", SAMPLE)
    monkeypatch.setattr(lab.factor, "sys", NS(platform="linux", path=sys.path))
    for key, value in lab.factor.ENV.items():
        monkeypatch.setenv(key, value)

    def query(cmd, **options):
        assert "--id=0" in cmd
        assert fault != "environment"
        if fault == "start":
            return "6400,59,30"
        return "2400,79,10" if len(t.model.calls) == 32 else "6200,55,2"

    monkeypatch.setattr(lab.factor.subprocess, "check_output", query)
    if fault == "environment":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(Invalid, match="^fa1_(preflight|gpu_budget|environment)$"):
        lab.run(*t.args, "forward", "wla2")
    assert len(t.model.calls) == (32 if fault == "hot" else 0)
    assert len(t.directories) == int(fault == "hot")
    assert not t.path("forward", "wla2").parent.exists()


SAMPLE = lab.factor._sample


def test_in_process_metadata_drift_rejected(setup, monkeypatch):
    t = setup
    real = lab.reads.read

    def change(*args):
        rows = real(*args)
        t.slots[0][0]["id"] = 4
        return rows

    monkeypatch.setattr(lab.reads, "read", change)
    with pytest.raises(Invalid, match="wt102r_drift"):
        lab.run(*t.args, "reverse", "base")


def test_source_binds_worker_recipe_and_module_roots(monkeypatch):
    monkeypatch.setattr(lab.exp, "source", lambda: dict(git="b" * 40))
    monkeypatch.setattr(lab.project, "_source", lambda: dict(recipe="test"))
    monkeypatch.setattr(lab.factor, "_packages", lambda: {"versions": {}})
    item = lab._source()
    assert item["worker"] == sha((lab.exp.ROOT / lab.nbest.WORKER).read_bytes())
    assert item["options"] == lab.reads._WORKER
    assert item["checkout"] == "b" * 40
    assert item["project"] == sha(encode({"recipe": "test"}))
    for name, value in [
        ("PLAN", "1" * 64),
        ("BLOCK", 0),
        ("__file__", "/elsewhere/ct2_run.py"),
    ]:
        with monkeypatch.context() as patch:
            patch.setattr(lab, name, value)
            with pytest.raises(Invalid, match="wt102r_source"):
                lab._source()
    monkeypatch.setattr(lab.hybrid_run, "__file__", None)
    with pytest.raises(Invalid, match="wt102r_source"):
        lab._source()


def test_pinned_offline_environment_only(monkeypatch, tmp_path):
    monkeypatch.setattr(lab.factor, "sys", NS(platform="linux"))
    model = Model()
    seen = []

    def engine(path, **kw):
        seen.append((path, kw))
        return model

    monkeypatch.setitem(
        sys.modules,
        "faster_whisper",
        NS(__file__=str(tmp_path / "__init__.py"), WhisperModel=engine),
    )
    for k, v in lab.factor.ENV.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(lab.exp, "digest", lambda path: lab.factor.VAD)
    assert lab._open(tmp_path) is model
    assert seen == [
        (
            str(tmp_path),
            dict(
                device="cuda",
                device_index=0,
                compute_type="float16",
                cpu_threads=2,
                num_workers=1,
                local_files_only=True,
            ),
        )
    ]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    with pytest.raises(Invalid, match="fa1_environment"):
        lab._open(tmp_path)
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("suite", "order", "arm"),
    [
        ("../vd54", "forward", "base"),
        ("vd86", True, "wla1"),
        ("ba1", "reverse", "../base"),
    ],
)
def test_closed_paths(suite, order, arm):
    with pytest.raises(Invalid, match="wt102r_schedule"):
        lab.destination(Path("/invalid"), suite, order, arm)


def test_cli_no_payload_or_retry_on_bad_inputs(setup, capsys):
    t = setup
    args = [str(t.root), *t.args[1:], "forward", "base"]
    assert lab.main(args) == 0
    pin = capsys.readouterr().out.strip()
    assert pin == sha(t.path("forward", "base").read_bytes())
    assert lab.main(args + ["--verify", pin]) == 0
    assert capsys.readouterr().out.strip() == pin
    assert lab.main(args + ["--verify", "fake", "--verify", pin]) == 1
    assert capsys.readouterr() == ("", "wt102r_invalid\n")
    assert len(t.directories) == 1
