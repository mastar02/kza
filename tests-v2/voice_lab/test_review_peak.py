"""Synthetic RC3 fixtures. No real speech, model, hardware or CPU policy changes."""

import os
import sys
from copy import deepcopy
from types import SimpleNamespace as Obj

import numpy as np
import pytest

import review_peak as app
import review_peak_inputs as inp
import review_peak_score as score
import test_review_locality as old
import test_review_locality_worker as machine
import test_review_perf as prior
from experiment import Invalid
from verifier_io import encode, sha


def pcm(units):
    return np.frombuffer(
        (np.asarray(units, dtype=np.float32) / 32768).tobytes(), np.float32
    )


def replace(row, text, scores):
    row.update(
        text=text,
        text_sha256=sha(text.encode()),
        scores=scores,
        **score.perf.fingerprints(scores),
    )


def synthetic():
    signals = [pcm([512 + 23 * i, -900]) for i in range(17)]
    cases = [
        dict(
            request=i % 2 == 0,
            named=True,
            text="Nexa apagá la luz" if i % 2 == 0 else "Nexa no apagá la luz",
            expected="off" if i % 2 == 0 else "none",
        )
        for i in range(17)
    ]
    grid = [
        dict(
            pcm_sha256=sha(x.tobytes()),
            samples=len(x),
            sha256=f"{i:064x}",
            row=i,
            request=cases[i]["request"],
        )
        for i, x in enumerate(signals)
    ]
    views = inp.views(signals, grid)
    rows, controls = [], {}
    for run, i, level, arm in inp.SCHEDULE:
        ms = 25_000 if run == "warmup" else 4000
        row = dict(
            run=run,
            index=i,
            level=level,
            arm=arm,
            prep_wall_ns=0,
            prep_cpu_ns=0,
            pcm_sha256=views[i][level][arm]["pcm_f32le_sha256"],
            worker_ms=ms,
            **prior.usage(ms),
        )
        replace(
            row,
            cases[i]["text"],
            [1.0, -0.5, 0.9 if i in (0, 2) and arm == "neutral" else 0.2],
        )
        rows.append(row)
        if level == "original" and arm == "neutral":
            controls[i] = inp.fingerprint(row)
    plan = dict(
        rw13=dict(rw6=dict(grid=grid)),
        views=views,
        reference=dict(backend="int8", anchors=[controls[i] for i in range(17)]),
    )
    block = dict(
        backend="int8",
        load=prior.usage(40_000),
        calls=rows,
        checked_threads=[4] * 260,
        cpus=list(range(48)),
        nice=13,
    )
    return plan, cases, signals, block


def historical():
    past = dict(rw6=dict(grid=prior.GRID, software=dict(git="1" * 40, arch="x86_64")))
    past["rw6_plan_sha256"] = sha(encode(past["rw6"]))
    pin = sha(encode(past))
    rows = [old.fixture(n) for n in range(12)]
    for n, row in enumerate(rows):
        row["plan_sha256"] = pin
        old.reseal(rows, n)
    current = deepcopy(past)
    current["rw6"]["software"]["git"] = "2" * 40
    current["rw6_plan_sha256"] = sha(encode(current["rw6"]))
    return current, past, pin, rows


def test_reference_rebuilds_rw13_and_only_git_may_change():
    current, past, pin, records = historical()
    raw = encode(inp.rw13.report(past, pin, records))
    ref = inp.reference(raw, current)
    assert ref["git"] == "1" * 40 and ref["plan_sha256"] == pin
    assert [a["pcm_sha256"] for a in ref["anchors"]] == [
        g["pcm_sha256"] for g in prior.GRID
    ]
    assert current["rw6"]["software"]["git"] == "2" * 40
    current["rw6"]["software"]["arch"] = "other"
    with pytest.raises(Invalid, match="rc3_plan_parity"):
        inp.reference(raw, current)


def test_free_anchor_rejects_f64_drift_even_with_equal_f32():
    current, past, pin, records = historical()
    warm = records[10]["rw6_block"]["warmup"]
    before = warm["f32_sha256"]
    warm["scores"][1] += 1e-12
    warm.update(score.perf.fingerprints(warm["scores"]))
    assert before == warm["f32_sha256"]
    old.reseal(records, 10)
    with pytest.raises(Invalid, match="rc3_free_parity"):
        inp.reference(encode(inp.rw13.report(past, pin, records)), current)


def test_only_fixed_crops_in_mirrored_order():
    assert inp.SCHEDULE[0] == ("warmup", 16, "original", "neutral")
    expected = [
        (i, lvl, arm)
        for i in range(16)
        for lvl in ("original", "faint")
        for arm in ("neutral", "peak")
    ]
    assert list(inp.SCHEDULE[1:65]) == [("forward", *job) for job in expected]
    assert list(inp.SCHEDULE[65:]) == [("reverse", *job) for job in reversed(expected)]
    assert inp.provenance()["review_peak.py"] == inp.exp.digest(
        inp.exp.LAB / "review_peak.py"
    )


def test_pcm_ties_negative_zero_and_single_peak_pass():
    x = pcm([-32768, -40, -24, -8, 8, 24, 40, 32767])
    raw = x.tobytes()
    assert inp.prepare(x, "original", "neutral")[0] is x
    faint, gain = inp.prepare(x, "faint", "neutral")
    assert (
        gain == 1
        and faint.tobytes() == pcm([-2048, -2, -2, 0, 0, 2, 2, 2048]).tobytes()
    )
    b, gain = inp.prepare(x, "faint", "peak")
    assert gain == 4 and b.tobytes() == pcm([-8192, -8, -8, 0, 0, 8, 8, 8192]).tobytes()
    assert not b.flags.writeable and x.tobytes() == raw
    b, gain = inp.prepare(x, "original", "peak")
    assert gain == 0.75 and b[0] == -0.75
    assert inp.prepare(pcm([0]), "faint", "peak")[1] == 1


@pytest.mark.parametrize(
    "bad", [pcm([0]).copy(), pcm([np.nan]), pcm([0.25]), pcm([0])[None, :], pcm([])]
)
def test_invalid_pcm(bad):
    with pytest.raises(Invalid):
        inp.prepare(bad, "faint", "peak")


def test_manifest_row_and_wave_both_required(tmp_path, monkeypatch):
    plan, cases, _, _ = synthetic()
    grid = plan["rw13"]["rw6"]["grid"]
    for case, cell in zip(cases, grid, strict=True):
        case["sha256"] = cell["sha256"]
    monkeypatch.setattr(inp.rw6.sm._Files, "read", lambda *args: b"fixture")
    monkeypatch.setattr(inp.rw6.sm, "_cases", lambda *args: dict(enumerate(cases)))
    assert inp.labels(tmp_path, grid) == cases
    grid[0]["row"] = 2
    with pytest.raises(Invalid, match="rc3_label"):
        inp.labels(tmp_path, grid)
    grid[0]["row"] = False
    with pytest.raises(Invalid, match="rc3_label"):
        inp.labels(tmp_path, grid)


@pytest.mark.parametrize("fault", [None, "loader_audit", "backend", "decode", "unload"])
def test_offline_worker_once_and_cleanup(monkeypatch, tmp_path, fault):
    plan, _, signals, sample = synthetic()
    log = []
    monkeypatch.syspath_prepend(str(inp.rw6.WORKER))
    for k, v in app.boot.FIXED.items():
        monkeypatch.setenv(k, v)
    from nexa_ml import whisper_slot

    directory = tmp_path / "assets/models" / inp.rw6.MODEL
    directory.mkdir(parents=True)
    for name in inp.rw6.MEMBERS:
        (directory / name).touch()
    proc = machine.process(monkeypatch, app.boot.FREE)
    monkeypatch.setattr(app, "os", inp.rw13.os)
    monkeypatch.setitem(
        sys.modules, "psutil", Obj(Process=lambda: proc, Error=machine.ProcessError)
    )

    def unload():
        log.append("unload")
        if fault == "unload":
            raise RuntimeError("unload")

    def load(path, **opts):
        assert path == str(directory)
        assert opts == dict(
            device="cpu",
            compute_type="int8",
            cpu_threads=4,
            num_workers=1,
            local_files_only=True,
        )
        log.append("load")
        if fault == "loader_audit":
            proc.memory_info = lambda: (_ for _ in ()).throw(RuntimeError("load"))
        return Obj(
            model=Obj(
                device="cpu",
                compute_type="float32" if fault == "backend" else "int8",
                unload_model=unload,
            )
        )

    def transcribe(model, pcm, opts, name):
        assert opts == whisper_slot.TranscribeOptions("es", 1, False, None, None)
        row = sample["calls"][len(log) - 1]
        assert sha(pcm.tobytes()) == row["pcm_sha256"] and not pcm.flags.writeable
        log.append(row["index"])
        return Obj(
            model_id=name if fault != "decode" else "wrong",
            text=row["text"],
            latency_ms=0,
            compression_ratio=1.0,
            avg_logprob=-0.5,
            no_speech_prob=row["scores"][2],
        )

    monkeypatch.setattr(whisper_slot, "transcribe_blocking", transcribe)
    monkeypatch.setitem(sys.modules, "faster_whisper", Obj(WhisperModel=load))
    if fault is None:
        block = app.worker(tmp_path, plan, signals)
        assert len(block["calls"]) == 129 and len(block["checked_threads"]) == 260
        assert log == ["load", *(job[1] for job in inp.SCHEDULE), "unload"]
    else:
        with pytest.raises((Invalid, RuntimeError)):
            app.worker(tmp_path, plan, signals)
        assert log[0] == "load" and log[-1] == "unload" and log.count("unload") == 1


def test_private_replay_without_second_inference_or_clobber(
    tmp_path, monkeypatch, capfd
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    prior_path = root / "rc50rw13c1.json"
    output = root / "rc3.json"
    plan, cases, signals, block = synthetic()
    log = []
    monkeypatch.setattr(app, "policy", lambda: None)
    monkeypatch.setattr(
        inp, "bind", lambda *args: (plan, signals, cases, lambda: log.append("seal"))
    )

    def worker(*args):
        log.append("worker")
        print(prior.SECRET)
        os.write(2, prior.SECRET.encode())
        return block

    monkeypatch.setattr(app, "worker", worker)
    assert app.run(root, prior_path, output, preflight=True) == sha(encode(plan))
    assert not output.exists() and log == ["seal"]
    pin = app.run(root, prior_path, output)
    assert output.stat().st_mode & 0o777 == 0o600 and pin == sha(output.read_bytes())
    assert app.run(root, prior_path, output, verify=pin) == pin
    assert log == ["seal", "worker", "seal", "seal"]
    with pytest.raises(Invalid, match="rc3_location"):
        app.run(root, prior_path, output)
    tampered = inp.rw13._object(output.read_bytes(), "test")
    assert (
        tampered["independent_validation"]
        is tampered["production_authorized_by_report"]
        is False
    )
    tampered["summary"]["measured"] = 1000
    output.write_bytes(encode(tampered))
    with pytest.raises(Invalid, match="rw13_seal"):
        app.run(root, prior_path, output, verify=pin)
    with pytest.raises(Invalid, match="rc3_replay"):
        app.run(root, prior_path, output, verify=sha(output.read_bytes()))
    assert log.count("worker") == 1
    captured = capfd.readouterr()
    assert prior.SECRET not in captured.out + captured.err


def test_preflight_fails_on_shared_root_or_foreign_file(tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o755)
    with pytest.raises(Invalid, match="rc3_private"):
        inp.bind(root, root / "rc50rw13c1.json")
    root.chmod(0o700)
    fake = root / "rc50rw13c1.json"
    fake.write_bytes(b"{}")
    fake.chmod(0o600)
    with pytest.raises(Invalid, match="rw13_seal"):
        inp.bind(root, fake)


def test_boot_restarts_without_preserving_ct2_or_openmp_flags(monkeypatch):
    env = {
        "OMP_NUM_THREADS": "81",
        "CT2_USE_MKL": "1",
        "PYTHONPATH": "local",
        "HF_HUB_OFFLINE": "0",
    }
    argv = ["review_peak.py", "local", "input", "output", "--preflight"]

    def restart(program, args):
        assert program == "python" and args == ["python", "-B", "-S", *argv]
        assert env == {"PYTHONPATH": "local", **app.boot.FIXED}
        raise SystemExit(57)

    monkeypatch.setattr(app, "__name__", "__main__")
    monkeypatch.setattr(
        app,
        "sys",
        Obj(platform="linux", flags=Obj(no_site=False), executable="python", argv=argv),
    )
    monkeypatch.setattr(
        app,
        "os",
        Obj(environ=env, sched_getaffinity=lambda _: set(range(48)), execv=restart),
    )
    with pytest.raises(SystemExit) as caught:
        app.startup()
    assert caught.value.code == 57


@pytest.mark.parametrize(
    "fault", [None, "wrong_mask", "foreign_import", "early_import"]
)
def test_site_after_priority_and_only_checkout_package(monkeypatch, fault):
    import importlib.util

    log = []
    monkeypatch.setattr(app, "__name__", "__main__")
    monkeypatch.setattr(
        app,
        "sys",
        Obj(
            platform="linux",
            flags=Obj(no_site=True, dont_write_bytecode=True),
            modules={"numpy": None} if fault == "early_import" else {},
        ),
    )
    monkeypatch.setattr(
        app,
        "os",
        Obj(
            sched_getaffinity=lambda _: set(range(47 if fault == "wrong_mask" else 48)),
            listdir=lambda _: ["1"],
            umask=log.append,
            getpriority=lambda *_: 4,
            PRIO_PROCESS=0,
            nice=log.append,
        ),
    )
    monkeypatch.setattr(
        app, "resource", Obj(RLIMIT_CORE=1, setrlimit=lambda *args: log.append(args))
    )
    monkeypatch.setattr(app, "policy", lambda: log.append("policy"))
    monkeypatch.setitem(sys.modules, "site", Obj(main=lambda: log.append("site")))
    origin = inp.rw6.WORKER / "nexa_ml/__init__.py"
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda _: Obj(origin="/bad" if fault == "foreign_import" else str(origin)),
    )
    if fault:
        with pytest.raises(Invalid):
            app.startup()
        if fault != "foreign_import":
            assert not log
    else:
        app.startup()
        assert log == [0o077, (1, (0, 0)), 9, "policy", "site", "policy"]
