"""No models, audio files, network, subprocesses or native inference."""

import io
import sys
from types import SimpleNamespace as Obj

import numpy as np
import pytest

import review_perf as app
import review_perf_inputs as inp
import review_perf_score as score
from experiment import Invalid
from verifier_io import encode, sha

SECRET = "canario-ñ-⏲"
THREADS = (4, 2, 6, 8, 8, 6, 2, 4)
SIGNALS = [np.array([i / 32], dtype=np.float32) for i in range(17)]
GRID = [dict(pcm_sha256=sha(v.tobytes())) for v in SIGNALS]
PLAN = {"grid": GRID}
PIN = sha(encode(PLAN))


def usage(ms):
    return dict(
        wall_ns=ms * 10**6,
        cpu_ns=ms * 3 * 10**6,
        caller_ns=ms * 10**6,
        before_bytes=500,
        after_bytes=600,
        peak_kib=12,
        threads_before=4,
        threads_after=4,
        common=4,
        thread_ticks=[4, 3, 1],
    )


def block(n):
    ms = 4000 if THREADS[n] == 4 else 3800

    def row(i):
        scores = [1.0, -0.2, 0.1]
        return dict(
            index=i,
            **GRID[i],
            text_sha256=sha(f"{SECRET}{i}".encode()),
            scores=scores,
            worker_ms=ms,
            **score.fingerprints(scores),
            **usage(ms),
        )

    return dict(
        ordinal=n,
        threads=THREADS[n],
        nice=13,
        affinity=16,
        backend="int8_float32",
        load=usage(5000),
        warmup=row(16),
        calls=[row(i) for i in inp.indices(n)],
    )


@pytest.fixture()
def blocks():
    return [block(n) for n in range(8)]


def test_fixed_grid_interleaves_extremes_and_uses_an_independent_warmup():
    rows = [
        dict(row=i, samples=i // 2, request=i < 62, pcm_sha256=f"{i:064x}")
        for i in range(73)
    ]
    selected = inp.select(rows)
    assert [m["row"] for m in selected] == [
        0,
        72,
        9,
        71,
        17,
        69,
        26,
        68,
        35,
        66,
        44,
        65,
        52,
        63,
        61,
        62,
        1,
    ]
    assert inp.RUNS == THREADS
    assert inp.indices(0) == list(range(16)) == inp.indices(7)[::-1]
    with pytest.raises(Invalid):
        inp.select(rows[:-1])
    rows[0]["pcm_sha256"] = rows[-1]["pcm_sha256"]
    with pytest.raises(Invalid):
        inp.select(rows)


def test_protocol_is_present_and_a_changed_copy_blocks_preflight(monkeypatch, tmp_path):
    protocol = inp.exp.LAB / "REVIEW_PERF.md"
    assert protocol.is_file() and not protocol.is_symlink()
    original = protocol.read_bytes()
    assert sha(original) == inp.PROTOCOL
    (tmp_path / protocol.name).write_bytes(original + b"changed")
    monkeypatch.setattr(inp.exp, "LAB", tmp_path)
    monkeypatch.setattr(inp.exp, "source", lambda: pytest.fail("checked Git first"))
    with pytest.raises(Invalid, match="^rw6_protocol$"):
        inp.software()


def test_repeat_order_and_each_contemporaneous_control(blocks):
    out = score.summarize(blocks, GRID)
    assert out["6"]["pooled"]["count"] == 32
    assert all(not m["vetoes"] for m in out.values())
    for row in blocks[-1]["calls"]:
        row.update(usage(3900), worker_ms=3899)
    assert score.summarize(blocks, GRID)["6"]["vetoes"] == ["pass2_speed"]


def test_tiny_score_change_and_unstable_control(blocks):
    row = blocks[2]["calls"][1]
    row["scores"][0] += 1e-12
    row.update(score.fingerprints(row["scores"]))
    blocks[-1]["calls"][0]["text_sha256"] = "c" * 64
    out = score.summarize(blocks, GRID)
    assert out["4"]["repeat"]["text_sha256"] == [15]
    assert out["6"]["repeat"]["f64_sha256"] == [1]
    assert not out["6"]["repeat"]["f32_sha256"]
    assert {"pass1_parity", "pass2_parity", "repeat", "unstable_control"} <= set(
        out["6"]["vetoes"]
    )
    assert "unstable_control" in out["2"]["vetoes"]


@pytest.mark.parametrize(
    "key,bad",
    [
        ("index", False),
        ("pcm_sha256", "a" * 64),
        ("worker_ms", -1),
        ("cpu_ns", False),
        ("thread_ticks", [1, 2]),
        ("common", 10),
        ("wall_ns", 0),
        ("scores", [float("nan"), 0.0, 0.0]),
        ("scores", [1.0, 0.0, 1.01]),
        ("scores", [1, -1.0, 0.0]),
        ("scores", [1.0, 0.0, 0.0]),
        ("f32_sha256", "1" * 64),
        ("text_sha256", "bad"),
        ("text", SECRET),
    ],
)
def test_invalid_or_swapped_observation(blocks, key, bad):
    blocks[0]["calls"][0][key] = bad
    with pytest.raises(Invalid):
        score.summarize(blocks, GRID)


@pytest.mark.parametrize(
    "key,bad",
    [
        ("threads", 8),
        ("nice", 9),
        ("affinity", 2),
        ("backend", "int8"),
        ("ordinal", False),
    ],
)
def test_block_binding(blocks, key, bad):
    blocks[0][key] = bad
    with pytest.raises(Invalid):
        score.summarize(blocks, GRID)


def test_missing_or_shuffled_cells(blocks):
    with pytest.raises(Invalid):
        score.summarize(blocks[1:], GRID)
    blocks[4]["calls"].reverse()
    with pytest.raises(Invalid):
        score.summarize(blocks, GRID)


def test_budget_cpu_and_tail_boundaries():
    base = score.stats([usage(4000)])
    x = score.stats([usage(3800)])
    x["cpu_total_ns"] = base["cpu_total_ns"] * 105 // 100
    x["cores"]["p95"] = 4.2
    assert not score.limits(x, base, False)
    x["cpu_total_ns"] += 1
    x["cores"]["p95"] += 0.001
    x["wall_ms"].update(p50=4200, p95=4010, maximum=18000)
    assert set(score.limits(x, base, False)) == {
        "tail",
        "speed",
        "cores",
        "cpu",
        "budget",
    }
    x["wall_ms"]["p50"] = 4201
    assert set(score.limits(x, base, True)) == {"median", "budget", "cores"}


@pytest.mark.parametrize("ordinal", range(len(THREADS)))
def test_child_loader_uses_checked_local_options_and_never_emits_text(
    monkeypatch, tmp_path, ordinal
):
    monkeypatch.syspath_prepend(str(inp.WORKER))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    from nexa_ml import review, whisper_slot

    # Both control runs must actually call the production loader. Keep its
    # offline and bundle checks intact, replacing only the native constructor.
    models = tmp_path / "assets/models"
    root = models / "whisper-large-v3"
    root.mkdir(parents=True)
    for filename in inp.MEMBERS:
        (root / filename).touch()
    control = review.review_loader
    delegated = []
    loaded = []
    seen = []
    released = []

    def track(models_dir, *, offline):
        load = control(models_dir, offline=offline)

        def run():
            delegated.append((models_dir, offline))
            return load()

        return run

    def loader(name, **kwargs):
        loaded.append((name, kwargs))
        return Obj(
            model=Obj(
                device="cpu",
                compute_type="int8",
                unload_model=lambda: released.append(True),
            )
        )

    def fake_review(model, pcm, options, name):
        assert options == whisper_slot.TranscribeOptions("es", 1, False, None, None)
        seen.append(int(pcm[0] * 32))
        return Obj(
            text=SECRET,
            model_id=name,
            latency_ms=10,
            compression_ratio=1.0,
            avg_logprob=-0.2,
            no_speech_prob=0.1,
        )

    monkeypatch.setattr(review, "review_loader", track)
    monkeypatch.setattr(whisper_slot, "transcribe_blocking", fake_review)
    monkeypatch.setitem(sys.modules, "faster_whisper", Obj(WhisperModel=loader))
    monkeypatch.setitem(
        sys.modules, "psutil", Obj(Process=lambda: Obj(nice=lambda: 13))
    )
    monkeypatch.setattr(inp, "bind", lambda _: (PLAN, SIGNALS, None, PIN))
    output = io.BytesIO()
    monkeypatch.setattr(
        app,
        "sys",
        Obj(
            platform="linux",
            argv=["", str(tmp_path), str(ordinal), PIN],
            stdout=Obj(buffer=output),
        ),
    )
    adjustments = []
    monkeypatch.setattr(
        app,
        "os",
        Obj(
            environ={"CUDA_VISIBLE_DEVICES": ""},
            nice=lambda n: adjustments.append(n) or 13,
            sched_getaffinity=lambda _: range(24),
        ),
    )
    monkeypatch.setattr(app, "measure", lambda _, fn: (fn(), usage(10)))
    app.worker()
    assert delegated == ([(str(models), True)] if ordinal in (0, 7) else [])
    assert loaded == [
        (
            str(root),
            dict(
                device="cpu",
                compute_type="int8",
                cpu_threads=THREADS[ordinal],
                num_workers=1,
                local_files_only=True,
            ),
        )
    ]
    assert seen == [16, *(range(16) if ordinal < 4 else reversed(range(16)))]
    assert released == [True] and adjustments == [0, 0]
    assert SECRET.encode() not in output.getvalue()
    assert app.parse(output.getvalue())["warmup"]["text_sha256"] == sha(SECRET.encode())


def test_partial_threads_are_not_the_cpu_total(monkeypatch):
    ends = iter([{11: 4, 12: 2, 13: 1}, {11: 7, 12: 2, 42: 5}])
    monkeypatch.setattr(app, "threads", lambda _: next(ends))
    _, row = app.measure(Obj(memory_info=lambda: Obj(rss=900)), lambda: 42)
    assert row["thread_ticks"] == [3] and row["common"] == 2
    assert row["threads_before"] == row["threads_after"] == 3


def test_closed_outputs_and_recalculation_without_inference(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    out = root / "rw6.json"
    calls = []

    def check():
        calls.append("verify")

    monkeypatch.setattr(inp, "bind", lambda _: (PLAN, SIGNALS, check, PIN))
    monkeypatch.setattr(
        app, "run_child", lambda root, n, pin: calls.append(n) or block(n)
    )
    assert app.run(root, out, preflight=True) == PIN and not out.exists()
    pin = app.run(root, out)
    assert pin == sha(out.read_bytes()) and SECRET.encode() not in out.read_bytes()
    assert app.run(root, out, verify=pin) == pin
    assert calls == ["verify", *range(8), "verify", "verify"]
    with pytest.raises(Invalid):
        app.run(root, out)
    with pytest.raises(Invalid):
        app.run(root, out, verify="0" * 64)
    doc = app.parse(out.read_bytes())
    doc["summary"]["2"]["vetoes"].append("invented")
    out.write_bytes(encode(doc))
    with pytest.raises(Invalid):
        app.run(root, out, verify=sha(out.read_bytes()))


def test_postseal_failure_writes_nothing(monkeypatch, tmp_path):
    root = tmp_path.resolve()

    def reject():
        raise Invalid("rw6_changed")

    monkeypatch.setattr(inp, "bind", lambda _: (PLAN, SIGNALS, reject, PIN))
    monkeypatch.setattr(app, "run_child", lambda root, n, pin: block(n))
    with pytest.raises(Invalid, match="rw6_changed"):
        app.run(root, root / "rw6.json")
    assert not list(root.iterdir())


def test_child_environment_is_local_and_single_worker(monkeypatch, tmp_path):
    def process(argv, *, cwd, env, stdin, stdout, stderr, **kw):
        assert cwd == inp.exp.LAB
        assert (
            env["PYTHONPATH"] == str(inp.WORKER) and env["CUDA_VISIBLE_DEVICES"] == ""
        )
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        assert env["OPENBLAS_NUM_THREADS"] == env["MKL_NUM_THREADS"] == "1"
        assert env["TOKENIZERS_PARALLELISM"] == "false"
        assert (
            stdin == stderr == app.subprocess.DEVNULL and stdout == app.subprocess.PIPE
        )
        assert argv[-3:] == [str(tmp_path), "0", PIN]
        return Obj(stdout=encode(block(0)))

    monkeypatch.setattr(app.subprocess, "run", process)
    assert app.run_child(tmp_path, 0, PIN) == block(0)


def test_known_model_files_are_exact_and_regular(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    model = root / "assets/models" / inp.MODEL
    model.mkdir(parents=True)
    for name in inp.MEMBERS:
        (model / name).write_bytes(name.encode())
    files = inp.model_files(root)
    pins = inp.exp.fingerprint({f"{inp.MODEL}/{k}": v for k, v in files.items()})
    monkeypatch.setattr(inp, "LARGE", pins[inp.MODEL])
    monkeypatch.setattr(inp, "MODEL_BIN", sha(b"model.bin"))
    assert inp.weights(files)["model.bin"] == inp.MODEL_BIN
    files["tokenizer.json"].write_bytes(b"changed")
    with pytest.raises(Invalid):
        inp.weights(files)
    files["tokenizer.json"].unlink()
    files["tokenizer.json"].symlink_to(files["model.bin"])
    with pytest.raises(Invalid):
        inp.model_files(root)


def test_failure_suppresses_diagnostic_content(monkeypatch, capsys):
    def fail(**kw):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(app, "run", fail)
    monkeypatch.setattr(sys, "argv", ["rw6", "fake", "fake/report.json"])
    assert app.main() == 1
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err
