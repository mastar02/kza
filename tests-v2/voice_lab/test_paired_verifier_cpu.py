"""HP1035. Synthetic fixtures only. No native executable or models."""

import hashlib
import io
import json
import os
import subprocess
import wave

import numpy as np
import pytest

from experiment import Invalid
import paired_verifier_cpu as cpu


def digest(data):
    return hashlib.sha256(data).hexdigest()


def frozen(pcm):
    pcm.flags.writeable = False
    return pcm


def signal(frames=1):
    units = np.resize(np.array([-32768, 0, 123, 32767], "<i2"), 1280 * frames)
    return frozen(units.astype("<f4") / 32768)


def native(job, delay=1.5, text=""):
    """Independent WAV and receipt, including the padding in both hashes."""
    key, pcm = job
    size = len(pcm) + 10240
    audio = bytes(5120 * 2) + (pcm * 32768).astype("<i2").tobytes() + bytes(5120 * 2)
    raw = io.BytesIO()
    with wave.open(raw, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(audio)
    row = dict(
        id=key,
        schema="nexa-synthetic-v1",
        sha256=digest(raw.getvalue()),
        samples=size,
        clip=0,
        start=0,
        end=size,
        pcm_f32le_sha256=digest(bytes(5120 * 4) + pcm.tobytes() + bytes(5120 * 4)),
        reads=[dict(text=text)],
        latency_ms=delay,
    )
    return raw.getvalue(), row


def line(row):
    return (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()


@pytest.fixture
def jobs():
    x = signal()
    return (
        ("holdout-hp1203-2", signal(87)),
        ("tune-hp0000-0", x),
        ("guard-hp0348-1", x),
    )


@pytest.fixture
def batch(tmp_path, monkeypatch, jobs):
    root = tmp_path.resolve() / "lab"
    binary = tmp_path.resolve() / "fake"
    ort = root / "assets/lib/libonnxruntime.so"
    models = cpu.tdt.directory(root)
    models.mkdir(parents=True)
    ort.parent.mkdir()
    root.chmod(0o700)
    pins = {}
    for name in cpu.tdt.FILES:
        (models / name).write_bytes(name.encode())
        pins[name] = digest(name.encode())
    ort.write_bytes(b"ort")
    binary.write_bytes(b"native")
    binary.chmod(0o700)
    monkeypatch.setattr(cpu, "VERIFIER", digest(b"native"))
    monkeypatch.setattr(cpu.ep, "ORT", digest(b"ort"))
    monkeypatch.setattr(cpu.tdt, "FILES", pins)
    monkeypatch.setenv("NEXA_LAB_QUIET_TRIGGER", "canary")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7")
    calls = []
    fixtures = [
        native(j, t, s)
        for j, t, s in zip(jobs, (0.1, 1800.0, 8020.0), ("¡Luz!", "", " "), strict=True)
    ]
    raw = b"".join(line(row) for _, row in fixtures)

    def child(argv, **options):
        folder = options["cwd"]
        out = folder / "reading.jsonl"
        assert folder.parent == root and folder.stat().st_mode & 0o777 == 0o700
        assert not os.path.lexists(out)
        assert argv == [
            str(binary),
            "--exact",
            "--ignored",
            "synthetic_parakeet",
            "--test-threads=1",
        ]
        assert options == dict(
            cwd=folder,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=dict(
                NEXA_LAB_BANK=str(folder),
                NEXA_LAB_MODELS=str(root / "assets/models"),
                NEXA_LAB_ASR=str(out),
                NEXA_LAB_CAPTURE=str(folder / "bounds.jsonl"),
                ORT_DYLIB_PATH=str(ort),
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                CUDA_VISIBLE_DEVICES="",
            ),
            timeout=2600,
            start_new_session=True,
            umask=0o077,
        )
        cases, events = [], []
        for wav, row in fixtures:
            key = row["id"]
            assert (folder / (key + ".wav")).read_bytes() == wav
            cases.append(
                dict(
                    id=key,
                    split=key.split("-")[0],
                    schema=row["schema"],
                    samples=row["samples"],
                    sha256=row["sha256"],
                )
            )
            events.append(
                dict(
                    id=key,
                    sha256=row["sha256"],
                    clips=[dict(start=0, end=row["samples"])],
                )
            )
        for name, expected in (("manifest", cases), ("bounds", events)):
            body = (folder / (name + ".jsonl")).read_bytes()
            assert (
                body.endswith(b"\n")
                and list(map(json.loads, body.splitlines())) == expected
            )
        assert all(f.stat().st_mode & 0o777 == 0o600 for f in folder.iterdir())
        calls.append(folder)
        out.write_bytes(raw)
        out.chmod(0o600)
        done = subprocess.CompletedProcess(
            argv,
            0,
            b"\nrunning 1 test\ntest synthetic_parakeet ... ok\n\ntest result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 16 filtered out; finished in 93.01s\n",
        )
        if change:
            change(out, done)
        return done

    monkeypatch.setattr(cpu.subprocess, "run", child)

    def invoke(action=None, scheduled=jobs):
        nonlocal change
        change = action
        try:
            return cpu.run(root, binary, scheduled)
        finally:
            assert set(root.iterdir()) == {root / "assets"}

    change = None
    return invoke, raw, calls, (binary, ort, models / "encoder-model.onnx.data")


def test_native_order_hashes_padding_and_timings(batch, jobs, monkeypatch):
    invoke, raw, calls, _ = batch
    assert invoke() == raw
    monkeypatch.setattr(cpu, "_assets", lambda *_: pytest.fail("assets used on replay"))
    readings = cpu.verify(raw, jobs)
    assert list(readings) == [k for k, _ in jobs]
    assert list(readings.values()) == [("¡Luz!", 0.1), ("", 1800.0), (" ", 8020.0)]
    assert len(calls) == 1 and not calls[0].exists()


def test_maximum_preserves_every_occurrence():
    x = signal()
    jobs = tuple((f"tune-hp{i//3:04}-{i%3}", x) for i in range(936))
    row = native(jobs[0])[1]
    raw = b"".join(line(row | dict(id=key)) for key, _ in jobs)
    assert list(cpu.verify(raw, jobs)) == [key for key, _ in jobs]
    with pytest.raises(Invalid, match="hp1035_batch"):
        cpu.verify(raw, jobs + (("tune-hp0312-0", x),))


@pytest.mark.parametrize(
    "bad",
    [
        "tune-hp1204-0",
        "guard-hp001-0",
        "tune-hp٠٠٠٠-1",
        "holdout-hp0001-3",
        "blind-hp0000-0",
        "../tune-hp0001-1",
        1,
    ],
)
def test_invalid_identifier(bad):
    with pytest.raises(Invalid, match="hp1035_id"):
        cpu.verify(b"", ((bad, signal()),))


def test_no_partial_batch_on_bad_late_job(batch, jobs):
    invoke, _, calls, _ = batch
    for bad in (
        [],
        (),
        list(jobs),
        (*jobs, jobs[-1]),
        (*jobs, ("guard-hp0350-0",)),
        (*jobs, ["guard-hp0350-0", signal()]),
    ):
        with pytest.raises(Invalid):
            invoke(scheduled=bad)
    assert calls == []


@pytest.mark.parametrize(
    "value", [np.inf, -np.inf, np.nan, np.finfo("f4").max, -1.01, 1.0, 1 / 65536, -0.0]
)
def test_no_saturation_fractional_units_or_negative_zero(value):
    x = signal().copy()
    x[-1] = value
    with pytest.raises(Invalid, match="hp1035_(pcm|s16)"):
        cpu.verify(b"", (("tune-hp0001-0", frozen(x)),))


def test_signal_contract():
    x = signal(2)
    for invalid in (
        x.copy(),
        x[:0],
        x[:640],
        x[::2],
        x.reshape(2, -1),
        frozen(x.astype(">f4")),
        frozen(x.astype("f8")),
        signal(88),
        None,
    ):
        with pytest.raises(Invalid, match="hp1035_pcm"):
            cpu.verify(b"", (("tune-hp0001-1", invalid),))


@pytest.mark.parametrize(
    "change",
    [
        dict(samples=1280),
        dict(start=False),
        dict(end=11520.0),
        dict(clip=False),
        dict(id="tune-hp0000-2"),
        dict(schema="synthetic"),
        dict(sha256="0" * 64),
        dict(pcm_f32le_sha256="0" * 64),
        dict(extra=1),
        dict(latency_ms=False),
        dict(latency_ms=0),
        dict(latency_ms=-1),
        dict(latency_ms="2"),
        dict(latency_ms=float("nan")),
        dict(reads=[]),
        dict(reads=[{"text": "ok"}, {"text": ""}]),
        dict(reads=[{"text": 1}]),
        dict(reads=[{"text": "", "other": 0}]),
        dict(reads=[None]),
        dict(reads={"text": ""}),
    ],
)
def test_last_row_is_mandatory_and_typed(jobs, change):
    rows = [native(j)[1] for j in jobs]
    rows[-1].update(change)
    with pytest.raises(Invalid, match="hp1035_(row|jsonl)"):
        cpu.verify(b"".join(map(line, rows)), jobs)


def test_replay_binds_order_body_and_complete_native_jsonl(jobs):
    lines = [line(native(j)[1]) for j in jobs]
    raw = b"".join(lines)
    for bad in (
        bytearray(raw),
        raw[:-1],
        raw.replace(b"\n", b"\r\n"),
        raw + b"\n",
        b"".join(lines[:-1]),
        raw + lines[-1],
        b"".join(reversed(lines)),
        raw.replace(b'"clip":0', b'"clip":0,"clip":0'),
        raw.replace(b'"text":""', b'"text":"\\ud800"'),
        raw.replace(b"1.5", b"1e999"),
        raw[:-2] + b"\xff\n",
    ):
        with pytest.raises(Invalid):
            cpu.verify(bad, jobs)
    altered = jobs[-1][1].copy()
    altered[-1] = 0
    with pytest.raises(Invalid, match="hp1035_row"):
        cpu.verify(raw, (*jobs[:-1], (jobs[-1][0], frozen(altered))))


@pytest.mark.parametrize("asset", [0, 1, 2])
@pytest.mark.parametrize("when", ["before", "after", "rewrite", "symlink"])
def test_every_artifact_is_sealed_around_run(batch, asset, when):
    invoke, _, calls, files = batch
    path = files[asset]
    if when == "before":
        path.write_bytes(b"changed")
    elif when == "symlink":
        other = path.with_name("copy")
        path.rename(other)
        path.symlink_to(other)

    def mutate(*_):
        if when == "rewrite":
            replacement = path.with_name("replacement")
            replacement.write_bytes(path.read_bytes())
            replacement.chmod(path.stat().st_mode & 0o777)
            replacement.replace(path)
        else:
            path.write_bytes(b"changed")

    with pytest.raises(Invalid):
        invoke(mutate)
    assert len(calls) == int(when in ("after", "rewrite"))


@pytest.mark.parametrize(
    "bad",
    [
        "exit",
        "summary",
        "twice",
        "timeout",
        "cancel",
        "missing",
        "link",
        "late",
        "mode",
        "extra",
        "manifest.jsonl",
        "bounds.jsonl",
        "tune-hp0000-0.wav",
    ],
)
def test_cleanup_and_rejection_even_with_otherwise_valid_receipt(batch, bad):
    invoke, _, calls, _ = batch

    def mutate(out, done):
        if bad == "exit":
            done.returncode = 1
        elif bad == "summary":
            done.stdout = done.stdout.replace(b"1 passed", b"0 passed")
        elif bad == "twice":
            done.stdout *= 2
        elif bad == "timeout":
            raise subprocess.TimeoutExpired(["hidden"], 2600)
        elif bad == "cancel":
            raise KeyboardInterrupt
        elif bad == "missing":
            out.unlink()
        elif bad == "link":
            out.unlink()
            out.symlink_to("absent")
        elif bad == "late":
            out.write_bytes(out.read_bytes()[:-1])
        elif bad == "mode":
            out.chmod(0o644)
        elif bad == "extra":
            (out.parent / "other").touch()
        else:
            (out.parent / bad).write_bytes(b"changed")

    with pytest.raises(KeyboardInterrupt if bad == "cancel" else Invalid):
        invoke(mutate)
    assert len(calls) == 1


def test_private_scratch_parent_required(batch):
    invoke, _, calls, (_, ort, _) = batch
    root = ort.parents[2]
    root.chmod(0o755)
    with pytest.raises(Invalid, match="ac7_private"):
        invoke()
    assert not calls


def test_readonly_view_changed_by_its_owner_during_inference(batch, jobs):
    invoke, _, calls, _ = batch
    backing = jobs[-1][1].copy()
    last = jobs[-1][0], frozen(backing.view())

    def mutate(*_):
        backing[-1] = 0

    with pytest.raises(Invalid, match="hp1035_changed"):
        invoke(mutate, (*jobs[:-1], last))
    assert len(calls) == 1
