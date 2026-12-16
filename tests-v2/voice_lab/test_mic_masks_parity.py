"""Synthetic MM1-P vectors and local pipe tests. No Rust build, model or audio."""

import hashlib
import io
import json
import os
import signal
import struct
import sys
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace

import experiment as exp
import mic_masks_parity as parity
import mic_masks_parity_native as native
import pytest
import test_mic_masks as base
import wake_signal as wake

trial = base.trial


def test_witness_byte_order_missing_values_and_boundaries():
    # Independently specify expected native bytes for one row. Deliberately
    # vary every axis to detect mislabeled, omitted or permuted observations.
    views, masks, pairs = {}, {}, {}
    pcm, probs, classes, ratios, ranks = (bytearray() for _ in range(5))
    values = struct.pack("<87f", 0.2, 0.5, 0.49999, 0.500001, *([0.9] * 83))
    for i, key in enumerate(("A", "B", "C", "A160")):
        pin = str(i) * 64
        bits = bytearray(values)
        bits[-1] = i
        views[key] = dict(
            s16le_sha256=pin, clipped=i, vad_bits=list(struct.unpack("<87I", bits))
        )
        masks[key] = "B" * i + "U" * (87 - i)
        pcm.extend(pin.encode() + bytes([i, 0, 0, 0]))
        probs.extend(bits)
        classes.extend(masks[key].encode())
    masks["window"] = "V" * 87
    classes.extend(b"V" * 87)
    ranks_by_value = [
        ("absent", None, -2),
        ("first", 30, 1),
        ("tie", 29, 0),
        ("second", -31, -1),
    ]
    for j, name in enumerate(("A/B", "A/C", "B/C", "A160/B")):
        pairs[name] = {}
        for k, mask in enumerate(("first", "second", "window")):
            label, delta, code = ranks_by_value[(j + k) % 4]
            pairs[name][mask] = dict(
                voice=j,
                background=k,
                ratios_tenths=[j - k, None if delta is None else j - k - delta],
                delta_tenths=delta,
                rank=label,
            )
            for dest, numbers in [
                (ratios, [j, k, j - k, None if delta is None else j - k - delta]),
                (ranks, [delta, code]),
            ]:
                for n in numbers:
                    dest.extend(
                        (n if n is not None else -2147483648).to_bytes(
                            4, "little", signed=True
                        )
                    )
    actual = parity.witness([dict(views=views, masks=masks, pairs=pairs)])
    assert actual["rows"] == 1 and actual["available"] == actual["near_cut"] == 9
    assert actual["near_vad"] == 12
    for k, data in (
        ("pcm", pcm),
        ("probabilities", probs),
        ("classes", classes),
        ("ratios", ratios),
        ("ranks", ranks),
    ):
        assert actual[k] == hashlib.sha256(data).hexdigest()


@pytest.mark.parametrize("layout", ["deps", "build/nexa-audiod/7b48c10746087176/out"])
def test_require_unique_test_with_own_features_path_and_profile(
    tmp_path, monkeypatch, layout
):
    monkeypatch.setattr(exp, "ROOT", tmp_path)
    debug = tmp_path / "target/debug"
    binary = debug / layout / "mic_masks-7b48c10746087176"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"fixture")
    binary.chmod(0o700)
    row = dict(
        reason="compiler-artifact",
        target=dict(
            name="mic_masks", kind=["test"], src_path=str(tmp_path / native.TEST)
        ),
        manifest_path=str(tmp_path / "crates/nexa-audiod/Cargo.toml"),
        profile=dict(test=True),
        features=["hardware", "voice-lab"],
        executable=str(binary),
    )
    line = json.dumps(row)
    assert native.artifact([line]) == binary
    for bad in (
        [line, line],
        [],
        [json.dumps(row | {"features": ["hardware"]})],
        [json.dumps(row | {"profile": {"test": False}})],
        [json.dumps(row | {"manifest_path": "other"})],
        [json.dumps(row | {"target": row["target"] | {"src_path": "other"}})],
    ):
        with pytest.raises(exp.Invalid):
            native.artifact(bad)
    for path in (
        "build/nexa-audiod/7b48c10746087175/out/mic_masks-7b48c10746087176",
        "build/another-crate/7b48c10746087176/out/mic_masks-7b48c10746087176",
        "build/nexa-audiod/7b48c10746087176/mic_masks-7b48c10746087176",
        "build/nexa-audiod/7b48c10746087176/out/extra/mic_masks-7b48c10746087176",
        "build/nexa-audiod/7b48/out/mic_masks-7b48",
        "deps/mic_masks-7b48c10746087176.bak",
    ):
        wrong = debug / path
        wrong.parent.mkdir(parents=True, exist_ok=True)
        wrong.write_bytes(b"fixture")
        wrong.chmod(0o700)
        with pytest.raises(exp.Invalid, match="wrong_artifact"):
            native.artifact([json.dumps(row | {"executable": str(wrong)})])
    link = debug / "build/nexa-audiod/c001c001c001c001/out/mic_masks-c001c001c001c001"
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(binary)
    with pytest.raises(exp.Invalid, match="wrong_artifact"):
        native.artifact([json.dumps(row | {"executable": str(link)})])
    binary.chmod(0o600)
    with pytest.raises(exp.Invalid):
        native.artifact([line])


@pytest.fixture
def sample(trial, monkeypatch):
    assert parity.mm1.main(trial.args) == 0
    ort = trial.root / "library"
    ort.write_bytes(b"simulated CPU")
    saved = exp.read_json(trial.index)
    expected = {}
    for split in wake.BANKS:
        saved["banks"][split]["cache_key"]["ort"] = exp.digest(ort)
        path = trial.out / (split + ".jsonl")
        monkeypatch.setitem(parity.ROWS, split, exp.digest(path))
        expected[split] = parity.witness([exp.read_json(path)])
    trial.index.write_text(json.dumps(saved))
    monkeypatch.setattr(parity, "INDEX", exp.digest(trial.index))
    trial.fail = None
    trial.native = 0
    trial.dest = trial.root / "verified"
    trial.command = [
        str(trial.dest),
        "--lab",
        str(trial.root),
        "--mm1",
        str(trial.out),
        "--ort",
        str(ort),
    ]
    binary = trial.root / "binary"
    binary.write_bytes(b"fake")
    monkeypatch.setattr(native, "build", lambda: binary)

    @contextmanager
    def stream(exe, folder, model, runtime, result):
        assert (exe, folder, runtime) == (binary, trial.out, ort)
        assert model == trial.root / parity.mm1.WEIGHTS
        trial.native += 1
        pipe = io.BytesIO()
        yield pipe
        assert pipe.tell() == 3 * 4 * wake.SAMPLES * 4
        if trial.fail == "changed_test":
            binary.write_bytes(b"other")
        elif trial.fail == "changed_wave":
            (trial.root / "tune" / "tune-0-000-0.wav").write_bytes(b"other")
        elif trial.fail:
            expected["guard"][trial.fail] = "0" * 64
        result.write_text(json.dumps(expected))

    monkeypatch.setattr(native, "stream", stream)
    return trial


def test_rebuild_and_verify_with_external_digest_without_second_execution(
    sample, monkeypatch
):
    assert parity.main(sample.command) == 0
    report = sample.dest / "run.json"
    assert list(sample.dest.iterdir()) == [report] and not report.stat().st_mode & 0o077
    saved = exp.read_json(report)
    assert saved["state"] == "complete" and saved["synthetic_only"]
    assert saved["banks"]["holdout"]["rows"] == 1
    assert saved["banks"]["tune"]["available"] == 4
    monkeypatch.setattr(
        native, "build", lambda: pytest.fail("build during verification")
    )
    pin = exp.digest(report)
    assert parity.main([*sample.command, "--verify", pin]) == 0
    assert sample.native == 1 and exp.digest(report) == pin
    assert parity.main(sample.command) == 2
    saved["banks"]["tune"]["near_cut"] = 100
    report.write_text(json.dumps(saved))
    for check in (pin, exp.digest(report)):
        assert parity.main([*sample.command, "--verify", check]) == 2


@pytest.mark.parametrize(
    "fault",
    [
        "pcm",
        "probabilities",
        "classes",
        "ratios",
        "ranks",
        "changed_test",
        "changed_wave",
    ],
)
def test_reject_any_failed_comparison_without_retaining_native_bytes(sample, fault):
    sample.fail = fault
    assert parity.main(sample.command) == 2 and sample.native == 1
    assert exp.read_json(sample.dest / "run.json") == dict(
        state="error", **parity.HEADER
    )


def test_original_tampering_or_overlap_never_runs_native(sample):
    assert parity.main([str(sample.out / "child"), *sample.command[1:]]) == 2
    (sample.out / "guard.jsonl").write_bytes(b"tampered")
    assert parity.main(sample.command) == 2 and sample.native == 0


def test_verify_binds_dsp_and_proto_and_checks_the_original_lockfile(
    sample, monkeypatch
):
    assert parity.main(sample.command) == 0
    report = sample.dest / "run.json"
    pin = exp.digest(report)
    inventory = exp.read_json(report)["metadata"]["source"]["runners"]
    digest = exp.digest
    for relative in (
        "Cargo.lock",
        "crates/nexa-audiod/src/dsp.rs",
        "crates/nexa-proto/build.rs",
        "crates/nexa-proto/proto/nexa/v1/audio.proto",
        "crates/nexa-proto/proto/nexa/v1/control.proto",
    ):
        target = exp.ROOT / relative
        assert inventory[relative] == digest(target)
        with monkeypatch.context() as changed:
            changed.setattr(
                exp, "digest", lambda path: "0" * 64 if path == target else digest(path)
            )
            assert parity.main([*sample.command, "--verify", pin]) == 2
            if relative == "Cargo.lock":
                assert parity.main([str(sample.root / "new"), *sample.command[1:]]) == 2
    assert sample.native == 1


@pytest.mark.parametrize("code", [0, 1, None])
def test_native_stream_is_closed_and_child_reaped(tmp_path, monkeypatch, code):
    result = tmp_path / "observation"
    binary = tmp_path / "test"
    clock = [10.0]
    monkeypatch.setattr(native, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    class Child:
        def __init__(self, cmd, **kwargs):
            read, write = os.pipe()
            self.reader = os.fdopen(read, "rb")
            self.stdin = os.fdopen(write, "wb", buffering=0)
            self.state = None
            assert cmd[0] == str(binary) and "--ignored" in cmd
            assert kwargs["stdin"] == native.subprocess.PIPE and kwargs["bufsize"] == 0
            env = kwargs["env"]
            assert "NEXA_BAD" not in env and env["CUDA_VISIBLE_DEVICES"] == ""
            assert env["NEXA_MM1_RESULT"] == str(result)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            with self.reader:
                assert self.stdin.closed and self.state is not None
                assert self.reader.read() == b"fixture"

        def wait(self, timeout=None):
            assert self.stdin.closed
            if code is None:
                assert self.state == -1
            else:
                assert timeout == 13.0
                self.state = code
                result.write_text("{}")
            return self.state

        def poll(self):
            return self.state

        def kill(self):
            self.state = -1

    monkeypatch.setenv("NEXA_BAD", "omit")
    monkeypatch.setattr(native.subprocess, "Popen", Child)

    def run():
        with native.stream(
            binary, tmp_path, tmp_path / "model", tmp_path / "lib", result
        ) as pipe:
            clock[0] += 137.0
            assert pipe.write(b"fix") == 3
            clock[0] += 150.0
            assert pipe.write(b"ture") == 4
            if code is None:
                raise exp.Invalid("interrupted")

    if code == 0:
        run()
    else:
        with pytest.raises(
            exp.Invalid, match="interrupted" if code is None else "native_failed"
        ):
            run()


@pytest.mark.parametrize("phase", ["blocked_write", "blocked_wait", "drain"])
def test_real_pipe_total_deadline_and_cleanup(tmp_path, monkeypatch, phase):
    # The child never handles PCM. Give even a broken watchdog a finite exit.
    popen = native.subprocess.Popen
    children = []
    programs = {
        "blocked_write": "import time; time.sleep(3)",
        "blocked_wait": "import sys, time; sys.stdin.buffer.read(); time.sleep(3)",
        "drain": """import os, sys
assert sys.stdin.buffer.read() == bytes(range(256)) * 16384
with open(os.environ["NEXA_MM1_RESULT"],"x") as out:
    out.write("{}")
""",
    }

    def simulated(_cmd, **options):
        child = popen(
            [sys.executable, "-I", "-S", "-B", "-c", programs[phase]], **options
        )
        children.append(child)
        return child

    monkeypatch.setattr(native.subprocess, "Popen", simulated)
    monkeypatch.setattr(native, "NATIVE_SECONDS", 3 if phase == "drain" else 0.25)
    result = tmp_path / "result"
    before = set(threading.enumerate())

    def run():
        with native.stream(
            tmp_path / "test", tmp_path, tmp_path / "model", tmp_path / "lib", result
        ) as pipe:
            if phase == "blocked_wait":
                assert pipe.write(b"end") == 3
            else:
                data = bytes(range(256)) * 16384
                assert pipe.write(data) == len(data)

    if phase == "drain":
        run()
        assert result.read_text() == "{}"
    else:
        start = time.monotonic()
        with pytest.raises(exp.Invalid, match="native_timeout"):
            run()
        assert 0.20 <= time.monotonic() - start < 2
        assert not result.exists()
    (child,) = children
    assert child.stdin.closed
    assert child.returncode == (0 if phase == "drain" else -signal.SIGKILL)
    with pytest.raises(ChildProcessError):
        os.waitpid(child.pid, os.WNOHANG)
    assert set(threading.enumerate()) <= before
