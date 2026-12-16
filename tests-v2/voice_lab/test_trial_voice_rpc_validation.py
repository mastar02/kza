"""Pure AC4-D contract tests. No worker, models, sockets or GPU."""

from __future__ import annotations

import importlib
import os
import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

pytest.importorskip("grpc")
bench = importlib.import_module("trial_voice_rpc")
inputs = bench.inputs
Invalid = bench.Invalid
MARKER = "ac4d_never_echo_this_exception"


@pytest.mark.parametrize(
    "case",
    [
        "success",
        "verify",
        "linux",
        "cuda",
        "omp",
        "openblas",
        "invalid",
        "record",
        "unknown",
        "failure",
        "interrupt",
        "bad_args",
    ],
)
def test_cli_restores_private_environment_and_emits_only_codes(
    monkeypatch, capsys, case
):
    env = dict(
        CUDA_VISIBLE_DEVICES="0",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
        HA_TEST=MARKER,
        NEXA_TEST=MARKER,
        HASS_TEST=MARKER,
        HOME_ASSISTANT_TEST=MARKER,
    )
    if case == "verify":
        env.pop("CUDA_VISIBLE_DEVICES")
    elif case == "cuda":
        env["CUDA_VISIBLE_DEVICES"] = "1"
    elif case == "omp":
        env.pop("OMP_NUM_THREADS")
    elif case == "openblas":
        env["OPENBLAS_NUM_THREADS"] = "2"
    initial = dict(env)
    masks = [0o027]

    def umask(mode):
        masks.append(mode)
        return masks[-2]

    # A private mapping exercises the actual exp.environment() without
    # touching the invoking shell's variables or the process umask.
    fake = NS(environ=env, umask=umask)
    monkeypatch.setattr(bench, "os", fake)
    monkeypatch.setattr(bench.exp, "os", fake)
    monkeypatch.setattr(
        bench,
        "sys",
        NS(platform="darwin" if case == "linux" else "linux", stderr=sys.stderr),
    )
    pin = "1" * 64

    def run(root, output, verify):
        assert str(root) == "/synthetic" and output == root / "trial.json"
        assert masks[-1] == 0o077 and MARKER not in env.values()
        assert verify == (pin if case == "verify" else None)
        assert env["CUDA_VISIBLE_DEVICES"] == ("" if case == "verify" else "0")
        assert env["OMP_NUM_THREADS"] == "2" and env["OPENBLAS_NUM_THREADS"] == "1"
        assert env["HF_HUB_OFFLINE"] == env["TRANSFORMERS_OFFLINE"] == "1"
        if case == "unknown":
            raise Invalid(MARKER)
        if case == "invalid":
            raise Invalid("ac4d_report")
        if case == "record":
            # Exercise the actual producer of this public code.
            bench.score.summarize({"load_ns": MARKER}, [])
        if case == "failure":
            raise OSError(MARKER)
        if case == "interrupt":
            raise KeyboardInterrupt
        return pin

    run = Mock(side_effect=run)
    monkeypatch.setattr(bench, "run", run)
    args = ["/synthetic", "/synthetic/trial.json"]
    if case == "verify":
        args += ["--verify", pin]
    if case == "bad_args":
        with pytest.raises(SystemExit) as exc:
            bench.main(args + ["--" + MARKER])
        assert exc.value.code == 2
        status = 2
    else:
        status = bench.main(args)
    out, err = capsys.readouterr()
    assert MARKER not in out + err and masks == [0o027, 0o077, 0o027] and env == initial
    assert run.call_count == int(
        case not in ("linux", "cuda", "omp", "openblas", "bad_args")
    )
    if case in ("success", "verify"):
        assert status == 0 and out == pin + "\n" and not err
    else:
        assert status == 2 and not out and err
        if case != "bad_args":
            assert err.strip() == {
                "invalid": "ac4d_report",
                "record": "ac4d_record",
                "unknown": "ac4d_invalid",
                "interrupt": "ac4d_incomplete",
                "failure": "ac4d_incomplete",
            }.get(case, "ac4d_environment")


@pytest.mark.parametrize(
    "bad",
    [
        b"{",
        b"{}",
        b"null",
        b"[]",
        b"[]\x80",
        b'{"origin":{}}',
        b'{"observations":null}',
        b'{"observations":{},"observations":{}}',
        b'{"origin":{"sha256":1e999}}',
        b"[" * 1200 + b"]" * 1200,
    ],
)
def test_bad_json_is_a_closed_verification_error(tmp_path, bad, monkeypatch):
    path = tmp_path.resolve() / "trial.json"
    path.write_bytes(bad)
    path.chmod(0o600)
    monkeypatch.setattr(
        inputs, "load", lambda *_: pytest.fail("loaded invalid receipt")
    )
    with pytest.raises(Invalid, match="^ac4d_json$"):
        bench.run(path.parent, path, bench.sha(bad))


def test_invalid_reference_hashes_fail_before_loading_the_bank(tmp_path, monkeypatch):
    # Keep an otherwise valid envelope so every rejection tests the hash field.
    envelope = dict(**bench._contract(), origin={}, observations={}, summary={})
    valid = dict(envelope, reference_sha256="a" * 64)
    assert bench._decode(bench.encode(valid)) == valid
    monkeypatch.setattr(inputs, "load", lambda *_: pytest.fail("opened the bank"))
    path = tmp_path.resolve() / "trial.json"
    for value in (123, True, None, [MARKER], {"marker": MARKER}, "a" * 63, "G" * 64):
        raw = bench.encode(dict(envelope, reference_sha256=value))
        path.write_bytes(raw)
        path.chmod(0o600)
        with pytest.raises(Invalid, match="^ac4d_json$"):
            bench.run(path.parent, path, bench.sha(raw))


@pytest.mark.parametrize(
    "fault",
    [
        "symlink",
        "hardlink",
        "owner",
        "mode",
        "missing",
        "directory",
        "large",
        "empty",
        "hash",
        "format",
    ],
)
def test_read_requires_private_owned_regular_file(tmp_path, monkeypatch, fault):
    where = tmp_path.resolve()
    path = where / "trial.json"
    data = b"{}"
    if fault == "large":
        data = b"x" * 2**20
    if fault == "empty":
        data = b""
    path.write_bytes(data)
    path.chmod(0o600)
    pin = bench.sha(data)
    if fault == "symlink":
        target = path.rename(where / "copy")
        path.symlink_to(target)
    elif fault == "hardlink":
        os.link(path, where / "copy")
    elif fault == "owner":
        uid = os.geteuid()
        monkeypatch.setattr(bench.os, "geteuid", lambda: uid + 1)
    elif fault == "mode":
        path.chmod(0o640)
    elif fault == "missing":
        path.unlink()
    elif fault == "directory":
        path.unlink()
        path.mkdir()
    elif fault == "hash":
        pin = "c" * 64
    elif fault == "format":
        pin = None
    with pytest.raises(Invalid):
        bench.read(path, pin)


@pytest.mark.parametrize("change", ["none", "before", "after", "grow"])
def test_one_checked_descriptor_and_bounded_read(tmp_path, monkeypatch, change):
    path = tmp_path.resolve() / "trial.json"
    other = path.with_name("other")
    data = b'{"test":1}'
    for candidate in (path, other):
        candidate.write_bytes(data)
        candidate.chmod(0o600)

    original_open, original_fdopen = os.open, os.fdopen
    descriptors = []
    lengths = []

    def open_report(name, flags):
        assert name == path and flags & os.O_NOFOLLOW and flags & os.O_NONBLOCK
        if change == "before":
            other.replace(path)
        fd = original_open(name, flags)
        descriptors.append(fd)
        return fd

    def wrap_read(fd, *args, **kwargs):
        handle = original_fdopen(fd, *args, **kwargs)
        original_read = handle.read

        def read(n):
            lengths.append(n)
            if change == "after":
                other.replace(path)
            elif change == "grow":
                path.write_bytes(data + b"x" * 100)
            return original_read(n)

        handle.read = read
        return handle

    with monkeypatch.context() as patch:
        patch.setattr(bench.os, "open", open_report)
        patch.setattr(bench.os, "fdopen", wrap_read)
        if change == "none":
            assert bench.read(path, bench.sha(data)) == data
        else:
            with pytest.raises(Invalid, match="^ac4d_report$"):
                bench.read(path, bench.sha(data))
    assert len(descriptors) == 1 and lengths == (
        [] if change == "before" else [len(data) + 1]
    )
    with pytest.raises(OSError):
        os.fstat(descriptors[0])


def test_source_digests_and_runtime_budgets(monkeypatch, tmp_path):
    lab = bench.exp.LAB
    monkeypatch.setattr(
        bench.exp,
        "source",
        lambda: dict(
            runners={
                p.relative_to(bench.exp.ROOT).as_posix(): bench.exp.digest(p)
                for p in bench.exp.RUNNERS
            }
        ),
    )
    runners = inputs.source()["runners"]
    assert runners["tests-v2/voice_lab/TRIAL_VOICE_RPC.md"] == inputs.PROTOCOL
    for path in (
        lab / "recognize.py",
        lab / "experiment.py",
        lab / "trial_voice_rpc.py",
        inputs.sr.WORKER / "nexa_ml/pb/common_pb2.py",
        inputs.sr.WORKER / "nexa_ml/whisper_slot.py",
    ):
        assert runners[path.relative_to(bench.exp.ROOT).as_posix()] == bench.exp.digest(
            path
        )
    for module, field, value, code in (
        (inputs, "PROTOCOL", "0" * 64, "ac4d_protocol"),
        (inputs.sr.server, "_TRIAL_RPC_S", 3, "ac4d_reference"),
        (inputs.sr.server, "_TRIAL_MAX_SECONDS", 8, "ac4d_reference"),
        (inputs.review, "_TRIAL_REPLAY_MAX_S", 0.351, "ac4d_reference"),
        (inputs.review, "_TRIAL_VOICE_MAX_S", 0.081, "ac4d_reference"),
        (inputs.review, "_REPLY_MARGIN_S", 0.099, "ac4d_reference"),
        (inputs.trial_voice, "_MODEL_SHA", "0" * 64, "ac4d_reference"),
        (inputs.trial_voice, "__file__", str(tmp_path / "other.py"), "ac4d_import"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(module, field, value)
            with pytest.raises(Invalid, match=code):
                inputs.source()


def test_binding_identity_versions_and_telemetry(monkeypatch, tmp_path):
    binary = tmp_path / "binding"
    binary.write_bytes(b"synthetic")
    capi = NS(onnxruntime_pybind11_state=NS(__file__=str(binary)))
    ort = NS(__version__="offline", disable_telemetry_events=Mock(), capi=capi)
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "onnxruntime.capi", capi)
    monkeypatch.setattr(inputs, "version", lambda key: "test-" + key)
    record = inputs.versions()
    ort.disable_telemetry_events.assert_called_once_with()
    assert record["ort_binding_sha256"] == bench.sha(binary.read_bytes())
    assert (
        record["onnxruntime"] == "offline"
        and record["python"] == sys.version.split()[0]
    )
    assert record["packages"] == {
        k: "test-" + k
        for k in (
            "faster-whisper",
            "ctranslate2",
            "soundfile",
            "psutil",
            "numpy",
            "grpcio",
            "protobuf",
        )
    }
