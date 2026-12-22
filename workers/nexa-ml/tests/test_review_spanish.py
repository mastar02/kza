"""Offline review contract for the independent Spanish reader, no real models."""

import hashlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from nexa_ml import review_spanish as r


def pin(data):
    return len(data), hashlib.sha256(data).hexdigest()


def live():
    return False


class Session:
    def __init__(self, name, owner):
        self.name = name
        self.owner = owner
        self.locked = False

    def disable_fallback(self):
        self.locked = True

    def get_providers(self):
        assert self.locked
        return self.owner.providers

    def ports(self, kind):
        items = [
            SimpleNamespace(name=key, type=f"tensor({dtype})", shape=["dynamic"] * dim)
            for key, dtype, dim in r._PORTS[self.name][kind]
        ]
        if self.owner.change and self.owner.change[:2] == (self.name, kind):
            field = self.owner.change[-1]
            if field == "count":
                return items[:-1]
            setattr(items[-1], field, [] if field == "shape" else "bad")
        return items

    def get_inputs(self):
        return self.ports(0)

    def get_outputs(self):
        return self.ports(1)


class Options:
    def __init__(self):
        self.options = {}

    def add_session_config_entry(self, k, v):
        self.options[k] = v


class FakeOrt:
    __version__ = "1.32.0"
    ExecutionMode = SimpleNamespace(ORT_SEQUENTIAL=object())
    SessionOptions = Options

    def __init__(self, folder):
        self.folder = folder
        self.off = False
        self.providers = ["CPUExecutionProvider"]
        self.loaded = []
        self.change = None
        self.fail = False

    def disable_telemetry_events(self):
        self.off = True

    def InferenceSession(self, data, *, sess_options, providers):
        name = data.decode()
        assert self.off and providers == ["CPUExecutionProvider"]
        o = sess_options
        assert o.intra_op_num_threads == (2 if name == "encoder" else 1)
        assert o.inter_op_num_threads == 1 and o.execution_mode is self.ExecutionMode.ORT_SEQUENTIAL
        assert not o.enable_profiling and not o.enable_cpu_mem_arena and not o.enable_mem_pattern
        assert o.log_severity_level == 4
        assert o.options == {f"session.{key}_op.allow_spinning": "0" for key in ["intra", "inter"]}
        self.loaded.append(name)
        if self.fail:
            raise ValueError("secret-native-failure")
        return Session(name, self)


@pytest.fixture
def export(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "reader"
    root.mkdir(mode=0o700)
    owners = FakeOrt(root)
    monkeypatch.setitem(sys.modules, "onnxruntime", owners)
    rows = ["<unk>"] + [f"▁pedazo{i}" for i in range(1, 1024)] + ["<blk>"]
    table = "".join(f"{word} {i}\n" for i, word in enumerate(rows)).encode()
    monkeypatch.setattr(r, "_TOKENS", pin(table))
    (root / "tokens.txt").write_bytes(table)
    for name in list(r._MODELS):
        monkeypatch.setitem(r._MODELS, name, pin(name.encode()))
        (root / f"{name}.int8.onnx").write_bytes(name.encode())
    return owners


def test_explicit_prepare_never_load_on_replay_and_no_cached_audio(export):
    reader = r.SpanishReader(export.folder)
    assert not reader.ready
    assert reader.compare(np.zeros(9000, "f"), stop=live) is None
    assert not export.loaded
    assert reader.prepare(stop=live) and reader.ready
    assert reader.prepare(stop=live)
    assert reader._net.words[1] == "▁pedazo1" and len(reader._net.words) == 1024
    assert export.loaded == ["decoder", "joiner", "encoder"]
    assert (reader._net.encoder.name, reader._net.decoder.name, reader._net.joiner.name) == (
        "encoder",
        "decoder",
        "joiner",
    )
    assert "pedazo" not in repr(reader._net)
    assert not hasattr(reader, "__dict__")
    assert not reader.prepare(stop=lambda: True)


@pytest.mark.parametrize("name", ["encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"])
@pytest.mark.parametrize("wrong", ["short", "changed", "trailer", "symlink", "pipe", "directory", "missing"])
def test_only_regular_exact_assets(export, name, wrong):
    path = export.folder / name
    before = path.read_bytes()
    path.unlink()
    if wrong == "short":
        path.write_bytes(before[:-1])
    if wrong == "changed":
        path.write_bytes(bytes([before[0] ^ 1]) + before[1:])
    if wrong == "trailer":
        path.write_bytes(before + b"data")
    if wrong == "symlink":
        other = path.with_suffix(".other")
        other.write_bytes(before)
        path.symlink_to(other)
    if wrong == "pipe":
        r.os.mkfifo(path)
    if wrong == "directory":
        path.mkdir()
    reader = r.SpanishReader(export.folder)
    assert not reader.prepare(stop=live) and not reader.ready
    assert name.removesuffix(".int8.onnx") not in export.loaded


def test_reject_unrooted_and_redirected_assets(export):
    path = export.folder
    alias = path.with_name("shortcut")
    alias.symlink_to(path, target_is_directory=True)
    for wrong in (
        alias,
        path / ".." / "reader",
        path.name,
        "https://invalid.invalid/",
        "//host/path",
        "/",
        None,
    ):
        assert not r.SpanishReader(wrong).prepare(stop=live)
    assert export.loaded == []
    parent = path.parent.with_name(path.parent.name + "-alias")
    parent.symlink_to(path.parent, target_is_directory=True)
    try:
        assert not r.SpanishReader(parent / path.name).prepare(stop=live)
    finally:
        parent.unlink()


@pytest.mark.parametrize("name", ["encoder", "decoder", "joiner"])
@pytest.mark.parametrize("kind", [0, 1])
@pytest.mark.parametrize("field", ["name", "type", "shape", "count"])
def test_refuse_malformed_model_signature(export, name, kind, field):
    export.change = name, kind, field
    reader = r.SpanishReader(export.folder)
    assert not reader.prepare(stop=live) and not reader.ready


@pytest.mark.parametrize("what", ["abi", "gpu", "err", "vocab", "junk"])
def test_failures_are_private_and_optional(export, what, capsys, caplog, monkeypatch):
    if what == "abi":
        export.__version__ = "1.31.9"
    if what == "gpu":
        export.providers.append("CUDAExecutionProvider")
    if what == "err":
        export.fail = True
    if what in ("vocab", "junk"):
        path = export.folder / "tokens.txt"
        data = path.read_bytes().replace(b"<blk>", b"<bad>" if what == "vocab" else b"\xff")
        path.write_bytes(data)
        monkeypatch.setattr(r, "_TOKENS", pin(data))
    reader = r.SpanishReader(export.folder)
    assert not reader.prepare(stop=live) and not reader.ready
    assert capsys.readouterr() == ("", "") and not caplog.records


@pytest.mark.parametrize("bad", ["digest", "signature"])
def test_invalid_last_component_discards_the_entire_network(export, monkeypatch, bad, capsys, caplog):
    caplog.set_level("DEBUG")
    reader = r.SpanishReader(export.folder)
    encoder = export.folder / "encoder.int8.onnx"
    if bad == "digest":
        encoder.write_bytes(b"Encoder")  # Right size, wrong bytes.
    else:
        export.change = ("encoder", 1, "type")
    assert not reader.prepare(stop=live)
    assert not reader.ready and reader._net is None
    expected = ["decoder", "joiner"] + (["encoder"] if bad == "signature" else [])
    assert export.loaded == expected

    def unexpected_decode(*args):
        pytest.fail("incomplete or stopped reader reached decode")

    monkeypatch.setattr(r.Network, "decode", unexpected_decode)
    pcm = (np.arange(5120, dtype=np.float32) % 200 - 100) / np.float32(32768)
    assert reader.compare(pcm, stop=live) is None
    assert export.loaded == expected

    # Repairing the last component cannot bypass a fresh check of the first.
    encoder.write_bytes(b"encoder")
    export.change = None
    decoder = export.folder / "decoder.int8.onnx"
    decoder.write_bytes(b"Decoder")
    assert not reader.prepare(stop=live) and not reader.ready
    assert export.loaded == expected
    decoder.write_bytes(b"decoder")
    assert reader.prepare(stop=live) and reader.ready
    assert export.loaded == expected + ["decoder", "joiner", "encoder"]
    # Even the repaired network must refuse a stopped request before decode.
    assert reader.compare(pcm, stop=lambda: True) is None
    assert capsys.readouterr() == ("", "") and not caplog.records


def test_revoke_all_load_gates_and_reuse_only_whole_verified_sessions(export):
    total = 0

    def measure():
        nonlocal total
        total += 1
        return False

    assert r.SpanishReader(export.folder).prepare(stop=measure)
    assert total > 25
    for limit in range(1, total + 1):
        count = 0
        reader = r.SpanishReader(export.folder)

        def revoke(at=limit):
            nonlocal count
            count += 1
            return count >= at

        export.loaded.clear()
        assert not reader.prepare(stop=revoke)
        assert reader.ready == (limit == total)
        before = len(export.loaded)
        assert reader.prepare(stop=live)
        assert export.loaded[-3:] == ["decoder", "joiner", "encoder"]
        assert len(export.loaded) == before + (0 if limit == total else 3)


@pytest.mark.parametrize("wrong", [0, None, True, np.bool_(False)])
def test_explicit_internal_permission(export, wrong):
    assert not r.SpanishReader(export.folder).prepare(stop=lambda: wrong)
    assert not export.loaded
