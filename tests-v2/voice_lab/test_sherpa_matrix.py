"""No model or network dependency. In-memory double, fake resources under tmp."""

import json
import os
import sys
from types import SimpleNamespace

import pytest

import recognize
import sherpa_matrix as sm
import sherpa_models as m
from experiment import Invalid

np = pytest.importorskip("numpy")


class Dummy:
    def __init__(self, texts):
        self.inputs = []
        self.expected = iter(texts)
        self.streams = []

    def create_stream(self):
        def accept(hz, data):
            assert hz == 16000 and data.ndim == 1 and not data.flags.writeable
            self.inputs.append(data.copy())

        flow = SimpleNamespace(accept_waveform=accept)
        self.streams.append(flow)
        return flow

    def decode_stream(self, flow):
        assert self.streams[-1] is flow
        flow.result = SimpleNamespace(text=next(self.expected))


def items(n):
    rows = {}
    records = []
    for i in range(n):
        key = "tune-0-%03d-0" % i
        arr = np.full(32, i / 4096, dtype=np.float32)
        arr.flags.writeable = False
        rows[key, 0] = dict(
            id=key,
            sha256="a" * 64,
            samples=len(arr),
            kind=5,
            reads=[{"text": "unrelated"}],
        )
        records.append((key, arr, recognize.pcm_digest(arr)))
    return rows, records


def test_repeat_never_changes_a_first_reading_even_when_it_was_empty():
    rows, records = items(60)
    words = ["NEXA."] + ["v"] * 28 + [""] + ["test"] * 30
    d = Dummy(words + ["Néxa", "new", "test"])
    results, repeats, report = sm.batch(d, rows, records)
    assert len(set(map(id, d.streams))) == 63 == len(d.inputs)
    assert [r["reads"][0]["text"] for r in results.values()] == words
    assert list(repeats) == [records[i][0] for i in (0, 29, 58)]
    assert report["raw_drift"] == list(repeats)[:2] and report["word_drift"] == [
        records[29][0]
    ]
    assert report["n"] == 60 and report["audio_ms"] == 120 and report["factor"] > 0
    assert all(
        np.array_equal(a, x)
        for a, (_, x, _) in zip(d.inputs, records + records[::29], strict=True)
    )


@pytest.mark.parametrize(
    "fault", ["order", "duplicate", "substitute", "size", "writeable", "missing"]
)
def test_reject_wrong_wave_or_alignment(fault):
    rows, records = items(3)
    if fault == "order":
        records.reverse()
    if fault == "duplicate":
        records[1] = records[0]
    if fault == "substitute":
        key, _, pin = records[1]
        records[1] = (key, records[0][1], pin)
    if fault == "size":
        rows[records[0][0], 0]["samples"] += 1
    if fault == "writeable":
        records[-1][1].flags.writeable = True
    if fault == "missing":
        records.pop()
    with pytest.raises(Invalid):
        sm.batch(Dummy([""] * 4), rows, records)


@pytest.mark.parametrize(
    "name,loader",
    [
        ("moon", "moonshine_v2"),
        ("ctces", "nemo_ctc"),
        ("rnnte", "transducer"),
        ("canary", "nemo_canary"),
        ("omni", "omnilingual_asr_ctc"),
        ("nano", "cohere_transcribe"),
        ("cohere", "cohere_transcribe"),
    ],
)
def test_fixed_configuration_is_prompt_free(tmp_path, name, loader):
    stub = SimpleNamespace(**{"from_" + loader: lambda **kwargs: kwargs})
    options = m.configure(name, tmp_path, stub)
    assert options["num_threads"] == 2 and options["provider"] == "cpu"
    assert options["decoding_method"] == "greedy_search" and options["debug"] is False
    assert (
        not {"hotwords_file", "rule_fsts", "prompt", "hotwords_score"} & options.keys()
    )
    if loader == "transducer":
        assert options["model_type"] == "nemo_transducer"
    if loader == "nemo_canary":
        assert options["src_lang"] == options["tgt_lang"] == "es"
    if loader == "cohere_transcribe":
        assert options["language"] == "es"
    for key in {"encoder", "decoder", "model", "joiner", "tokens"} & options.keys():
        assert options[key].startswith(str(tmp_path / name) + "/")


def test_resource_hashes_match_a_unique_public_inventory():
    for name, (asset, pin, files) in m.MODELS.items():
        assert asset.startswith("sherpa-onnx-") and len(bytes.fromhex(pin)) == 32
        assert "tokens.txt" in files and all(
            len(bytes.fromhex(s)) == 32 for s in files.values()
        )
        assert pin in (m.exp.LAB / "SHERPA_MATRIX.md").read_text()
        assert name and len(files) >= 2


@pytest.mark.parametrize(
    "fault", ["missing", "changed", "link", "second", "old", "directory"]
)
def test_unsealed_model_input_is_not_accepted(tmp_path, monkeypatch, fault):
    root = tmp_path.resolve()
    local = root / "ctces"
    local.mkdir()
    f = local / "model.int8.onnx"
    f.write_bytes(b"fake")
    monkeypatch.setitem(m.MODELS, "ctces", ["fake", "a" * 64, {f.name: m.digest(f)}])
    good = m.verify(root, "ctces")
    assert good[0]["files"][f.name] == m.digest(f)
    if fault == "missing":
        f.unlink()
    elif fault == "changed":
        f.write_bytes(b"fake2")
    elif fault == "link":
        f.symlink_to(f.rename(root / "other"))
    elif fault == "second":
        (root / "copy").hardlink_to(f)
    elif fault == "old":
        (local / "unused").touch()
    else:
        local.symlink_to(local.rename(root / "another"), target_is_directory=True)
    with pytest.raises(Invalid):
        m.verify(root, "ctces")


def test_report_is_the_last_file(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    out = root / "trial"
    args = ["--root", str(root), "--name", "moon", "--output", str(out)]

    def fail(*args):
        raise Invalid("test")

    monkeypatch.setattr(sm, "run", fail)
    assert sm.main(args) == 1 and not out.exists()
    out.mkdir()
    monkeypatch.setattr(
        sm, "run", lambda *_: {"production_authorized_by_report": False}
    )
    assert sm.main(args) == 0 and sm.main(args) == 1
    assert json.loads((out / "report.json").read_bytes()) == {
        "production_authorized_by_report": False,
        "native_diagnostics": {"errors": 0, "non_eos_fallbacks": 0},
    }


@pytest.mark.parametrize("fail_at", [1, 2, 3, 10, None])
def test_native_diagnostics_gate_the_last_file_only(
    tmp_path, monkeypatch, capfd, fail_at
):
    """Warm-ups, first delivery and last repetition can all fail with blank text."""
    root = tmp_path.resolve()
    out = root / "trial"
    args = ["--root", str(root), "--name", "moon", "--output", str(out)]
    warning = (
        b"Using the best non-eos token instead, otherwise the transcript "
        b"would be empty (see issue #3919)\n"
    )

    class Native(Dummy):
        def decode_stream(self, flow):
            super().decode_stream(flow)
            if len(self.inputs) == fail_at:
                for part in (
                    b"fake-private-detail: Caught ex",
                    b"ception:\nGot invalid dimensions for input: "
                    b"in_n_layer_self_k_cache for the following indices\n",
                    b" index: 4 Got: 0 Expected: 128\n",
                    b" Please fix either the inputs/outputs or the model.\n",
                    b"Return an empty result. Number of input frames: 177.",
                ):
                    os.write(2, part)
            elif len(self.inputs) in (1, 10):
                os.write(2, warning)

    model = Native([""] * 10)
    monkeypatch.setattr(sm, "sys", SimpleNamespace(platform="linux", stderr=sys.stderr))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(sm, "lineage", lambda: {})
    monkeypatch.setattr(sm.build, "identify", lambda *_: {"fixture": True})
    monkeypatch.setattr(sm.exp, "outside", lambda path: path)
    monkeypatch.setattr(sm, "version", lambda _: "double")
    monkeypatch.setattr(m, "verify", lambda *_: ({}, {}))
    monkeypatch.setattr(m, "configure", lambda *_: model)
    monkeypatch.setitem(
        sys.modules,
        "sherpa_onnx",
        SimpleNamespace(__version__=m.VERSION, OfflineRecognizer=object),
    )
    monkeypatch.setitem(
        sys.modules,
        "sherpa_inputs",
        SimpleNamespace(GROUPS=sm.GROUPS, load=lambda *_: ({}, *items(1))),
    )
    monkeypatch.setitem(
        sys.modules, "sherpa_score", SimpleNamespace(summarize=lambda *_: {})
    )
    status = sm.main(args)
    captured = capfd.readouterr()
    assert len(model.inputs) == 10
    assert "fake-private-detail" not in captured.out
    for group in sm.GROUPS:
        row = json.loads((out / (group + ".jsonl")).read_bytes())
        assert row["reads"] == [{"text": ""}]
        assert (out / (group + "-repeat.json")).exists()
    report = out / "report.json"
    if fail_at is not None:
        assert not report.exists()
        assert status == 1 and captured.err == "sm1_backend_error\n"
    else:
        assert status == 0 and captured.err == ""
        assert json.loads(report.read_bytes())["native_diagnostics"] == {
            "errors": 0,
            "non_eos_fallbacks": 2,
        }


@pytest.mark.parametrize(
    "fault", ["abnormal", "partial", "stuck", "exception", "exit", "closed", "replaced"]
)
def test_monitor_or_backend_failure_blocks_publication(
    tmp_path, monkeypatch, capfd, fault
):
    root = tmp_path.resolve()
    args = ["--root", str(root), "--name", "moon", "--output", str(root)]
    if fault in ("abnormal", "partial", "stuck"):
        # Even an apparently valid packet cannot mask abnormal termination.
        packet = sm.diagnostics._scan([])
        program = {
            "abnormal": f"sys.stdout.buffer.write({packet!r})\nsys.exit(7)",
            "partial": f"sys.stdout.buffer.write({packet[:-1]!r})",
            "stuck": "time.sleep(60)",
        }[fault]
        reader = root / "reader.py"
        reader.write_text("import sys, time\nsys.stdin.buffer.read()\n" + program)
        monkeypatch.setattr(sm.diagnostics, "__file__", str(reader))
        monkeypatch.setattr(sm.diagnostics, "_EOF_SECONDS", 1)

    def finish(*_):
        os.write(2, b"fake-private-detail")
        if fault == "exception":
            raise ArithmeticError("fake-private-detail")
        if fault == "exit":
            raise SystemExit("fake-private-detail")
        if fault == "closed":
            os.close(2)
        if fault == "replaced":
            with open(os.devnull, "wb") as other:
                os.dup2(other.fileno(), 2)
        return {}

    monkeypatch.setattr(sm, "run", finish)
    assert sm.main(args) == 1
    assert capfd.readouterr() == ("", "sm1_run_failed\n")
    assert not (root / "report.json").exists()
