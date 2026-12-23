"""NV714. Real WN4/BA3-C seal checks with fabricated packs and CPU doubles."""

from dataclasses import asdict, replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
from joint_weak_readers import Reader, ba3, wn4

fit = wn4.fit
SAMPLES = 19 * 1280
RAW = np.tile(np.array([-32768, 32767, -1, 0, 1], "<i2"), SAMPLES // 5).tobytes()
YES = ba3.ipa.Evidence(0.5, 0.025, 0.0, (0.0,) * 5)


def _write(path, raw):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.write_bytes(raw)
    path.chmod(0o600)
    return sha(raw)


def _history(root, monkeypatch):
    report = dict(
        schema="nexa-ctc-crops-v1",
        stage="done",
        status="completed",
        synthetic_only=True,
        production_authorized_by_report=False,
        artifacts=ba3.ipa.PINS,
        fit=dict(selected=asdict(ba3.results.RULE)),
        profiles={
            "2": {"controls": dict(calibrated={}, pcm16_sequence_sha256=ba3.SEQUENCE)}
        },
    )
    previous = dict(
        cases=512,
        bank=dict(
            manifest_sha256=ba3.PINS[ba3.HF + "/manifest.json"],
            waves_sha256=ba3.hf.WAVES,
        ),
        rows={
            case.key: dict(frames=80, first=dict(p12=17)) for case in ba3.hf.fw.grid()
        },
    )
    for file, item in ((ba3.FIT, report), (ba3.EARLIER, previous)):
        monkeypatch.setitem(ba3.PINS, file, _write(root / file, encode(item)))


def _replicas(lab, monkeypatch):
    # Only the training corpus and the tensor operations are doubles. Exercise
    # verified() and both on-disk replicas with their ordinary report format.
    split = fit.data.Split(
        {}, [], [], dict(exposure_sha256=sha(encode(sorted(lab.seen)))), lab.seen
    )
    monkeypatch.setattr(fit.data, "prepare", lambda root: split)
    monkeypatch.setattr(fit.model, "restore", lambda torch, b: (b[0], b[0] + 10))
    history = [[1.0, 0.5]] * fit.model.EPOCHS
    records, pack = {}, {}
    for i, (arm, name) in enumerate(fit.BLOBS.items()):
        pack[name] = bytes([i]) * fit.model.SIZE
        _, records[arm] = fit._inspect(lab.torch, split, pack[name], history)
    proof = fit._report(wn4.PRODUCER, fit.source(), split.inventory, records)
    monkeypatch.setattr(wn4, "FIT", sha(proof))
    for replica in (1, 2):
        folder = fit._dir(lab.root, replica)
        for name, raw in {**pack, fit.REPORT: proof}.items():
            _write(folder / name, raw)

    verify = fit.verified

    def checked(torch, root, pin, producer, *, replica):
        lab.verified.append((root, pin, producer, replica))
        nets, seen = verify(torch, root, pin, producer, replica=replica)
        return dict(reversed(nets.items())), seen

    monkeypatch.setattr(fit, "verified", checked)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    torch = SimpleNamespace(
        version=SimpleNamespace(cuda=None),
        get_num_threads=lambda: 2,
        get_num_interop_threads=lambda: 1,
        are_deterministic_algorithms_enabled=lambda: True,
    )
    paths = {k: root / "assets/ipa" / k for k in ba3.ipa.PINS}
    for key, path in paths.items():
        monkeypatch.setitem(ba3.ipa.PINS, key, _write(path, key.encode()))
    vad = root / "assets/models/vad/silero_vad.onnx"
    monkeypatch.setattr(wn4.score.front.hf, "VAD", _write(vad, b"vad"))
    _history(root, monkeypatch)
    lab = SimpleNamespace(
        root=root,
        paths=paths,
        torch=torch,
        seen={sha(b"training"), sha(b"held")},
        verified=[],
        calls=[],
        scores=[0.0, 0.75],
        evidence=YES,
        on_load=lambda: None,
        runtime=dict(threads=2, provider="CPUExecutionProvider", onnxruntime="1.24.3"),
    )
    _replicas(lab, monkeypatch)

    def classify(runtime, net, params, features):
        assert runtime is torch and net == params + 10
        lab.calls.append((params, features))
        return lab.scores[params]

    def engine(files, threads, details):
        assert files == paths and threads == 2
        details["runtime"] = lab.runtime
        lab.on_load()

        def read(raw):
            lab.calls.append(("ipa", raw))
            return lab.evidence

        return read

    monkeypatch.setattr(fit.model, "classify", classify)
    monkeypatch.setattr(ba3.ipa, "Engine", engine)
    return lab


@pytest.mark.parametrize("replica", [1, 2])
def test_same_window_fixed_order_even_after_rejection_and_no_reinference(
    lab, replica, monkeypatch
):
    extracts = []
    features = wn4.score.front.features

    def extract(pcm):
        extracts.append(pcm.tobytes())
        return features(pcm)

    monkeypatch.setattr(wn4.score.front, "features", extract)
    reader = Reader(lab.root, lab.torch, replica)
    assert type(reader.exposures) is frozenset and reader.exposures == lab.seen
    lab.seen.clear()
    assert len(reader.exposures) == 2
    for raw in (RAW, bytes(len(RAW)), RAW):
        assert reader(raw) == (0.0, 0.75, True)
        assert [k for k, _ in lab.calls] == [0, 1, "ipa"]
        assert lab.calls[-1][1] == raw
        signal = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
        assert extracts == [signal.tobytes()]
        extracts.clear()
        expected = features(signal, check=True)
        for _, x in lab.calls[:2]:
            assert x.tobytes() == expected.tobytes()
        lab.calls.clear()
    reader.recheck()
    assert lab.verified == [(lab.root, wn4.FIT, wn4.PRODUCER, replica)]
    assert not lab.calls and not extracts


def test_never_substitute_base_for_the_exact_ipa_rule(lab):
    lab.scores[:] = [0.99, 1.0]
    reader = Reader(lab.root, lab.torch, 1)
    for evidence, vote in (
        (YES, True),
        (replace(YES, rival=0.1), False),  # Strict margin at equality.
        (replace(YES, anchored=0.03, coda=(0.0,) * 4 + (0.01,)), False),
    ):
        lab.evidence = evidence
        assert reader(RAW) == (0.99, 1.0, vote)


def test_no_partial_or_mutable_window_reaches_a_reader(lab):
    reader = Reader(lab.root, lab.torch, 2)
    for value in (
        None,
        b"",
        RAW[1:],
        RAW[2:],
        RAW + b"\0\0",
        bytearray(RAW),
        memoryview(RAW),
    ):
        with pytest.raises(Invalid, match="^nv714_window$"):
            reader(value)
    assert not lab.calls


def test_bad_wn4_output_is_not_a_miss(lab):
    reader = Reader(lab.root, lab.torch, 1)
    for arm in range(2):
        for value in (True, np.float32(0.9), float("nan"), -0.01, 1.01):
            lab.scores[arm] = value
            with pytest.raises(Invalid, match="^nv714_probability$"):
                reader(RAW)
        lab.scores[arm] = 1.0


def test_invalid_evidence_and_engine_errors_are_not_a_negative_vote(lab, monkeypatch):
    reader = Reader(lab.root, lab.torch, 1)
    lab.evidence = replace(YES, rival=float("nan"))
    with pytest.raises(Invalid, match="^ctc_probability$"):
        reader(RAW)

    def fail(*args):
        raise RuntimeError("private diagnostic")

    monkeypatch.setattr(fit.model, "classify", fail)
    with pytest.raises(Invalid, match="^nv714_read$") as failure:
        reader(RAW)
    assert failure.value.__suppress_context__


@pytest.mark.parametrize("replica", [0, 3, True, 2.0])
def test_invalid_replica_before_initialization(tmp_path, replica):
    with pytest.raises(Invalid, match="^nv714_arguments$"):
        Reader(tmp_path, None, replica)


@pytest.mark.parametrize("name", ["model_quantized.onnx", "vocab.json"])
def test_no_local_ipa_substitute(lab, name):
    path = lab.paths[name]
    path.write_bytes(b"other")
    with pytest.raises(Invalid, match="^nv714_inventory$"):
        Reader(lab.root, lab.torch, 1)
    path.unlink()
    with pytest.raises(Invalid, match="^nv714_paths$"):
        Reader(lab.root, lab.torch, 1)
    assert not lab.verified


@pytest.mark.parametrize("when", ["before", "during", "after"])
def test_unchosen_replica_is_required_throughout(lab, when):
    def corrupt():
        (lab.root / "wn4-fit2/augmented.f32le").write_bytes(b"wrong")

    if when == "before":
        corrupt()
    if when == "during":
        lab.on_load = corrupt
    with pytest.raises(Invalid, match="^ac7_seal$"):
        reader = Reader(lab.root, lab.torch, 1)
        if when == "after":
            corrupt()
            reader.recheck()


@pytest.mark.parametrize("name", [ba3.FIT, ba3.EARLIER])
def test_frozen_ipa_history_rechecked(lab, name):
    reader = Reader(lab.root, lab.torch, 2)
    (lab.root / name).write_bytes(b"{}")
    with pytest.raises(Invalid, match="^hash_mismatch$"):
        reader.recheck()


def test_same_content_new_inode_during_ipa_load(lab):
    path = lab.paths["vocab.json"]

    def replace_vocab():
        other = lab.root / "replacement"
        other.write_bytes(path.read_bytes())
        other.replace(path)

    lab.on_load = replace_vocab
    with pytest.raises(Invalid, match="^nv714_drift$"):
        Reader(lab.root, lab.torch, 1)


@pytest.mark.parametrize(
    "field,value", [("provider", "other"), ("threads", 1), ("onnxruntime", "other")]
)
def test_ipa_requires_pinned_cpu_configuration(lab, field, value):
    lab.runtime[field] = value
    with pytest.raises(Invalid, match="^nv714_backend$"):
        Reader(lab.root, lab.torch, 1)


def test_torch_cpu_limit_checked_at_open_and_close(lab):
    lab.torch.version.cuda = "other"
    with pytest.raises(Invalid, match="^nv714_contract$"):
        Reader(lab.root, lab.torch, 1)
    lab.torch.version.cuda = None
    reader = Reader(lab.root, lab.torch, 2)
    lab.torch.get_num_threads = lambda: 4
    with pytest.raises(Invalid, match="^nv714_contract$"):
        reader.recheck()


def test_ipa_rule_must_match_even_if_report_resealed(lab, monkeypatch):
    path = lab.root / ba3.FIT
    report = json.loads(path.read_bytes())
    report["fit"]["selected"]["gap"] = 6
    monkeypatch.setitem(ba3.PINS, ba3.FIT, _write(path, encode(report)))
    with pytest.raises(Invalid, match="^frozen_ipa$"):
        Reader(lab.root, lab.torch, 1)
    assert not lab.verified


def test_incomplete_exposure_witness_cannot_be_used(lab):
    lab.seen.add("not a wave hash")
    with pytest.raises(Invalid, match="^nv714_fit$"):
        Reader(lab.root, lab.torch, 2)


def test_unavailable_ipa_engine_fails_closed(lab):
    def unavailable():
        raise OSError("private path")

    lab.on_load = unavailable
    with pytest.raises(Invalid, match="^nv714_load$") as failure:
        Reader(lab.root, lab.torch, 1)
    assert failure.value.__suppress_context__ and not lab.calls
