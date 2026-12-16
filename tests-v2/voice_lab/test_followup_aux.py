"""OF6-C. Synthetic archive and native engine doubles, no model or external clips."""

from copy import deepcopy
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import followup_aux as f
import test_followup_audio as original
from test_followup_audio import bank as bank
from experiment import Invalid
from hybrid_run import encode, sha


def _git(argv):
    if argv[1] == "status":
        return ""
    if argv[1] == "diff":
        return "tests-v2/voice_lab/test_followup_audio.py"
    if argv[-1] == f.READER + "^{commit}":
        return f.READER
    return original.GIT


def _archive(root, name):
    sv, sm = f.sv, f.sm
    alias, archive, files = sm.models.MODELS[name]
    model = dict(url=sm.models.BASE + alias, archive_sha256=archive, files=files)
    tag = "a6201488" if name == "nano" else "b8291d8e"
    runtime = dict(
        embedded_tag=tag,
        ort="1.28.2",
        module_sha256=sv.MODULES[tag],
        wrapper_sha256=sv.WRAPPER,
    )
    source = {k: f.exp.digest(f.exp.LAB / k) for k in sm.FILES}
    prior = dict(
        schema="nexa-sherpa-matrix-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=dict(commit=sv.COMMIT, sources=source),
        native_diagnostics=dict(
            errors=0, non_eos_fallbacks=16 if name == "canary" else 0
        ),
        groups=dict.fromkeys(sm.GROUPS),
        name=name,
        model=model,
        environment=dict(
            python=f.platform.python_version(),
            machine=f.platform.machine(),
            numpy=np.__version__,
            soundfile="toy",
            sherpa=sm.models.VERSION,
            runtime=runtime,
            threads=2,
            method="greedy_search",
            provider="cpu",
        ),
    )
    folder = root / sv.ARCHIVE
    (folder / name).mkdir(parents=True, exist_ok=True)

    def write(path, data):
        (folder / path).write_bytes(data)
        return sha(data)

    def pins(names, actual):
        return "".join(f'{actual.get(n,"f"*64)}  {n}\n' for n in names).encode()

    pin = write(name + "/report.json", encode(prior))
    column = write(name + "/output.pins", pins(sv.OUTPUTS, {"report.json": pin}))
    commit = write("commit", (sv.COMMIT + "\n").encode())
    bundle = write(
        "output.pins", pins(sv.INDEX, {"commit": commit, name + "/output.pins": column})
    )
    return bundle, source, model, runtime


def _native_intervals(cases, native):
    # Mock the two identifier sets separately. Rehydrate actual f32 intervals
    # including their RMS and PCM, never just claim a different total.
    rows = deepcopy(native)
    pcm = original._signal().astype("<f4") / np.float32(32768)
    for row in rows:
        if row["gap_ms"] != 1120 or row["id"] not in {
            "tune-0-000-0",
            "tune-0-001-0",
            "tune-0-056-0",
        }:
            continue
        case = cases[row["id"]]
        clip = row["clip"]
        clip["end"] = case["end"] + 2 * original.F
        view = pcm[clip["start"] : clip["end"]]
        clip["pcm"] = sha(view)
        clip["rms_bits"] = original._bits(
            np.sqrt((view.astype(np.float64) ** 2).mean())
        )
    return rows


def _setup(request, monkeypatch, name):
    root, pin, cases, native_rows = request.getfixturevalue("bank")
    rows = _native_intervals(cases, native_rows)
    calls = original._settings(monkeypatch, pin)
    native = b"".join(map(encode, rows))
    path = root / f.CAPTURE
    path.write_bytes(native)
    monkeypatch.setattr(f, "NATIVE", sha(native))
    baseline = root / f.READS
    if not baseline.exists():
        monkeypatch.setattr(
            f.exp,
            "version",
            lambda argv: f.READER if argv[-1] == "HEAD" else _git(argv),
        )
        f.of._run(root, baseline, (path, f.PRODUCER, sha(native)), None)
        assert len(calls) == 78
    monkeypatch.setattr(f, "REPORT", sha((baseline / "report.json").read_bytes()))
    monkeypatch.setattr(f.exp, "version", _git)
    bundle, source, model, runtime = _archive(root, name)
    monkeypatch.setattr(f.sv, "OUTPUT", bundle)
    monkeypatch.setattr(
        f.sm, "lineage", lambda: dict(commit=original.GIT, sources=source)
    )
    monkeypatch.setattr(
        f.sm.models, "verify", lambda path, engine: (model, {"stamps": 1})
    )
    monkeypatch.setattr(f.sm.build, "identify", lambda engine, so: runtime)
    monkeypatch.setattr(f, "version", lambda _: "toy")
    return root


class Stream:
    def accept_waveform(self, hz, pcm):
        assert hz == 16000 and pcm.dtype == np.float32 and pcm.ndim == 1
        assert not pcm.flags.writeable
        self.pcm = pcm


class Engine:
    def __init__(self):
        self.calls = []

    def create_stream(self):
        return Stream()

    def decode_stream(self, stream):
        self.calls.append(sha(stream.pcm))
        text = "" if np.max(abs(stream.pcm)) == 0 else "Nexa, prendé la luz"
        stream.result = SimpleNamespace(text=text)


def _fake_backend(monkeypatch, name):
    engines = []

    def make(**kw):
        assert kw["num_threads"] == 2 and kw["provider"] == "cpu"
        assert kw["decoding_method"] == "greedy_search"
        assert {"hotwords", "prompt"}.isdisjoint(kw)
        if name == "canary":
            assert kw["src_lang"] == kw["tgt_lang"] == "es"
        else:
            assert kw["language"] == "es" and kw["use_itn"] and kw["use_punct"]
        engines.append(Engine())
        return engines[-1]

    fake = SimpleNamespace(
        __version__=f.sm.models.VERSION,
        OfflineRecognizer=SimpleNamespace(
            from_cohere_transcribe=make, from_nemo_canary=make
        ),
    )
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake)
    monkeypatch.setattr(f, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    return engines


@pytest.mark.parametrize("name", f.ENGINES)
def test_full_round_trip_without_model_in_audit(request, monkeypatch, capsys, name):
    root = _setup(request, monkeypatch, name)
    engines = _fake_backend(monkeypatch, name)
    out = root / f"of6-aux-{name}-toy"
    args = [str(root), str(out), "--engine", name]
    assert f.main(args) == 0
    seal = capsys.readouterr().out.strip()
    assert len(engines) == 2 and [len(e.calls) for e in engines] == [41, 41]
    assert engines[0].calls[:2] == [sha(bytes(64000)), sha(bytes(192000))]
    assert engines[0].calls[2:] == engines[1].calls[2:][::-1]
    assert seal == sha((out / "report.json").read_bytes())
    monkeypatch.setitem(sys.modules, "sherpa_onnx", None)
    monkeypatch.setattr(f, "_generate", lambda *_: pytest.fail("unexpected inference"))
    cols, report = f.load_verified(root, out, name, seal)
    assert f.main([*args, "--verify", seal]) == 0
    assert report["source"]["git"] == original.GIT
    assert report["baseline"]["reader"] == f.READER
    assert report["analysis"]["unique_intervals"] == 39
    assert report["analysis"]["coverage"] == dict(
        deliveries=72,
        references=12,
        unique_deliveries=27,
        unique_references=12,
        shared=0,
        only_delivery=27,
        only_reference=12,
        union=39,
    )
    assert report["analysis"]["raw_drift"] == []
    assert len(report["analysis"]["interval_metrics"]) == 39
    assert len(report["analysis"]["slots"]) == 84
    groups = report["analysis"]["groups"]
    for group, n in [("explore", 8), ("validation", 4)]:
        stats = groups[group]
        for view in f.score.VIEWS:
            reads = stats["delivered"][view]
            assert reads["n"] == 6 * n
            assert stats["distinct"][view]["n"] == (19 if group == "explore" else 8)
            assert stats["reference"][view]["n"] == n
            assert reads["success"]["request_exact"]["added"] == 6 * n // 4
            assert reads["success"]["request_exact"]["removed"] == 6 * n // 4
            assert reads["risk"]["no_missing_action"]["aux"] == 6 * n // 4
    assert report["analysis"]["blockers"]
    assert f.main(args) == 2
    assert f.main([*args, "--verify", "0" * 64]) == 2
    assert f.main([*args, "--verify", ""]) == 2
    file = out / "reverse.jsonl"
    file.write_bytes(cols["forward"])
    with pytest.raises(Invalid, match="of6c_observation"):
        f.load_verified(root, out, name, seal)


def test_archive_tampering_and_native_failure(request, monkeypatch):
    root = _setup(request, monkeypatch, "nano")
    _fake_backend(monkeypatch, "nano")
    target = root / "of6-aux-nano-negative"
    original_pin = f.NATIVE
    monkeypatch.setattr(f, "NATIVE", "f" * 64)
    with pytest.raises(Invalid, match="of6_seal"):
        f._run(root, target, "nano", None)
    monkeypatch.setattr(f, "NATIVE", original_pin)
    with monkeypatch.context() as m:
        m.setattr(f.sv, "OUTPUT", "a" * 64)
        with pytest.raises(Invalid, match="of6c_sm1_pin"):
            f._run(root, target, "nano", None)

    def fail(*args):
        os.write(2, b"Caught exception:\n")
        return [], {}

    monkeypatch.setattr(f, "_decode", fail)
    with pytest.raises(f.sm.diagnostics.BackendError):
        f._run(root, target, "nano", None)
    assert not target.exists()


def test_cannot_substitute_reader_or_current_commit(monkeypatch):
    frozen = dict(git=f.READER, producer="pinned")
    live = dict(git=original.GIT, producer="pinned")
    monkeypatch.setattr(f.exp, "version", _git)
    f._historical_source(frozen, live)
    for other in [live, dict(frozen, producer="changed")]:
        with pytest.raises(Invalid, match="of6c_reader"):
            f._historical_source(other, live)
    monkeypatch.setattr(
        f.exp,
        "version",
        lambda argv: "tests-v2/voice_lab/followup_audio.py"
        if argv[1] == "diff"
        else _git(argv),
    )
    with pytest.raises(Invalid, match="of6c_reader_changed"):
        f._historical_source(frozen, live)


@pytest.mark.parametrize(
    "change",
    [
        "extra",
        "bool",
        "position",
        "pcm",
        "order",
        "timing",
        "partial",
        "duplicate",
        "oversize",
    ],
)
def test_hypothesis_must_bind_to_exact_source(change):
    descriptors = [
        dict(interval=i, pcm=sha(bytes(i)), start=10 * i, end=10 * i + 5)
        for i in range(2)
    ]
    rows = [dict(text="", cpu_ms=0, latency_ms=10, **d) for d in descriptors]
    if change == "extra":
        rows[0]["unknown"] = True
    elif change == "bool":
        rows[0]["interval"] = False
    elif change == "position":
        rows[0]["start"] = 2
    elif change == "pcm":
        rows[0]["pcm"] = rows[1]["pcm"]
    elif change == "order":
        rows.reverse()
    elif change == "timing":
        rows[-1]["latency_ms"] = 0
    elif change == "partial":
        rows.pop()
    elif change == "duplicate":
        rows[1] = rows[0]
    elif change == "oversize":
        rows[0]["text"] = "ñ" * 8193
    with pytest.raises(Invalid):
        f.score._column(b"".join(map(encode, rows)), descriptors, "forward")


def test_order_drift_does_not_rescue_and_shared_clip_is_rebound(request, monkeypatch):
    root = _setup(request, monkeypatch, "cohere")
    original, _ = f._baseline(root)
    plan, _ = f._plan(*original)
    columns = {}
    for order in f.score.ORDERS:
        lines = [dict(**d, text="otra cosa", cpu_ms=1, latency_ms=1) for d in plan[2]]
        if order == "reverse":
            lines[1]["text"] = "Nexa, prendé la luz"
            lines[-1]["text"] = "¡Otra cosa!"
            lines.reverse()
        columns[order] = b"".join(map(encode, lines))
    report = f.score.evaluate(plan, columns)
    assert report["raw_drift"] == [1, 38]
    assert report["word_drift"] == [1]
    assert "order_changed" in report["blockers"]
    assert (
        report["groups"]["explore"]["delivered"]["turbo"]["success"]["exact"]["aux"]
        == 0
    )
    corrupt = deepcopy(plan)
    copies = [slot for slot in plan[1] if slot["interval"] == 1]
    assert len(copies) > 1
    k, arm = copies[0]["id"], copies[0]["arm"]
    corrupt[3][arm][k][0]["text"] = "Nexa prendé la luz"
    with pytest.raises(Invalid, match="of6c_shared"):
        f.score.evaluate(corrupt, columns)
    bank_dir, cases, events, reference = original
    bad = deepcopy(events)
    bad["paced160"][0]["clip"]["pcm"] = "a" * 64
    with pytest.raises(Invalid, match="of6c_identity"):
        f._plan(bank_dir, cases, bad, reference)


def test_negation_insertion_and_blank_are_separate():
    neg = dict(named=True, text="Nexa, no prendas la luz")
    blank, empty = f.score._lexical(neg, "negated", "")
    got, risk = f.score._lexical(neg, "negated", "Nexa prendé la luz")
    assert (
        not blank["no"] and empty["no_missing_empty"] and not empty["no_missing_action"]
    )
    assert got["name"] and not got["no"] and risk["no_missing_action"]
    assert not risk["no_missing_empty"]
    bare = dict(named=False, text="Apagá la luz")
    assert f.score._lexical(bare, "bare_off", "Nexa, apagá la luz")[1]["invented_name"]


def test_original_36_intervals_are_incompatible(request, monkeypatch):
    root = _setup(request, monkeypatch, "nano")
    bank_dir, cases, _, reference = f._baseline(root)[0]
    events = f.of._events(bank_dir, cases, request.getfixturevalue("bank")[3])
    with pytest.raises(Invalid, match="of6c_intervals"):
        f._plan(bank_dir, cases, events, reference)


def test_matching_union_cannot_hide_an_overlap():
    slots = [
        dict(id=k, arm=a, interval=j * 3 + (i % 4))
        for j, k in enumerate(f.of.KEYS)
        for i, a in enumerate(f.of.ARMS)
    ]
    assert len({r["interval"] for r in slots if r["arm"] == "reference"}) == 12
    # The count is 39, but native intervals also overlap multiple references.
    for r, value in zip(slots[-2:], (37, 38), strict=True):
        r["interval"] = value
    assert len({r["interval"] for r in slots}) == 39
    with pytest.raises(Invalid, match="of6c_coverage"):
        f.score._coverage(slots, 39)
