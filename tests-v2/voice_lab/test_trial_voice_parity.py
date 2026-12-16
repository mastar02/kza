"""Synthetic QD7 fixtures and an independent integer VAD double. No ONNX."""

from __future__ import annotations

import itertools
from pathlib import Path
from types import SimpleNamespace as Obj

import numpy as np
import pytest

import trial_voice_parity as bench
import trial_voice_parity_inputs as inputs
import trial_voice_parity_score as score
from corpus import FRAME
from experiment import Invalid
from hybrid_run import encode, sha
from phase_repeat_inputs import parse

CANARY = "sentinel AC4-S"


class Session:
    providers = ("CPUExecutionProvider",)
    intra, inter = 1, 1

    def get_providers(self):
        return list(self.providers)

    def get_session_options(self):
        return Obj(intra_op_num_threads=self.intra, inter_op_num_threads=self.inter)


def clocks(ns):
    return dict(wall_ns=ns, cpu_ns=ns // 2)


def activity(pcm):
    # The fixture is constant per frame. Positive S16 means voiced and
    # +197 is the first value strictly above 0.006 * 32768.
    levels = pcm[::FRAME] * np.float32(32768)
    hits = levels >= 197
    runs = [sum(group) for bit, group in itertools.groupby(hits.tolist()) if bit]
    return Obj(
        frames=len(levels),
        voiced=int((levels > 0).sum()),
        strong=int(hits.sum()),
        longest=max(runs, default=0),
    )


def reseal(d, monkeypatch):
    q = inputs.qr
    files = {name: sha((d.source / name).read_bytes()) for name in q.FILES}
    raw = "".join(f"{v}  {k}\n" for k, v in files.items()).encode()
    (d.source / "output.pins").write_bytes(raw)
    monkeypatch.setattr(inputs, "SEAL", sha(raw))
    monkeypatch.setattr(q, "MANIFEST", files["waves/manifest.jsonl"])
    monkeypatch.setattr(q, "ACTIVITY", files["activity.jsonl"])


def lines(rows):
    return b"".join(map(encode, rows))


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    folder = root / inputs.ORIGIN
    waves = folder / "waves"
    waves.mkdir(parents=True)
    model = root / "assets/models" / inputs.MODEL
    model.parent.mkdir(parents=True)
    model.write_bytes(b"silero test fixture")
    monkeypatch.setattr(inputs.vad, "MODEL", sha(model.read_bytes()))
    d = Obj(
        root=root,
        source=folder,
        waves=waves,
        output=root / "summary.json",
        model=model,
        calls=[],
        adjust=None,
        ns=2_000_000,
        env="cpu",
        label=[],
        rows=[],
    )
    for n, key in enumerate(("guard-70-000-0", "tune-70-001-93")):
        levels = [0, 196, 197, 197, -999, 197, 196, 197, 197, 197] * 9 + [n * 1024]
        pcm = np.repeat(np.array(levels, dtype="<f4") / 32768, FRAME)
        blob, levels_rms = inputs.q3.wave_bytes(pcm)
        (waves / (key + ".wav")).write_bytes(blob)
        d.rows.append(
            dict(
                schema="nexa-synthetic-v1",
                id=key,
                sha256=sha(blob),
                samples=len(pcm),
                pcm_f32le_sha256=sha(pcm.tobytes()),
                metadata=CANARY,
            )
        )
        d.label.append(
            dict(
                id=key,
                sha256=sha(blob),
                activity=[
                    [0.5 if v > 0 else 0.0, rms]
                    for v, rms in zip(levels, levels_rms, strict=True)
                ],
            )
        )
    (waves / "manifest.jsonl").write_bytes(lines(d.rows))
    (folder / "commit").write_text(inputs.PRODUCER + "\n")
    (folder / "activity.jsonl").write_bytes(lines(d.label))
    (folder / "capture.jsonl").write_bytes(encode(dict(shadow=CANARY)))
    monkeypatch.setattr(inputs, "ROWS", len(d.rows))
    reseal(d, monkeypatch)

    class Trial:
        def __init__(self, models):
            assert models == root / "assets/models"
            self._session = Session()

        def evaluate(self, pcm, *, stop):
            assert not stop() and pcm.dtype == np.float32 and pcm.ndim == 1
            assert pcm.flags.owndata and pcm.flags.c_contiguous
            d.calls.append((len(pcm) // FRAME, sha(pcm.tobytes())))
            obj = activity(pcm)
            if d.adjust:
                return d.adjust(self, pcm, obj)
            return obj

    monkeypatch.setattr(
        inputs, "runtime", lambda: (Trial, Obj(InferenceSession=Session))
    )
    monkeypatch.setattr(inputs, "provenance", lambda ort: dict(machine=d.env))
    monkeypatch.setattr(score, "memory", lambda: dict(rss_bytes=100, peak_bytes=200))
    monkeypatch.setattr(score, "timed", lambda fn: (fn(), clocks(d.ns)))
    return d


def launch(d):
    digest = bench.run(d.root, d.output)
    raw = d.output.read_bytes()
    assert sha(raw) == digest
    return digest, parse(raw)


def test_protocol_contract_and_threshold_ties():
    assert (
        inputs.exp.digest(Path(__file__).with_name("TRIAL_VOICE.md")) == inputs.PROTOCOL
    )
    assert inputs.ROWS == 612 and score.LENGTHS == (1, 13, 26, 50, 87)
    assert list(score.WINDOWS.values()) == [1, 13, 26, 50, 87, 87]
    high = inputs.q3.F32(0.006)
    low = float(np.nextafter(np.float32(high), np.float32(0.0)))
    labels = [
        (0.5, high),
        (0.5, low),
        (0.5, high),
        (0.9, high),
        (0.95, high),
        (0.49999, 0.9),
    ]
    assert inputs.references(labels, 6) == (6, 5, 4, 3)
    assert inputs.references(labels, 1) == (1, 1, 1, 1)
    assert inputs.references(labels, 2) == (2, 2, 1, 1)


def test_cli_complete_forward_reverse_and_verification_without_reusing_times(
    lab, capsys
):
    d = lab
    args = [str(d.root), str(d.output)]
    assert bench.main(args) == 0
    digest = capsys.readouterr().out.strip()
    raw = d.output.read_bytes()
    result = parse(raw)
    assert digest == sha(raw) and CANARY.encode() not in raw
    assert all(row["id"].encode() not in raw for row in d.rows)
    assert result["decision"] == {"passed": True, "vetoes": []}
    p = result["parity"]
    assert (p["calls"], p["rust_checks"], p["reverse_checks"]) == (24, 20, 12)
    assert "tail_87" not in p["vs_rust"] and "tail_87" in p["vs_reverse"]
    assert p["vs_rust"]["prefix_13"]["fields"]["voiced"]["expected"] > 0
    assert d.calls[:12] == list(reversed(d.calls[12:]))
    assert [x[0] for x in d.calls[:6]] == [1, 13, 26, 50, 87, 87]
    assert d.calls[4][1] != d.calls[5][1]
    assert d.output.stat().st_mode & 0o777 == 0o600
    assert all(w["hot_count"] == 3 for w in result["cost"]["windows"].values())
    d.ns = score.LIMIT_NS + 1
    assert bench.main([*args, "--verify", digest]) == 0
    assert capsys.readouterr().out.strip() == digest
    assert d.output.read_bytes() == raw and len(d.calls) == 48
    with pytest.raises(Invalid):
        bench.run(d.root, d.output)


def test_reverse_tail_comparison_independent_of_the_rust_stream(lab):
    d = lab

    def alternate(_engine, _pcm, record):
        if len(d.calls) == 13:
            return Obj(frames=87, voiced=0, strong=0, longest=0)
        return record

    d.adjust = alternate
    _, result = launch(d)
    assert result["decision"]["vetoes"] == ["vs_reverse"]
    tail = result["parity"]["vs_reverse"]["tail_87"]
    assert tail["mismatches"] == 1 and tail["fields"]["strong"]["differences"] == 1


def test_repeatable_but_wrong_rust_results_are_vetoed(lab):
    d = lab

    def wrong(_engine, _pcm, record):
        if record.frames == 13:
            record.voiced += 1
        return record

    d.adjust = wrong
    d.ns = score.LIMIT_NS
    _, result = launch(d)
    assert result["decision"]["vetoes"] == ["vs_rust"]
    assert result["parity"]["vs_rust"]["prefix_13"]["mismatches"] == 4


def test_first_call_and_hot_p99_are_not_interchangeable(lab, monkeypatch):
    d = lab
    first = score.LIMIT_NS + 100

    def timed(fn):
        result = fn()
        slow = len(d.calls) <= 6 or len(d.calls) == 24
        return result, clocks(first if slow else 3)

    monkeypatch.setattr(score, "timed", timed)
    _, result = launch(d)
    assert result["decision"] == {"passed": False, "vetoes": ["p99_prefix_1"]}
    assert result["cost"]["windows"]["tail_87"]["first"]["wall_ns"] == first
    assert score.distribution(range(1, 101)) == {
        "p50": 50,
        "p95": 95,
        "p99": 99,
        "max": 100,
    }
    assert score.distribution(range(1, 1224))["p99"] == 1211


@pytest.mark.parametrize(
    "part", ["output.pins", *inputs.qr.FILES, "model", "wave", "extra", "alias"]
)
def test_changed_inventory_is_not_usable(lab, part):
    d = lab
    one = d.waves / (d.rows[0]["id"] + ".wav")
    if part == "alias":
        backup = d.root / "aux.wav"
        one.rename(backup)
        one.symlink_to(backup)
    elif part == "extra":
        (d.waves / "extra.wav").write_bytes(b"")
    else:
        target = {"model": d.model, "wave": one}.get(part, d.source / part)
        target.write_bytes(target.read_bytes() + b"!")
    with pytest.raises(Invalid):
        bench.run(d.root, d.output)
    assert not d.output.exists()


@pytest.mark.parametrize(
    "part",
    [
        "order",
        "id",
        "duplicate",
        "checksum",
        "samples",
        "rms",
        "vad",
        "count",
        "manifest",
        "keys",
        "pcm",
    ],
)
def test_even_resealed_structural_errors_are_rejected(lab, monkeypatch, part):
    d = lab
    row = d.rows[0]
    activity = d.label[0]["activity"]
    if part == "order":
        d.label.reverse()
    elif part == "id":
        d.label[0]["id"] = "other"
    elif part == "duplicate":
        d.rows[1]["id"] = row["id"]
    elif part == "checksum":
        d.label[0]["sha256"] = "0" * 64
    elif part == "samples":
        row["samples"] += 1
    elif part == "rms":
        activity[2][1] = 0.0
    elif part == "vad":
        activity[1][0] = True
    elif part == "count":
        activity.pop()
    elif part == "manifest":
        d.rows.pop()
    elif part == "keys":
        d.label[0]["sentinel"] = CANARY
    elif part == "pcm":
        row["pcm_f32le_sha256"] = "0" * 64
    (d.waves / "manifest.jsonl").write_bytes(lines(d.rows))
    (d.source / "activity.jsonl").write_bytes(lines(d.label))
    reseal(d, monkeypatch)
    with pytest.raises(Invalid):
        bench.run(d.root, d.output)
    assert not d.output.exists()


@pytest.mark.parametrize(
    "failure",
    [
        "absent",
        "bool",
        "range",
        "longest",
        "mutation",
        "swap",
        "provider",
        "intra",
        "inter",
        "changed",
    ],
)
def test_invalid_worker_never_publishes(lab, failure):
    d = lab

    def bad(worker, pcm, result):
        if failure == "absent":
            return None
        if failure == "bool":
            result.voiced = True
        if failure == "range":
            result.strong = result.voiced + 1
        if failure == "longest":
            result.voiced = result.strong = 1
            result.longest = 0
        if failure == "mutation":
            pcm.fill(-1)
        if failure == "swap":
            worker._session = Session()
        if failure == "provider":
            worker._session.providers = (
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            )
        if failure == "intra":
            worker._session.intra = 2
        if failure == "inter":
            worker._session.inter = 0
        if failure == "changed" and len(d.calls) == 24:
            path = d.waves / (d.rows[0]["id"] + ".wav")
            path.write_bytes(path.read_bytes() + b"!")
        return result

    d.adjust = bad
    with pytest.raises(Invalid):
        bench.run(d.root, d.output)
    assert not d.output.exists()


@pytest.mark.parametrize(
    "change",
    [
        "seal",
        "bytes",
        "mode",
        "summary",
        "source",
        "worker",
        "cost",
        "hot_count",
        "order",
        "negative",
        "extra",
    ],
)
def test_verification_rebuilds_results_and_checks_identity_and_cost(lab, change):
    d = lab
    pin, old = launch(d)
    action = old["cost"]["windows"]["prefix_1"]
    if change == "seal":
        pin = "0" * 64
    elif change == "bytes":
        d.output.write_bytes(d.output.read_bytes() + b" ")
    elif change == "mode":
        d.output.chmod(0o644)
    elif change == "source":
        d.env = "changed"
    elif change == "worker":

        def changed(_worker, _pcm, result):
            if result.frames == 26:
                result.voiced += 1
            return result

        d.adjust = changed
    else:
        if change == "summary":
            old["decision"]["passed"] = False
        if change == "cost":
            action["hot"]["wall_ns"].update(
                p99=score.LIMIT_NS + 1, max=score.LIMIT_NS + 1
            )
        if change == "hot_count":
            action["hot_count"] = 2
        if change == "order":
            old["parity"]["pass_sha256"].reverse()
        if change == "negative":
            action["first"]["cpu_ns"] = -1
        if change == "extra":
            action["extra"] = CANARY
        raw = encode(old)
        d.output.write_bytes(raw)
        pin = sha(raw)
    with pytest.raises(Invalid):
        bench.run(d.root, d.output, pin)


def test_full_scheduled_grid_and_orders_with_constant_windows(lab, monkeypatch):
    # Keep the full programmed denominator, without 612 copies of a fixture.
    d = lab
    bank = inputs.load(d.root)
    entries = (bank.entries[0],) * 612
    zero = np.zeros(87 * FRAME, dtype=np.float32)
    monkeypatch.setattr(
        inputs, "signal", lambda _bank, _entry: (zero, [(0.0, 0.0)] * 87)
    )
    factory, ort = inputs.runtime()
    parity, cost = bench.measure(Obj(entries=entries, models=bank.models), factory, ort)
    assert (parity["calls"], parity["rust_checks"], parity["reverse_checks"]) == (
        7344,
        6120,
        3672,
    )
    assert all(v["hot_count"] == 1223 for v in cost["windows"].values())
    assert score.decision(parity, cost, 612) == dict(passed=True, vetoes=[])


def test_same_order_is_invalid_even_if_every_count_matches():
    table = {(0, k): (n, 0, 0, 0) for k, n in score.WINDOWS.items()}
    native = {k: v for k, v in table.items() if k[1] != "tail_87"}
    with pytest.raises(Invalid, match="ac4_order"):
        score.parity(1, native, [table, table])


def test_invalid_cli_has_no_output_or_raw_messages(lab, capsys):
    d = lab
    (d.source / "capture.jsonl").write_text(CANARY)
    assert bench.main([str(d.root), str(d.output)]) == 2
    out = capsys.readouterr()
    assert not out.out and CANARY not in out.err and not d.output.exists()


@pytest.mark.parametrize("variable", ["CUDA_VISIBLE_DEVICES", *inputs.THREADS])
def test_cpu_only_even_before_worker_import(monkeypatch, variable):
    monkeypatch.setattr(inputs.sys, "platform", "linux")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for name in inputs.THREADS:
        monkeypatch.setenv(name, "1")
    monkeypatch.setenv(variable, "2")
    with pytest.raises(Invalid, match="ac4_cpu_environment"):
        inputs.runtime()


def test_local_worker_session_and_binary_evidence(monkeypatch, tmp_path):
    monkeypatch.setattr(inputs.sys, "platform", "linux")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for name in inputs.THREADS:
        monkeypatch.setenv(name, "1")
    binding = tmp_path / "runtime.so"
    binding.write_bytes(b"binding")
    lib = tmp_path / "libonnxruntime.so.1"
    lib.write_bytes(b"library")
    runtime = Obj(__version__="1.0.1", disable_telemetry_events=lambda: None)
    monkeypatch.setitem(inputs.sys.modules, "onnxruntime", runtime)
    monkeypatch.setitem(
        inputs.sys.modules,
        "onnxruntime.capi",
        Obj(onnxruntime_pybind11_state=Obj(__file__=str(binding))),
    )
    package = inputs.WORKER / "nexa_ml"
    worker = Obj(__file__=str(package / "trial_voice.py"), TrialVoice=object)
    monkeypatch.setitem(
        inputs.sys.modules, "nexa_ml", Obj(__file__=str(package / "__init__.py"))
    )
    monkeypatch.setitem(inputs.sys.modules, "nexa_ml.trial_voice", worker)
    saved_path = inputs.sys.path.copy()
    assert inputs.runtime() == (object, runtime)
    assert inputs.sys.path == saved_path
    monkeypatch.setattr(inputs.os, "sched_getaffinity", lambda _: {0}, raising=False)
    monkeypatch.setattr(inputs.os, "nice", lambda _: 0, raising=False)
    monkeypatch.setattr(inputs.exp, "source", lambda: dict(git="0" * 40, runners={}))
    original = inputs.exp.digest
    monkeypatch.setattr(
        inputs.exp,
        "digest",
        lambda p: "1" * 64 if p.name == "trial_voice.py" else original(p),
    )
    proof = inputs.provenance(runtime)
    assert proof["binaries"]["ort"] == sha(binding.read_bytes())
    assert proof["binaries"]["ort_libraries"] == {lib.name: sha(lib.read_bytes())}
    assert (
        proof["source"]["runners"]["workers/nexa-ml/src/nexa_ml/trial_voice.py"]
        == "1" * 64
    )
    runtime.__version__ = "2.0.1"
    assert inputs.provenance(runtime)["onnxruntime"] == "2.0.1"
    worker.__file__ = str(tmp_path / "different.py")
    with pytest.raises(Invalid, match="ac4_worker"):
        inputs.runtime()
    assert inputs.sys.path == saved_path


def test_wrong_length_on_tail_is_vetoed_without_a_rust_tail_label(lab):
    d = lab

    def shorter(_engine, _pcm, result):
        if len(d.calls) in (6, 12, 13, 19):
            result.frames -= 1
        return result

    d.adjust = shorter
    _, result = launch(d)
    assert result["parity"]["wrong_length"] == 4
    assert result["decision"]["vetoes"] == ["wrong_length"]
