"""SV2-A. Synthetic waves, native fixture bindings, a fake CPU speech model."""

from dataclasses import replace
from types import SimpleNamespace
import json
import os
import sys

import numpy as np
import pytest

import aux_tempo as aux
import test_modal_reads as lq
import test_speaker_reads as ks
from experiment import Invalid
from hybrid_run import encode, sha


class Stream:
    def accept_waveform(self, hz, pcm):
        assert hz == 16000 and not pcm.flags.writeable
        assert pcm.dtype == np.float32 and pcm.ndim == 1
        self.pcm = pcm


class Engine:
    def __init__(self):
        self.seen = []
        self.hook = lambda n: None

    def from_cohere_transcribe(self, **kwargs):
        assert kwargs["language"] == "es" and kwargs["num_threads"] == 2
        assert (
            kwargs["provider"] == "cpu" and kwargs["decoding_method"] == "greedy_search"
        )
        assert kwargs["use_punct"] and kwargs["use_itn"]
        assert kwargs["encoder"].endswith("/nano/cohere-encoder.int8.onnx")
        return self

    def create_stream(self):
        return Stream()

    def decode_stream(self, stream):
        assert not hasattr(stream, "result")
        self.seen.append(stream.pcm)
        i = len(self.seen)
        self.hook(i)
        stream.result = SimpleNamespace(text="Nano de prueba." if i == 3 else "")


def setup(root, suite, patch):
    helper = ks if suite == "ks2" else lq
    t = helper.setup(root, patch)
    reader = aux.ks if suite == "ks2" else aux.modal_report.reader
    reader._run(root, t.out, t.binding, None)
    orig, folder = aux.FIXTURES[suite]
    fixture = replace(
        orig,
        reader=t.out.name,
        producer=ks.GIT,
        manifest=reader.MANIFEST,
        seal=sha((t.out / "report.json").read_bytes()),
        capture=t.binding,
    )
    patch.setitem(aux.FIXTURES, suite, (fixture, folder))
    patch.setattr(ks.s, "_decode", ks.must_not_run)
    engine = Engine()
    so = SimpleNamespace(OfflineRecognizer=engine, __version__=aux.sm.models.VERSION)
    patch.setitem(sys.modules, "sherpa_onnx", so)
    patch.setenv("CUDA_VISIBLE_DEVICES", "")
    patch.setattr(aux, "sys", SimpleNamespace(platform="linux", stderr=sys.stderr))
    patch.setattr(aux, "version", lambda name: "0.14.0")
    patch.setattr(aux.sm.build, "identify", lambda k, s: {"module_sha256": "b" * 64})
    lineage = dict(commit="5" * 40, sources={"sherpa_models.py": "6" * 64})
    patch.setattr(aux.sm, "lineage", lambda: lineage)
    model = dict(files={"encoder": "1" * 64})
    patch.setattr(aux.sm.models, "verify", lambda a, n: (model.copy(), {}))
    prior = dict(
        schema="nexa-sherpa-matrix-v1",
        name="nano",
        model=model,
        synthetic_only=True,
        production_authorized_by_report=False,
        environment=aux._runtime(so),
        native_diagnostics=dict(errors=0),
        source=dict(lineage, commit="222af8b30975543ed128f504acccd07c4588ff3c"),
    )
    matrix = root / "rc37sm1rerun1/nano/report.json"
    matrix.parent.mkdir(parents=True)
    matrix.write_bytes(encode(prior))
    patch.setattr(aux.si3, "SM1", sha(encode(prior)))
    out = root / f"sv2-{suite}-rc40sv2r1"
    return SimpleNamespace(
        root=root,
        suite=suite,
        parent=t,
        fixture=fixture,
        out=out,
        argv=[str(root), str(out), "--suite", suite],
        lineage=lineage,
        engine=engine,
        matrix=matrix,
    )


@pytest.fixture
def toy(tmp_path, monkeypatch):
    return setup(tmp_path.resolve(), "ks2", monkeypatch)


@pytest.mark.parametrize("suite", ["ks2", "lq1"])
def test_live_pair_binding_replaces_only_tempo_text_and_replays_without_sherpa(
    tmp_path, monkeypatch, capsys, suite
):
    t = setup(tmp_path.resolve(), suite, monkeypatch)
    cases, events, columns = aux.tr._frozen(t.root, t.fixture)
    assert aux.main(t.argv) == 0
    pin = capsys.readouterr().out.strip()
    assert pin == sha((t.out / "report.json").read_bytes())
    assert len(t.engine.seen) == 4
    assert [len(x) for x in t.engine.seen[:2]] == [16000, 48000]
    for i, wave in enumerate(t.engine.seen[2:]):
        raw = (t.parent.bank / (t.parent.rows[i]["id"] + ".wav")).read_bytes()
        f = events["h90"][i]["clips"][0]
        signal = np.frombuffer(raw, dtype="<i2", offset=44)[f["start"] : f["end"]]
        assert np.array_equal(wave, signal.astype("<f4") / 32768)
    assert t.out.stat().st_mode & 0o777 == 0o700
    assert {p.name for p in t.out.iterdir()} == {
        "cur.jsonl",
        "h90.jsonl",
        "report.json",
    }
    assert all(p.stat().st_mode & 0o777 == 0o600 for p in t.out.iterdir())
    monkeypatch.delitem(sys.modules, "sherpa_onnx")
    for obj, attr in (
        (aux, "_decode"),
        (aux.sm.models, "verify"),
        (aux.sm.build, "identify"),
        (aux.sherpa_diagnostics, "monitored"),
    ):
        monkeypatch.setattr(obj, attr, ks.must_not_run)
    t.lineage["commit"] = "d" * 40
    assert aux.main(t.argv + ["--verify", pin]) == 0
    assert capsys.readouterr().out.strip() == pin
    manifest, projected, output, report = aux.load_verified(t.root, t.out, suite, pin)
    assert manifest == cases
    assert report["source"]["git"] == "5" * 40 and report["suite"] == suite
    assert (
        report["schema"] == "nexa-sv2-reads-v1"
        and report["synthetic_only"]
        and not report["production_authorized_by_report"]
    )
    assert report["baseline"] == dict(
        reader=t.fixture.reader,
        producer=t.fixture.producer,
        seal=t.fixture.seal,
        capture=list(t.fixture.capture),
        manifest=t.fixture.manifest,
        files={a: sha(v) for a, v in columns.items()},
    )
    assert report["files"] == {k: sha(v) for k, v in output.items()}
    assert encode(report) == (t.out / "report.json").read_bytes()
    assert b"Nano de prueba" not in encode(report)
    assert projected["cur"] == events["cur"] and output["cur"] == columns["cur"]
    assert report["unique_tempo"] == len(report["measurements"]) == 2
    assert report["deliveries"] == 5 and report["signals"] == 2
    assert report["arms"]["cur"]["tempo_clips"] == 0
    assert (
        report["arms"]["h90"]["nano"]["empty"]
        == report["arms"]["h90"]["lost_nonempty"]
        == 1
    )
    for i, text in enumerate(("Nano de prueba.", "")):
        original = events["h90"][i]
        clip = original["clips"][0]
        assert projected["h90"][i] == dict(original, clips=[dict(clip, shadow=text)])
        assert json.loads(output["h90"].splitlines()[i]) == dict(
            json.loads(columns["h90"].splitlines()[i]), shadow=text
        )


def test_time_is_shared_only_within_the_same_wave_and_identical_interval(toy):
    _, inputs = aux._input(toy.root, toy.suite)
    bank, cases, events, base = inputs
    # Reclassify just the double's first matching interval as secondary.
    spec = events["h90"][0]["clips"][0]
    events["cur"][0]["clips"][0] = spec.copy()
    rows = [json.loads(x) for x in base["cur"].splitlines()]
    rows[0].update({k: v for k, v in spec.items() if k not in ("start", "end")})
    base["cur"] = b"".join(map(encode, rows))
    count = 0

    def observe(wave, pin):
        nonlocal count
        count += 1
        assert sha(wave) == pin
        return dict(
            text=f"trial {count}", latency_ms=1800 if count == 1 else 1799, cpu_ms=2
        )

    changed, output, report = aux.binding.bind(
        bank, cases, events, base, invoke=observe
    )
    assert count == report["unique_tempo"] == 2
    assert (
        report["arms"]["h90"]["tempo_clips"] == 2
        and report["arms"]["cur"]["tempo_clips"] == 1
    )
    assert all(group["nano"]["at_budget"] == 1 for group in report["arms"].values())
    assert (
        changed["cur"][0]["clips"][0]["shadow"]
        == changed["h90"][0]["clips"][0]["shadow"]
        == "trial 1"
    )
    assert changed["h90"][1]["clips"][0]["shadow"] == "trial 2"
    output["h90"] = output["h90"].replace(b"trial 1", b"trial x", 1)
    with pytest.raises(Invalid):
        aux.binding.bind(*inputs, candidate=output, entries=report["measurements"])


@pytest.mark.parametrize("when", [1, 4])
def test_native_errors_in_warmup_or_the_last_empty_read_veto_publication(
    capfd, toy, when
):
    def handle(n):
        if n == when:
            os.write(2, b"Caught exce")
            os.write(2, b"ption: synthetic failure\n")

    toy.engine.hook = handle
    # The Linux platform double predates this test's active fd capture.
    aux.sys.stderr = sys.stderr
    assert aux.main(toy.argv) == 1
    captured = capfd.readouterr()
    assert not captured.out and captured.err == "sv2_reads_failed\n"
    assert len(toy.engine.seen) == 4 and not toy.out.exists()


@pytest.mark.parametrize(
    "problem",
    ["sm1", "runtime", "model", "source", "capture", "input", "outside", "gpu"],
)
def test_reject_drift_without_a_partial_publication(toy, problem, monkeypatch):
    if problem == "sm1":
        toy.matrix.write_bytes(toy.matrix.read_bytes() + b"\n")
    elif problem == "runtime":
        monkeypatch.setattr(
            aux.sm.build, "identify", lambda *_: {"module_sha256": "c" * 64}
        )
    elif problem == "model":
        monkeypatch.setattr(aux.sm.models, "verify", lambda *_: ({"foreign": True}, {}))
    elif problem == "source":
        toy.lineage["sources"]["sherpa_models.py"] = "f" * 64
    elif problem == "outside":
        toy.out = toy.root / "other"
    elif problem == "gpu":
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    elif problem == "input":
        path = toy.parent.out / "cur.jsonl"
        path.write_bytes(path.read_bytes() + b" ")
    else:

        def drift(n):
            if n == 4:
                (toy.parent.folder / "output.pins").write_bytes(b"changed\n")

        toy.engine.hook = drift
    with pytest.raises(Invalid):
        aux.run(toy.root, toy.out, toy.suite)
    assert not toy.out.exists()
    assert len(toy.engine.seen) == (4 if problem == "capture" else 0)


@pytest.mark.parametrize(
    "problem",
    [
        "seal",
        "timing",
        "shape",
        "clip",
        "words",
        "primary",
        "first",
        "order",
        "extra_row",
        "extra_file",
        "old_cost",
        "source",
        "native",
        "projection",
        "suite",
        "seal_reader",
        "capture",
        "timing_order",
        "permissions",
    ],
)
def test_revalidation_rejects_resealed_corruption(toy, problem):
    seal = aux.run(toy.root, toy.out, toy.suite)
    out = toy.out
    path = out / "report.json"
    report = json.loads(path.read_bytes())
    suite = toy.suite
    if problem == "seal":
        seal = "0" * 64
    elif problem == "suite":
        suite = "lq1"
    elif problem == "extra_file":
        (out / "other").write_bytes(b"private")
    elif problem == "permissions":
        (out / "cur.jsonl").chmod(0o644)
    elif problem == "capture":
        (toy.parent.folder / "inputs.sha").write_bytes(b"foreign\n")
    else:
        if problem == "timing":
            report["measurements"][0][1] = True
        elif problem == "timing_order":
            report["measurements"].reverse()
        elif problem == "source":
            report["source"]["files"]["aux_tempo.py"] = "b" * 64
        elif problem == "seal_reader":
            report["baseline"]["seal"] = "a" * 64
        elif problem == "native":
            report["native_diagnostics"]["errors"] = 1
        elif problem == "projection":
            report["arms"]["h90"]["nano"]["empty"] = 0
        else:
            arm = "cur" if problem == "primary" else "h90"
            column = out / (arm + ".jsonl")
            rows = [json.loads(x) for x in column.read_bytes().splitlines()]
            if problem == "first":
                rows[0]["reads"][0]["text"] = "foreign"
            elif problem == "shape":
                rows[0]["unexpected"] = False
            elif problem == "clip":
                rows[0]["samples"] += 1
            elif problem == "order":
                rows.reverse()
            elif problem == "extra_row":
                rows.append(rows[0])
            elif problem == "old_cost":
                rows[0]["shadow_ms"] += 1
            else:
                rows[0]["shadow"] = "foreign"
            column.write_bytes(b"".join(map(encode, rows)))
            report["files"][arm] = sha(column.read_bytes())
        path.write_bytes(encode(report))
        seal = sha(path.read_bytes())
    with pytest.raises(Invalid):
        aux.load_verified(toy.root, out, suite, seal)
    assert len(toy.engine.seen) == 4


def test_title_and_capture_pins_match_the_registered_external_fixtures():
    expected = {
        "ks2": (
            "ks2-rc40ks2r1",
            "dcbadb83651327620f83da06ef3cb5ba26398a0e7203885023289b4e2ac4fec7",
            (
                "rc40ks2a1",
                "11e24c357d2ffe004cdafb4014b1005612e0f57fe4841c26e81ac47ba0f1c3ac",
            ),
        ),
        "lq1": (
            "lq1-rc40lq1r1",
            "cea5a5258866357d85b4b14b0f2e548cdf10d28209773ac64689a79833ad2b02",
            (
                "rc40lq1b1",
                "c8073123fe1f306e6862765298b903278681e407fd0f9b37370289a1372b95ba",
            ),
        ),
    }
    for suite, (f, _) in aux.FIXTURES.items():
        assert (f.reader, f.seal, f.capture) == expected[suite]


def test_preexisting_directory_is_not_replaced_or_reused(toy):
    toy.out.mkdir(mode=0o700)
    with pytest.raises(Invalid):
        aux.run(toy.root, toy.out, toy.suite)
    assert not list(toy.out.iterdir()) and not toy.engine.seen


def test_two_passes_preserve_bytes_and_interval_order_even_with_nonfatal_warnings(toy):
    def warning(n):
        if n == 4:
            os.write(
                2,
                b"Using the best non-eos token instead, otherwise the transcript would be empty\n",
            )

    toy.engine.hook = warning
    outputs = []
    for run in (1, 2):
        toy.engine.seen.clear()
        out = toy.root / f"sv2-ks2-rc40sv2r{run}"
        seal = aux.run(toy.root, out, toy.suite)
        _, _, columns, report = aux.load_verified(toy.root, out, toy.suite, seal)
        assert report["native_diagnostics"] == dict(errors=0, non_eos_fallbacks=1)
        outputs.append((columns, report["files"], report["interval_order_sha256"]))
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize("problem", ["nan", "infinite", "oversized", "cost"])
def test_bad_measurement_or_response_never_binds(toy, problem):
    _, inputs = aux._input(toy.root, toy.suite)

    def corrupted(_wave, _pin):
        return dict(
            text="x" * 16385 if problem == "oversized" else "",
            latency_ms=float("nan")
            if problem == "nan"
            else 0
            if problem == "cost"
            else 2.5,
            cpu_ms=float("inf") if problem == "infinite" else 1.5,
        )

    with pytest.raises(Invalid, match="sv2_observation"):
        aux.binding.bind(*inputs, invoke=corrupted)
