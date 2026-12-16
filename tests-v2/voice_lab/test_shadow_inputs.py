"""SV1 tests with three integer ramps per bank and eight fictitious decoders."""

import importlib.util
import io
import json
import os
import sys
import wave
from types import SimpleNamespace

import numpy as np
import pytest

import experiment as exp
import shadow_inputs as sv
import sherpa_score as score
import test_sherpa_inputs as samples
from experiment import Invalid
from verifier_io import encode, sha

# Simulate the archived lineage without binding these tests to the current HEAD.
SOURCE = dict(commit=sv.COMMIT, sources={k: sha(k.encode()) for k in sv.matrix.FILES})


def _write(path, raw):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return sha(raw)


def _seal(directory, names):
    return _write(
        directory / "output.pins",
        "".join(
            f"{sha((directory/name).read_bytes())}  {name}\n" for name in names
        ).encode(),
    )


def _report(engine):
    model = "cohere" if engine == "adapted" else engine
    tag = "a6201488" if engine in {"nano", "adapted"} else "b8291d8e"
    archive, pin, resources = sv.models.MODELS[model]
    return dict(
        schema="nexa-sherpa-matrix-v1",
        synthetic_only=True,
        production_authorized_by_report=False,
        source=SOURCE,
        name=model,
        model=dict(url=sv.models.BASE + archive, archive_sha256=pin, files=resources),
        environment=dict(
            sherpa=sv.models.VERSION,
            provider="cpu",
            threads=2,
            method="greedy_search",
            runtime=dict(
                embedded_tag=tag,
                ort="1.28.2",
                module_sha256=sv.MODULES[tag],
                wrapper_sha256=sv.WRAPPER,
            ),
        ),
        native_diagnostics=dict(
            errors=0, non_eos_fallbacks=16 if engine == "canary" else 0
        ),
        groups={},
    )


def _engine(folder, engine, split, basis, monkeypatch):
    cases, baseline, records = basis
    report = _report(engine)
    texts = iter(["primario", "" if engine == "nano" else f" ¡{engine}! ", "primario"])
    times = iter([1.0, 2.5, 3.0])

    def observe(*args):
        return dict(text=next(texts), latency_ms=next(times), cpu_ms=0.5)

    monkeypatch.setattr(sv.matrix, "observe", observe)
    candidate, repeats, stats = sv.matrix.batch(None, baseline, records)
    for group in sv.matrix.GROUPS:
        # Other groups are covered by the inventory. No other WAV bank exists.
        rows = (
            b"".join(map(encode, candidate.values()))
            if group == split
            else encode({"kind": 1})
        )
        again = encode(repeats if group == split else {})
        report["groups"][group] = dict(
            inputs=sv.matrix.pair_signature(*basis),
            reads=_write(folder / (group + ".jsonl"), rows),
            repetitions=_write(folder / (group + "-repeat.json"), again),
            stats=stats,
            scores=score.summarize(cases, baseline, candidate)
            if group == split
            else {},
        )
    _write(folder / "report.json", encode(report))
    _seal(folder, sorted(sv.OUTPUTS))


@pytest.fixture
def archive(tmp_path, request, monkeypatch):
    root = tmp_path.resolve()
    split = getattr(request, "param", "tune")
    if importlib.util.find_spec("soundfile") is None:

        def read(source, dtype):
            assert dtype == "float32"
            with wave.open(
                source if isinstance(source, io.BytesIO) else str(source), "rb"
            ) as f:
                data = np.frombuffer(f.readframes(f.getnframes()), "<i2")
                return data.astype("float32") / 32768, f.getframerate()

        monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=read))
    monkeypatch.setattr(sv, "SOURCE", sha(encode(SOURCE)))
    packet = samples.fixture(root, monkeypatch, split)
    basis = sv.inputs.load(root, split)
    cases, _, records = basis
    monkeypatch.setitem(score.GRIDS, (3, 2), (split, split, 1))
    specs = [
        (k, (r["voice"], r["text"], r["expected"], r["profile"]))
        for k, r in cases.items()
    ]
    monkeypatch.setattr(score, "_grid", lambda _: specs)
    monkeypatch.setitem(score.corpus.VOICE_HASHES, "synthetic", "a" * 64)
    key, _, checksum = records[-1]
    events = [json.loads(line) for line in packet.side.read_bytes().splitlines()]
    clip = events[-1]["clips"][0]
    phase = dict(
        id=key,
        clip=0,
        sha256=cases[key]["sha256"],
        start=clip["start"],
        end=clip["end"],
        pcm_f32le_sha256=checksum,
        reads=[
            dict(
                name=k,
                left_ms=v,
                right_ms=640 - v,
                latency_ms=7.0,
                text=clip["shadow"] if k in ("base", "repeat") else "alternativa",
            )
            for k, v in sv.vp2.ARMS.items()
        ],
    )
    path = root / "rc36vp2extract1" / (split + ".jsonl")
    monkeypatch.setitem(sv.PHASE, split, _write(path, encode(phase)))
    directory = root / sv.ARCHIVE
    _write(directory / "commit", (sv.COMMIT + "\n").encode())
    _write(directory / "preflight", b"test\n")
    for engine in sv.ENGINES:
        _write(directory / (engine + ".time"), b"0.25\n")
        _engine(directory / engine, engine, split, basis, monkeypatch)
    monkeypatch.setattr(sv, "OUTPUT", _seal(directory, sv.INDEX))
    return SimpleNamespace(
        root=root,
        split=split,
        directory=directory,
        key=key,
        phase=phase,
        packet=packet,
        events=events,
        path=path,
        basis=basis,
    )


@pytest.mark.parametrize("archive", ["tune", "guard", "holdout"], indirect=True)
def test_frozen_columns_for_type_five_only(archive):
    a = archive
    corpus, events, frozen, alters = sv.load(a.root, a.split)
    assert list(corpus.values()) == a.packet.cases
    assert events == a.events and frozen == a.packet.rows
    assert list(alters) == [a.key]
    assert list(alters[a.key]) == ["base", *sv.ENGINES]
    assert alters[a.key]["base"] == a.phase["reads"][0]
    for engine in sv.ENGINES:
        assert alters[a.key][engine] == dict(
            text="" if engine == "nano" else f" ¡{engine}! ", latency_ms=2.5, cpu_ms=0.5
        )
    alters[a.key]["base"]["text"] = "cambio local"
    assert frozen[-1]["shadow"] == events[-1]["clips"][0]["shadow"] == "prueba"


@pytest.mark.parametrize("split", ["bounds", "blind", "tune/..", "", None, 0, True, []])
def test_no_other_bank_is_opened(split, monkeypatch):
    def forbidden(path):
        pytest.fail("unexpected filesystem access")

    monkeypatch.setattr(exp, "outside", forbidden)
    with pytest.raises(Invalid, match="sv1_split"):
        sv.load(exp.ROOT, split)


def _resign(a, engine, report, patch):
    folder = a.directory / engine
    _write(folder / "report.json", encode(report))
    _seal(folder, sv.OUTPUTS)
    patch.setattr(sv, "OUTPUT", _seal(a.directory, sv.INDEX))


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema", "invalid"),
        ("synthetic_only", 1),
        ("production_authorized_by_report", 0),
        ("source.commit", "f" * 40),
        ("source.sources.measure.py", "0" * 64),
        ("name", "adapted"),
        ("model.files", {}),
        ("model.archive_sha256", "f" * 64),
        ("environment.runtime.module_sha256", sv.MODULES["b8291d8e"]),
        ("environment.runtime.embedded_tag", "b8291d8e"),
        ("environment.runtime.ort", "1.27.0"),
        ("environment.runtime.wrapper_sha256", "f" * 64),
        ("environment.threads", 2.0),
        ("environment.provider", "cuda"),
        ("native_diagnostics.errors", 1),
        ("native_diagnostics.errors", False),
        ("native_diagnostics.non_eos_fallbacks", 1),
        ("groups.tune.inputs", "a" * 64),
        ("groups.tune.stats.n", 2.0),
        ("groups.tune.stats.repeated", True),
        ("groups.tune.stats.repeat_ms", {}),
        ("groups.tune.scores", {}),
        ("groups.guard.reads", "a" * 64),
        ("groups.holdout.repetitions", "a" * 64),
        ("groups.bounds.stats.raw_drift", ["secret"]),
        ("groups.guard.stats.word_drift", ["secret"]),
    ],
)
def test_engine_build_diagnostics_and_scores_are_bound(
    archive, monkeypatch, field, value
):
    a = archive
    folder = a.directory / "adapted"
    report = json.loads((folder / "report.json").read_bytes())
    obj = report
    while field not in obj:
        parent, field = field.split(".", 1)
        obj = obj[parent]
    obj[field] = value
    _resign(a, "adapted", report, monkeypatch)
    with pytest.raises(Invalid) as err:
        sv.load(a.root, a.split)
    assert "secret" not in str(err.value)


@pytest.mark.parametrize(
    "fault",
    [
        "reorder",
        "omission",
        "duplicate",
        "id",
        "ordinal",
        "wav",
        "pcm",
        "kind",
        "size",
        "bool_size",
        "latency",
        "cpu",
        "second_read",
        "fabricated_probability",
        "long_text",
        "missing_repeat",
        "extra_repeat",
        "drift",
        "drift_punctuation",
        "repeat_cpu",
        "duplicate_field",
        "nonfinite",
        "unterminated",
        "malformed",
    ],
)
def test_resealed_first_read_and_repeat_integrity(archive, monkeypatch, fault):
    a = archive
    folder = a.directory / "moon"
    report = json.loads((folder / "report.json").read_bytes())
    f = folder / "tune.jsonl"
    b = folder / "tune-repeat.json"
    rows = [json.loads(r) for r in f.read_bytes().splitlines()]
    repeats = json.loads(b.read_bytes())
    duplicate = next(iter(repeats.values()))
    mutations = {
        "id": ("id", "secret"),
        "ordinal": ("clip", False),
        "wav": ("sha256", "0" * 64),
        "pcm": ("pcm_f32le_sha256", "b" * 64),
        "kind": ("kind", True),
        "size": ("samples", 1),
        "bool_size": ("samples", True),
        "latency": ("latency_ms", 0),
        "cpu": ("cpu_ms", False),
    }
    if fault in mutations:
        k, v = mutations[fault]
        # Changing a type-1 row must also invalidate the type-5 output.
        rows[0][k] = v
    elif fault == "reorder":
        rows.reverse()
    elif fault == "omission":
        rows.pop()
    elif fault == "duplicate":
        rows.append(rows[0])
    elif fault == "second_read":
        rows[1]["reads"] *= 2
    elif fault == "fabricated_probability":
        rows[1]["reads"][0]["avg_logprob"] = -0.1
    elif fault == "long_text":
        rows[1]["reads"][0]["text"] = "ñ" * 8193
    elif fault == "missing_repeat":
        repeats.clear()
    elif fault == "extra_repeat":
        repeats[rows[1]["id"]] = duplicate
    elif fault == "drift":
        duplicate["text"] = "otra"
    elif fault == "drift_punctuation":
        duplicate["text"] += "."
    elif fault == "repeat_cpu":
        duplicate["cpu_ms"] = -1
    raw = b"".join(map(encode, rows))
    if fault == "duplicate_field":
        raw = raw.replace(b'"clip":0', b'"clip":0,"clip":0')
    elif fault == "nonfinite":
        raw = raw.replace(b'"cpu_ms":0.5', b'"cpu_ms":1e999')
    elif fault == "unterminated":
        raw = raw.rstrip()
    elif fault == "malformed":
        raw = b"secret\n"
    info = report["groups"]["tune"]
    info["reads"] = _write(f, raw)
    info["repetitions"] = _write(b, encode(repeats))
    _resign(a, "moon", report, monkeypatch)
    with pytest.raises(Invalid) as err:
        sv.load(a.root, a.split)
    assert "secret" not in str(err.value)


@pytest.mark.parametrize(
    "name",
    [
        "output.pins",
        "commit",
        "preflight",
        "moon.time",
        "omni/output.pins",
        "nano/report.json",
        "ctces/guard.jsonl",
        "canary/bounds-repeat.json",
        "adapted/holdout.jsonl",
        "cohere/tune-repeat.json",
        "rnnte/tune.jsonl",
    ],
)
def test_changed_sealed_file_in_any_group_aborts(archive, name):
    file = archive.directory / name
    file.write_bytes(file.read_bytes() + b"\n")
    with pytest.raises(Invalid):
        sv.load(archive.root, archive.split)


@pytest.mark.parametrize(
    "fault",
    ["missing", "repeated", "relative", "absolute", "crlf", "uppercase", "separator"],
)
def test_inventory_names_are_never_interpreted_as_paths(fault):
    p = "a" * 64
    names = ("one", "two")
    second = dict(
        missing="",
        repeated=p + "  one\n",
        relative=p + "  ../secret\n",
        absolute=p + "  /secret\n",
        crlf=p + "  two\r\n",
        uppercase=p.upper() + "  two\n",
        separator=p + " two\n",
    )[fault]
    with pytest.raises(Invalid):
        sv._pins((p + "  one\n" + second).encode(), names)


@pytest.mark.parametrize(
    "fault", ["hardlink", "symlink", "folder", "phase", "capture", "bytes", "root"]
)
def test_aliases_and_mid_run_replacement_are_rejected(archive, monkeypatch, fault):
    a = archive
    target = a.directory / "moon" / "report.json"
    other = a.root / "alternate"
    root = a.root
    if fault == "hardlink":
        os.link(target, other)
    elif fault == "bytes":
        original = sv._column

        def switched(*args):
            result = original(*args)
            if target.exists():
                other.write_bytes(target.read_bytes())
                other.replace(target)
                monkeypatch.setattr(sv, "_column", original)
            return result

        monkeypatch.setattr(sv, "_column", switched)
    elif fault == "root":
        root = other
        other.symlink_to(a.root, target_is_directory=True)
    else:
        target = {
            "folder": target.parent,
            "phase": a.path,
            "capture": a.packet.side,
        }.get(fault, target)
        target.rename(other)
        target.symlink_to(other, target_is_directory=other.is_dir())
    with pytest.raises(Invalid):
        sv.load(root, a.split)


@pytest.mark.parametrize("fault", ["phase", "paired", "frozen", "manifest"])
def test_vp2_and_sm1_must_agree(archive, monkeypatch, fault):
    a = archive
    if fault == "phase":
        a.phase["reads"][-1]["text"] = "cambio"
        monkeypatch.setitem(sv.PHASE, a.split, _write(a.path, encode(a.phase)))
    else:
        original = sv.vp2.bind

        def changed(*args):
            cases, events, frozen, verified = original(*args)
            if fault == "paired":
                verified.clear()
            elif fault == "manifest":
                cases[a.key]["seed"] += 1
            else:
                frozen[-1]["reads"][0]["text"] = "otro"
            return cases, events, frozen, verified

        monkeypatch.setattr(sv.vp2, "bind", changed)
    with pytest.raises(Invalid):
        sv.load(a.root, a.split)
