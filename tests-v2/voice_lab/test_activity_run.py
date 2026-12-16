"""Closed-loop AC5 doubles. Never open a device, engine or external fixture."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import activity_run as r
from experiment import Invalid
from hybrid_run import encode, sha


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(r.resource, "setrlimit", lambda *_: None)
    root = tmp_path.resolve()
    name = "ac5-synthetic-test"
    x = np.full(29 * 1280, 0.25, np.float32)
    data = SimpleNamespace(rows=(), keys=(sha(x),), pcm=(x,))
    calls = []

    def variant(x, level, profile):
        j = 1 + r.rec.LEVELS.index(level) * 3 + r.rec.PROFILES.index(profile)
        return x * j / 8

    keys = [sha(variant(x, a, b)) for _, a, b in r.rec.schedule([0], "forward")]

    def score(rows, readings, activity):
        assert activity[0]["native"]["peak"] == (29, 5, 4, 3)
        assert readings[0]["native"]["neutral"] == "sintético"
        return dict(production_authorized_by_report=False)

    def engines(root):
        def activity(signal):
            calls.append(sha(signal))
            return [29, 5, 4, 3]

        return activity, lambda signal: "sintético"

    monkeypatch.setattr(r, "VIEWS", sha(encode(keys)))
    monkeypatch.setattr(r, "source", lambda root: dict(uid="test"))
    monkeypatch.setattr(r.fa.si, "weights", lambda root: "weights")
    monkeypatch.setattr(r.inputs, "evaluation", lambda root: data)
    monkeypatch.setattr(r.pcm, "inventory", lambda data: {0: "sintético"})
    monkeypatch.setattr(r.pcm, "variant", variant)
    monkeypatch.setattr(r, "engines", engines)
    monkeypatch.setattr(r.score, "summarize", score)
    monkeypatch.setattr(r, "sample", lambda n: [n, 2560, 70, 50, 2048])
    return SimpleNamespace(
        root=root, name=name, path=root / (name + ".json"), calls=calls, keys=keys
    )


def test_round_trip_recomputes_without_opening_gpu(env, monkeypatch):
    pin = r.run(env.root, env.path)
    assert env.calls == env.keys + env.keys[::-1]
    raw = env.path.read_bytes()
    assert pin == sha(raw)
    doc = json.loads(raw)
    assert doc["synthetic_only"] and doc["production_authorized_by_report"] is False
    assert doc["measurements"]["calls"] == 12
    monkeypatch.setattr(
        r, "engines", lambda root: pytest.fail("offline validation opened a model")
    )
    with pytest.raises(Invalid):
        r.run(env.root, env.path)
    assert r.run(env.root, env.path, pin) == pin
    assert env.path.read_bytes() == raw


@pytest.mark.parametrize(
    "mutation",
    [
        lambda d: d.update(unknown=True),
        lambda d: d.update(production_authorized_by_report=True),
        lambda d: d["configuration"].update(beam=2),
        lambda d: d["usage"].update(total_ns=1),
        lambda d: d["usage"].update(process_ns=1),
        lambda d: d["usage"].update(peak_rss_kib=True),
        lambda d: d["measurements"].update(calls=1),
        lambda d: d["measurements"].update(ignored=True),
        lambda d: d["usage"].update(ignored=True),
        lambda d: d["observations"]["forward"].pop(),
        lambda d: d["observations"]["forward"][0].__setitem__(3, "0" * 64),
        lambda d: d["observations"]["reverse"][0].__setitem__(5, "otro texto"),
        lambda d: d["comparison"].update(production_authorized_by_report=True),
        lambda d: d["samples"].pop(),
    ],
)
def test_mutated_resealed_record_is_inconsistent(env, mutation):
    r.run(env.root, env.path)
    doc = json.loads(env.path.read_bytes())
    mutation(doc)
    body = encode(doc)
    env.path.write_bytes(body)
    with pytest.raises(Invalid):
        r.run(env.root, env.path, sha(body))
    assert env.path.read_bytes() == body


@pytest.mark.parametrize(
    "fault", ["historical", "grid", "activity", "source", "weights", "score", "samples"]
)
def test_no_publication_on_failed_experiment(env, monkeypatch, fault):
    if fault == "grid":
        monkeypatch.setattr(r, "VIEWS", "1" * 64)
    elif fault in ("historical", "activity"):
        values = [29, 6, 1, 0] if fault == "activity" else [29, 5, 4, 3]
        text = "distinto" if fault == "historical" else "sintético"
        monkeypatch.setattr(
            r, "engines", lambda root: (lambda x: values, lambda x: text)
        )
    elif fault == "score":
        monkeypatch.setattr(
            r.score,
            "summarize",
            lambda *args: {"production_authorized_by_report": True},
        )
    elif fault == "samples":
        monkeypatch.setattr(r, "sample", lambda i: [i, 1234, 88, 91, 876])
    else:
        target = r if fault == "source" else r.fa.si
        monkeypatch.setattr(target, fault, lambda root: len(env.calls))
    with pytest.raises(Invalid):
        r.run(env.root, env.path)
    assert not env.path.exists()


def test_stdout_has_only_the_seal(env, capsys, monkeypatch):
    args = [str(env.root), env.name]
    assert r.main(args) == 0
    output = capsys.readouterr()
    assert "forward 0" in output.err
    assert output.out == sha(env.path.read_bytes()) + "\n"
    assert r.main([*args, "--verify", output.out.strip()]) == 0
    assert capsys.readouterr().out == output.out

    def fail(*args):
        raise RuntimeError("sentinel-private-input")

    monkeypatch.setattr(r, "run", fail)
    assert r.main(args) == 1
    output = capsys.readouterr()
    assert output.err == "ac5_invalid\n" and not output.out


def test_path_escape_fails_before_loading(env, monkeypatch):
    monkeypatch.setattr(
        r, "source", lambda p: pytest.fail("source called for invalid path")
    )
    with pytest.raises(Invalid):
        r.run(env.root, env.root.parent / env.path.name)


@pytest.mark.parametrize(
    "fault,reason,public",
    [
        ("identity", "ac5_identity", "ac5_identity"),
        ("digest", "ac5_variants", "ac5_variants"),
        ("gpu", "fa1_gpu_budget", "fa1_gpu_budget"),
        ("position", "ac5_samples", "ac5_invalid"),
        ("source", "ac5_recompute", "ac5_recompute"),
        ("observations", "ac5_records", "ac5_invalid"),
        ("samples", "ac5_records", "ac5_invalid"),
        ("usage", "ac5_records", "ac5_invalid"),
    ],
)
def test_verify_resealed_evidence_fails_for_the_expected_reason(
    env, fault, reason, public, monkeypatch, capsys
):
    pin = r.run(env.root, env.path)
    capsys.readouterr()
    doc = json.loads(env.path.read_bytes())
    if fault in ("identity", "digest"):
        forward, reverse = (doc["observations"][order] for order in r.rec.PASSES)
        assert forward[0][1:3] == reverse[-1][1:3] == ["native", "neutral"]
        assert doc["measurements"]["views_sha256"] == sha(
            encode([row[:6] for row in forward])
        )
        if fault == "identity":
            forward[0][5] = reverse[-1][5] = "synthetic-not-historical"
        else:
            forward[0][3] = reverse[-1][3] = "0" * 64
        # Also repair the views digest. A simple cross-pass or checksum test
        # cannot distinguish this from a legitimate unanimous reading.
        doc["measurements"]["views_sha256"] = sha(encode([row[:6] for row in forward]))
    elif fault == "gpu":
        doc["samples"][-1][2] = doc["measurements"]["gpu"]["peak_temperature_c"] = 79
    elif fault == "position":
        doc["samples"][-1][0] = 11
    elif fault == "source":
        doc["source"]["uid"] = "different-origin"
    else:
        del doc[fault]

    def forbidden(*_):
        pytest.fail("unexpected engine, telemetry or scoring call")

    monkeypatch.setattr(r, "engines", forbidden)
    monkeypatch.setattr(r, "sample", forbidden)
    if fault != "source":
        monkeypatch.setattr(r.score, "summarize", forbidden)
    raw = encode(doc)
    assert sha(raw) != pin
    env.path.write_bytes(raw)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        r.run(env.root, env.path, sha(raw))
    assert r.main([str(env.root), env.name, "--verify", sha(raw)]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == public + "\n"
    assert env.path.read_bytes() == raw


def test_assemble_accounts_for_load_activity_decoder_and_process_independently(env):
    data = r.inputs.evaluation(env.root)
    indices = r.pcm.inventory(data)
    forward = [
        [*key, digest, [29, 5, 4, 3], "sintético", 2, 3, 7]
        for key, digest in zip(
            r.rec.schedule(indices, "forward"), env.keys, strict=True
        )
    ]
    rows = dict(forward=forward, reverse=forward[::-1])
    samples = [[n, 1350, 78, 100, 256] for n in (0, 10, 12)]
    args = ({}, data, indices, rows, samples)
    usage = dict(total_ns=70, load_ns=10, peak_rss_kib=50, process_ns=84)
    assert r.assemble(*args, usage)["usage"] == usage
    for key in ("total_ns", "process_ns"):
        with pytest.raises(Invalid, match="^ac5_usage$"):
            r.assemble(*args, dict(usage, **{key: usage[key] - 1}))


@pytest.mark.parametrize("temp,pauses", [(73, []), (74, [0.65]), (78, [0.65])])
def test_sample_preserves_device_and_process_readings_and_throttles(
    temp, pauses, monkeypatch
):
    sleeps = []
    monkeypatch.setattr(r.fa, "_sample", lambda: [1350, temp, 100])
    monkeypatch.setattr(r.fa.recognize, "gpu_mib", lambda: 2222)
    monkeypatch.setattr(r.time, "sleep", sleeps.append)
    assert r.sample(20) == [20, 1350, temp, 100, 2222]
    assert sleeps == pauses
    monkeypatch.setattr(r.fa.recognize, "gpu_mib", lambda: True)
    with pytest.raises(Invalid, match="^ac5_measurement$"):
        r.sample(30)
    assert sleeps == pauses


@pytest.mark.parametrize(
    ("fault", "reason"),
    [
        ("model", "ac5_model"),
        ("profiles", "ac5_profiles"),
        ("plan", "ac5_protocol"),
        ("link", "ac5_protocol"),
    ],
)
def test_source_checks_synthetic_plan_profiles_and_model(
    tmp_path, monkeypatch, fault, reason
):
    root = tmp_path.resolve()
    plan = root / "ACTIVITY_READS.md"
    plan.write_bytes(b"synthetic-plan")
    model = root / "assets" / "models" / r.vad.MODEL
    model.parent.mkdir(parents=True)
    model.write_bytes(b"synthetic-model")
    worker = root / "workers/nexa-ml/src/nexa_ml"
    worker.mkdir(parents=True)
    files = ("trial_voice.py", "whisper_slot.py", "offline.py")
    for name in files:
        (worker / name).write_bytes(name.encode())
    monkeypatch.setattr(r.exp, "LAB", root)
    monkeypatch.setattr(r.exp, "ROOT", root)
    monkeypatch.setattr(r, "PLAN", sha(plan.read_bytes()))
    monkeypatch.setattr(r, "VAD", sha(model.read_bytes()))
    monkeypatch.setattr(r.tape, "source", lambda: {"origin": "synthetic"})
    monkeypatch.setattr(r.fa, "_packages", lambda: {"package": "synthetic"})
    monkeypatch.setattr(r.fa.si, "TURBO", "fake")
    assert r.source(root) == dict(
        origin="synthetic",
        ac5=r.PLAN,
        silero=r.VAD,
        turbo="fake",
        versions={"package": "synthetic"},
        worker={name: sha(name.encode()) for name in files},
    )
    if fault == "model":
        model.write_bytes(b"changed")
    elif fault == "profiles":
        monkeypatch.setattr(r.pcm, "PROFILES", r.rec.PROFILES[::-1])
    elif fault == "link":
        target = plan.rename(root / "other.md")
        plan.symlink_to(target)
    else:
        plan.write_bytes(b"changed")
    with pytest.raises(Invalid, match=f"^{reason}$"):
        r.source(root)
