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
