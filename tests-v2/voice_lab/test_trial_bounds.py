"""AC6. Verify synthetic bindings, timing and safe read-only recomputation."""

from types import SimpleNamespace as NS
import stat

import pytest

import trial_bounds as run
from experiment import Invalid
from hybrid_run import encode, sha
from phase_repeat_inputs import parse


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    path = root / "ac6-edges-control.json"
    old = dict(
        source=dict(git=run.AC5_GIT, silero=run.ac5.VAD),
        observations=[],
        samples=[],
        usage={},
        synthetic_only=True,
        production_authorized_by_report=False,
    )
    data = NS(pcm=[NS(size=1280)], keys=("hash",), rows=({"marker": "never exported"},))
    indices = {0: "synthetic private text"}
    hashes = {
        0: {
            k: {p: sha(encode([k, p])) for p in run.ac5.rec.PROFILES}
            for k in run.ac5.rec.LEVELS
        }
    }
    counts = {
        0: {
            k: {p: (1, 1, 0, 0) for p in run.ac5.rec.PROFILES}
            for k in run.ac5.rec.LEVELS
        }
    }
    value = [1, 1, 0, 0, 1, 1, 0, 0]
    rows = {
        a: [
            [i, k, p, hashes[i][k][p], value, value, 1, 1]
            for i, k, p in run.ac5.rec.schedule(indices, a)
        ]
        for a in run.ac5.rec.PASSES
    }
    monkeypatch.setattr(run.ac5.inputs, "evaluation", lambda r: data)
    monkeypatch.setattr(run.ac5.pcm, "inventory", lambda d: indices)
    monkeypatch.setattr(run.ac5, "assemble", lambda *args: old)
    monkeypatch.setattr(run.ac5.rec, "analyze", lambda *args: (hashes, counts, {}, {}))
    monkeypatch.setattr(run.score, "summarize", lambda *args: {"synthetic": True})
    monkeypatch.setattr(run, "origin", lambda r: ({"git": "pinned"}, b"model"))
    monkeypatch.setattr(run.signal, "acquire", lambda *args: rows)
    raw = encode(old)
    monkeypatch.setattr(run, "AC5_PIN", sha(raw))
    run.publish(root / run.AC5_FILE, raw)
    return root, path


def test_private_output_without_reference_text_or_new_engine_on_verify(
    env, monkeypatch
):
    root, path = env
    pin = run.run(root, path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    raw = path.read_bytes()
    assert (
        sha(raw) == pin
        and b"never exported" not in raw
        and b"synthetic private text" not in raw
    )
    doc = parse(raw)
    assert doc["parity"] == dict(views=6, checks=12, drift=0)
    assert doc["production_authorized_by_report"] is False
    assert doc["independent_validation"] is False
    assert doc["configuration"]["decoder_calls"] == 0
    monkeypatch.setattr(run.signal, "acquire", lambda *_: pytest.fail("must not run"))
    assert run.run(root, path, pin) == pin
    with pytest.raises(Invalid, match="^q17_existing$"):
        run.run(root, path)
    assert path.read_bytes() == raw


@pytest.mark.parametrize("route", ["alias", "outside", "other", "existing"])
def test_no_acquisition_for_unsafe_destination(env, monkeypatch, route):
    root, path = env
    monkeypatch.setattr(run, "origin", lambda *_: pytest.fail("reached inputs"))
    if route == "alias":
        path.symlink_to(root / "missing")
    elif route == "outside":
        path = root.parent / path.name
    elif route == "other":
        path = root / "ac5-synthetic-another.json"
    else:
        path.touch()
    with pytest.raises(Invalid):
        run.run(root, path)


@pytest.mark.parametrize(
    "change",
    [
        "pin",
        "mode",
        "source",
        "authorization",
        "synthetic",
        "samples",
        "silero",
        "link",
    ],
)
def test_input_seal_alone_cannot_authorize_a_mismatched_predecessor(
    env, monkeypatch, change
):
    root, path = env
    src = root / run.AC5_FILE
    old = parse(src.read_bytes())
    if change == "pin":
        monkeypatch.setattr(run, "AC5_PIN", "0" * 64)
    elif change == "mode":
        src.chmod(0o644)
    elif change == "link":
        target = root / "copy"
        src.rename(target)
        src.symlink_to(target)
    else:
        if change == "source":
            old["source"]["git"] = "0" * 40
        if change == "silero":
            old["source"]["silero"] = "0" * 64
        if change == "authorization":
            old["production_authorized_by_report"] = True
        if change == "synthetic":
            old["synthetic_only"] = 1
        if change == "samples":
            old["samples"] = [1]
        src.write_bytes(encode(old))
        monkeypatch.setattr(run, "AC5_PIN", sha(src.read_bytes()))
    monkeypatch.setattr(
        run.signal, "acquire", lambda *_: pytest.fail("reached evaluation")
    )
    with pytest.raises(Invalid):
        run.run(root, path)
    assert not path.exists()


@pytest.mark.parametrize(
    "change",
    [
        "counter",
        "endpoint",
        "drift",
        "mode",
        "latency",
        "usage",
        "provider",
        "levels",
        "text",
        "duplicate",
        "empty",
    ],
)
def test_resealed_report_is_not_an_authority(env, monkeypatch, change):
    root, path = env
    run.run(root, path)
    doc = parse(path.read_bytes())
    row = doc["observations"]["reverse"][0]
    if change == "counter":
        row[4][1] = 0
    if change == "endpoint":
        row[4][5] = 0
    if change == "drift":
        doc["parity"]["drift"] = 1
    if change == "mode":
        path.chmod(0o644)
    if change == "latency":
        row[7] = doc["usage"]["elapsed_ns"]
    if change == "usage":
        doc["usage"]["process_ns"] = False
    if change == "provider":
        doc["configuration"]["device"] = "gpu"
    if change == "levels":
        doc["levels"]["synthetic"] = False
    if change == "text":
        doc["text"] = "private marker"
    raw = encode(doc)
    if change == "duplicate":
        raw = b'{"parity":{},' + raw[1:]
    if change == "empty":
        raw = b"[]"
    path.write_bytes(raw)
    monkeypatch.setattr(
        run.signal, "acquire", lambda *_: pytest.fail("reached evaluation")
    )
    with pytest.raises(Invalid):
        run.run(root, path, sha(raw))
    assert path.read_bytes() == raw


@pytest.mark.parametrize("drift", ["git", "input", "rows", "keys"])
def test_input_drift_fails_before_publication(env, monkeypatch, drift):
    root, path = env
    real = run.signal.acquire

    def acquire(*args):
        if drift == "git":
            monkeypatch.setattr(run, "origin", lambda _: ({}, None))
        if drift == "input":
            (root / run.AC5_FILE).write_bytes(b"{}")
        if drift in ("rows", "keys"):
            new = NS(rows=args[1].rows, keys=args[1].keys)
            setattr(new, drift, ())
            monkeypatch.setattr(run.ac5.inputs, "evaluation", lambda _: new)
        return real(*args)

    monkeypatch.setattr(run.signal, "acquire", acquire)
    with pytest.raises(Invalid):
        run.run(root, path)
    assert not path.exists()


@pytest.mark.parametrize(
    "error,reason",
    [
        (Invalid("ac6_oracle"), "ac6_oracle"),
        (ValueError("ac6_oracle"), "ac6_invalid"),
        (Invalid("never exported"), "ac6_invalid"),
    ],
)
def test_public_error_and_core_limit(env, monkeypatch, capsys, error, reason):
    root, path = env
    calls = []

    def fail(*args):
        assert calls == [(run.resource.RLIMIT_CORE, (0, 0))]
        raise error

    monkeypatch.setattr(run.resource, "setrlimit", lambda *args: calls.append(args))
    monkeypatch.setattr(run, "run", fail)
    assert run.main([str(root), path.stem]) == 2
    assert calls == [(run.resource.RLIMIT_CORE, (0, 0))]
    assert capsys.readouterr() == ("", reason + "\n")
    assert not path.exists()
