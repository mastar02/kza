import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import solo_literal as runner
from experiment import Invalid

KEY = ("speech", ("fixture", 1))


def mark(ordinal=0, intent="on", target="here", **extras):
    return runner.encoded(dict(ordinal=ordinal, intent=intent, target=target, **extras))


def test_only_first_text_is_visible_in_rust():
    key = KEY[1]
    row = dict(
        secret="sentinel", reads=[dict(text="después\notra"), dict(text="sentinel")]
    )
    run = SimpleNamespace(reads={key: row})
    items = runner.collect(dict(cur=run, h90=run), {key: row})
    assert len(items) == 3
    assert runner.serialize(items).decode().splitlines() == [
        f'{{"ordinal":{i},"text":"después\\notra"}}' for i in range(3)
    ]


@pytest.mark.parametrize(
    "items",
    [{}, {KEY: b""}, {KEY: None}, {KEY: "á" * 8192}, dict.fromkeys(range(4097), "a")],
)
def test_bad_frame(items):
    with pytest.raises(Invalid):
        runner.serialize(items)


@pytest.mark.parametrize(
    "line",
    [
        mark(1),
        mark(-1),
        mark(0.0),
        mark(False),
        mark(target=None),
        mark(intent="no"),
        mark(target="unknown"),
        mark(intent="room_on"),
        mark(intent="time", target="escritorio"),
        mark(intent="none"),
        mark(extra="data"),
        mark().rstrip(),
        b"{}\n",
        b"",
        mark() + mark(),
        b'{"ordinal":0,"ordinal":0,"intent":"on","target":"here"}\n',
    ],
)
def test_bad_response(line):
    with pytest.raises(Invalid):
        runner.results({KEY: "x"}, line)


def test_only_expected_pairs():
    for intent, valid in runner.TARGETS.items():
        for target in valid:
            assert runner.results({KEY: "x"}, mark(intent=intent, target=target)) == {
                KEY: (intent, target)
            }


def execute(args, env):
    assert args == runner.COMMAND
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    inputs = Path(env["KZA_SOLO_TEXT_INPUT"])
    out = Path(env["KZA_SOLO_TEXT_OUTPUT"])
    assert not out.exists()
    labels = []
    for raw in inputs.read_bytes().splitlines():
        frame = json.loads(raw)
        assert set(frame) == {"text", "ordinal"}
        key = frame["ordinal"]
        labels.append(mark(key, "on" if frame["text"] == "a" else "off"))
    out.write_bytes(b"".join(labels))
    os.chmod(out, 0o600)
    return 0


def test_reverse_and_delete_staging(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.exp, "invoke", execute)
    a = ("cur", ("fixture", 0))
    groups, proof = runner.classify(tmp_path, {KEY: "a", a: "b"})
    assert groups["cur"][a[1]] == ("off", "here")
    assert groups["speech"][KEY[1]] == ("on", "here")
    assert proof["forward"] != proof["reverse"]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "bad",
    [
        "first_corrupt",
        "second_corrupt",
        "permissions",
        "child",
        "input",
        "link",
        "truncated",
        "extra",
    ],
)
def test_bad_batch_never_leaves_readings(tmp_path, monkeypatch, bad):
    def failure(args, env):
        execute(args, env)
        source = Path(env["KZA_SOLO_TEXT_INPUT"])
        path = Path(env["KZA_SOLO_TEXT_OUTPUT"])
        if bad == "child":
            return 1
        if bad == "input":
            source.write_bytes(b"changed")
        if bad == "link":
            os.link(path, path.with_suffix(".extra"))
        if bad == "permissions":
            os.chmod(path, 0o644)
        if bad == "truncated":
            path.write_bytes(b"")
        if bad == "extra":
            path.write_bytes(path.read_bytes() + b" " * 512)
        if bad == "first_corrupt" and path.name.startswith("first"):
            path.write_bytes(mark(intent="off"))
        if bad == "second_corrupt" and path.name.startswith("reverse"):
            path.write_bytes(mark(intent="off"))
        return 0

    monkeypatch.setattr(runner.exp, "invoke", failure)
    with pytest.raises(Invalid):
        runner.classify(tmp_path, {KEY: "a"})
    assert list(tmp_path.iterdir()) == []


def test_external_report_identity_and_no_clobber(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    report = base / "si2-test.json"
    monkeypatch.setattr(runner, "evaluate", lambda *_: b"{}\n")
    runner.run(base, base, report, None)
    pin = runner.exp.digest(report)
    runner.run(base, base, report, pin)
    with pytest.raises(Invalid):
        runner.run(base, base, report, None)
    with pytest.raises(Invalid):
        runner.run(base, base, report, "c" * 64)
    monkeypatch.setattr(runner, "evaluate", lambda *_: b'{"drift":0}\n')
    with pytest.raises(Invalid):
        runner.run(base, base, report, pin)
    assert runner.exp.digest(report) == pin


def test_bound_archive_cannot_change_checkout_or_list(tmp_path, monkeypatch):
    f = tmp_path.resolve() / "report.json"
    monkeypatch.setattr(
        runner.si, "source", lambda: dict(git="current", runners={"a": "b"})
    )
    monkeypatch.setattr(runner, "SOURCES", ())
    data = dict(
        source=dict(git=runner.ORIGIN, runners={"a": "b"}),
        production_authorized_by_report=False,
        synthetic_only=True,
        groups=dict.fromkeys(runner.si.nbest.SPLITS, {}),
    )
    f.write_bytes(runner.encoded(data))
    monkeypatch.setattr(runner, "REPORT", runner.exp.digest(f))
    assert runner.bound_report(f)[1] == data
    data["source"]["git"] = "another"
    f.write_bytes(runner.encoded(data))
    with pytest.raises(Invalid):
        runner.bound_report(f)
    monkeypatch.setattr(runner, "REPORT", runner.exp.digest(f))
    with pytest.raises(Invalid):
        runner.bound_report(f)
