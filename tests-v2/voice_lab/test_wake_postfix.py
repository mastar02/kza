"""WE5. Exercise the reader without opening a bank or starting any model."""

import json
from pathlib import Path
import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import wake_postfix as cli


CASES = {"a": {"sha256": "A"}, "b": {"sha256": "B"}}
A = encode(dict(id="a", first=1))
B = encode(dict(id="b", first=None))


def test_parity_also_requires_original_keys_in_order():
    rows = dict(cli.rows(A + B, B + A, CASES))
    assert list(rows) == ["a", "b"]
    assert rows["b"]["first"] is None


@pytest.mark.parametrize(
    "fwd,rev",
    [
        (A, A),
        (A + B, A + B),
        (B + A, A + B),
        (B + B, B + B),
        (A + B, B + A.replace(b"1", b"true")),
        (A + B, B + A[:-1]),
        (A + B, B + A + b"\n"),
        (B, B + A),
        (A + B + A, A + B + A),
    ],
)
def test_neither_valid_pairs_nor_python_equality_hide_changed_tapes(fwd, rev):
    with pytest.raises(Invalid):
        list(cli.rows(fwd, rev, CASES))


@pytest.mark.parametrize(
    "row",
    [
        b'{"id":"a","id":"a"}\n',
        b'{"id":"a","n":1e999}\n',
        b'{"id":"a","x":NaN}\n',
        b'{"id":"a"}\r\n',
        b'{"id": "a"}\n',
        b'{"id":"\\u0061"}\n',
        b'{"id":"a","n":-0}\n',
        b'{"id":"a","n":"\xff"}\n',
        b'{"id":"a","n":"' + b"x" * 32768 + b'"}\n',
    ],
)
def test_duplicate_keys_and_noncanonical_records_cannot_hide_in_both_directions(row):
    with pytest.raises(Invalid):
        list(cli.rows(row + B, B + row, CASES))


@pytest.fixture
def lab(tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    monkeypatch.setattr(cli, "source", lambda: dict(producer=cli.NATIVE))
    monkeypatch.setattr(
        cli,
        "inventory",
        lambda root: (
            CASES,
            {"a": 10, "b": 20},
            {"cache": "verified"},
        ),
    )

    def archive(path, name, seal):
        assert (path, name, seal) == (
            tmp_path / cli.bank.NATIVE,
            cli.bank.BANK + ".json",
            "verified",
        )
        return {"waves": [0, 1]}

    def wave(path, name, pin):
        assert path == tmp_path / cli.bank.BANK
        assert name == pin.lower() + ".wav"
        return bytes(44) + pin.encode()

    def validate(row, case, event, record, raw):
        assert row["id"].upper() == case["sha256"] == raw.decode()
        assert ("ab"[record], record * 10 + 10) == (row["id"], event)
        return row["first"]

    monkeypatch.setattr(cli.bank.cache, "_archive", archive)
    monkeypatch.setattr(cli.bank.cache, "read", wave)
    monkeypatch.setattr(cli.events, "validate", validate)
    monkeypatch.setattr(cli.events, "summarize", lambda waves: dict(checked=waves))
    for name, content in (("forward", A + B), ("reverse", B + A)):
        p = tmp_path / f"we5-x-{name}.jsonl"
        p.write_bytes(content)
        p.chmod(0o600)
    return tmp_path, "x", sha(A + B), sha(B + A)


def test_recompute_against_ordered_cache_and_private_output(lab):
    root = lab[0]
    digest = cli.execute(*lab)
    path = root / "we5-score-x" / "index.json"
    raw = path.read_bytes()
    assert sha(raw) == digest == cli.execute(*lab, verify=digest)
    z = json.loads(raw)
    assert z["summary"] == {"checked": {"a": 1, "b": None}}
    assert set(z["traces"].values()) == set(lab[2:])
    assert z["synthetic_only"] and z["acoustic_crossings_measured"]
    assert not any(
        z[k]
        for k in (
            "independent_validation",
            "detection_measured",
            "production_authorized_by_report",
            "physical_actions_measured",
        )
    )
    with pytest.raises(Invalid):
        cli.execute(*lab)
    with pytest.raises(Invalid):
        cli.execute(*lab, verify="f" * 64)
    path.write_bytes(raw + b" ")
    with pytest.raises(Invalid):
        cli.execute(*lab, verify=digest)


@pytest.mark.parametrize(
    "mode", ["write", "inventory", "origin", "unlink", "report", "external", "alias"]
)
def test_reject_modification_during_comparison(lab, mode, monkeypatch):
    root = lab[0]
    trace = root / "we5-x-reverse.jsonl"
    target = root / "we5-score-x"

    def mutate(*args, **kwargs):
        if mode == "write":
            trace.write_bytes(b"")
        elif mode == "inventory":
            monkeypatch.setattr(cli, "inventory", lambda root: (CASES, {}, {}))
        elif mode == "origin":
            monkeypatch.setattr(cli, "source", lambda: dict(producer="different"))
        elif mode == "unlink":
            trace.unlink()
        elif mode == "alias":
            (root / "copy").hardlink_to(trace)
        elif mode == "external":
            trace.chmod(0o644)
        else:
            target.mkdir(mode=0o700)
        return {}

    monkeypatch.setattr(cli, "analyze", mutate)
    with pytest.raises((Invalid, OSError)):
        cli.execute(*lab)
    assert not (target / "index.json").exists()


@pytest.mark.parametrize("label", ["../x", "X", "", "0" * 25, "a.b", "-n"])
def test_console_never_emits_input_text(lab, label, capsys):
    assert cli.main([str(lab[0]), label, *lab[2:]]) == 1
    assert capsys.readouterr() == ("", "")
    assert not (Path(lab[0]) / "we5-score-x").exists()
