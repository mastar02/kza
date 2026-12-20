"""FT63-R. Artifacts and scripted test inputs only, no live runtime."""

from pathlib import Path
import subprocess

import pytest

import delivery_echo_run as run
from experiment import Invalid
from hybrid_run import encode, sha
import test_delivery_echo_receipts as rig

matrix = rig.matrix


def _fixture(matrix, goal="f02", model="silent"):
    case, p, row = rig._attempt(matrix, goal, model=model)
    item = {
        k: v for k, v in p.items() if k not in ("schema", "model", "initial", "key")
    }
    item["trace"] = dict(live_reread="none", unrepresentable=[])
    before = dict(condition=dict(model="silent", initial=p["initial"], id=case["id"]))
    return case, item, before, p, row


@pytest.mark.parametrize("model", run.MODELS)
def test_evidence_bound_and_ordered(matrix, model):
    cases, rows, posts = {}, {}, []
    for i in range(1, 13):
        case, item, before, p, row = _fixture(matrix, f"f{i:02d}", model)
        key = case["id"]
        payload = run.payload(case, before, item, model)
        assert encode(payload) == encode(p)
        cases[key] = case
        rows[key] = payload
        posts.append(encode(row))
    assert len(cases) == 12
    assert run._batch(list(rows.values())) == b"".join(encode(p) for p in rows.values())
    out = run.evaluate(b"".join(posts), cases, rows)
    assert list(out) == list(rows)
    assert sum(r["hit"] for r in out.values()) == 11
    assert sum(r["time_quiet"] for r in out.values()) == 1
    assert not any(r["accidental"] for r in out.values())
    for raw in (posts[::-1], posts[:-1], posts + [posts[-1]], [posts[0], *posts[:-1]]):
        with pytest.raises(Invalid):
            run.evaluate(b"".join(raw), cases, rows)


def test_pilot_excludes_unpublished_unrepresentable_and_validation():
    cases = {
        i: dict(split="tune" if i < 7 else "holdout", cohort="control")
        for i in range(10)
    }
    items = {
        i: dict(
            kind=1 if i < 4 else 5,
            leading_speech_cut=i >= 6,
            trace=dict(unrepresentable=[], live_reread="none"),
        )
        for i in cases
    }
    items[0] = None
    assert run.selected(cases, items, True) == [1, 2, 4, 5, 6]
    assert run.selected(cases, items, False) == list(range(1, 10))
    items[9]["trace"]["unrepresentable"] = ["missing"]
    for pilot in (True, False):
        with pytest.raises(Invalid):
            run.selected(cases, items, pilot)


def test_rejects_extra_headers_and_missing_reads(matrix):
    case, item, before, p, row = _fixture(matrix)
    for body in (
        dict(item, reads=[]),
        dict(item, trace=dict(unrepresentable=["x"])),
        dict(item, label="wrong"),
    ):
        with pytest.raises(Invalid):
            run.payload(case, before, body, "silent")
    with pytest.raises(Invalid):
        run.payload(
            case,
            dict(condition=dict(before["condition"], model="turn_on")),
            item,
            "silent",
        )
    with pytest.raises(Invalid):
        run.payload(case, before, item, "bad")
    # Adopt the exact byte limits used by the Rust parser.
    p = run.payload(
        case,
        before,
        dict(item, shadow="ñ" * 4096, reads=[dict(item["reads"][0], text="x" * 4096)]),
        "silent",
    )
    assert p["shadow"] == "ñ" * 4096
    for body in ([], [p, p], [dict(p, extra="!" * run.LINE)]):
        with pytest.raises(Invalid):
            run._batch(body)


def test_no_missing_duplicate_or_loosely_bound_json(matrix):
    case, item, before, p, row = _fixture(matrix)
    key = case["id"]
    line = encode(row)
    for raw in (
        b"",
        b"{}\n",
        b"null\n",
        b"\n",
        line.rstrip(),
        line + b"\n",
        line.replace(b"\n", b"\r\n"),
        b'{"key":"x",' + line[1:],
        encode(dict(row, input_sha256=sha(encode(p)))),
        encode(dict(row, key="a" * 64)),
        b'{"x":NaN}\n',
        b"x" * run.LINE + b"\n",
    ):
        with pytest.raises(Invalid):
            run.evaluate(raw, {key: case}, {key: p})


@pytest.fixture
def private(tmp_path):
    tmp_path = tmp_path.resolve()
    tmp_path.chmod(0o700)
    return tmp_path


def test_closed_environment_and_temporary_wires(monkeypatch, private):
    monkeypatch.setenv("NEXA_TEST", "not-a-service")
    monkeypatch.setenv("HA_TEST", "not-a-service")
    monkeypatch.setenv("KZA_TEST", "not-a-service")
    binary = private / "binary"
    binary.touch(mode=0o700)
    stamp = run.runner._stamp(binary)
    body = b"{}\n"

    def mock(argv, **kw):
        assert argv == [
            str(binary),
            "--exact",
            run.TEST,
            "--ignored",
            "--quiet",
            "--test-threads=1",
        ]
        env = kw["env"]
        assert set(env) == {
            "PATH",
            "LC_ALL",
            "CUDA_VISIBLE_DEVICES",
            "NEXA_LAB_ECHO63",
            "NEXA_LAB_ECHO63_OUT",
        }
        assert kw["stdin"] == subprocess.DEVNULL and kw["timeout"] < 1000
        assert kw["capture_output"] and kw["umask"] == 0o077
        start = Path(env["NEXA_LAB_ECHO63"])
        finish = Path(env["NEXA_LAB_ECHO63_OUT"])
        assert start.parent == finish.parent and start.parent.parent == private
        assert run.stage.locked(start) == body
        run.stage.publish(finish, b"test\n")
        return subprocess.CompletedProcess(
            argv,
            0,
            b"test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 52 filtered out; finished in 0.32s\n",
            b"",
        )

    monkeypatch.setattr(run.subprocess, "run", mock)
    assert run.execute(private, binary, stamp, body) == b"test\n"
    assert list(private.iterdir()) == [binary]

    def fail(argv, **kw):
        proc = mock(argv, **kw)
        proc.stderr = b"private"
        return proc

    monkeypatch.setattr(run.subprocess, "run", fail)
    with pytest.raises(Invalid, match="ft63_runner"):
        run.execute(private, binary, stamp, body)
    assert list(private.iterdir()) == [binary]


@pytest.mark.parametrize("pilot", [True, False])
def test_verify_reconstructs_and_rejects_substitution(monkeypatch, private, pilot):
    def produce(root, binary, pin, mode, cached):
        assert mode == pilot
        files = {n: b"{}\n" for _, _, n in run.series(mode)}
        files[run.TABLE] = encode({"all": 1})
        files[run.INDEX] = encode(
            dict(pilot=mode, outputs={k: sha(b) for k, b in files.items()})
        )
        assert cached is None or files == cached
        return files

    monkeypatch.setattr(run, "_files", produce)
    args = private, private / "dir", "f" * 64
    seal = run.run(*args, pilot=pilot)
    folder = next(private.iterdir())
    assert run.run(*args, pilot=pilot, verify=seal) == seal
    with pytest.raises(Invalid):
        run.run(*args, pilot=pilot)
    with pytest.raises(Invalid):
        run.run(*args, pilot=pilot, verify="0" * 64)
    with pytest.raises(Invalid):
        run._saved(folder, not pilot, seal)
    extra = folder / "extra"
    extra.touch(mode=0o600)
    with pytest.raises(Invalid):
        run.run(*args, pilot=pilot, verify=seal)
    extra.unlink()
    (folder / run.TABLE).write_bytes(encode({"all": 0}))
    with pytest.raises(Invalid):
        run.run(*args, pilot=pilot, verify=seal)


def test_pilot_end_to_end_checks_both_directions(monkeypatch, private, matrix):
    cases, items, baseline, out = {}, {}, {}, {}
    for goal in ("f02", "f01"):
        case, item, before, p, row = _fixture(matrix, goal)
        k = case["id"]
        cases[k] = dict(case, split="tune")
        items[k] = item
        baseline[k] = before
        out[p["key"]] = row
    monkeypatch.setattr(run, "_load", lambda root: (cases, {}, baseline, items))
    monkeypatch.setattr(run, "_target", lambda *_: ({"git": "g"}, 42))
    orders = []

    def mock(root, binary, stamp, body):
        keys = [run.stage.record(line, "json")["key"] for line in body.splitlines()]
        orders.append(keys)
        return b"".join(encode(out[key]) for key in keys)

    monkeypatch.setattr(run, "execute", mock)
    args = private, private / "fake", "0" * 64
    seal = run.run(*args, pilot=True)
    assert orders == [list(out), list(out)[::-1]]
    files = run._saved(private / "ft63-pilot1", True, seal)
    tables = run.stage.record(files[run.TABLE], "table")
    assert tables["discordant"] == 0 and tables["pilot"]["forward"]["hit"] == 2
    assert run.run(*args, pilot=True, verify=seal) == seal
    assert len(orders) == 2


def test_cli_redacts_errors(monkeypatch, capsys):
    def fail(**kw):
        raise RuntimeError("not for output")

    monkeypatch.setattr(run, "run", fail)
    assert run.main([".", "binary", "x"]) == 1
    assert capsys.readouterr() == ("", "")


def test_timeout_removes_private_transfer(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    binary = root / "fake"
    binary.touch(mode=0o700)

    def timeout(*a, **kw):
        raise subprocess.TimeoutExpired("synthetic", kw["timeout"])

    monkeypatch.setattr(run.subprocess, "run", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        run.execute(root, binary, run.runner._stamp(binary), b"{}\n")
    assert list(root.iterdir()) == [binary]
