"""Synthetic fixtures. FT63 already exercises the isolated process and Rust wire."""

import pytest

import delivery_repeat as repeat
from experiment import Invalid
from hybrid_run import encode, sha

echo = repeat.echo
REV = "d" * 40
PIN = "f" * 64


@pytest.fixture
def run(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    binary = root / "binary"
    live = dict(git=REV, binary=PIN, test=echo.TEST)
    calls = []
    changes = {}

    def target(file, pin):
        assert file == binary and pin == PIN
        return dict(live), 1

    def files(base, file, pin, pilot, stored):
        assert base == root and target(file, pin) and pilot is False
        calls.append(stored is not None)
        files = {name: encode({"ok": True}) for _, _, name in echo.series(False)}
        files[echo.TABLE] = encode({"all": 312})
        index = dict(
            schema="ft63-run-v1",
            inputs={n: sha(encode(n)) for _, _, n in echo.series(False)},
            order="9" * 64,
            source=dict(live),
            n=312,
            cases=echo.CASES,
            deliveries=echo.INVENTORY,
            pilot=False,
            outputs={k: sha(b) for k, b in files.items()},
        )
        files[echo.INDEX] = encode(index | changes)
        return files

    monkeypatch.setattr(echo, "_target", target)
    monkeypatch.setattr(echo, "_files", files)
    return (root, binary, PIN, REV), calls, changes, live


def test_new_per_revision_and_rebuild_without_execution(run):
    args, calls, changes, live = run
    root = args[0]
    ref = root / "ft63-echo1"
    ref.mkdir(mode=0o700)
    seal = repeat.run(*args)
    assert not list(ref.iterdir())
    path = repeat.folder(root, REV)
    assert path == root / ("ft109-echo-" + REV)
    assert repeat.run(*args, verify=seal) == seal
    for code in (None, "", "0" * 64):
        with pytest.raises(Invalid):
            repeat.run(*args, verify=code)
    assert calls == [False, True]
    changes["extra"] = 1
    with pytest.raises(Invalid, match="ft109_identity"):
        repeat.run(*args, verify=seal)
    changes.clear()
    live["git"] = "a" * 40
    new = (*args[:-1], live["git"])
    other = repeat.run(*new)
    assert other != seal
    with pytest.raises(Invalid):
        repeat.run(*new, verify=seal)
    live["git"] = REV
    (path / echo.TABLE).write_bytes(b"{}\n")
    with pytest.raises(Invalid):
        repeat.run(*args, verify=seal)


@pytest.mark.parametrize(
    "revision", [None, False, "", "../", REV[:39], REV.upper(), "0" * 40]
)
def test_only_exact_clean_revision(run, revision):
    args, calls, _, _ = run
    with pytest.raises(Invalid):
        repeat.run(*args[:-1], revision)
    assert not calls and not list(args[0].iterdir())


@pytest.mark.parametrize(
    "delta",
    [
        dict(source=dict(git=REV, binary=PIN, test="other")),
        dict(source=dict(git=REV, binary="a" * 64, test=echo.TEST)),
        dict(source=dict(git="b" * 40, binary=PIN, test=echo.TEST)),
        dict(n=311),
        dict(n=312.0),
        dict(extra=True),
        dict(outputs={}),
        dict(cases="f" * 64),
        dict(deliveries="e" * 64),
        dict(pilot=0),
    ],
)
def test_no_publication_with_mismatched_manifest(run, delta):
    args, _, changes, _ = run
    changes.update(delta)
    with pytest.raises(Invalid, match="ft109_identity"):
        repeat.run(*args)
    assert not list(args[0].iterdir())


def test_stale_target_stamp(run, monkeypatch):
    args, calls, _, live = run
    monkeypatch.setattr(echo, "_target", lambda *a: (dict(live), len(calls)))
    with pytest.raises(Invalid, match="ft109_identity"):
        repeat.run(*args)
    assert not list(args[0].iterdir())


def test_failure_while_checking_seals_precedes_publication(run, monkeypatch):
    args, _, _, _ = run

    def fail(folder, *args):
        assert (folder / echo.INDEX).is_file()
        raise Invalid("unreadable")

    monkeypatch.setattr(echo, "_saved", fail)
    with pytest.raises(Invalid, match="unreadable"):
        repeat.run(*args)
    assert not list(args[0].iterdir())


@pytest.mark.parametrize("error,code", [(KeyboardInterrupt, 130), (OSError, 2)])
def test_cli_separates_interrupts_and_unexpected_errors(
    run, monkeypatch, capsys, error, code
):
    args, _, _, _ = run

    def fail(*args):
        raise error("sensitive")

    monkeypatch.setattr(echo, "_target", fail)
    assert repeat.main(list(map(str, args))) == code
    assert capsys.readouterr() == ("", "ft109_error\n" if code == 2 else "")


def test_cli_rejects_silently(run, capsys):
    args, _, _, _ = run
    argv = list(map(str, args))
    assert repeat.main(argv) == 0
    seal = capsys.readouterr().out.strip()
    assert len(seal) == 64
    assert repeat.main(argv + ["--verify", seal]) == 0
    assert capsys.readouterr().out.strip() == seal
    assert repeat.main(argv + ["--verify", "untrusted"]) == 1
    assert capsys.readouterr() == ("", "")
