"""WT453: run the sealed comparison against invented FT63 inputs and replies."""

from contextlib import nullcontext
import json
from pathlib import Path

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import test_verifier_wire as rig
import verifier_replay as driver

campaign = rig.campaign
source = rig.source
matrix = rig.matrix
archive = rig.archive
data = rig.data


@pytest.fixture
def trial(tmp_path, monkeypatch, data, archive):
    root = tmp_path.resolve()
    root.chmod(0o700)
    calls = []
    state = [1, 2, 3]
    monkeypatch.setattr(driver, "N", len(data[0]))
    monkeypatch.setattr(driver, "_origin", lambda: dict(experiment="synthetic"))
    monkeypatch.setattr(driver, "_snapshot", lambda _: list(state))
    monkeypatch.setattr(
        driver, "_load", lambda _: (data, {"secondary": len(data[0])}, {})
    )
    monkeypatch.setattr(
        driver.ft, "_target", lambda wt, n: (Path("ft63"), 81) if n == 81 else None
    )

    def fake(directory, binary, stamp, body):
        name = rig.RUN[len(calls)]
        assert directory == root and binary == Path("ft63") and stamp == 81
        assert sha(body) == archive[1][name]
        calls.append(name)
        return archive[0][name]

    monkeypatch.setattr(driver.ft.echo, "execute", fake)
    return root, calls, state


def test_sealed_replay_requires_no_worker_and_counts_each_command_once(
    trial, archive, monkeypatch
):
    root, calls, _ = trial
    pin = driver.run(root, wt=root)
    folder = root / driver.OUT
    assert calls == list(rig.RUN)
    files = driver._stored(folder, pin)
    table = json.loads(files[driver.INDEX])
    summary = json.loads(files[driver.REPORT])
    assert table["order"] == calls
    assert table["target"] == driver.ft._identity(81)
    assert summary["comparisons"] == archive[2]
    assert summary["inventory"] == {"secondary": 8}
    for name in calls:
        assert table["slots"][name]["receipt"] == sha(archive[0][name])
        assert table["slots"][name]["body"] == archive[1][name]
    for t in (summary, table):
        assert all(t[k] is v for k, v in driver.FLAGS.items())
    with pytest.raises(Invalid):
        driver.run(root, wt=root)
    monkeypatch.setattr(driver.ft, "_target", lambda *_: pytest.fail("unneeded target"))
    assert driver.run(root, verify=pin) == pin
    assert driver._stored(folder, pin) == files
    assert calls == list(rig.RUN)


@pytest.mark.parametrize(
    "change", ["summary", "slot", "order", "witness", "release", "file"]
)
def test_a_self_consistent_checksum_cannot_supply_evidence(trial, change):
    root, calls, _ = trial
    pin = driver.run(root, wt=root)
    folder = root / driver.OUT
    files = driver._stored(folder, pin)
    x = json.loads(files[driver.INDEX])
    if change == "summary":
        s = json.loads(files[driver.REPORT])
        s["evidence_for_release"] = True
        (folder / driver.REPORT).write_bytes(encode(s))
        x["outputs"][driver.REPORT] = sha(encode(s))
    elif change == "slot":
        x["slots"][calls[0]]["binding"] = "a" * 64
    elif change == "order":
        x["order"][:2] = x["order"][:2][::-1]
    elif change == "witness":
        x["inputs"]["witnesses"]["nano"] = "b" * 64
    elif change == "release":
        x["target"]["version"] = 80
    else:
        (folder / "extra").touch(mode=0o600)
    (folder / driver.INDEX).write_bytes(encode(x))
    with pytest.raises(Invalid):
        driver.run(root, verify=sha(encode(x)))
    assert len(calls) == 18


def test_changed_inputs_during_last_batch_prevent_publication(trial, monkeypatch):
    root, calls, state = trial
    original = driver.ft.echo.execute

    def alter(*args):
        raw = original(*args)
        if len(calls) == 18:
            state[-1] += 1
        return raw

    monkeypatch.setattr(driver.ft.echo, "execute", alter)
    with pytest.raises(Invalid, match="wt457_changed"):
        driver.run(root, wt=root)
    assert not (root / driver.OUT).exists()


def test_reject_incomplete_before_first_launch(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    monkeypatch.setattr(
        driver.audio,
        "inventory",
        lambda *_: ({}, {}, {}, dict(absent=90, primary=97, secondary=34)),
    )
    with pytest.raises(Invalid, match="wt457_inventory"):
        driver._load(root)


@pytest.mark.parametrize(
    "options",
    [
        [],
        ["--wt", "a", "--verify", "hash"],
        ["--verify", "bad"],
        ["--wt", "a", "--wt", "b"],
    ],
)
def test_errors_never_print_sensitive_options(tmp_path, capsys, options):
    with (
        pytest.raises(SystemExit)
        if not options or ("--wt" in options and "--verify" in options)
        else nullcontext()
    ):
        assert driver.main([str(tmp_path), *options]) == 2
    result = capsys.readouterr()
    assert not result.out and str(tmp_path) not in result.err
