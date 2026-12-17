"""TR1 dispatch isolation. Only synthetic directories and a fake Cargo process."""

import os
from pathlib import Path
import subprocess

import pytest

import profile_execute as job
from experiment import Invalid
from test_profile_stage import OK, _fake_cargo


def _trial(brain):
    job.trial(brain, Path("reads"), Path("out"), "on_off", "silent")


def test_alternating_snapshots_ignore_inherited_target_and_preserve_environment(
    tmp_path, monkeypatch
):
    first = tmp_path.resolve() / "first"
    second = tmp_path.resolve() / "second"
    first.mkdir()
    (second / "target").mkdir(parents=True)
    calls = []

    def capture(argv, *, cwd, env, **kwargs):
        assert argv == job.CARGO
        assert env["CARGO_TARGET_DIR"] == str(cwd / "target")
        assert {"CARGO_BUILD_TARGET_DIR", "CARGO_BUILD_BUILD_DIR"}.isdisjoint(env)
        calls.append((cwd, {k: v for k, v in env.items() if k != "CARGO_TARGET_DIR"}))
        return subprocess.CompletedProcess(argv, 0, OK)

    _fake_cargo(monkeypatch, capture)
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    _trial(first)  # Fresh snapshot: Cargo would create target on first build.
    shared = str(second / "target")
    for key in ("CARGO_TARGET_DIR", "CARGO_BUILD_TARGET_DIR", "CARGO_BUILD_BUILD_DIR"):
        monkeypatch.setenv(key, shared)
    _trial(second)
    _trial(first)
    assert [cwd for cwd, _ in calls] == [first, second, first]
    assert calls[0][1] == calls[1][1] == calls[2][1]
    assert os.environ["CARGO_TARGET_DIR"] == shared


@pytest.mark.parametrize(
    "alias",
    [
        "snapshot",
        "target",
        "dangling",
        "file",
        "tmp",
        "debug",
        "debug/.fingerprint",
        "debug/deps",
        "debug/build",
        "debug/incremental",
    ],
)
def test_no_process_starts_with_a_redirected_build_root(tmp_path, monkeypatch, alias):
    root = tmp_path.resolve()
    other = root / "other"
    other.mkdir()
    brain = root / "brain"
    if alias == "snapshot":
        brain.symlink_to(other, target_is_directory=True)
    else:
        brain.mkdir()
        target = brain / "target"
        if alias == "file":
            target.touch()
        elif alias == "dangling":
            target.symlink_to(other / "missing", target_is_directory=True)
        else:
            link = target if alias == "target" else target / alias
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(other, target_is_directory=True)
    monkeypatch.setattr(
        job.subprocess, "Popen", lambda *a, **k: pytest.fail("launched")
    )
    with pytest.raises(Invalid, match="^ac7_brain$"):
        _trial(brain)
    assert not list(other.iterdir())


def test_warm_snapshot_is_checked_again_before_each_trial(tmp_path, monkeypatch):
    brain = tmp_path.resolve() / "brain"
    target = brain / "target"
    target.mkdir(parents=True)
    events = _fake_cargo(
        monkeypatch, lambda argv, **kwargs: subprocess.CompletedProcess(argv, 0, OK)
    )
    _trial(brain)
    cached = tmp_path.resolve() / "shared"
    target.rename(cached)
    target.symlink_to(cached, target_is_directory=True)
    with pytest.raises(Invalid, match="^ac7_brain$"):
        _trial(brain)
    assert events == ["closed"]
