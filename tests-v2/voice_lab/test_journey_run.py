"""Contract tests of the FJ1-R runner. No audio, GPU, network or house."""

from contextlib import asynccontextmanager
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import journey_asr
import journey_inputs as src
import journey_run as run


def bank(n=81):
    return {
        f"x-{i}": dict(cohort="reference", initial="on_off" if i % 2 else "off_off")
        for i in range(n)
    }


def row(case):
    return dict(
        schema="nexa-synthetic-journey-r1",
        case=case,
        events=[],
        speech=[],
        chunks=[],
        audio={},
        house={},
        history={},
        catalog={},
    )


def registry():
    return dict(
        schema="nexa-synthetic-journey-command-asr-v1",
        warmup={"index": -1, "status": "OK"},
        inflight=0,
        calls=[dict(index=0, status="OK", elapsed_ns=123)],
        counts=dict(ok=1, error=0, cancelled=0, pending=0),
    )


def test_schedule_reverses_full_arm_before_paging():
    cases = bank()
    for order in src.ORDERS:
        options = dict(src.DEFAULTS, order=order)
        a = src.schedule(cases, options)
        b = src.schedule(cases, dict(options, batch=1))
        assert (len(a), len(b)) == (80, 1)
        keys = list(cases)
        assert [v["id"] for v in a + b] == (keys if order == "forward" else keys[::-1])
        assert all(v["initial"] == cases[v["id"]]["initial"] for v in a + b)
        with pytest.raises(Invalid):
            src.schedule(cases, dict(options, batch=2))


def test_wiring_fixed_excluded_and_overrides():
    cases = bank()
    for i, k in enumerate(src.SMOKE):
        cases[k] = dict(initial="on_off", cohort="control" if i == 2 else "reference")
    options = dict(
        src.DEFAULTS,
        arm="wiring",
        initial="off_on",
        scene="tie",
        model="turn_on",
        fault="ignore_first",
    )
    assert src.schedule(cases, options) == [
        dict(id=k, initial="off_on", scene="tie", model="turn_on", fault="ignore_first")
        for k in src.SMOKE
    ]
    cases[src.SMOKE[2]]["cohort"] = "reference"
    with pytest.raises(Invalid):
        src.schedule(cases, options)


@pytest.mark.parametrize(
    "m",
    [
        dict(batch=-1),
        dict(batch=True),
        dict(scene="active"),
        dict(order=None),
        dict(extra=1),
        dict(model="gpu"),
        dict(fault="ignore"),
        dict(initial="ambient"),
        dict(arm="live"),
    ],
)
def test_closed_options(m):
    with pytest.raises(Invalid):
        src.schedule(bank(), dict(src.DEFAULTS, **m))


def test_alignment_uses_whole_entry():
    order = src.schedule(bank(2), src.DEFAULTS)
    obs = [row(o) for o in order]

    def check(data):
        return src.rows(b"".join(encode(x) for x in data), order)

    assert check(obs) == obs
    for bad in (
        [],
        obs[:-1],
        obs[::-1],
        obs * 2,
        [obs[0]] * 2,
        [obs[0], dict(obs[1], case=dict(order[1], scene="tie"))],
        [dict(obs[0], schema="older"), obs[1]],
        [obs[0], dict(obs[1], audio=None)],
    ):
        with pytest.raises(Invalid):
            check(bad)


def test_receipts_complete_and_accounted():
    good = registry()
    run.check_calls(good)
    for bad in (
        dict(inflight=1),
        dict(calls=[]),
        dict(counts=dict(good["counts"], cancelled=1)),
        dict(warmup=good["calls"][0]),
        dict(schema="old"),
    ):
        with pytest.raises(Invalid):
            run.check_calls({**good, **bad})
    for bad in (
        dict(index=False),
        dict(index=1),
        dict(elapsed_ns=-1),
        dict(status="PENDING"),
    ):
        with pytest.raises(Invalid):
            run.check_calls(dict(good, calls=[dict(good["calls"][0], **bad)]))
    run.check_calls(
        dict(
            good,
            calls=[*good["calls"], dict(index=1, status="CANCELLED", elapsed_ns=0)],
            counts=dict(good["counts"], cancelled=1),
        )
    )


def test_environment_no_external_target(monkeypatch):
    monkeypatch.setenv("SECRET", "canary")
    env = src.environment(Path("/lab"), Path("/local"), "1" * 64)
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert "SECRET" not in env and "HOME" not in env
    assert env["NEXA_FJ_RUN"] == "/local" and env["ORT_DYLIB_PATH"].startswith("/lab/")


@pytest.fixture
def fake(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    wt = root / "wt"
    binary = wt / "target/release/deps" / ("voice_lab-" + "1" * 16)
    binary.parent.mkdir(mode=0o700, parents=True)
    opts = dict(src.DEFAULTS)
    cases = bank(2)
    order = src.schedule(cases, opts)
    raw = b"".join(encode(row(o)) for o in order)
    script = (
        b"""#!/bin/sh
set -eu
test "$1" = '--ignored'
test "$2" = '--exact'
test "$3" = 'journey::live_synthetic_house'
test "$NEXA_FJ_RUN" = "$PWD"
test -f input.json
umask 077
cat > receipts.jsonl <<'OBS'
"""
        + raw
        + b"""OBS
echo canary
echo 'test result: ok. 1 passed; 0 failed;'
"""
    )
    binary.write_bytes(script)
    binary.chmod(0o700)
    git = "a" * 40

    def identity(w, *args):
        assert w == wt
        return {
            ("rev-parse", "HEAD"): git,
            ("status", "--porcelain", "--untracked-files=all"): "",
            ("rev-parse", "--show-toplevel"): str(wt),
        }[args]

    monkeypatch.setattr(src, "git", identity)
    monkeypatch.setattr(src, "native_assets", lambda _: src.ASSETS)
    monkeypatch.setattr(src, "bank", lambda _: cases)
    monkeypatch.setattr(run, "source", lambda: dict(git="b" * 40))

    @asynccontextmanager
    async def serve(r, path):
        assert r == root and not list(path.iterdir())
        yield SimpleNamespace(snapshot=registry)

    monkeypatch.setattr(journey_asr, "serve", serve)
    return root, root / "fj1-unit", wt, binary, git, sha(script), opts


def test_pinned_release_file(fake):
    root, out, wt, binary, git, pin, opts = fake
    assert src.target(wt, binary, git, pin)["test"] == src.TEST
    for path, ref, digest in (
        (binary, "c" * 40, pin),
        (binary, git, "0" * 64),
        (root / "bad", git, pin),
    ):
        with pytest.raises(Invalid):
            src.target(wt, path, ref, digest)
    alt = binary.with_name("voice_lab-" + "2" * 16)
    alt.symlink_to(binary)
    with pytest.raises(Invalid):
        src.target(wt, alt, git, pin)
    binary.chmod(0o722)
    with pytest.raises(Invalid):
        src.target(wt, binary, git, pin)


@pytest.mark.asyncio
async def test_transaction(fake, capsys):
    root, out, *_ = fake
    assert len(await run.run(*fake, preflight=True)) == 64
    assert not out.exists()
    seal = await run.run(*fake)
    assert not any(capsys.readouterr())
    cases, rows, calls, index = run.verified(root, out, seal)
    assert len(cases) == len(rows) == 2 and calls == registry()
    assert index["native"]["wall_ns"] > 0 and index["independent_validation"] is False
    assert all(b"canary" not in f.read_bytes() for f in out.iterdir())
    with pytest.raises(Invalid):
        await run.run(*fake)
    with pytest.raises(Invalid):
        run.verified(root, out, "0" * 64)
    extra = out / "surprise"
    extra.touch()
    with pytest.raises(Invalid):
        run.verified(root, out, seal)
    extra.unlink()
    (out / "receipts.jsonl").write_bytes(b"")
    with pytest.raises(Invalid):
        run.verified(root, out, seal)


@pytest.mark.asyncio
async def test_no_drift_or_output_on_failure(fake, monkeypatch):
    root, out, *_ = fake
    calls = iter(("a" * 40, "b" * 40))
    monkeypatch.setattr(run, "source", lambda: dict(git=next(calls)))
    with pytest.raises(Invalid, match="fj_changed"):
        await run.run(*fake)
    assert not os.path.lexists(out)
