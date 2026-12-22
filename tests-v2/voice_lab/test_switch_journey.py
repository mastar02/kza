"""IN614-R with synthetic manifests, a disposable libtest double and no models."""

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import journey_asr
import switch_journey as runner
import test_journey_join as rpc
import test_journey_run as fake
import test_switch_challenge_bank as toy

lab, synthetic, mini = toy.lab, toy.synthetic, toy.mini
TEST = "journey::live_synthetic_switch"
WIRE = "nexa-synthetic-journey-in614-r1"


@pytest.fixture
def roster(monkeypatch):
    slots = {c["id"]: c for c in runner.bank.grid()}
    monkeypatch.setattr(runner, "BANK", sha(b"".join(map(encode, slots.values()))))
    return slots


def test_pinned_grid_and_pilot_on_physical_synthetic_bank(mini, monkeypatch):
    pin = runner.bank.freeze(mini.root, mini.out)
    slots = runner.bank.load(mini.root, mini.out, pin)
    monkeypatch.setattr(runner, "BANK", pin)
    blocks = [runner.calendar(slots, i) for i in range(16)]
    assert all(len(b) == 24 for b in blocks)
    scheduled = [v for b in blocks for v in b]
    assert [v["id"] for v in scheduled] == list(slots)
    for i, c in enumerate(scheduled):
        assert c == dict(
            id=list(slots)[i],
            scene="solo",
            fault="none",
            model="silent",
            initial="off_off" if i // 4 % 4 == 2 else "on_off",
        )
    pilot = runner.calendar(slots, 16)
    assert [v["id"] for v in pilot] == [f"tune-60-{i:03d}-0" for i in range(4)]
    assert pilot == scheduled[:16:4]
    assert all(slots[v["id"]]["request"] for v in pilot)
    (mini.out / (scheduled[-1]["id"] + ".wav")).write_bytes(b"bad")
    with pytest.raises(Invalid):
        runner.bank.load(mini.root, mini.out, pin)


@pytest.mark.parametrize("block", [-1, 17, True, 0.0, "0", None])
def test_only_integer_blocks(roster, block):
    with pytest.raises(Invalid, match="^in614r_block$"):
        runner.calendar(roster, block)


def test_schedule_is_bound_to_even_the_unselected_slots(roster):
    key = next(reversed(roster))
    with pytest.raises(Invalid, match="^in614r_bank$"):
        runner.calendar(dict(reversed(roster.items())), 16)
    roster[key]["item"] = 0
    with pytest.raises(Invalid, match="^in614r_bank$"):
        runner.calendar(roster, 16)
    roster.pop(key)
    with pytest.raises(Invalid, match="^in614r_bank$"):
        runner.calendar(roster, 16)


def _publish(path, data):
    path.write_bytes(data)
    path.chmod(0o600)
    return sha(data)


@pytest.fixture
def trial(tmp_path, roster, monkeypatch, request):
    root = tmp_path.resolve()
    root.chmod(0o700)
    manifest = root / runner.FOLDER / "manifest.jsonl"
    manifest.parent.mkdir(mode=0o700)
    _publish(manifest, b"".join(map(encode, roster.values())))
    monkeypatch.setattr(runner, "PLAN", _publish(root / "in614.plan", b"test plan\n"))
    wt = root / "checkout"
    binary = wt / "target/release/deps/voice_lab-0123456789abcdef"
    binary.parent.mkdir(parents=True)
    rev = "a" * 40
    block = getattr(request, "param", 16)
    order = runner.calendar(roster, block)
    rows = [dict(fake.row(c), schema=WIRE) for c in order]
    rows[-1]["events"] = [rpc.begin(), rpc.answer()]
    script = (
        b"""#!/bin/sh
set -eu
umask 077
test "$1" = --ignored
test "$2" = --exact
test "$3" = journey::live_synthetic_switch
test -z "$CUDA_VISIBLE_DEVICES"
test -z "${HOME-}"
if [ "$4" = --list ]; then
    test "$5" = --format
    test "$6" = terse
    test -z "${NEXA_FJ_ROOT-}"
    echo "$3: test"
    exit 0
fi
test "$4" = --test-threads=1
test "$5" = --nocapture
test "$NEXA_FJ_RUN" = "$PWD"
test -f "$NEXA_FJ_ROOT/in614.plan"
test -f input.json
test "$NEXA_FJ_PIN" = """
        + sha(encode(order)).encode()
        + b"""
cat > receipts.jsonl <<'END'
"""
        + b"".join(map(encode, rows))
        + b"""END
echo 'test result: ok. 1 passed; 0 failed;'
"""
    )
    binary.write_bytes(script)
    binary.chmod(0o700)
    out = root / "in614r-trial"
    args = (root, out, wt, binary, rev, sha(script), block)
    native = [
        "--wt",
        str(wt),
        "--binary",
        str(binary),
        "--revision",
        rev,
        "--pin",
        args[5],
        "--block",
        str(block),
    ]
    state = SimpleNamespace(
        root=root,
        out=out,
        args=args,
        roster=roster,
        binary=binary,
        cli=[str(root), str(out), *native],
        rows=rows,
        served=0,
        loads=0,
        late=False,
    )

    def git(w, *args):
        assert w == wt != runner.exp.ROOT
        return {
            ("rev-parse", "HEAD"): rev,
            ("status", "--porcelain", "--untracked-files=all"): "",
            ("rev-parse", "--show-toplevel"): str(wt),
        }[args]

    def producer():
        source = fake.source()
        source["journey"]["journey_child.py"] = "9" * 64
        return source

    def load(base, folder, pin):
        assert base == root and folder == root / "in614-bank-a" and pin == runner.BANK
        state.loads += 1
        return deepcopy(roster)

    @asynccontextmanager
    async def serve(base, runtime):
        assert base == root and not list(runtime.iterdir())
        state.served += 1
        calls = fake.registry()
        yield SimpleNamespace(snapshot=lambda: deepcopy(calls))
        if state.late:
            calls["load_ns"] += 1

    monkeypatch.setattr(runner.src, "git", git)
    monkeypatch.setattr(runner.src, "native_assets", lambda _: runner.src.ASSETS)
    monkeypatch.setattr(runner.fj, "source", producer)
    monkeypatch.setattr(runner.bank, "load", load)
    monkeypatch.setattr(journey_asr, "serve", serve)
    return state


@pytest.mark.parametrize("trial", [0, 15, 16], indirect=True)
def test_exact_cli_child_and_reopen_after_binary_rotation(trial, monkeypatch, capsys):
    t = trial
    assert runner.main([*t.cli, "--preflight"]) == 0
    preflight = capsys.readouterr().out.strip()
    assert runner.provenance.digest(preflight)
    assert not t.out.exists() and not t.served
    assert runner.main(t.cli) == 0
    pin = capsys.readouterr().out.strip()
    assert t.served == 1 and t.loads == 3
    assert pin != preflight and pin == sha((t.out / "index.json").read_bytes())
    assert {p.name for p in t.out.iterdir()} == {
        "receipts.jsonl",
        "asr.json",
        "index.json",
    }
    with pytest.raises(Invalid, match="^in614r_new$"):
        asyncio.run(runner.run(*t.args))
    t.binary.unlink()
    monkeypatch.setattr(journey_asr, "serve", None)
    monkeypatch.setattr(runner.fj, "source", None)
    monkeypatch.setattr(runner.src, "git", None)
    monkeypatch.setattr(runner.src, "native_assets", None)
    rows, reads, idx = runner.verified(t.root, t.out, pin, t.roster)
    assert t.loads == 3 and rows == t.rows and reads == fake.registry()
    assert idx["block"] == t.args[-1] and idx["cases"] == len(rows)
    assert idx["source"]["git"] != idx["binary"]["git"] == t.args[4]
    assert idx["binary"]["test"] == TEST and idx["binary"]["sha256"] == t.args[5]
    assert all(r["schema"] == WIRE for r in rows)
    assert (
        sha(encode({k: v for k, v in idx.items() if k not in ("native", "files")}))
        == preflight
    )
    assert runner.main(t.cli[:2] + ["--verify", pin]) == 0
    assert capsys.readouterr() == (pin + "\n", "")
    assert t.loads == 4
    with pytest.raises(Invalid):
        runner.verified(t.root, t.out, preflight)


@pytest.mark.parametrize(
    "bad",
    [
        "wire",
        "order",
        "case",
        "chunk",
        "call",
        "asr",
        "binary",
        "driver",
        "timing",
        "bank",
        "plan",
        "block",
        "files",
        "promotion",
    ],
)
def test_resealed_incompatible_receipts_are_rejected(trial, bad):
    t = trial
    pin = asyncio.run(runner.run(*t.args))
    rows, reads, idx = runner.verified(t.root, t.out, pin)
    if bad == "wire":
        rows[-1]["schema"] = runner.src.SCHEMA
    elif bad == "order":
        rows.reverse()
    elif bad == "case":
        rows[-1]["case"]["initial"] = "off_off"
    elif bad == "chunk":
        rows[-1]["chunks"] = [{}]
    elif bad == "call":
        reads["calls"][0]["pcm_sha256"] = "4" * 64
    elif bad == "asr":
        reads["identity"]["language"] = "en"
    elif bad == "binary":
        idx["binary"]["test"] = runner.src.TEST
    elif bad == "driver":
        idx["driver"].pop("switch_journey.py")
    elif bad == "timing":
        idx["native"]["wall_ns"] = True
    elif bad in ("bank", "plan"):
        idx[bad] = "0" * 64
    elif bad == "block":
        idx["block"] = False
    elif bad == "promotion":
        idx["production_authorized_by_report"] = True
    raw = b"".join(map(encode, rows))
    idx["files"]["receipts.jsonl"] = _publish(t.out / "receipts.jsonl", raw)
    idx["files"]["asr.json"] = _publish(t.out / "asr.json", encode(reads))
    if bad == "files":
        (t.out / "extra").touch()
    resealed = _publish(t.out / "index.json", encode(idx))
    with pytest.raises(Invalid):
        runner.verified(t.root, t.out, resealed)


@pytest.mark.parametrize(
    "bad", ["late", "drift", "listing", "plan", "assets", "changed", "unauthorized"]
)
def test_no_publication_when_acquisition_is_not_attested(trial, monkeypatch, bad):
    t = trial
    args = list(t.args)
    if bad == "late":
        t.late = True
    elif bad == "drift":
        prior = runner._measure

        async def mutate(*arguments):
            measured = await prior(*arguments)
            t.binary.write_bytes(t.binary.read_bytes())
            return measured

        monkeypatch.setattr(runner, "_measure", mutate)
    elif bad == "listing":
        data = t.binary.read_bytes().replace(
            b'echo "$3: test"', b'echo "another: test"'
        )
        t.binary.write_bytes(data)
        args[5] = sha(data)
    elif bad == "plan":
        (t.root / "in614.plan").write_bytes(b"other")
    elif bad == "assets":
        monkeypatch.setattr(runner.src, "native_assets", lambda _: "1" * 64)
    elif bad == "changed":
        args[5] = "0" * 64
    else:
        args[4] = "HEAD"
    with pytest.raises(Invalid):
        asyncio.run(runner.run(*args))
    assert t.served == int(bad in ("late", "drift"))
    assert not t.out.exists()


def test_no_other_wire_or_unexpected_size_can_use_the_switch_bridge():
    for n in (1, 5, 23, 25, True, 4.0):
        with pytest.raises(Invalid, match="^fj_batch$"):
            asyncio.run(runner.child.switch(None, None, None, n))
    with pytest.raises(Invalid, match="^fj_binary$"):
        asyncio.run(runner.child.native(None, None, None, 4, test=TEST))
    with pytest.raises(Invalid, match="^fj_binary$"):
        asyncio.run(runner.child._spawn(None, None, None, 4, TEST + "_other"))


def test_cli_rejects_cross_modes_and_never_echoes_data(trial, capsys):
    for args in (
        trial.cli[:2],
        trial.cli[:-2],
        trial.cli + ["--verify", "0" * 64],
        trial.cli + ["--block=0"],
        trial.cli + ["--pin", trial.args[5]],
        trial.cli + ["--preflight", "--preflight"],
        trial.cli[:2] + ["--verify", "PRIVATE_CANARY"],
    ):
        assert runner.main(args) == 2
        assert capsys.readouterr() == ("", "IN614-R invalid\n")
    assert not trial.out.exists() and not trial.served


def test_no_reuse_of_untrusted_output_at_installation(trial, monkeypatch):
    publish = runner.storage.publish

    def replace(path, data):
        if path.name == "asr.json":
            data = encode({"changed": True})
        publish(path, data)

    monkeypatch.setattr(runner.storage, "publish", replace)
    with pytest.raises(Invalid, match="^in614r_origin$"):
        asyncio.run(runner.run(*trial.args))
    assert not trial.out.exists() and not list(trial.root.glob(".ac7-*"))


def test_staged_cancellation_leaves_no_partial_block(trial, monkeypatch):
    reopen = runner._reopen

    def stop(*args):
        reopened = reopen(*args)
        asyncio.current_task().cancel()
        return reopened

    monkeypatch.setattr(runner, "_reopen", stop)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(runner.run(*trial.args))
    assert not trial.out.exists() and not list(trial.root.glob(".ac7-*"))
