"""SS120-U. Fabricated BA1 labels and synthetic echo63 receipts only."""

import asyncio
from types import SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import separation_replay as lab
import test_separation_echo as rig

matrix = rig.matrix
grid = rig.grid
inputs = rig.inputs
PIN = sha(b"synthetic asr")


@pytest.fixture
def bundle(inputs, tmp_path, monkeypatch):
    tmp_path.chmod(0o700)
    wt = tmp_path / "fixture"
    wt.mkdir(mode=0o700)
    f = wt / lab.TARGET["path"]
    f.parent.mkdir(parents=True)
    f.write_bytes(b"synthetic, never executed")
    f.chmod(0o700)
    monkeypatch.setattr(lab, "TARGET", dict(lab.TARGET, binary=sha(f.read_bytes())))

    def git(cwd, *args):
        assert cwd == wt
        return {
            ("rev-parse", "--show-toplevel"): str(wt),
            ("rev-parse", "HEAD"): lab.TARGET["git"],
            ("status", "--porcelain", "--untracked-files=all"): "",
        }[args]

    monkeypatch.setattr(lab.echo, "git", git)
    (tmp_path / lab.src.OUT).mkdir(mode=0o700)
    monkeypatch.setattr(lab.src, "_stamps", lambda root: 1)
    monkeypatch.setattr(lab.runs, "_source", lambda: ({"git": "1" * 40}, {}))

    def load(root, pin):
        assert pin == PIN and root == tmp_path
        return inputs

    monkeypatch.setattr(lab.words, "load", load)
    calls = []
    fake = rig._execute(inputs, calls)

    def execute(root, binary, stamp, body):
        assert root == tmp_path and binary == f and lab.echo.runner._stamp(f) == stamp
        return fake(body)

    monkeypatch.setattr(lab.echo, "execute", execute)
    return SimpleNamespace(
        root=tmp_path, grid=inputs, folder=tmp_path / lab.OUT, wt=wt, exe=f, calls=calls
    )


def test_joins_full_synthetic_grid_and_rechecks_without_binary(
    bundle, capsys, monkeypatch
):
    b = bundle
    assert lab.main([str(b.root), PIN, "--wt", str(b.wt)]) == 0
    seal = capsys.readouterr().out.strip()
    assert len(b.calls) == 8
    files = lab._stored(b.folder, seal)
    doc = lab.runs._load_pass(files[lab.INDEX])
    assert doc["asr"] == PIN and doc["inputs"] == lab.words.GRID
    assert doc["slot_order"] == list(lab.RECEIPTS)
    assert [doc["slots"][k]["batch"] for k in lab.RECEIPTS] == b.calls
    assert [doc["slots"][k]["count"] for k in lab.RECEIPTS] == [312, 398, 361, 335] * 2
    assert len({v["binding"] for v in doc["slots"].values()}) == 8
    report = lab.runs._load_pass(files[lab.TABLE])
    for group in (doc, report):
        assert group["synthetic_only"] is group["diagnostic_only"] is True
        assert (
            group["independent_validation"]
            is group["physical_actions_measured"]
            is group["deadlines_observed"]
            is group["production_authorized_by_report"]
            is False
        )
    assert doc["initial_trial_eligible"] is False
    assert report["groups"]["all"]["scheduled"] == 1204
    assert (
        report["groups"]["all"]["arms"]["noisy"]["reverse"]["score"]["missing_read"]
        == 1
    )
    with pytest.raises(Invalid, match="ss120u_new"):
        lab.run(b.root, PIN, wt=b.wt)
    before = lab.bank._snapshot(b.folder)
    b.exe.unlink()
    monkeypatch.setattr(lab.echo, "execute", pytest.fail)
    assert lab.main([str(b.root), PIN, "--verify", seal]) == 0
    assert capsys.readouterr().out.strip() == seal
    assert before == lab.bank._snapshot(b.folder)
    assert len(b.calls) == 8


@pytest.mark.parametrize(
    "change", ["target", "pin", "mode", "type", "outside", "extra", "order"]
)
def test_no_execute_on_wrong_arguments_or_modified_build(bundle, change):
    b = bundle
    args = {"wt": b.wt}
    pin = PIN
    reason = "ss120u_build"
    if change == "target":
        b.exe.write_bytes(b"changed")
    if change == "mode":
        args["verify"] = PIN
        reason = "ss120u_mode"
    if change == "pin":
        pin = ""
        reason = "ss120u_root"
    if change == "type":
        args = {"verify": True}
        reason = "ss120u_mode"
    if change == "outside":
        args = {"wt": b.wt.relative_to(b.root)}
        reason = "ss120u_target"
    if change == "extra":
        b.exe.chmod(0o722)
        reason = "ft58i_mode"
    if change == "order":
        b.grid[2]["reverse"]["enhance"].popitem()
        reason = "ss120e_alignment"
    with pytest.raises(Invalid, match=reason):
        lab.run(b.root, pin, **args)
    assert not b.calls and not b.folder.exists()


@pytest.mark.parametrize("change", ["file", "swap", "summary", "slots"])
def test_slot_binding_does_not_rely_on_wire_alone(bundle, change):
    b = bundle
    old = lab.run(b.root, PIN, wt=b.wt)
    files = lab._stored(b.folder, old)
    idx = lab.runs._load_pass(files[lab.INDEX])
    name = "reverse-noisy.jsonl"
    if change == "file":
        (b.folder / name).write_bytes(b"changed")
        with pytest.raises(Invalid, match="ac7_seal"):
            lab.run(b.root, PIN, verify=old)
        return
    if change == "swap":
        # Same FT63 inputs on these two passes, but a different missing retry.
        # A plain FT63 wire check accepts the reversed replacement.
        replaced = b"".join(
            reversed(files["forward-noisy.jsonl"].splitlines(keepends=True))
        )
        assert replaced != files[name]
        (b.folder / name).write_bytes(replaced)
        idx["outputs"][name] = sha(replaced)
        # Rebuild every dependent metric and checksum, keeping just the
        # original per-slot binding. The wire accepts the new order.
        files[name] = replaced
        changed = lab._materialize(b.root, PIN, b.grid, idx["source"], None, files)
        new = lab.runs._load_pass(changed[lab.INDEX])
        assert new["slots"][name]["binding"] != idx["slots"][name]["binding"]
        (b.folder / lab.TABLE).write_bytes(changed[lab.TABLE])
        idx["outputs"][lab.TABLE] = sha(changed[lab.TABLE])
        new["slots"][name]["binding"] = idx["slots"][name]["binding"]
        assert encode(new) == encode(idx)
    elif change == "summary":
        raw = encode({"synthetic_only": False})
        (b.folder / lab.TABLE).write_bytes(raw)
        idx["outputs"][lab.TABLE] = sha(raw)
    else:
        idx["slots"][name] = idx["slots"]["forward-noisy.jsonl"]
    (b.folder / lab.INDEX).write_bytes(encode(idx))
    with pytest.raises(Invalid, match="ss120u_replay"):
        lab.run(b.root, PIN, verify=sha(encode(idx)))
    assert len(b.calls) == 8


def test_stale_after_sampling_and_failure_never_publish(bundle, monkeypatch, capsys):
    b = bundle
    original = lab.echo.execute

    def replace(root, binary, stamp, body):
        if len(b.calls) == 3:
            raise RuntimeError("do not expose")
        return original(root, binary, stamp, body)

    monkeypatch.setattr(lab.echo, "execute", replace)
    assert lab.main([str(b.root), PIN, "--wt", str(b.wt)]) == 1
    assert capsys.readouterr() == ("", "ss120u_failed\n")
    assert len(b.calls) == 3 and not b.folder.exists()
    b.calls.clear()
    monkeypatch.setattr(lab.echo, "execute", original)
    monkeypatch.setattr(lab.src, "_stamps", lambda root: len(b.calls))
    with pytest.raises(Invalid, match="ss120u_change"):
        lab.run(b.root, PIN, wt=b.wt)
    assert len(b.calls) == 8 and not b.folder.exists()


@pytest.mark.parametrize(
    "change", ["symlink", "missing", "root", "binary", "dirty", "revision", "toplevel"]
)
def test_target_requires_canonical_checked_release(bundle, monkeypatch, change):
    b = bundle
    wt = b.wt
    if change == "missing":
        wt = b.root / "missing"
    if change == "symlink":
        wt = b.root / "link"
        wt.symlink_to(b.wt)
    if change == "root":
        wt = lab.exp.ROOT
    if change == "binary":
        b.exe.unlink()
    original = lab.echo.git

    def git(cwd, *args):
        if (change, args[-1]) in {
            ("dirty", "--untracked-files=all"),
            ("revision", "HEAD"),
            ("toplevel", "--show-toplevel"),
        }:
            return "changed"
        return original(cwd, *args)

    monkeypatch.setattr(lab.echo, "git", git)
    why = (
        "ss120u_target" if change in ("symlink", "missing", "root") else "ss120u_build"
    )
    with pytest.raises(Invalid, match=why):
        lab.run(b.root, PIN, wt=wt)
    assert not b.calls and not b.folder.exists()


@pytest.mark.parametrize("change", ["initial_trial_eligible", "pilot", "missing"])
def test_report_flags_cannot_grant_authority(bundle, monkeypatch, change):
    b = bundle
    report = dict(
        synthetic_only=True,
        diagnostic_only=True,
        independent_validation=False,
        physical_actions_measured=False,
        deadlines_observed=False,
        production_authorized_by_report=False,
    )
    if change == "missing":
        report.pop("production_authorized_by_report")
    else:
        report[change] = True
    monkeypatch.setattr(lab.score, "report", lambda *a: report)
    with pytest.raises(Invalid, match="ss120u_status"):
        lab.run(b.root, PIN, wt=b.wt)
    assert not b.folder.exists()


@pytest.mark.parametrize("error", [KeyboardInterrupt, asyncio.CancelledError])
def test_interrupt_and_cancel_do_not_disclose_arguments(
    bundle, monkeypatch, error, capsys
):
    b = bundle

    def cancel(*args):
        raise error("synthetic context")

    monkeypatch.setattr(lab.echo, "execute", cancel)
    assert lab.main([str(b.root), PIN, "--wt", str(b.wt)]) == 130
    assert capsys.readouterr() == ("", "")
    assert not b.folder.exists()
