"""SS120-U. Fabricated BA1 labels and synthetic echo63 receipts only."""

import asyncio
import logging
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import pytest

from experiment import Invalid
from hybrid_run import encode, sha
import separation_replay as lab
import test_separation_echo as rig

matrix = rig.matrix
grid = rig.grid
inputs = rig.inputs
archive = rig.archive
PIN = sha(b"synthetic asr")


@pytest.fixture
def bundle(inputs, tmp_path, monkeypatch):
    tmp_path = tmp_path.resolve()
    tmp_path.chmod(0o700)
    wt = tmp_path / "fixture"
    wt.mkdir(mode=0o700)
    f = wt / lab.TARGET["path"]
    f.parent.mkdir(parents=True)
    f.write_bytes(b"synthetic, never executed")
    f.chmod(0o700)
    monkeypatch.setattr(
        lab, "TARGET", MappingProxyType(dict(lab.TARGET, binary=sha(f.read_bytes())))
    )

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

    wire = lab.echo.execute
    monkeypatch.setattr(lab.echo, "execute", execute)
    return SimpleNamespace(
        root=tmp_path,
        grid=inputs,
        folder=tmp_path / lab.OUT,
        wt=wt,
        exe=f,
        calls=calls,
        wire=wire,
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
    assert type(lab.TARGET) is MappingProxyType
    assert doc["target"] == dict(lab.TARGET)
    with pytest.raises(TypeError):
        lab.TARGET["binary"] = PIN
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
    assert doc["pilot"] is doc["initial_trial_eligible"] is False
    assert set(report) == {
        "synthetic_only",
        "diagnostic_only",
        "independent_validation",
        "physical_actions_measured",
        "deadlines_observed",
        "production_authorized_by_report",
        "groups",
    }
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


@pytest.mark.parametrize("mode", ["relative", "file", "link", "missing", "nul"])
def test_root_must_be_a_canonical_existing_directory(bundle, mode):
    b = bundle
    link = b.root / "link"
    link.symlink_to(b.wt)
    path = {
        "relative": Path("relative"),
        "file": b.exe,
        "link": link,
        "missing": b.root / "missing",
        "nul": b.root / "bad\0name",
    }[mode]
    with pytest.raises(Invalid, match="^ss120u_root$"):
        lab.run(path, PIN, wt=b.wt)
    assert not b.calls and not b.folder.exists()


@pytest.mark.parametrize("mode", ["directory", "linked_binary", "linked_parent"])
def test_real_release_stamp_rejects_aliases_even_with_same_bytes(bundle, mode):
    b = bundle
    if mode == "directory":
        b.exe.unlink()
        b.exe.mkdir()
        reason = "ss120u_build"
    else:
        old = b.exe if mode == "linked_binary" else b.exe.parent
        moved = old.rename(b.root / "outside-build")
        old.symlink_to(moved)
        assert b.exe.is_file() and sha(b.exe.read_bytes()) == lab.TARGET["binary"]
        reason = "ft58i_path"
    with pytest.raises(Invalid, match=f"^{reason}$"):
        lab.run(b.root, PIN, wt=b.wt)
    assert not b.calls and not b.folder.exists()


@pytest.mark.parametrize("module", [lab.words, lab.simulate, lab.score])
def test_source_disallows_reversed_protocol(bundle, monkeypatch, module):
    monkeypatch.setattr(module, "ORDERS", ("reverse", "forward"))
    with pytest.raises(Invalid, match="^ss120u_protocol$"):
        lab.run(bundle.root, PIN, wt=bundle.wt)
    assert not bundle.calls and not bundle.folder.exists()


def _bindings(grid):
    files = {name: b"synthetic" for name in lab.RECEIPTS}
    return lab._bindings(PIN, grid, files, {name: PIN for name in files})


@pytest.mark.parametrize(
    "fault",
    [
        "missing_case",
        "extra_case",
        "reordered_cases",
        "empty",
        "no_arm",
        "no_order",
        "no_column",
        "foreign",
        "reversed_column",
        "empty_grid",
    ],
)
def test_binding_requires_nonempty_ordered_subsets_of_the_full_catalog(inputs, fault):
    cases, clips, passes = inputs
    if fault == "missing_case":
        del cases[next(iter(cases))]
    if fault == "extra_case":
        cases["foreign"] = {}
    if fault == "reordered_cases":
        k = next(iter(cases))
        cases[k] = cases.pop(k)
    if fault == "empty":
        clips["enhance"].clear()
        for values in passes.values():
            values["enhance"].clear()
    if fault == "no_arm":
        del clips["enhance"]
    if fault == "no_order":
        del passes["reverse"]
    if fault == "no_column":
        del passes["reverse"]["enhance"]
    if fault == "foreign":
        for values in (clips, *passes.values()):
            k, value = values["enhance"].popitem()
            assert k in cases
            values["enhance"]["foreign"] = value
    if fault == "reversed_column":
        column = passes["reverse"]["enhance"]
        passes["reverse"]["enhance"] = dict(reversed(column.items()))
    if fault == "empty_grid":
        cases.clear()
    with pytest.raises(Invalid, match="^ss120u_sequence$"):
        _bindings(inputs)


def test_unpublished_cases_still_belong_to_the_upstream_matrix(bundle):
    cases, clips, _ = bundle.grid
    unseen = next(k for k in cases if all(k not in arm for arm in clips.values()))
    cases[unseen]["onset"] += 1
    with pytest.raises(Invalid, match="^ft57bs_matrix$"):
        lab.run(bundle.root, PIN, wt=bundle.wt)
    assert not bundle.calls and not bundle.folder.exists()


def test_receipt_names_must_be_ordered_and_complete(inputs):
    files = {name: b"synthetic" for name in lab.RECEIPTS}
    pins = {name: PIN for name in files}
    with pytest.raises(Invalid, match="^ss120u_slots$"):
        lab._bindings(PIN, inputs, dict(reversed(files.items())), pins)
    pins.popitem()
    with pytest.raises(Invalid, match="^ss120u_slots$"):
        lab._bindings(PIN, inputs, files, pins)


def test_binding_uses_case_metadata_and_actual_order_only_where_published(inputs):
    cases, clips, passes = inputs
    original = _bindings(inputs)
    k = next(reversed(clips["noisy"]))
    assert all(k not in clips[a] for a in lab.src.ARMS if a != "noisy")
    cases[k]["onset"] += 1
    changed = _bindings(inputs)
    for name, (order, arm) in zip(lab.RECEIPTS, lab.SLOTS, strict=True):
        keys = list(clips[arm])
        if order == "reverse":
            keys.reverse()
        expected = [(i, cases[i], clips[arm][i], passes[order][arm][i]) for i in keys]
        assert changed[name]["positions"] == sha(encode(expected))
        assert (changed[name]["binding"] != original[name]["binding"]) == (
            arm == "noisy"
        )


def test_summary_uses_exact_scorer_flags_without_index_only_fields(
    inputs, archive, monkeypatch
):
    valid = lab.score.report(*inputs, archive[2])

    def evaluate(*args):
        return archive[0].copy(), archive[1], archive[2]

    monkeypatch.setattr(lab.simulate, "evaluate", evaluate)

    def check(value):
        monkeypatch.setattr(lab.score, "report", lambda *args: value)
        return lab._materialize(None, PIN, inputs, {}, None, archive[0])

    assert type(lab.TARGET) is MappingProxyType
    files = check(valid)
    assert files[lab.TABLE] == encode(valid)
    assert lab.runs._load_pass(files[lab.INDEX])["target"] == dict(lab.TARGET)
    for field, flag in valid.items():
        if field != "groups":
            for bad in (not flag, int(flag), None):
                with pytest.raises(Invalid, match="^ss120u_status$"):
                    check(valid | {field: bad})
        with pytest.raises(Invalid, match="^ss120u_status$"):
            check({k: v for k, v in valid.items() if k != field})
    for key in (
        "pilot",
        "initial_trial_eligible",
        "trial_eligible",
        "production_authorized",
    ):
        for extra in (True, False):
            with pytest.raises(Invalid, match="^ss120u_status$"):
                check(valid | {key: extra})
    for invalid in (None, [], {}, valid | {"groups": None}):
        with pytest.raises(Invalid, match="^ss120u_status$"):
            check(invalid)
    all_cases = valid["groups"]["all"]
    for extra in ({"scheduled": 1204.0}, {"scheduled": 1203}, {"pilot_approved": 1}):
        with pytest.raises(Invalid, match="^ss120u_status$"):
            check(valid | {"groups": valid["groups"] | {"all": all_cases | extra}})
    for value in (True, "unexpected", float("inf")):
        arms = all_cases["arms"]
        poisoned = arms | {"native": arms["native"] | {"pilot_approved": value}}
        with pytest.raises(Invalid, match="^ss120u_status$"):
            check(
                valid
                | {"groups": valid["groups"] | {"all": all_cases | {"arms": poisoned}}}
            )


def test_unexpected_authority_in_score_prevents_publication(bundle, monkeypatch):
    real = lab.score.report
    monkeypatch.setattr(
        lab.score, "report", lambda *a: real(*a) | {"trial_eligible": True}
    )
    with pytest.raises(Invalid, match="^ss120u_status$"):
        lab.run(bundle.root, PIN, wt=bundle.wt)
    assert len(bundle.calls) == 8 and not bundle.folder.exists()


@pytest.mark.parametrize(
    ("error", "stop", "code"),
    [
        (KeyboardInterrupt, 0, 130),
        (asyncio.CancelledError, 0, 130),
        (KeyboardInterrupt, 4, 130),
        (asyncio.CancelledError, 4, 130),
        (OSError, 4, 1),
        (Invalid, 4, 1),
    ],
)
def test_interrupted_real_staging_cleans_inputs_and_hides_arguments(
    bundle, monkeypatch, error, stop, code, caplog, capsys
):
    b = bundle
    staged = []
    fake = lab.echo.execute

    def invoke(*args):
        return (fake if len(b.calls) < stop else b.wire)(*args)

    def interrupt(*args, **kwargs):
        start = Path(kwargs["env"]["NEXA_LAB_ECHO63"])
        assert start.parent.parent == b.root and start.is_file()
        staged.append(start.parent)
        logging.error("synthetic context")
        raise error("synthetic context")

    monkeypatch.setattr(lab.echo, "execute", invoke)
    monkeypatch.setattr(lab.echo.subprocess, "run", interrupt)
    before = set(b.root.rglob("*"))
    level = logging.root.manager.disable
    assert lab.main([str(b.root), PIN, "--wt", str(b.wt)]) == code
    assert capsys.readouterr() == ("", "" if code == 130 else "ss120u_failed\n")
    assert not caplog.records and logging.root.manager.disable == level
    assert len(b.calls) == stop and len(staged) == 1 and not staged[0].exists()
    assert set(b.root.rglob("*")) == before and not b.folder.exists()


def test_invalid_arguments_are_opaque(capsys, caplog):
    with pytest.raises(SystemExit) as exc:
        lab.main(["synthetic", PIN, "--unexpected-private-argument"])
    assert exc.value.code == 2
    assert capsys.readouterr() == ("", "Opciones inválidas. Consultá --help.\n")
    assert not caplog.records
