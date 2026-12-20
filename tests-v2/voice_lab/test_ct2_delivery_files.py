"""Isolate output and CLI checks from FT82’s in-memory archive fixtures."""

import logging
import os

import pytest

import ct2_delivery_run as lab
from experiment import Invalid
from hybrid_run import encode, sha

PINS = [sha(encode(i)) for i in range(6)]


def test_targets_are_external_clean_and_pinned(tmp_path, monkeypatch):
    wt = tmp_path.resolve()
    binary = wt / "target/release/deps/voice_lab-0123456789abcdef"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"fake test fixture")
    binary.chmod(0o700)
    monkeypatch.setattr(lab, "BINARY", lab.exp.digest(binary))
    monkeypatch.setattr(lab.reference, "TARGET", lab.BINARY)
    state = {"status": "", "head": lab.PRODUCER, "top": str(wt)}

    def git(path, *args):
        assert path == wt
        if args == ("rev-parse", "--show-toplevel"):
            return state["top"]
        if args == ("rev-parse", "HEAD"):
            return state["head"]
        assert args == ("status", "--porcelain", "--untracked-files=all")
        return state["status"]

    monkeypatch.setattr(lab, "git", git)
    info, stamp = lab._target(wt, binary)
    assert info == dict(git=lab.PRODUCER, binary=lab.BINARY, test=lab.echo.TEST)
    assert stamp == lab.echo.runner._stamp(binary)
    for field, value in (
        ("status", "dirty"),
        ("head", "a" * 40),
        ("top", str(wt.parent)),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(state, field, value)
            with pytest.raises(Invalid):
                lab._target(wt, binary)
    with pytest.raises(Invalid):
        lab._target(wt, wt / "other")
    with pytest.raises(Invalid):
        lab._target(wt, binary.relative_to(wt))
    binary.write_bytes(b"altered")
    with pytest.raises(Invalid, match="wt127_target"):
        lab._target(wt, binary)


def test_preflight_never_writes_and_replay_reexecutes(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    output = root / lab.FOLDER / lab.evidence.SUMMARY
    calls = []
    doc = {"synthetic_only": True, "n": 11}

    def measure(r, wt, binary, pins):
        assert r == root
        calls.append(pins)
        return doc

    monkeypatch.setattr(lab, "_exercise", measure)

    def run(tapes, **opts):
        return lab.run(root, None, None, tapes, **opts)

    expected = sha(encode(doc))
    assert run([], preflight=True) == expected
    assert calls == [None] and not output.parent.exists()
    for tapes, opts in (
        ([], {}),
        (PINS[:-1], {}),
        (PINS[:-1] + PINS[:1], {}),
        (PINS, {"preflight": True}),
        ([], {"preflight": True, "verify": expected}),
        (PINS, {"verify": "invalid"}),
    ):
        with pytest.raises(Invalid):
            run(tapes, **opts)
    assert calls == [None] and not output.parent.exists()
    assert run(PINS) == expected
    assert calls[-1] == dict(zip(lab.reader.SCHEDULE, PINS, strict=True))
    assert output.read_bytes() == encode(doc)
    with pytest.raises(Invalid, match="wt127_exists"):
        run(PINS)
    assert run(PINS, verify=expected) == expected
    assert len(calls) == 3
    doc["n"] = 12
    with pytest.raises(Invalid, match="wt127_replay"):
        run(PINS, verify=expected)
    assert len(calls) == 4 and sha(output.read_bytes()) == expected
    output.write_bytes(encode(doc))
    with pytest.raises(Invalid):
        run(PINS, verify=expected)
    assert len(calls) == 4


def test_drift_rejected_even_when_hashes_stay_equal(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    root.chmod(0o700)
    raw = encode(dict(synthetic_only=True))

    def replace(*args):
        previous = root / lab.FOLDER / lab.evidence.SUMMARY
        if previous.exists():
            before = previous.stat()
            temp = previous.with_suffix(".partial")
            temp.write_bytes(raw)
            temp.chmod(0o600)
            os.utime(temp, ns=(before.st_atime_ns, before.st_mtime_ns))
            os.replace(temp, previous)
        return dict(synthetic_only=True)

    monkeypatch.setattr(lab, "_exercise", replace)
    assert lab.run(root, None, None, PINS) == sha(raw)
    with pytest.raises(Invalid, match="wt127_replay"):
        lab.run(root, None, None, PINS, verify=sha(raw))


@pytest.mark.parametrize(
    ("error", "code", "message"),
    [
        (Invalid, 1, "wt127_invalid"),
        (RuntimeError, 1, "wt127_failed"),
        (KeyboardInterrupt, 130, ""),
    ],
)
def test_cli_limits_errors_and_restores_caller(
    capsys, monkeypatch, error, code, message
):
    def fail(**kwargs):
        assert kwargs["tapes"] == PINS
        assert kwargs["verify"] is None
        assert logging.root.manager.disable >= logging.CRITICAL
        raise error("fixture: keep this local")

    monkeypatch.setattr(lab, "run", fail)
    saved = logging.root.manager.disable
    mask = os.umask(0o027)
    try:
        assert lab.main(["/tmp", "/lab", "/empty", *PINS]) == code
        assert os.umask(0o027) == 0o027
        assert logging.root.manager.disable == saved
        streams = capsys.readouterr()
        assert not streams.out and streams.err.strip() == message
    finally:
        os.umask(mask)


@pytest.fixture
def context(tmp_path, monkeypatch):
    # The imported helpers stand in for WT102. Give only the three harness
    # modules a separate synthetic tree. No Git commands or binaries run.
    base = tmp_path.resolve()
    root, wt, runner = (base / name for name in ("assets", "echo", "runner"))
    root.mkdir(mode=0o700)
    wt.mkdir(mode=0o700)
    binary = wt / "target/release/deps/voice_lab-0123456789abcdef"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"test")
    binary.chmod(0o700)
    monkeypatch.setattr(lab, "BINARY", lab.exp.digest(binary))
    monkeypatch.setattr(lab.reference, "TARGET", lab.BINARY)
    here = runner / "tests-v2/voice_lab"
    here.mkdir(parents=True)
    plan = "CT2_DELIVERY.md"
    (here / plan).write_bytes((lab.exp.LAB / plan).read_bytes())
    for module in (lab, lab.binding, lab.scoring):
        path = here / (module.__name__ + ".py")
        path.touch()
        monkeypatch.setattr(module, "__file__", str(path))
    heads = {runner: "b" * 40, lab.exp.ROOT: lab.READER, wt: lab.PRODUCER}

    def git(path, *args):
        return {
            ("rev-parse", "--show-toplevel"): str(path),
            ("rev-parse", "HEAD"): heads[path],
            ("status", "--porcelain", "--untracked-files=all"): "",
        }[args]

    for module in (lab, lab.journey_inputs, lab.echo):
        monkeypatch.setattr(module, "git", git)
    monkeypatch.chdir(runner)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    prefix = [lab.exp.ROOT / "workers/nexa-ml/src", lab.exp.LAB, here, base / "site"]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(map(str, prefix)))
    return root, wt, binary


def test_pinned_plan_reader_and_search_path(context, monkeypatch):
    root, wt, binary = context
    source, node, _ = lab._source(*context)
    assert source["reader"] == lab.READER and source["echo"]["git"] == lab.PRODUCER
    assert source["code"]["CT2_DELIVERY.md"] == lab.PLAN
    assert node == (root.stat().st_dev, root.stat().st_ino)
    prefix = os.environ["PYTHONPATH"].split(os.pathsep)
    prefix[1], prefix[2] = prefix[2], prefix[1]
    for name, value in [
        ("CUDA_VISIBLE_DEVICES", "0"),
        ("HF_HUB_OFFLINE", "0"),
        ("TRANSFORMERS_OFFLINE", ""),
        ("PYTHONPATH", os.pathsep.join(prefix)),
    ]:
        with monkeypatch.context() as patch:
            patch.setenv(name, value)
            with pytest.raises(Invalid, match="wt127_context"):
                lab._source(*context)
    with pytest.raises(Invalid, match="wt127_context"):
        lab._source(root, lab.exp.ROOT, binary)
    with pytest.raises(Invalid, match="wt127_context"):
        lab._source(wt, wt, binary)
    for module in (
        lab.binding,
        lab.scoring,
        lab.hybrid_run,
        lab.journey_inputs,
        lab.binding.ct2_reads,
        lab.binding.effects,
        lab.binding.outcome,
        lab.reader.bank,
        lab.echo.runner,
    ):
        with monkeypatch.context() as patch:
            patch.setattr(module, "__file__", lab.__file__)
            with pytest.raises(Invalid, match="wt127_source"):
                lab._source(*context)
    with monkeypatch.context() as patch:
        patch.setitem(lab.reader.FLAGS, "eos_observed", 0)
        with pytest.raises(Invalid, match="wt127_source"):
            lab._source(*context)
    (lab.Path(lab.__file__).parent / "CT2_DELIVERY.md").write_bytes(b"changed")
    with pytest.raises(Invalid, match="wt127_source"):
        lab._source(*context)


def test_canonical_paths_required_by_the_original_helpers(context):
    root, wt, binary = context
    link = root.with_name("alias")
    link.symlink_to(root, target_is_directory=True)
    for wrong in (lab.Path("."), link, root / ".." / root.name):
        with pytest.raises(Invalid, match="ac7_outside"):
            lab._source(wrong, wt, binary)
    with pytest.raises(Invalid, match="wt127_checkout"):
        lab._target(lab.Path("."), binary)
    real = binary.rename(binary.with_suffix(".real"))
    binary.symlink_to(real)
    with pytest.raises(Invalid, match="ft58i_path"):
        lab._target(wt, binary)
    binary.unlink()
    real.rename(binary)
    target = wt / "target"
    target.symlink_to(target.rename(wt / "other"), target_is_directory=True)
    with pytest.raises(Invalid, match="ft58i_path"):
        lab._target(wt, binary)


def test_reader_inventory_is_bound_to_ba1_and_pinned_revision(monkeypatch):
    metadata = dict(
        source=dict(checkout=lab.READER),
        suite="ba1",
        baseline=lab.BASELINE,
        exported=lab.EXPORTED,
    )
    columns = dict(slots=1204, unique=2720)
    inventory = ((1, metadata), columns, object())
    root = object()

    def read(*args):
        assert args == (root, "ba1", lab.BASELINE, lab.EXPORTED)
        return inventory

    monkeypatch.setattr(lab.reader, "inventory", read)
    assert lab._inventory(root) == inventory
    for obj, key, other in (
        (metadata["source"], "checkout", lab.PRODUCER),
        (metadata, "suite", "vd54"),
        (metadata, "baseline", lab.EXPORTED),
        (metadata, "exported", lab.BASELINE),
        (columns, "slots", 1203),
        (columns, "unique", 2719),
        (columns, "slots", 1204.0),
    ):
        with monkeypatch.context() as patch:
            patch.setitem(obj, key, other)
            with pytest.raises(Invalid, match="wt127_inventory"):
                lab._inventory(root)


def test_cli_preflight_measures_verifies_and_refuses_repeat_options(
    tmp_path, monkeypatch, capsys
):
    root = tmp_path.resolve()
    root.chmod(0o700)
    args = [str(root), "/synthetic", "/dummy"]
    seen = []

    def exercise(r, wt, binary, pins):
        assert r == root and str(wt) == args[1] and str(binary) == args[2]
        seen.append(pins)
        return {"preflight": pins is None}

    monkeypatch.setattr(lab, "_exercise", exercise)
    seal = sha(encode({"preflight": False}))
    preflight = sha(encode({"preflight": True}))
    for extra, expected in (
        (["--preflight"], preflight),
        (PINS, seal),
        ([*PINS, "--verify", seal], seal),
        (["--preflight"], preflight),
    ):
        assert lab.main([*args, *extra]) == 0
        assert capsys.readouterr() == (expected + "\n", "")
    pins = dict(zip(lab.reader.SCHEDULE, PINS, strict=True))
    assert seen == [None, pins, pins, None]
    for extra in (
        ["--preflight", "--preflight"],
        [*PINS, "--verify", "secret", "--verify", "other"],
    ):
        assert lab.main([*args, *extra]) == 1
        assert capsys.readouterr() == ("", "wt127_invalid\n")
    with pytest.raises(SystemExit, match="2"):
        lab.main([*args, "--preflight", "--verify", "secret"])
    out, err = capsys.readouterr()
    assert not out and "secret" not in err and "Opciones inválidas" in err
    assert len(seen) == 4
