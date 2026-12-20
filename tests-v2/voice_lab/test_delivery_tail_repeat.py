"""FT122 ABBA, original and trace must never be silently interchangeable."""

import json
import os
from pathlib import Path
from types import SimpleNamespace as Obj

import pytest

import delivery_tail_repeat as replay
from experiment import Invalid
from hybrid_run import encode, sha


def test_schedule_permutation_and_restricted_population(monkeypatch):
    keys = [k for pair in replay.PAIRS for k in pair]
    cases = {k: dict(request=False) for k in keys}
    baseline = {
        k: dict(
            condition=dict(
                id=k, scene="solo", model="silent", fault="none", initial="on_off"
            )
        )
        for k in keys
    }
    monkeypatch.setattr(replay.ft, "_select", lambda *_: keys)
    data = (cases, {}, baseline, {}, ())
    plan = replay._schedule(data)
    assert list(plan) == ["af", "bf", "br", "ar"]
    assert plan["af"] == plan["bf"] and plan["br"] == plan["ar"]
    assert plan["af"][0] == keys == plan["ar"][0][::-1]
    for bad in (True, 0, None):
        cases[keys[-1]]["request"] = bad
        with pytest.raises(Invalid, match="^ft122_selection$"):
            replay._schedule(data)
    cases[keys[-1]]["request"] = False
    baseline[keys[-1]]["condition"]["fault"] = "reject_first"
    with pytest.raises(Invalid, match="^ft68_schedule$"):
        replay._schedule(data)
    baseline[keys[-1]]["condition"]["fault"] = "none"
    with monkeypatch.context() as m:
        m.setattr(replay.ft, "_select", lambda *_: keys[:-1])
        with pytest.raises(Invalid, match="^ft122_selection$"):
            replay._schedule(data)
    # Two distinct eligible clips from the same utterance are not two witnesses.
    other = keys[0].rsplit("-", 1)[0] + "-1"
    cases[other] = dict(request=False)
    baseline[other] = dict(condition=dict(baseline[keys[0]]["condition"], id=other))
    with monkeypatch.context() as m:
        m.setattr(replay.ft, "_select", lambda *_: [*keys, other])
        m.setattr(replay, "PAIRS", (*replay.PAIRS[:-1], (keys[-2], other)))
        assert len(set(k for pair in replay.PAIRS for k in pair)) == 10
        with pytest.raises(Invalid, match="^ft122_selection$"):
            replay._schedule(data)
    monkeypatch.setattr(replay, "PAIRS", replay.PAIRS[:1] * 5)
    with pytest.raises(Invalid, match="^ft122_selection$"):
        replay._schedule(data)


def test_source_fingerprints_the_reader_and_local_modules(tmp_path, monkeypatch):
    # The checkout can be dirty while developing. Only stand in for Git.
    git = "d" * 40
    monkeypatch.setattr(
        replay.exp, "version", lambda args: git if "HEAD" in args else ""
    )
    source = replay._source()
    assert source["reader"] == replay.ft.journey.source()
    names = (
        "delivery_tail_run.py",
        "delivery_tail_probe.py",
        "delivery_signal_runs.py",
        "delivery_tail_observation.py",
        "delivery_echo_run.py",
        "delivery_tail_drops.py",
        "delivery_tail_selection.py",
        "delivery_tail_repeat.py",
    )
    assert source["modules"] == {
        name: sha((Path(__file__).resolve().parent / name).read_bytes())
        for name in names
    }
    foreign = tmp_path / "delivery_tail_drops.py"
    foreign.write_bytes(Path(replay.drops.__file__).read_bytes())
    monkeypatch.setattr(replay.drops, "__file__", str(foreign))
    with pytest.raises(Invalid, match="^ft122_paths$"):
        replay._source()


@pytest.fixture
def harness(tmp_path, monkeypatch):
    monkeypatch.setattr(replay.selection, "recover", lambda *_: replay.PAIRS)
    h = Obj(
        root=tmp_path.resolve(), targets={}, calls=[], runtimes=[], fault=None, serial=0
    )
    h.root.chmod(0o700)
    keys = [k for pair in replay.PAIRS for k in pair]
    cases = {k: dict(request=False) for k in keys}
    base = {
        k: dict(
            condition=dict(
                id=k, scene="solo", model="silent", fault="none", initial="on_off"
            )
        )
        for k in keys
    }
    for name in replay.TARGETS:
        tree = h.root / name
        rel = "target/release/deps/voice_lab-" + ("1" if name == "trace" else "0") * 16
        binary = tree / rel
        binary.parent.mkdir(parents=True)
        binary.write_bytes(name.encode())
        binary.chmod(0o700)
        h.targets[name] = tree

    def git(path, *args):
        if args == ("rev-parse", "HEAD"):
            return replay.TARGETS[path.name][0]
        return str(path) if args[0] == "rev-parse" else ""

    def invoke(binary, env, runtime, n):
        assert n == 10 and runtime.parent == replay.Path("/tmp").resolve()
        h.runtimes.append(runtime)
        index = len(h.calls)
        trace = index in (1, 2)
        data = (runtime / "input.json").read_bytes()
        expected = replay.inputs.environment(h.root, runtime, sha(data))
        assert not expected["CUDA_VISIBLE_DEVICES"]
        if trace:
            expected[replay.FLAG] = "1"
        assert env == expected
        assert binary.read_bytes() == (b"trace" if trace else b"original")
        batch = json.loads(data)
        h.calls.append([p["id"] for p in batch])
        if h.fault == "order":
            batch.reverse()
        if h.fault == "source":
            h.serial += 1
        if h.fault == "input":
            (runtime / "input.json").write_bytes(b"cambio")
        if h.fault == "swap":
            # Create a different inode while the original is still live. Even
            # the digest, mode, size and mtime can stay the same on replacement.
            stamp = binary.stat()
            replacement = binary.with_name("replacement")
            replacement.write_bytes(binary.read_bytes())
            replacement.chmod(0o700)
            os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
            replacement.replace(binary)
            assert not os.path.samestat(binary.stat(), stamp)
        if h.fault == "unexpected":
            raise OSError("private canary")
        if h.fault == "timeout":
            raise replay.subprocess.TimeoutExpired("private canary", 1)
        replay.stage.publish(
            runtime / "receipts.jsonl", b"".join(encode(dict(case=c)) for c in batch)
        )
        return dict(
            clock=replay.ft.journey.CLOCK,
            wall_ns=10,
            child_peak_rss_kib=5,
            cpu_sys_s=0.2,
            cpu_user_s=0.1,
            stdout_sha256=sha(data),
        )

    def view(panel, arm, order, body, raw):
        require_order = replay.ft._read(raw, len(order))
        if [v["case"]["id"] for v in require_order] != order:
            raise Invalid("ft122_order")
        return {
            k: dict(commands=1, first_secondary=True, warnings=[], rooms={})
            for k in order
        }

    monkeypatch.setattr(
        replay,
        "TARGETS",
        {
            name: (git(tree, "rev-parse", "HEAD"), sha(name.encode()))
            for name, tree in h.targets.items()
        },
    )
    monkeypatch.setattr(replay.inputs, "git", git)
    monkeypatch.setattr(replay.ft, "_select", lambda *_: keys)
    monkeypatch.setattr(replay.ft, "_panel", lambda root: (cases, {}, base, {}, ()))
    monkeypatch.setattr(replay.inputs, "native_assets", lambda root: "c" * 64)
    monkeypatch.setattr(replay, "_source", lambda: dict(serial=h.serial))
    monkeypatch.setattr(replay.ft, "_child", invoke)
    monkeypatch.setattr(replay, "_verify_block", view)
    monkeypatch.setenv(replay.FLAG, "never inherited")
    return h


def test_selection_and_warning_contracts_cannot_drift(harness, monkeypatch):
    monkeypatch.setattr(replay.selection, "recover", lambda *_: replay.PAIRS[::-1])
    with pytest.raises(Invalid, match="^ft122_pairs$"):
        replay.run(harness.root, **harness.targets)
    assert not harness.calls
    monkeypatch.setattr(replay.ft.scoring, "_WARNINGS", ("incomplete_frames",))
    with pytest.raises(Invalid, match="^ft122_warnings$"):
        replay._summary({})


def test_anchored_abba_is_reproducible_without_contacting_children(
    harness, monkeypatch
):
    h = harness
    plan = replay.run(h.root, **h.targets)
    with pytest.raises(Invalid, match="^ft122_preflight$"):
        replay.run(h.root, acquire="0" * 64, **h.targets)
    assert not h.calls
    pin = replay.run(h.root, acquire=plan, **h.targets)
    assert len(h.calls) == 4
    assert h.calls[0] == h.calls[1] == h.calls[2][::-1] == h.calls[3][::-1]
    folder = h.root / replay.OUT
    report = json.loads((folder / "summary.json").read_bytes())
    assert report["retained"]["af"]["causes"] is None
    assert report["lost"]["br"]["causes"] == []
    assert report["lost"]["br"]["first_secondary"] == 5
    with pytest.raises(Invalid, match="^ft122_new$"):
        replay.run(h.root, acquire=plan, **h.targets)
    monkeypatch.setattr(
        replay, "_release", lambda *_: pytest.fail("verify accessed binary")
    )
    assert replay.run(h.root, verify=pin) == pin and len(h.calls) == 4


@pytest.mark.parametrize(
    "file,issue,reason",
    [
        ("bf.jsonl", "missing", "ft68_rows"),
        ("ar.jsonl", "swap", "ft122_order"),
        ("timings.json", "tags", "ft122_names"),
        ("timings.json", "bool", "fj_measurement"),
        ("per_case.json", "role", "ft122_verify"),
        ("summary.json", "count", "ft122_verify"),
        ("index.json", "arm", "ft122_plan"),
        ("index.json", "scope", "ft122_plan"),
    ],
)
def test_seal_and_reconstruction_each_reject_tampering(harness, file, issue, reason):
    h = harness
    plan = replay.run(h.root, **h.targets)
    pin = replay.run(h.root, acquire=plan, **h.targets)
    folder = h.root / replay.OUT
    index = folder / "index.json"
    path = folder / file
    if file.endswith(".jsonl"):
        lines = path.read_bytes().splitlines(keepends=True)
        path.write_bytes(b"".join(lines[:-1] if issue == "missing" else lines[::-1]))
    else:
        data = json.loads(path.read_bytes())
        if issue == "tags":
            del data["br"]
        elif issue == "bool":
            data["ar"]["wall_ns"] = True
        elif issue == "role":
            data["bf"][h.calls[1][0]]["first_secondary"] = False
        elif issue == "count":
            data["lost"]["br"]["first_secondary"] -= 1
        elif issue == "arm":
            data["blocks"][0]["arm"] = "trace"
        else:
            data["production_authorized_by_report"] = True
        path.write_bytes(encode(data))
    with pytest.raises(Invalid, match="^ac7_seal$"):
        replay.run(h.root, verify=pin)
    # Even a fresh external pin cannot make an inconsistent archive coherent.
    if path != index:
        manifest = json.loads(index.read_bytes())
        manifest["outputs"][path.name] = sha(path.read_bytes())
        index.write_bytes(encode(manifest))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        replay.run(h.root, verify=sha(index.read_bytes()))
    assert len(h.calls) == 4


@pytest.mark.parametrize(
    "issue,diagnostic",
    [
        ("input", "ft122_invalid"),
        ("order", "ft122_invalid"),
        ("source", "ft122_invalid"),
        ("swap", "ft122_invalid"),
        ("timeout", "ft122_timeout"),
        ("unexpected", "ft122_failed"),
    ],
)
def test_no_partial_results_and_no_detail_on_failure(
    harness, issue, diagnostic, capsys
):
    h = harness
    pin = replay.run(h.root, **h.targets)
    h.fault = issue
    assert (
        replay.main(
            [
                str(h.root),
                "--original",
                str(h.targets["original"]),
                "--trace",
                str(h.targets["trace"]),
                "--acquire",
                pin,
            ]
        )
        == 1
    )
    out, err = capsys.readouterr()
    assert not out
    assert err == diagnostic + "\n"
    assert len(h.calls) == (4 if issue == "source" else 1)
    assert all(not d.exists() for d in h.runtimes)
    assert not (h.root / replay.OUT).exists()


def test_invalid_options_do_not_echo_arguments(capsys):
    with pytest.raises(SystemExit) as failure:
        replay.main(["root", "--verify", "x", "--private-canary"])
    assert failure.value.code == 2
    assert capsys.readouterr() == ("", "Opciones inválidas. Consultá --help.\n")


@pytest.mark.parametrize(
    "issue,reason",
    [("swap", "ft122_after"), ("input", "ft122_after"), ("source", "ft122_drift")],
)
def test_rejection_phase(harness, issue, reason):
    h = harness
    pin = replay.run(h.root, **h.targets)
    h.fault = issue
    with pytest.raises(Invalid, match=f"^{reason}$"):
        replay.run(h.root, acquire=pin, **h.targets)
    assert not (h.root / replay.OUT).exists()


@pytest.mark.parametrize(
    "problem,reason",
    [
        ("wrong", "ft122_target"),
        ("dup", "ft122_target"),
        ("missing", "ft122_target"),
        ("symlink", "ft58i_path"),
        ("deps_link", "ft58i_path"),
        ("mode", "ft58i_mode"),
    ],
)
def test_binary_rejects_ambiguous_or_wrong_tree(harness, problem, reason):
    h = harness
    (b,) = h.targets["trace"].glob("target/release/deps/voice_lab-*")
    if problem == "wrong":
        b.write_bytes(b"wrong")
    elif problem == "dup":
        p = b.with_name("voice_lab-" + "3" * 16)
        p.write_bytes(b.read_bytes())
        p.chmod(0o700)
    elif problem in ("symlink", "deps_link"):
        target = b if problem == "symlink" else b.parent
        target.rename(h.root / "outside")
        target.symlink_to(h.root / "outside", target_is_directory=target != b)
    elif problem == "mode":
        b.chmod(0o722)
    else:
        b.unlink()
    with pytest.raises(Invalid, match=f"^{reason}$"):
        replay.run(h.root, **h.targets)
    assert not h.calls


@pytest.mark.parametrize("issue", ["dirty", "head", "toplevel", "relative", "symlink"])
def test_release_requires_clean_matching_checkout(harness, monkeypatch, issue):
    h = harness
    tree = h.targets["trace"]
    if issue == "relative":
        monkeypatch.chdir(h.root)
        tree = tree.relative_to(h.root)
    elif issue == "symlink":
        alias = h.root / "alias"
        alias.symlink_to(tree, target_is_directory=True)
        tree = alias
    else:
        query, bad = {
            "dirty": (("status", "--porcelain", "--untracked-files=all"), " M fake"),
            "head": (("rev-parse", "HEAD"), replay.TARGETS["original"][0]),
            "toplevel": (("rev-parse", "--show-toplevel"), str(h.root)),
        }[issue]
        git = replay.inputs.git
        monkeypatch.setattr(
            replay.inputs,
            "git",
            lambda path, *args: bad if args == query else git(path, *args),
        )
    with pytest.raises(Invalid, match="^ft122_tree$"):
        replay._release(tree, "trace")
    assert not h.calls


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"acquire": "0" * 64},
        {"verify": True},
        {"original": True, "verify": "1" * 64},
    ],
)
def test_mode_rejected_before_reading_a_directory(kw):
    with pytest.raises(Invalid, match="^ft122_mode$"):
        replay.run(None, **kw)
