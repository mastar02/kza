"""FT122 ABBA, original and trace must never be silently interchangeable."""

import json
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
        with pytest.raises(Invalid, match="selection"):
            replay._schedule(data)
    cases[keys[-1]]["request"] = False
    baseline[keys[-1]]["condition"]["fault"] = "reject_first"
    with pytest.raises(Invalid, match="ft68_schedule"):
        replay._schedule(data)
    monkeypatch.setattr(replay, "PAIRS", replay.PAIRS[:1] * 5)
    with pytest.raises(Invalid, match="selection"):
        replay._schedule(data)


@pytest.fixture
def harness(tmp_path, monkeypatch):
    monkeypatch.setattr(replay.selection, "recover", lambda *_: replay.PAIRS)
    h = Obj(root=tmp_path.resolve(), targets={}, calls=[], fault=None, serial=0)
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
            binary.write_bytes(binary.read_bytes())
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
            raise Invalid("order")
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


def test_anchored_abba_is_reproducible_without_contacting_children(
    harness, monkeypatch
):
    h = harness
    plan = replay.run(h.root, **h.targets)
    with pytest.raises(Invalid, match="preflight"):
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
    with pytest.raises(Invalid, match="new"):
        replay.run(h.root, acquire=plan, **h.targets)
    monkeypatch.setattr(
        replay, "_release", lambda *_: pytest.fail("verify accessed binary")
    )
    assert replay.run(h.root, verify=pin) == pin and len(h.calls) == 4
    path = folder / "summary.json"
    path.write_bytes(encode(dict(wrong=1)))
    with pytest.raises(Invalid):
        replay.run(h.root, verify=pin)
    manifest = json.loads((folder / "index.json").read_bytes())
    manifest["outputs"][path.name] = sha(path.read_bytes())
    index = encode(manifest)
    (folder / "index.json").write_bytes(index)
    with pytest.raises(Invalid, match="verify"):
        replay.run(h.root, verify=sha(index))


@pytest.mark.parametrize("issue", ["input", "order", "source", "swap", "timeout"])
def test_no_partial_results_and_no_detail_on_failure(harness, issue, capsys):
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
    assert not out and err in ("ft122_invalid\n", "ft122_timeout\n")
    assert not (h.root / replay.OUT).exists()


@pytest.mark.parametrize("problem", ["wrong", "dup", "symlink", "missing"])
def test_binary_rejects_ambiguous_or_wrong_tree(harness, problem):
    h = harness
    (b,) = h.targets["trace"].glob("target/release/deps/voice_lab-*")
    if problem == "wrong":
        b.write_bytes(b"wrong")
    elif problem == "dup":
        p = b.with_name("voice_lab-" + "3" * 16)
        p.write_bytes(b.read_bytes())
        p.chmod(0o700)
    elif problem == "symlink":
        b.rename(h.root / "outside")
        b.symlink_to(h.root / "outside")
    else:
        b.unlink()
    with pytest.raises(Invalid):
        replay.run(h.root, **h.targets)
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
    with pytest.raises(Invalid, match="mode"):
        replay.run(None, **kw)
