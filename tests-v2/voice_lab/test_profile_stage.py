"""Synthetic-only staging and dispatch, without model files, Cargo or a live house."""

import os
from pathlib import Path
import subprocess

import pytest
import profile_execute as job
import profile_stage as s
from experiment import Invalid
from hybrid_run import encode, sha
from phase_repeat_inputs import parse


@pytest.fixture
def root(tmp_path):
    root = tmp_path.resolve()
    root.chmod(0o700)
    return root


@pytest.fixture
def staged(root, monkeypatch):
    source = dict(
        git=s.PRODUCER,
        dirty=False,
        ac7=s.turbo.PLAN,
        ac5_seal=s.ac6.AC5_PIN,
        silero=s.ac5.VAD,
        turbo=s.turbo.fa.si.TURBO,
    )
    evidence = dict(
        source=source,
        synthetic_only=True,
        production_authorized_by_report=False,
        independent_validation=False,
    )

    def write():
        raw = encode(evidence)
        f = root / s.READ_FILE
        f.write_bytes(raw)
        f.chmod(0o600)
        monkeypatch.setattr(s, "READ_PIN", sha(raw))

    write()
    old = s.tape.location

    def read(path, out, target, pin):
        if out.name == s.ac6.AC5_FILE:
            assert pin == s.ac6.AC5_PIN
            return b"old"
        return old(path, out, target, pin)

    monkeypatch.setattr(s.tape, "location", read)
    monkeypatch.setattr(s.tape, "source", lambda: dict(git="2" * 40, dirty=False))
    training = object()
    monkeypatch.setattr(s.ac6, "evidence", lambda r: (training, {1: "x"}))
    monkeypatch.setattr(s.pcm, "inventory", lambda t: {1: "x"})

    def restore(data, prev, dataset):
        assert dataset[0] is training and data == encode(evidence)
        assert encode(prev) == encode(source)
        return {"test": 1}

    monkeypatch.setattr(s.turbo, "restore", restore)

    def profile(suite, p):
        return {
            a: b"".join(
                encode(
                    dict(schema="nexa-synthetic-v1", ordinal=n, suite=suite, profile=p)
                )
                for n in range(s.NAMES[f"{suite}-{p}-{a}.jsonl"])
            )
            for a in s.ARMS
        }

    monkeypatch.setattr(
        s.binding, "historical", lambda r, k: ({}, {}, profile(k, "neutral"))
    )

    def rebind(t, k, h, o):
        assert t is training and o == {"test": 1}
        return {p: profile(k, p) for p in s.PROFILES}

    monkeypatch.setattr(s.binding, "rebind", rebind)
    return root, evidence, write


def test_seal_bound_to_all_publications(staged):
    root, _, _ = staged
    pin = s.prepare(root)
    assert pin == s.prepare(root, pin)
    grid = s.inspect(root, pin)
    assert len(grid) == 19 and sum(s.NAMES.values()) == 3 * 1366
    assert parse(grid["index.json"])["counts"] == s.NAMES
    with pytest.raises(Invalid, match="ac7_new"):
        s.prepare(root)
    with pytest.raises(Invalid, match="ac7_seal"):
        s.inspect(root, "3" * 64)


@pytest.mark.parametrize(
    "key",
    [
        "git",
        "dirty",
        "ac7",
        "ac5_seal",
        "silero",
        "turbo",
        "synthetic_only",
        "production_authorized_by_report",
        "independent_validation",
    ],
)
def test_resealed_other_acquisition(staged, key):
    root, example, write = staged
    if key in example:
        example[key] = not example[key]
    else:
        example["source"][key] = "wrong"
    write()
    with pytest.raises(Invalid, match="ac7_acquisition"):
        s.prepare(root)
    assert not (root / "ac7-columns").exists()


@pytest.mark.parametrize(
    "fault,why",
    [
        ("raw", "ac7_content"),
        ("alias", "ac7_outside"),
        ("link", "ac7_private"),
        ("reader", "ac7_private"),
        ("extra", "ac7_index"),
        ("folder", "ac7_private"),
    ],
)
def test_cannot_swap_a_column(staged, fault, why):
    root, _, _ = staged
    pin = s.prepare(root)
    work = root / "ac7-columns"
    first = work / "ma1-hp100-h90.jsonl"
    if fault == "raw":
        first.write_bytes((work / "ma1-neutral-h90.jsonl").read_bytes())
    if fault == "alias":
        first.rename(root / "ok")
        first.symlink_to(root / "ok")
    if fault == "link":
        os.link(first, root / "copy")
    if fault == "reader":
        first.chmod(0o644)
    if fault == "extra":
        (work / "extra").touch()
    if fault == "folder":
        work.chmod(0o755)
    with pytest.raises(Invalid, match=why):
        s.inspect(root, pin)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("empty", "ac7_size"),
        ("newline", "ac7_size"),
        ("schema", "ac7_synthetic"),
        ("missing", "ac7_arms"),
        ("neutral", "ac7_neutral"),
    ],
)
def test_invalid_rebinding_never_published(staged, monkeypatch, fault, reason):
    root, _, _ = staged
    original = s.binding.rebind

    def altered(*args):
        d = original(*args)
        if fault == "empty":
            d["peak"]["cur"] = b""
        if fault == "newline":
            d["peak"]["cur"] = d["peak"]["cur"].rstrip()
        if fault == "schema":
            d["peak"]["cur"] = d["peak"]["cur"].replace(b"nexa-synthetic-v1", b"x", 1)
        if fault == "missing":
            del d["peak"]
        if fault == "neutral":
            d["neutral"] = d["peak"]
        return d

    monkeypatch.setattr(s.binding, "rebind", altered)
    with pytest.raises(Invalid, match=reason):
        s.prepare(root)
    assert not (root / "ac7-columns").exists()


def test_request_only_exact_cargo_harness(monkeypatch, root):
    monkeypatch.setenv("NEXA_LAB_SUGGESTION", "turn_off")
    monkeypatch.setenv("NEXA_LAB_FAKE", "bad")

    def invoke(argv, **kw):
        assert argv == (
            "cargo",
            "test",
            "--locked",
            "--offline",
            "-p",
            "nexa-brain",
            "--test",
            "voice_lab",
            "--",
            "--ignored",
            "--exact",
            "synthetic_voice_transitions",
        )
        env = {k: v for k, v in kw["env"].items() if k.startswith("NEXA_")}
        assert env == dict(
            NEXA_LAB_INITIAL="on_off",
            NEXA_LAB_CONCURRENCY="4",
            NEXA_LAB_DECISIONS="reads",
            NEXA_LAB_TRANSITIONS="out",
        )
        assert kw["cwd"] == root and kw["timeout"] == 900
        return subprocess.CompletedProcess(
            argv, 0, b"test result: ok. 1 passed; 0 failed; 1 filtered out"
        )

    monkeypatch.setattr(job.subprocess, "run", invoke)
    job.trial(root, Path("reads"), Path("out"), "on_off", "silent")
    monkeypatch.setattr(
        job.subprocess,
        "run",
        lambda *args, **kw: subprocess.CompletedProcess((), 0, b"0 passed"),
    )
    with pytest.raises(Invalid, match="ac7_runner"):
        job.trial(root, Path("reads"), Path("out"), "on_off", "silent")


def test_each_launch_recorded_once_in_exact_reverse_order(staged, monkeypatch):
    root, _, _ = staged
    pin = s.prepare(root)
    calls = []
    monkeypatch.setattr(job, "brain_ok", lambda x: None)

    def trial(brain, src, out, initial, mode):
        s.publish(out, s.locked(src))
        calls.append((src.name, out.name, initial, mode))

    monkeypatch.setattr(job, "trial", trial)
    seal = job.run(root, root, "ks2", pin)
    folder = root / "ac7-house-ks2"
    result = parse(s.locked(folder / "index.json", seal))
    assert len(calls) == len(result["schedule"]) == 144
    assert calls[0] == (
        "ks2-neutral-cur.jsonl",
        "forward-neutral-off_off-cur-silent.jsonl",
        "off_off",
        "silent",
    )
    assert calls[71][1] == "forward-hp100-on_on-h90-turn_off.jsonl"
    assert calls[:72] == [
        (a, b.replace("reverse", "forward"), c, d) for a, b, c, d in calls[:71:-1]
    ]
    assert [r["output"] for r in result["schedule"]] == [r[1] for r in calls]
    assert all(
        r["elapsed_ns"] > 0 and r["input_sha256"] == r["output_sha256"]
        for r in result["schedule"]
    )
    with pytest.raises(FileExistsError):
        job.run(root, root, "ks2", pin)


@pytest.mark.parametrize("fault", ["partial", "input_changed", "extra_byte"])
def test_torn_result_has_no_root_seal(staged, monkeypatch, fault):
    root, _, _ = staged
    pin = s.prepare(root)
    monkeypatch.setattr(job, "brain_ok", lambda x: None)

    def bad(brain, src, out, initial, mode):
        data = s.locked(src)
        if fault == "partial":
            data = b"line\n"
        if fault == "extra_byte":
            data += b"x"
        if fault == "input_changed":
            src.write_bytes(b"changed")
        s.publish(out, data)

    monkeypatch.setattr(job, "trial", bad)
    with pytest.raises(Invalid, match="ac7_(elapsed|count)"):
        job.run(root, root, "lq1", pin)
    assert not (root / "ac7-house-lq1" / "index.json").exists()


def test_cli_no_exception_text(monkeypatch, capsys, root):
    def fail(*args):
        raise ValueError("x-debug")

    monkeypatch.setattr(s, "prepare", fail)
    old = os.umask(0o077)
    try:
        assert job.main([str(root), "prepare"]) == 2
    finally:
        os.umask(old)
    assert capsys.readouterr() == ("", "ac7_invalid\n")
