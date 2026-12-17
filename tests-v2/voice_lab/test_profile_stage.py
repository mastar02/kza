"""Synthetic-only staging and dispatch, without model files, Cargo or a live house."""

from functools import cache
import os
from pathlib import Path
import subprocess

import pytest
import profile_execute as job
import profile_stage as s
from experiment import Invalid
from hybrid_run import encode, sha
from phase_repeat_inputs import parse
from test_transition_score import bank, trial as synthetic


@cache
def _example():
    batch = bank()
    key = next(iter(batch[0]))
    row = synthetic(batch, key, "off_off", "none")
    return batch[2][key, 0], row


def column(label, count=1):
    template, _ = _example()
    return b"".join(
        encode(
            dict(template, id=f"blind-0-{n:03}-0", sha256=sha(f"{label}-{n}".encode()))
        )
        for n in range(count)
    )


def receipts(body, initial, mode, *, reverse=False):
    _, row = _example()
    pin = list(bytes.fromhex(sha(body)))
    state = dict(
        row["transition"]["before"],
        light_on=initial.startswith("on_"),
        cosmos=initial.endswith("_on"),
    )
    return b"".join(
        encode(
            dict(
                row,
                id=parse(line)["id"],
                input_sha256=pin,
                suggestion=job.proof.MODES[mode],
                transition=dict(before=state, after=state),
                max_in_flight=min(j, 4),
                observation_ms=5 if reverse else 3,
            )
        )
        for j, line in enumerate(body.splitlines(), 1)
    )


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
    s.publish(root / s.ac6.AC5_FILE, b"old")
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
            a: column(f"{suite}-{p}-{a}", s.NAMES[f"{suite}-{p}-{a}.jsonl"])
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
        ("no_control", "ac7_arms"),
        ("nonobject", "ac7_synthetic"),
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
        if fault == "no_control":
            del d["neutral"]
        if fault == "nonobject":
            d["peak"]["cur"] = b"null\n" * s.NAMES[f"{args[1]}-peak-cur.jsonl"]
        if fault == "neutral":
            d["neutral"] = d["peak"]
        return d

    monkeypatch.setattr(s.binding, "rebind", altered)
    with pytest.raises(Invalid, match=reason):
        s.prepare(root)
    assert not (root / "ac7-columns").exists()


@pytest.mark.parametrize("mode", ("silent", "turn_on", "turn_off"))
def test_request_only_exact_cargo_harness(monkeypatch, root, mode):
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
        assert kw["env"]["CARGO_NET_OFFLINE"] == "true"
        assert kw["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kw["stderr"] is subprocess.DEVNULL
        expected = dict(
            NEXA_LAB_INITIAL="on_off",
            NEXA_LAB_CONCURRENCY="4",
            NEXA_LAB_DECISIONS="reads",
            NEXA_LAB_TRANSITIONS="out",
        )
        if mode != "silent":
            expected["NEXA_LAB_SUGGESTION"] = mode
        assert env == expected
        assert kw["cwd"] == root and kw["timeout"] == 900
        return subprocess.CompletedProcess(
            argv, 0, b"test result: ok. 1 passed; 0 failed; 1 filtered out"
        )

    monkeypatch.setattr(job.subprocess, "run", invoke)
    job.trial(root, Path("reads"), Path("out"), "on_off", mode)
    monkeypatch.setattr(
        job.subprocess,
        "run",
        lambda *args, **kw: subprocess.CompletedProcess((), 0, b"0 passed"),
    )
    with pytest.raises(Invalid, match="ac7_runner"):
        job.trial(root, Path("reads"), Path("out"), "on_off", mode)


def test_each_launch_recorded_once_in_exact_reverse_order(staged, monkeypatch):
    root, _, _ = staged
    monkeypatch.setattr(s, "NAMES", dict.fromkeys(s.NAMES, 2))
    pin = s.prepare(root)
    calls = []
    monkeypatch.setattr(job, "brain_ok", lambda x: None)

    def trial(brain, src, out, initial, mode):
        s.publish(out, receipts(s.locked(src), initial, mode))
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
        r["elapsed_ns"] > 0 and r["input_sha256"] != r["output_sha256"]
        for r in result["schedule"]
    )
    with pytest.raises(Invalid, match="^ac7_new$"):
        job.run(root, root, "ks2", pin)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("partial", "ac7_count"),
        ("input_changed", "ac7_content"),
        ("extra_byte", "ac7_count"),
        ("copied", "ac7_receipt"),
        ("blank", "ac7_receipt"),
        ("not_json", "ac7_receipt"),
        ("unsafe_mode", "ac7_private"),
    ],
)
def test_torn_result_has_no_root_seal(staged, monkeypatch, fault, reason):
    root, _, _ = staged
    monkeypatch.setattr(s, "NAMES", dict.fromkeys(s.NAMES, 2))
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
        if fault == "blank":
            data = b"\n" * 2
        if fault == "not_json":
            data = b"[}\n" * 2
        s.publish(out, data)
        if fault == "unsafe_mode":
            out.chmod(0o644)

    monkeypatch.setattr(job, "trial", bad)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        job.run(root, root, "lq1", pin)
    assert not (root / "ac7-house-lq1").exists()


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


@pytest.mark.parametrize(
    "data", [b"{}", b"null", b"{", b'{"source":[]}', b'{"source":{}}']
)
def test_acquisition_schema_fails_before_decoding(staged, monkeypatch, data):
    root, _, _ = staged
    (root / s.READ_FILE).write_bytes(data)
    monkeypatch.setattr(s, "READ_PIN", sha(data))
    with pytest.raises(Invalid, match="^ac7_acquisition$"):
        s.seal(root)


@pytest.mark.parametrize(
    "fault", ["revision", "dirty", "other_root", "timeout", "failure"]
)
def test_brain_identity_requires_a_clean_exact_checkout(root, monkeypatch, fault):
    monkeypatch.setenv("GIT_DIR", "somewhere")
    fail = False

    def invoke(cmd, **options):
        assert options["cwd"] == root and options["check"]
        assert options["timeout"] == 20 and "GIT_DIR" not in options["env"]
        if fail and fault == "timeout":
            raise subprocess.TimeoutExpired(cmd, 20)
        if fail and fault == "failure":
            raise subprocess.CalledProcessError(1, cmd)
        table = {
            ("git", "rev-parse", "--show-toplevel"): os.fsencode(root) + b"\n",
            ("git", "rev-parse", "--verify", "HEAD"): s.BRAIN.encode() + b"\n",
            ("git", "status", "--porcelain", "--untracked-files=all"): b"",
        }
        raw = table[cmd]
        if (
            fail
            and {
                "--show-toplevel": "other_root",
                "HEAD": "revision",
                "--untracked-files=all": "dirty",
            }[cmd[-1]]
            == fault
        ):
            raw = b"x"
        return subprocess.CompletedProcess(cmd, 0, raw)

    monkeypatch.setattr(job.subprocess, "run", invoke)
    job.brain_ok(root)
    fail = True
    for candidate in (root, root / "absent"):
        with pytest.raises(Invalid, match="^ac7_brain$"):
            job.brain_ok(candidate)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("timeout", "ac7_elapsed"),
        ("exit", "ac7_runner"),
        ("multiple", "ac7_runner"),
        ("prefix", "ac7_runner"),
        ("conflicting", "ac7_runner"),
        ("absent", "ac7_runner"),
    ],
)
def test_runner_failure_never_accepted_by_success_substring(
    monkeypatch, root, fault, reason
):
    def invoke(cmd, **options):
        if fault == "timeout":
            raise subprocess.TimeoutExpired(cmd, 900)
        raw = b"test result: ok. 1 passed; 0 failed; 1 filtered out\n"
        if fault == "prefix":
            raw = b"diagnostic: " + raw
        if fault == "conflicting":
            raw += b"test result: FAILED. 0 passed; 1 failed;\n"
        if fault == "absent":
            raise FileNotFoundError()
        return subprocess.CompletedProcess(
            cmd, 1 if fault == "exit" else 0, raw * (2 if fault == "multiple" else 1)
        )

    monkeypatch.setattr(job.subprocess, "run", invoke)
    with pytest.raises(Invalid, match=f"^{reason}$"):
        job.trial(root, Path("reads"), Path("out"), "on_off", "silent")


@pytest.mark.parametrize(
    "mutation",
    [
        {"id": "blind-0-002-0"},
        {"clip": True},
        {"reads_requested": 2},
        {"command_tail": "continued"},
        {"input_sha256": [0] * 32},
        {"suggestion": "turn_on"},
        {"concurrency": 2},
        {"admitted": True},
        {"confirmed": True},
        {"posts": [{"path": "missing_body"}]},
        {"observation_ms": 30001},
        {"max_in_flight": 1},
        {"extra": "x"},
    ],
)
def test_bad_receipt_rejected_at_dispatch_even_with_complete_count(mutation):
    src = column("ks2", 2)
    body = receipts(src, "off_off", "silent")
    a, b = map(parse, body.splitlines())
    job.validate_output(src, body, "off_off", "silent")
    with pytest.raises(Invalid, match="^ac7_receipt$"):
        job.validate_output(src, encode(a) + encode(b | mutation), "off_off", "silent")


@pytest.mark.parametrize(
    "fault", ["initial", "state", "swapped", "tail", "duplicate", "nonnumeric"]
)
def test_reject_shifted_condition_slots_or_untyped_state(fault):
    src = column("ks2", 2)
    body = receipts(src, "on_off", "silent")
    a, b = map(parse, body.splitlines())
    if fault == "state":
        a["transition"]["after"]["light_on"] = 1
    if fault == "swapped":
        a, b = b, a
    if fault == "tail":
        a["transition"]["after"]["rgb"] = [12, 2, 256]
    if fault == "duplicate":
        b = a
    if fault == "nonnumeric":
        b["observation_ms"] = None
    with pytest.raises(Invalid, match="^ac7_receipt$"):
        job.validate_output(
            src,
            encode(a) + encode(b),
            "off_on" if fault == "initial" else "on_off",
            "silent",
        )


@pytest.mark.parametrize(
    "fault, reason",
    [
        ("before", "ac7_before"),
        ("closing", "ac7_closing"),
        ("extra", "ac7_files"),
        ("folder", "ac7_private"),
        ("raced", "ac7_race"),
        ("seal", "ac7_publication"),
    ],
)
def test_incomplete_or_conflicting_run_cannot_take_the_final_name(
    staged, monkeypatch, fault, reason
):
    root, _, _ = staged
    monkeypatch.setattr(s, "NAMES", dict.fromkeys(s.NAMES, 1))
    pin = s.prepare(root)
    dest = root / "ac7-house-ks2"
    monkeypatch.setattr(job, "brain_ok", lambda _: None)

    def interrupted(brain, src, out, initial, mode):
        s.publish(out, receipts(s.locked(src), initial, mode))
        if out.name == "forward-neutral-off_off-cur-silent.jsonl" and fault == "before":
            (out.parent / "forward-neutral-off_off-h90-silent.jsonl").touch()
        if out.name != "reverse-neutral-off_off-cur-silent.jsonl":
            return
        if fault == "closing":
            monkeypatch.setattr(s.tape, "source", lambda: {"git": "changed"})
            monkeypatch.setattr(s, "inspect", lambda *_: all_inputs)
        if fault == "extra":
            (out.parent / "unexpected").touch()
        if fault == "folder":
            out.parent.chmod(0o755)
        if fault == "raced":
            dest.mkdir(mode=0o700)

    all_inputs = s.inspect(root, pin)
    monkeypatch.setattr(job, "trial", interrupted)
    if fault == "seal":
        monkeypatch.setattr(job, "publish", lambda path, raw: s.publish(path, b"wrong"))
    with pytest.raises(Invalid, match=f"^{reason}$"):
        job.run(root, root, "ks2", pin)
    if fault == "raced":
        assert dest.is_dir() and not list(dest.iterdir())
    else:
        assert not dest.exists()


def test_cli_house_stdout_has_one_seal_after_retry(staged, monkeypatch, capsys):
    root, _, _ = staged
    monkeypatch.setattr(s, "NAMES", dict.fromkeys(s.NAMES, 1))
    pin = s.prepare(root)
    monkeypatch.setattr(job, "brain_ok", lambda _: None)
    args = [str(root), "house", str(root), "ks2", pin]

    def trial(brain, src, out, i, m):
        s.publish(out, receipts(s.locked(src), i, m))

    old = os.umask(0o077)
    try:
        monkeypatch.setattr(job, "trial", lambda *a: s.publish(a[2], b"null\n"))
        assert job.main(args) == 2
        assert capsys.readouterr() == ("", "ac7_receipt\n")
        monkeypatch.setattr(job, "trial", trial)
        assert job.main(args) == 0
    finally:
        os.umask(old)
    stdout, progress = capsys.readouterr()
    assert stdout == sha(s.locked(root / "ac7-house-ks2" / "index.json")) + "\n"
    assert len(progress.splitlines()) == 24


@pytest.mark.parametrize(
    "reason",
    ["ac7_outside", "ac7_arms", "ac7_race", "ac7_publication", "ac7_pass", "ac7_suite"],
)
def test_cli_preserves_closed_reasons_only(monkeypatch, root, capsys, reason):
    def fail(*_):
        raise Invalid(reason)

    monkeypatch.setattr(job, "run", fail)
    old = os.umask(0o077)
    try:
        assert job.main([str(root), "house", str(root), "ks2", "bad"]) == 2
    finally:
        os.umask(old)
    assert capsys.readouterr() == ("", reason + "\n")


@pytest.mark.parametrize("late", (False, True))
def test_ac5_must_stay_private_during_binding(staged, monkeypatch, late):
    root, _, _ = staged
    path = root / s.ac6.AC5_FILE
    evidence = s.ac6.evidence
    if not late:
        path.chmod(0o644)

    def release(r):
        assert late, "unsafe file reached evidence()"
        result = evidence(r)
        path.chmod(0o644)
        return result

    monkeypatch.setattr(s.ac6, "evidence", release)
    with pytest.raises(Invalid, match="^ac7_private$"):
        s.prepare(root)
    assert not (root / "ac7-columns").exists()


@pytest.mark.parametrize("malformed", ("duplicate", "nonfinite", "utf16"))
def test_jsonl_receipts_are_utf8_unique_and_finite(malformed):
    original = column("ks2")
    row = receipts(original, "off_off", "silent").removesuffix(b"\n")
    if malformed == "duplicate":
        row = b'{"observation_ms":3,' + row[1:]
    if malformed == "nonfinite":
        row = row.replace(b'"observation_ms":3', b'"observation_ms":1e999')
    if malformed == "utf16":
        row = row.decode().encode("utf-16le")
    with pytest.raises(Invalid, match="^ac7_receipt$"):
        job.validate_output(original, row + b"\n", "off_off", "silent")
