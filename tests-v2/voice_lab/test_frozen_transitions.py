"""TR1-P. Real seals and temporary files, fake Git and fake test process only."""

import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

import frozen_transitions as ft
from experiment import Invalid
from hybrid_run import encode, sha
from test_profile_stage import column, receipts


TEST = "synthetic_voice_transitions"
NAME = b"test synthetic_voice_transitions ... ok\n"
SUMMARY = (
    b"test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; "
    b"8 filtered out; finished in 0.25s\n"
)
GIT = (
    ("git", "rev-parse", "--show-toplevel"),
    ("git", "rev-parse", "--verify", "HEAD"),
    ("git", "status", "--porcelain", "--untracked-files=all"),
)
PINS = {
    "50": (
        "4af7fe0d2f74095e28ba4170461b92f37707d49c",
        "5a806ee4ed3be6cab8a0644be2c14e0529475a2b1208a5755976abbaeeed15e7",
    ),
    "51": (
        "9a1ed0ce21d9a3e451208f095e9d61223107e376",
        "fa8bf751f23313c9f47bd2cf1c01cc066518b9fc986e4cbb8d05163d843b5e39",
    ),
    "52": (
        "7f4d90b84826350a6aa24f90d0b39f28c55950d4",
        "2b0c201ba98aa8f81ae18d76002023258205674c406e1b98adf2c291fe326c54",
    ),
    "52f": (
        "f42fff3ef2b84c0deec251d3bf26b48b73b7b632",
        "9c05c1b87026f6af42468e7fdfcfc1b72b88478c847659cb223d6d772f60ad03",
    ),
}


def test_only_frozen_binary_identities():
    assert ft.PROGRAM == Path(
        "target/debug/build/nexa-brain/20fd2add1bb02302/out/voice_lab-20fd2add1bb02302"
    )
    assert ft.TARGETS == PINS
    for version, (commit, executable) in PINS.items():
        assert ft.identity(version) == dict(
            commit=commit, executable=executable, test=TEST, concurrency=4
        )
    for invalid in (50, True, None, "050", "53", "51\n"):
        with pytest.raises(Invalid, match="^tr1p_version$"):
            ft.identity(invalid)


def private(path, content, mode=0o600):
    path.write_bytes(content)
    path.chmod(mode)


def no_child(*args, **kwargs):
    pytest.fail("a real process must never be started")


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "Popen", no_child)
    monkeypatch.setattr(ft, "sys", SimpleNamespace(platform="linux"))
    for name in (
        "RUSTFLAGS",
        "LD_PRELOAD",
        "GIT_DIR",
        "NEXA_LAB_SUGGESTION",
        "NEXA_LAB_RECEIPTS",
        "CUDA_VISIBLE_DEVICES",
    ):
        monkeypatch.setenv(name, "must-not-be-inherited")

    root = tmp_path.resolve()
    brain, work = root / "brain", root / "work"
    work.mkdir(mode=0o700)
    program = brain / ft.PROGRAM
    program.parent.mkdir(parents=True)
    markers = {v: ("inert fixture " + v).encode() for v in PINS}
    monkeypatch.setattr(
        ft, "TARGETS", {v: (commit, sha(markers[v])) for v, (commit, _) in PINS.items()}
    )
    private(program, markers["50"], 0o700)
    source = column("trial", count=2)
    src = work / "input.jsonl"
    private(src, source)
    t = SimpleNamespace(
        brain=brain,
        program=program,
        markers=markers,
        src=src,
        dest=work / "output.jsonl",
        pin=sha(source),
        initial="on_off",
        mode="silent",
        version="50",
        output=receipts(source, "on_off", "silent"),
        stdout=NAME + SUMMARY,
        commands=[],
        calls=[],
        after=lambda: None,
        failure=None,
        git={
            GIT[0]: os.fsencode(brain) + b"\n",
            GIT[1]: PINS["50"][0].encode() + b"\n",
            GIT[2]: b"",
        },
    )

    def run(argv, **opts):
        t.commands.append(argv)
        assert opts["cwd"] == brain
        assert (
            opts["check"] is True
            and opts["stdin"] == opts["stderr"] == subprocess.DEVNULL
        )
        assert opts["stdout"] == subprocess.PIPE
        if argv[0] == "git":
            assert argv in GIT and opts["timeout"] == 20
            assert "must-not-be-inherited" not in opts["env"].values()
            assert opts["env"]["GIT_CONFIG_NOSYSTEM"] == "1"
            return SimpleNamespace(stdout=t.git[argv])
        assert argv[0] == str(program)
        t.calls.append((argv, opts))
        if t.failure is not None:
            raise t.failure
        assert not os.path.lexists(t.dest)
        if t.output is not None:
            private(t.dest, t.output)
        t.after()
        return SimpleNamespace(stdout=t.stdout)

    monkeypatch.setattr(subprocess, "run", run)
    return t


def execute(t):
    return ft.execute(t.brain, t.version, t.src, t.dest, t.pin, t.initial, t.mode)


@pytest.mark.parametrize("version", sorted(PINS))
@pytest.mark.parametrize("initial", ["off_off", "on_off", "off_on", "on_on"])
@pytest.mark.parametrize("mode", ["silent", "turn_on", "turn_off"])
def test_exact_test_command_isolated_environment_and_both_source_checks(
    lab, version, initial, mode
):
    lab.version, lab.initial, lab.mode = version, initial, mode
    lab.git[GIT[1]] = PINS[version][0].encode() + b"\n"
    private(lab.program, lab.markers[version], 0o700)
    lab.output = receipts(lab.src.read_bytes(), initial, mode)
    assert execute(lab) == sha(lab.output)
    assert lab.dest.read_bytes() == lab.output
    command = (str(lab.program), "--ignored", "--exact", TEST, "--test-threads=1")
    assert lab.commands == [*GIT, command, *GIT]
    env = dict(
        LC_ALL="C",
        PATH="/usr/bin:/bin",
        CUDA_VISIBLE_DEVICES="",
        NEXA_LAB_CONCURRENCY="4",
        NEXA_LAB_INITIAL=initial,
        NEXA_LAB_DECISIONS=str(lab.src),
        NEXA_LAB_TRANSITIONS=str(lab.dest),
    )
    if mode != "silent":
        env["NEXA_LAB_SUGGESTION"] = mode
    assert lab.calls == [
        (
            command,
            dict(
                cwd=lab.brain,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
                umask=0o077,
                timeout=900,
                check=True,
            ),
        )
    ]


@pytest.mark.parametrize(
    ("fault", "why"),
    [
        ("initial", "tr1p_condition"),
        ("mode", "tr1p_condition"),
        ("pin_type", "tr1p_condition"),
        ("self", "tr1p_condition"),
        ("suffix", "tr1p_condition"),
        ("outside", "tr1p_condition"),
        ("existing", "tr1p_condition"),
        ("dangling", "tr1p_condition"),
        ("directory", "ac7_private"),
        ("inside_git", "ac7_outside"),
        ("input", "ac7_private"),
        ("linked", "ac7_private"),
        ("alias", "ac7_outside"),
        ("pin", "ac7_seal"),
        ("version", "tr1p_version"),
        ("platform", "tr1p_brain"),
        ("root", "tr1p_brain"),
    ],
)
def test_bad_batch_never_starts_even_git(lab, monkeypatch, fault, why):
    if fault == "initial":
        lab.initial = "on"
    elif fault == "mode":
        lab.mode = "arbitrary"
    elif fault == "pin_type":
        lab.pin = lab.pin.encode()
    elif fault == "self":
        lab.dest = lab.src
    elif fault == "suffix":
        lab.dest = lab.dest.with_suffix(".json")
    elif fault == "outside":
        lab.dest = lab.brain / lab.dest.name
    elif fault == "existing":
        private(lab.dest, b"preserve")
    elif fault == "dangling":
        lab.dest.symlink_to("missing")
    elif fault == "directory":
        lab.src.parent.chmod(0o750)
    elif fault == "inside_git":
        (lab.src.parent / ".git").touch()
    elif fault == "input":
        lab.src.chmod(0o640)
    elif fault == "linked":
        lab.src.with_suffix(".copy").hardlink_to(lab.src)
    elif fault == "alias":
        real = lab.src.rename(lab.src.with_suffix(".copy"))
        lab.src.symlink_to(real)
    elif fault == "pin":
        lab.pin = "a" * 64
    elif fault == "version":
        lab.version = "49"
    elif fault == "platform":
        ft.sys.platform = "darwin"
    else:
        monkeypatch.setattr(ft, "os", SimpleNamespace(path=os.path, getuid=lambda: 0))
    with pytest.raises(Invalid, match=f"^{why}$"):
        execute(lab)
    assert not lab.commands and not lab.calls
    if fault == "existing":
        assert lab.dest.read_bytes() == b"preserve"
    if fault == "dangling":
        assert lab.dest.is_symlink()


def swap_inode(path):
    saved = path.rename(path.with_suffix(".previous"))
    shutil.copy2(saved, path)
    assert not path.samefile(saved)


@pytest.mark.parametrize(
    ("fault", "why"),
    [
        ("toplevel", "tr1p_brain"),
        ("revision", "tr1p_brain"),
        ("dirty", "tr1p_brain"),
        ("target", "ac7_brain"),
        ("ancestor", "tr1p_binary"),
        ("mode", "tr1p_binary"),
        ("owner", "tr1p_binary"),
        ("alias", "tr1p_binary"),
        ("hardlink", "tr1p_binary"),
        ("content", "tr1p_binary"),
        ("during_digest", "tr1p_binary"),
        ("missing", "tr1p_failure"),
    ],
)
def test_wrong_or_unstable_program_never_runs(lab, monkeypatch, fault, why):
    p = lab.program
    if fault == "toplevel":
        lab.git[GIT[0]] = os.fsencode(lab.brain.parent) + b"\n"
    elif fault == "revision":
        lab.git[GIT[1]] = PINS["51"][0].encode() + b"\n"
    elif fault == "dirty":
        lab.git[GIT[2]] = b"?? surprise\n"
    elif fault in ("target", "ancestor", "alias"):
        link = {"target": lab.brain / "target", "ancestor": p.parent, "alias": p}[fault]
        link.symlink_to(link.rename(link.with_suffix(".real")))
    elif fault == "mode":
        p.chmod(0o755)
    elif fault == "owner":
        # Model only the runner's UID check. Keep actual file ownership intact.
        monkeypatch.setattr(
            ft,
            "os",
            SimpleNamespace(
                path=os.path, fsencode=os.fsencode, getuid=lambda: os.getuid() + 1
            ),
        )
    elif fault == "hardlink":
        p.with_suffix(".link").hardlink_to(p)
    elif fault == "content":
        private(p, lab.markers["51"], 0o700)
    elif fault == "during_digest":
        digest = ft.exp.digest

        def change(path):
            pin = digest(path)
            swap_inode(path)
            return pin

        monkeypatch.setattr(ft.exp, "digest", change)
    else:
        p.unlink()
    with pytest.raises(Invalid, match=f"^{why}$"):
        execute(lab)
    assert not lab.calls and not lab.dest.exists()


@pytest.mark.parametrize(
    ("fault", "why"),
    [
        ("program", "tr1p_drift"),
        ("directory", "tr1p_drift"),
        ("revision", "tr1p_brain"),
        ("input", "ac7_seal"),
        ("output_mode", "ac7_private"),
        ("link", "ac7_private"),
        ("missing", "ac7_private"),
    ],
)
def test_recheck_after_one_execution_never_retries(lab, fault, why):
    def change():
        if fault == "program":
            swap_inode(lab.program)
        elif fault == "directory":
            folder = lab.src.parent
            previous = folder.rename(folder.with_suffix(".previous"))
            shutil.copytree(previous, folder)
        elif fault == "revision":
            lab.git[GIT[1]] = PINS["51"][0].encode() + b"\n"
        elif fault == "input":
            private(lab.src, column("other", count=2))
        elif fault == "output_mode":
            lab.dest.chmod(0o644)
        elif fault == "link":
            lab.dest.with_suffix(".copy").hardlink_to(lab.dest)

    if fault == "missing":
        lab.output = None
    lab.after = change
    with pytest.raises(Invalid, match=f"^{why}$"):
        execute(lab)
    assert len(lab.calls) == 1


@pytest.mark.parametrize(
    "stdout",
    [
        SUMMARY,
        NAME,
        NAME + SUMMARY + SUMMARY,
        b"test synthetic_voice_decisions ... ok\n" + SUMMARY,
        NAME + SUMMARY.replace(b"1 passed", b"0 passed"),
        NAME + SUMMARY.replace(b"0 ignored", b"1 ignored"),
    ],
)
def test_must_have_exact_pass_and_one_summary_even_with_valid_receipts(lab, stdout):
    lab.stdout = stdout
    with pytest.raises(Invalid, match="^tr1p_test$"):
        execute(lab)
    assert len(lab.calls) == 1 and lab.dest.read_bytes() == lab.output


@pytest.mark.parametrize(
    "error",
    [
        subprocess.TimeoutExpired("synthetic", 1),
        subprocess.CalledProcessError(1, "synthetic"),
        OSError("synthetic"),
    ],
)
def test_failed_process_is_discrete_and_never_retried(lab, error, capsys):
    lab.failure = error
    with pytest.raises(Invalid, match="^tr1p_failure$"):
        execute(lab)
    assert len(lab.calls) == 1 and not lab.dest.exists()
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    ("fault", "why"),
    [
        ("foreign", "ea2_receipt_pin"),
        ("control", "ea2_receipt_pin"),
        ("concurrency", "ea2_receipt_pin"),
        ("light", "tr1p_initial"),
        ("cosmos", "tr1p_initial"),
        ("boolean", "tr1p_initial"),
        ("partial", "tr1p_size"),
        ("newline", "ea2_records"),
        ("duplicate_key", "ea2_duplicate"),
    ],
)
def test_mismatch_in_only_the_last_receipt_fails(lab, fault, why):
    rows = ft.proof.records(lab.output, False)
    last = rows[-1]
    if fault == "foreign":
        last["input_sha256"] = list(bytes.fromhex(sha(column("other", count=2))))
    elif fault == "control":
        last["suggestion"] = "turn_off"
    elif fault == "concurrency":
        last["concurrency"] = 4.0
    elif fault == "light":
        last["transition"]["before"]["light_on"] = False
    elif fault == "cosmos":
        last["transition"]["before"]["cosmos"] = True
    elif fault == "boolean":
        last["transition"]["before"]["cosmos"] = 0
    elif fault == "partial":
        rows.pop()
    lab.output = b"".join(map(encode, rows))
    if fault == "newline":
        lab.output = lab.output[:-1]
    if fault == "duplicate_key":
        lab.output = encode(rows[0]) + b'{"clip":0,' + encode(last)[1:]
    with pytest.raises(Invalid, match=f"^{why}$"):
        execute(lab)
    assert len(lab.calls) == 1


@pytest.mark.parametrize("fault", ["permuted_ids", "clip", "boolean_clip"])
def test_matching_batch_hash_does_not_authenticate_another_delivery(lab, fault):
    rows = ft.proof.records(lab.output, False)
    a, b = rows
    assert a["id"] != b["id"] and a["clip"] == b["clip"] == 0
    if fault == "permuted_ids":
        a["id"], b["id"] = b["id"], a["id"]
    elif fault == "clip":
        b["clip"] = 1
    else:
        b["clip"] = False
    # Keep the valid batch, control, concurrency and initial state. Only
    # the binding between a receipt and its ordered (id, clip) has changed.
    ft.proof.bind_receipts(lab.src.read_bytes(), rows, None)
    lab.output = b"".join(map(encode, rows))
    keys = [(r["id"], r["clip"]) for r in ft.proof.records(lab.src.read_bytes(), True)]
    with pytest.raises(Invalid, match="^ep_key$"):
        ft.trial.ep._slots(lab.output, keys)
    with pytest.raises(Invalid):
        execute(lab)
    assert len(lab.calls) == 1


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("brightness", 254, "mixed_tr1_initial"),
        ("rgb", [0, 0, 254], "mixed_tr1_initial"),
        ("brightness", True, "invalid_tr1_state"),
        ("rgb", [False, 0, 255], "invalid_tr1_state"),
        ("extra", 0, "invalid_tr1_state"),
    ],
)
def test_entire_initial_state_must_match_fixed_house(lab, field, value, reason):
    rows = ft.proof.records(lab.output, False)
    baseline = {(r["id"], r["clip"]): r for r in rows}
    profile = (4, None)
    ft.tr._project(baseline, lab.initial, profile)
    rows[-1]["transition"]["before"][field] = value
    # Confirm the downstream scoring contract would reject this exact receipt.
    with pytest.raises(Invalid, match=f"^{reason}$"):
        ft.tr._project(baseline, lab.initial, profile)
    lab.output = b"".join(map(encode, rows))
    with pytest.raises(Invalid):
        execute(lab)
    assert len(lab.calls) == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("id", ""),
        ("id", True),
        ("clip", False),
        ("clip", -1),
        ("schema", "unknown"),
        ("id", None),
    ],
)
def test_invalid_source_slot_rejected_before_process(lab, field, value):
    rows = ft.proof.records(lab.src.read_bytes(), True)
    rows[1][field] = rows[0]["id"] if value is None else value
    body = b"".join(map(encode, rows))
    private(lab.src, body)
    lab.pin = sha(body)
    with pytest.raises(Invalid, match="^tr1p_(input|duplicate)$"):
        execute(lab)
    assert lab.commands == []
    assert not lab.dest.exists()
