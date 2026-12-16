"""KS2. Generated PCM, artificial capture/worker responses, no ML or hardware."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest

from experiment import Invalid
from fresh_bank import publish
from hybrid_run import encode, sha
import rebind_reads as binder
import speaker_reads as s
from test_boundary_trace import _event, publish as clip
from test_rearm_proof import bits, compact
from test_speaker_reserve import synth

F = 1280
GIT = "4" * 40
FREE, READY = [4800, 47, 4], [2100, 49, 27]


def repin(folder):
    data = b"".join(
        f"{sha((folder/name).read_bytes())}  {name}\n".encode()
        for name in sorted(s.FILES)
    )
    (folder / "output.pins").write_bytes(data)
    return folder.name, sha(data)


def capture(bank, folder, manifest):
    # Emulate the Rust recorder with a real PCM digest per frame. Two intervals
    # share their geometry between arms. Only cur has a second publication.
    groups = {arm: [] for arm in ("cur", "h90")}
    waves = []
    for i, row in enumerate(manifest):
        wav = (bank / (row["id"] + ".wav")).read_bytes()
        pcm = np.frombuffer(wav, "<i2", offset=44).astype("<f4") / np.float32(32768)
        signal = dict(
            id=row["id"],
            wav=sha(wav),
            pcm=sha(pcm),
            frames=[sha(b) for b in pcm.reshape(-1, F)],
        )
        cur = _event(row)
        h90 = deepcopy(cur)
        h90["secondary"] = h90["trace"][38][1] = 0.90625
        if i < 2:
            clip(cur)
            clip(h90, kind=5, score=0.90625, tail="continued")
        if i == 0:
            clip(cur, first=62, last=98, score=0.9375, tail="unknown")
        groups["cur"].append(cur)
        groups["h90"].append(h90)
        scores = [
            dict(
                vad=bits(0.1),
                primary=bits(a),
                bank=bits(b),
                probe=bits(0.90625 if j == 38 else 0.25),
                native_wake_ms=bits(c),
            )
            for j, (a, b, c) in enumerate(cur["trace"])
        ]
        waves.append(dict(signal=signal, scores=scores))
    key = s._key()
    archive = dict(key=key, waves=waves)
    body = compact(dict(sha256=sha(compact(archive)), bank=archive))
    (folder / s.SCORES).write_bytes(body)
    (folder / "commit").write_text(s.PRODUCER + "\n")
    for arm, rows in groups.items():
        filename = arm + "-ks1.jsonl"
        writer = arm == "h90"
        frames = sum(r["frames"] for r in rows)
        data = b"".join(map(encode, rows))
        meta = dict(
            schema=binder.CACHE,
            mode="write" if writer else "read",
            cases=len(rows),
            frames=frames,
            capture_sha256=sha(data),
            cache_sha256=sha(body),
            requested=key if writer else dict(key, probe=None),
            stored=key,
            policy=dict(
                threshold=binder.THRESHOLD,
                probe_min=binder.PROBE_MIN if writer else None,
                settle_ms=0,
                probe_delay_ms=0,
            ),
            trace_wake_timing="native_ms" if writer else "recorded_native_ms",
            recorded_wake_sum_ms=float(frames),
            replay_lookup_sum_ms=None if writer else 2.0,
            pipeline_wall_sum_ms=12.0,
            parakeet="live",
        )
        (folder / filename).write_bytes(data)
        (folder / (filename + ".cache.json")).write_bytes(encode(meta))
        (folder / (arm + "-ks1.time")).write_bytes(b"unused timer")
    return repin(folder)


def setup(root, monkeypatch, *, full=False):
    bank, folder = root / "ks1-bank-a", root / "rc40ks2a2"
    folder.mkdir(mode=0o700)

    # Only Git, installed wheels, neural weights, machine telemetry and
    # inference are doubles. Leave the EA13 reader, padding and binding live.
    def version(argv):
        assert argv[0] == "git" and argv[1] in {"status", "rev-parse"}
        return "" if argv[1] == "status" else GIT

    monkeypatch.setattr(s.exp, "version", version)
    monkeypatch.setattr(s.br.fa, "_packages", lambda: dict(versions={"toy": "1"}))
    monkeypatch.setattr(s.br.si, "weights", lambda _: {"toy": 1})
    if full:
        pin = s.ks.freeze(root, bank, synth)
    else:
        # Reduced grid for adversarial tests. Only the full run claims
        # KS1 grid coverage. Use its real wave generator even here.
        bank.mkdir(mode=0o700)
        rows = []
        for c in list(s.ks.grid())[:2]:
            r, wav = s.ks._mix(c, synth(c["voice"], c["text"], c["speed"]))
            publish(bank / (r["id"] + ".wav"), wav)
            rows.append(r)
        manifest = b"".join(map(encode, rows))
        publish(bank / "manifest.jsonl", manifest)
        pin = sha(manifest)

        def reduced(path, cases, sealed):
            assert path == bank and cases == rows and sealed

        monkeypatch.setattr(s.ks, "_check", reduced)
    monkeypatch.setattr(s, "MANIFEST", pin)
    (folder / "inputs.sha").write_bytes(b"synthetic-only\n")
    monkeypatch.setattr(s, "INPUTS", sha((folder / "inputs.sha").read_bytes()))
    rows = [json.loads(b) for b in (bank / "manifest.jsonl").read_bytes().splitlines()]
    binding = capture(bank, folder, rows)
    calls = []

    def infer(model, worker, view, cell):
        assert model == "model" and worker == "worker" and cell == "000"
        assert view.ndim == 1 and view.dtype == np.float32
        calls.append(view.copy())
        result = dict(
            text=f"synthetic-{len(calls)}",
            avg_logprob=-0.3,
            no_speech_prob=0.02,
            compression_ratio=1.0,
        )
        return result, dict(worker_ms=3, cpu_ms=1.0, wall_ms=3.4)

    fa = s.br.fa
    monkeypatch.setattr(fa, "_environment", lambda: None)
    monkeypatch.setattr(
        fa, "_model", lambda r: ("model", dict(before=FREE, load_ms=25.0, ready=READY))
    )
    monkeypatch.setattr(fa, "_worker", lambda: "worker")
    monkeypatch.setattr(fa, "_invoke", infer)
    monkeypatch.setattr(fa, "_sample", lambda: READY)
    monkeypatch.setattr(s.br.recognize, "gpu_mib", lambda: 400)
    return SimpleNamespace(
        root=root,
        out=root / "ks2-check",
        folder=folder,
        bank=bank,
        binding=binding,
        rows=rows,
        calls=calls,
    )


@pytest.fixture
def toy(tmp_path, monkeypatch):
    return setup(tmp_path.resolve(), monkeypatch)


def must_not_run(*args, **kwargs):
    pytest.fail("attempted to use a GPU or decode while verifying")


def invoke(lab, capsys, *options):
    argv = [str(lab.root), str(lab.out), "--capture", *lab.binding, *options]
    status = s.main(argv)
    return status, capsys.readouterr().out


def test_complete_ks1_bank_decoded_once_per_interval_and_verified_offline(
    monkeypatch, capsys
):
    with TemporaryDirectory(prefix="ks2-toy-") as tmp:
        lab = setup(Path(tmp).resolve(), monkeypatch, full=True)
        status, output = invoke(lab, capsys)
        assert status == 0
        seal = sha256((lab.out / "report.json").read_bytes()).hexdigest()
        assert output == seal + "\n"
        assert len(lab.calls) == 6
        for a, b in zip(lab.calls[::2], lab.calls[1::2], strict=True):
            assert np.array_equal(b, np.pad(a, (5120, 0)))
        for name in ("_model", "_worker", "_sample", "_invoke", "_environment"):
            monkeypatch.setattr(s.br.fa, name, must_not_run)
        monkeypatch.setattr(s.br.recognize, "gpu_mib", must_not_run)
        assert invoke(lab, capsys, "--seal", seal) == (0, output)
        cases, events, columns, report = s.load_verified(
            lab.root, lab.out, lab.binding, seal
        )
        assert list(cases.values()) == lab.rows
        assert list(events) == list(columns) == ["cur", "h90"]
        assert report["signals"] == len(cases) == 216 and report["source"]["git"] == GIT
        assert report["deliveries"] == 5 and report["unique_pairs"] == 3
        assert report["files"] == {k: sha(data) for k, data in columns.items()}
        assert report["schema"] == "nexa-ks2-reads-v1" and report["synthetic_only"]
        assert not report["production_authorized_by_report"]
        assert {p.name for p in lab.out.iterdir()} == {
            "cur.jsonl",
            "h90.jsonl",
            "report.json",
        }
        assert lab.out.stat().st_mode & 0o777 == 0o700
        assert all(p.stat().st_mode & 0o777 == 0o600 for p in lab.out.iterdir())
        a, b, c = [json.loads(line) for line in columns["cur"].splitlines()]
        d, e = [json.loads(line) for line in columns["h90"].splitlines()]
        assert a["reads"] == d["reads"] != c["reads"] == e["reads"]
        assert (a["clip"], b["clip"], c["clip"]) == (0, 1, 0)
        assert (a["kind"], d["kind"]) == (1, 5)
        assert (a["command_tail"], d["command_tail"]) == ("quiet", "continued")
        assert d["shadow"] == "synthetic verifier" and a["shadow"] == ""
        assert events["cur"][-1]["clips"] == events["h90"][-1]["clips"] == []
        assert b"synthetic-" not in (lab.out / "report.json").read_bytes()


def test_minimal_run(toy, capsys):
    status, text = invoke(toy, capsys)
    assert status == 0
    assert invoke(toy, capsys, "--seal", text.strip()) == (0, text)


def revise(folder, change):
    # Give the mutation a freshly signed sidecar and inventory so rejection
    # must come from validation inside the capture, not just the file hash.
    path = folder / "h90-ks1.jsonl"
    link = folder / "h90-ks1.jsonl.cache.json"
    rows = [json.loads(x) for x in path.read_bytes().splitlines()]
    meta = json.loads(link.read_bytes())
    change(rows, meta)
    data = b"".join(map(encode, rows))
    path.write_bytes(data)
    link.write_bytes(encode(dict(meta, capture_sha256=sha(data))))
    return repin(folder)


@pytest.mark.parametrize(
    "fault,code",
    [
        ("commit", "ks2_binding"),
        ("inputs.sha", "ks2_binding"),
        ("raw", "ks2_binding"),
        ("extra", "ks2_inventory"),
        ("alias", "ks2_inventory"),
        ("corrupt_cache", "ks2_archive"),
        ("capture_pin", "ep_seal"),
        ("manifest", "ks1_pin"),
        ("wav", "ks2_wav"),
    ],
)
def test_only_exact_synthetic_inputs_can_start_inference(toy, monkeypatch, fault, code):
    t = toy
    monkeypatch.setattr(s, "_decode", must_not_run)
    if fault in ("commit", "inputs.sha"):
        (t.folder / fault).write_bytes(b"x")
        t.binding = repin(t.folder)
    elif fault == "raw":
        (t.folder / "cur-ks1.jsonl").write_bytes(b"{}\n")
    elif fault == "extra":
        (t.folder / "private.txt").write_bytes(b"foreign")
    elif fault == "alias":
        path = t.folder / "cur-ks1.time"
        path.unlink()
        path.symlink_to(t.folder / "commit")
    elif fault == "corrupt_cache":
        path = t.folder / s.SCORES
        pack = json.loads(path.read_bytes())
        pack["bank"]["waves"][0]["signal"]["frames"][0] = "0" * 64
        path.write_bytes(compact(pack))
        t.binding = repin(t.folder)
    elif fault == "capture_pin":
        t.binding = t.folder.name, "0" * 64
    elif fault == "manifest":
        (t.bank / "manifest.jsonl").write_bytes(b"{}\n")
    else:
        (t.bank / (t.rows[0]["id"] + ".wav")).write_bytes(b"x")
    with pytest.raises(Invalid, match=f"^{code}$"):
        s._run(t.root, t.out, t.binding, None)
    assert not t.out.exists()


@pytest.mark.parametrize(
    "mutation,code",
    [
        (lambda r, m: r.reverse(), "ea1_order"),
        (lambda r, m: r[0]["clips"][0].update(start=1), "bad_clip"),
        (lambda r, m: r[0]["clips"][0].update(end=23 * F), "ea1_duration"),
        (lambda r, m: r[0]["clips"][0].update(score=0.71), "ea1_score"),
        (lambda r, m: r[0]["trace"][0].__setitem__(1, 0.07), "ks2_probe_trace"),
        (lambda r, m: r[0]["trace"][1].__setitem__(0, 0.07), "ks2_probe_trace"),
        (lambda r, m: m["policy"].update(probe_min=0.7), "ea1_recipe"),
        (lambda r, m: m["stored"].update(arch="arm64"), "ea1_recipe"),
        (lambda r, m: m.update(replay_lookup_sum_ms=0), "ks2_cache_meta"),
        (lambda r, m: m.update(cases=2.0), "ks2_cache_meta"),
    ],
)
def test_resealed_native_corruption_is_not_an_observation(toy, mutation, code):
    binding = revise(toy.folder, mutation)
    with pytest.raises(Invalid, match=f"^{code}$"):
        s._run(toy.root, toy.out, binding, None)
    assert toy.calls == [] and not toy.out.exists()


@pytest.mark.parametrize(
    "fault,code",
    [
        ("seal", "ks2_report"),
        ("foreign", "ks2_outputs"),
        ("duplicate", "ks2_evidence"),
        ("column", "ks2_evidence"),
        ("vote", "ep_binding"),
        ("shared", "ep_binding"),
        ("git", "ep_report"),
        ("margin", "ep_report"),
        ("overheat", "fa1_gpu_budget"),
        ("timer", "ks2_evidence"),
        ("mode", "ks2_private"),
        ("link", "ks2_private"),
    ],
)
def test_reject_changed_bytes_even_if_resealed(toy, monkeypatch, capsys, fault, code):
    t = toy
    status, line = invoke(t, capsys)
    assert status == 0
    pin = line.strip()
    report = t.out / "report.json"
    column = t.out / "h90.jsonl"
    info = json.loads(report.read_bytes())
    if fault == "seal":
        pin = "0" * 64
    elif fault == "foreign":
        (t.out / ".unexpected").write_bytes(b"foreign")
    elif fault == "column":
        column.write_bytes(column.read_bytes() + b"\n")
    elif fault == "link":
        column.unlink()
        column.symlink_to(t.out / "cur.jsonl")
    elif fault == "mode":
        column.chmod(0o644)
    else:
        if fault == "git":
            info["source"]["git"] = "0" * 40
        elif fault == "margin":
            info["padding_ms"] = 250
        elif fault == "timer":
            info["load"]["load_ms"] = False
        elif fault == "overheat":
            info["samples"][0][1][1] = 79
        else:
            rows = [json.loads(x) for x in column.read_bytes().splitlines()]
            if fault == "shared":
                rows[0]["reads"][0]["text"] = "different recognition"
            elif fault == "vote":
                rows[0]["shadow"] = "changed verifier"
            else:
                rows.append(rows[0])
            column.write_bytes(b"".join(map(encode, rows)))
            info["files"]["h90"] = sha(column.read_bytes())
        report.write_bytes(encode(info))
        pin = sha(report.read_bytes())
    monkeypatch.setattr(s, "_decode", must_not_run)
    with pytest.raises(Invalid, match=f"^{code}$"):
        s.load_verified(t.root, t.out, t.binding, pin)
    assert invoke(t, capsys, "--seal", pin) == (2, "KS2 rejected\n")


def test_refuses_implicit_generation_and_invalid_paths(toy, monkeypatch, capsys):
    monkeypatch.setattr(s, "_decode", must_not_run)
    for seal in (None, "", 0, "A" * 64):
        with pytest.raises(Invalid, match="^ks2_seal$"):
            s.load_verified(toy.root, toy.out, toy.binding, seal)
    toy.binding = "../private-placeholder", toy.binding[1]
    assert invoke(toy, capsys) == (2, "KS2 rejected\n")
    for out in (toy.root / "ks2", toy.out / "ks2-bad", toy.folder):
        with pytest.raises(Invalid, match="^ks2_path$"):
            s._run(toy.root, out, toy.binding, None)
    assert not toy.out.exists()


def test_weights_moving_during_inference_leave_no_report(toy, monkeypatch):
    readings = iter(["initial", "changed"])
    monkeypatch.setattr(s.br.si, "weights", lambda _: next(readings))
    with pytest.raises(Invalid, match="^ks2_drift$"):
        s._run(toy.root, toy.out, toy.binding, None)
    assert toy.calls and not toy.out.exists()


def test_empty_delivery_arm_is_distinct_from_missing_column(toy, capsys):
    def empty(rows, _):
        for row in rows:
            row.update(clips=[], selected=0, no_speech=1)

    toy.binding = revise(toy.folder, empty)
    status, line = invoke(toy, capsys)
    assert status == 0 and (toy.out / "h90.jsonl").read_bytes() == b""
    cases, events, columns, report = s.load_verified(
        toy.root, toy.out, toy.binding, line.strip()
    )
    assert len(cases) == len(events["h90"]) == 2
    assert columns["h90"] == b"" and report["deliveries"] == report["unique_pairs"] == 3
    (toy.out / "h90.jsonl").unlink()
    assert invoke(toy, capsys, "--seal", line.strip()) == (2, "KS2 rejected\n")


def test_repeated_creation_cannot_reopen_inference(toy, capsys, monkeypatch):
    status, output = invoke(toy, capsys)
    assert status == 0
    monkeypatch.setattr(s, "_decode", must_not_run)
    assert invoke(toy, capsys) == (2, "KS2 rejected\n")
    assert invoke(toy, capsys, "--seal", output.strip()) == (0, output)


def test_writer_reserves_before_inference_and_keeps_verification_free(
    toy, monkeypatch, capsys
):
    decode = s._decode

    def contend(*args):
        assert not toy.out.exists()
        with monkeypatch.context() as extra:
            extra.setattr(s, "_inputs", must_not_run)
            with pytest.raises(BlockingIOError):
                s._run(toy.root, toy.out, toy.binding, None)
        return decode(*args)

    monkeypatch.setattr(s, "_decode", contend)
    status, output = invoke(toy, capsys)
    assert status == 0 and len(toy.calls) == 6
    with s._directory(toy.root) as parent:
        s.fcntl.flock(parent, s.fcntl.LOCK_EX | s.fcntl.LOCK_NB)
        assert invoke(toy, capsys, "--seal", output.strip()) == (0, output)


@pytest.mark.parametrize("stop", [1, 2, 3, 4, 5])
def test_interrupt_at_each_sync_leaves_absence_or_a_complete_sealable_output(
    toy, capsys, monkeypatch, stop
):
    sync = s.os.fsync
    steps = []

    def interrupt(fd):
        steps.append(s.os.fstat(fd))
        assert toy.out.exists() == (len(steps) == 5)
        if len(steps) == stop:
            raise KeyboardInterrupt
        sync(fd)

    with monkeypatch.context() as extra:
        extra.setattr(s.os, "fsync", interrupt)
        with pytest.raises(KeyboardInterrupt):
            s._run(toy.root, toy.out, toy.binding, None)
    assert len(steps) == stop
    assert not list(toy.root.glob(".ks2-*"))
    if stop < 5:
        assert not toy.out.exists()
        assert invoke(toy, capsys)[0] == 0
    else:
        assert all(s.stat.S_ISREG(x.st_mode) for x in steps[:3])
        assert all(s.stat.S_ISDIR(x.st_mode) for x in steps[3:])
        assert s.os.path.samestat(steps[3], toy.out.stat())
        assert s.os.path.samestat(steps[4], toy.root.stat())
    seal = sha((toy.out / s.REPORT).read_bytes())
    assert invoke(toy, capsys, "--seal", seal) == (0, seal + "\n")


@pytest.mark.parametrize("kind", ["empty", "occupied", "file", "dangling", "link"])
def test_no_replace_even_if_foreign_target_arrives_at_the_rename(
    toy, capsys, monkeypatch, kind
):
    install = s._install
    other = toy.root / "other"
    other.mkdir()
    target = toy.out
    observed = []

    def race(parent, source, destination, node):
        assert not target.exists()
        assert {p.name for p in (toy.root / source).iterdir()} == s.OUTPUTS | {s.REPORT}
        if kind in {"empty", "occupied"}:
            target.mkdir()
            if kind == "occupied":
                (target / "keep").write_bytes(b"keep")
        elif kind == "file":
            target.write_bytes(b"keep")
        else:
            target.symlink_to(other if kind == "link" else other / "missing")
        observed.append(target.lstat())
        install(parent, source, destination, node)

    monkeypatch.setattr(s, "_install", race)
    with pytest.raises(Invalid, match="^ks2_install$"):
        s._run(toy.root, target, toy.binding, None)
    assert s.os.path.samestat(target.lstat(), observed[0])
    assert not list(other.iterdir()) and not list(toy.root.glob(".ks2-*"))
    if kind == "occupied":
        assert (target / "keep").read_bytes() == b"keep"
    elif kind == "file":
        assert target.read_bytes() == b"keep"
    elif kind == "empty":
        assert not list(target.iterdir())
    monkeypatch.setattr(s, "_decode", must_not_run)
    assert invoke(toy, capsys) == (2, "KS2 rejected\n")


def test_substituted_staging_directory_is_neither_published_nor_deleted(
    toy, monkeypatch
):
    install = s._install
    foreign = toy.root / "foreign"
    foreign.mkdir()
    (foreign / "cur.jsonl").write_bytes(b"keep")

    def swap(parent, source, destination, node):
        stage = toy.root / source
        stage.rename(toy.root / "moved")
        stage.symlink_to(foreign)
        install(parent, source, destination, node)

    monkeypatch.setattr(s, "_install", swap)
    with pytest.raises(Invalid, match="^ks2_stage$"):
        s._run(toy.root, toy.out, toy.binding, None)
    assert not s.os.path.lexists(toy.out)
    assert (foreign / "cur.jsonl").read_bytes() == b"keep"
    assert next(toy.root.glob(".ks2-*")).is_symlink()


def test_prepublication_drift_never_exposes_output_and_a_stale_partial_is_ignored(
    toy, monkeypatch, capsys
):
    orphan = toy.root / ".ks2-previous"
    orphan.mkdir(mode=0o700)
    (orphan / "cur.jsonl").write_bytes(b"untouched")
    check = s._check_output

    def corrupt(stage, *args):
        assert not toy.out.exists()
        (stage / "cur.jsonl").write_bytes(b"changed")
        check(stage, *args)

    with monkeypatch.context() as extra:
        extra.setattr(s, "_check_output", corrupt)
        with pytest.raises(Invalid, match="^ks2_columns$"):
            s._run(toy.root, toy.out, toy.binding, None)
    assert not toy.out.exists() and list(toy.root.glob(".ks2-*")) == [orphan]
    assert invoke(toy, capsys)[0] == 0
    assert (orphan / "cur.jsonl").read_bytes() == b"untouched"
