"""Reproducible fake scores, ASR and mock receipts on the small numeric bank."""

import copy
import json
import os
import shutil
import sys
import wave
from types import SimpleNamespace

import direct_wishes_eval as cli
import direct_wishes_evidence as evidence
import direct_wishes_score as score
import experiment as exp
import numpy as np
import pytest
import recognize
import test_bridge_proof as fixture
import test_direct_wishes as generator
import test_experiment as fake
import test_flow_pairs_analysis as frames
import test_paired_brain as doubles
from paired_brain_io import lines

sample, signed = generator.sample, generator.signed


def native(case, mode):
    event = frames.native(case, dict(zones=[case, case], gap_frames=0), "current")
    if case["family"] == "overlap" and case["profile"] == "far":
        event.update(clips=[], selected=0, detected=0)
    else:
        event["clips"][0].update(end=40 * 1280)
    return event


def readings(case, event):
    for i, c in enumerate(event["clips"]):
        text = case["text"]
        yield dict(
            schema=case["schema"],
            id=case["id"],
            clip=i,
            sha256=case["sha256"],
            samples=c["end"] - c["start"],
            cpu_ms=0.3,
            latency_ms=1.2,
            reads=[
                dict(
                    text=t,
                    model_id="whisper-v3-turbo",
                    latency_ms=0.7,
                    no_speech_prob=0.01,
                    compression_ratio=1.0,
                    avg_logprob=-0.2,
                )
                for t in (text, "do not echo this")
            ],
            reread_ms=2.0,
            reread_padding_ms=320,
            **{k: v for k, v in c.items() if k not in ("start", "end")},
        )


def meta(folder, events, script, hash_, mode):
    path = folder / "capture.jsonl"
    cache = fixture.sidecar(
        "current" if mode == "cur" else "h90", hash_, sum(e["frames"] for e in events)
    )
    for k in ("stored", "requested"):
        cache[k].update(arch="x86_64", ort=evidence.ORT, vad=evidence.VAD)
    if mode == "h90":
        cache.update(
            mode="write", replay_lookup_sum_ms=None, trace_wake_timing="native_ms"
        )
    cache.update(
        capture_sha256=exp.digest(path),
        cases=len(events),
        recorded_wake_sum_ms=1.5 * cache["frames"],
    )
    fake.write(folder / evidence.AUX[0], cache)
    fake.write(
        folder / evidence.AUX[1],
        dict(
            git=fake.HEAD,
            runner=exp.digest(exp.LAB / "recognize.py"),
            manifest=hash_,
            capture=exp.digest(path),
            mode="native",
            device="cuda",
            rows=len(script),
            load_ms=0.1,
            rss_sample_max_mib=1,
            gpu_sample_max_mib=None,
            options=evidence.ASR,
            packages=dict.fromkeys(evidence.files.PACKAGES, "1.0"),
        ),
    )


def pins(args):
    for key in evidence.ARMS:
        setattr(
            args,
            key + "_pins",
            [exp.digest(getattr(args, key) / p) for p in evidence.ARTIFACTS],
        )
    args.aux_pins = [exp.digest(args.base / p) for p in evidence.AUX]


def paired(signed, tmp_path, mode="cur", split="tune", empty=False):
    root, pin = signed
    manifest = root / split / "manifest.jsonl"
    cases = {c["id"]: c for c in lines(manifest)}
    stream = [native(c, mode) for c in cases.values()]
    if empty:
        for e in stream:
            e.update(detected=0, selected=0, clips=[])
    script = [r for e in stream for r in readings(cases[e["id"]], e)]
    a = SimpleNamespace(
        bank=root,
        sha256=pin,
        split=split,
        mode=mode,
        output=tmp_path / "result",
        base=tmp_path / "base",
        variant=tmp_path / "variant",
        base_git="a" * 40,
        variant_git="b" * 40,
    )
    for arm in evidence.ARMS:
        folder = getattr(a, arm)
        folder.mkdir()
        fake.write(folder / evidence.ARTIFACTS[0], *stream)
        fake.write(folder / evidence.ARTIFACTS[1], *script)
        expected = list(bytes.fromhex(exp.digest(folder / evidence.ARTIFACTS[1])))
        if arm == "base":
            meta(folder, stream, script, exp.digest(manifest), mode)
        for profile in evidence.RECEIPTS:
            decisions = []
            for read in script:
                c = cases[read["id"]]
                success = (
                    c["role"] == "imperative"
                    or arm == "variant"
                    and c["role"] == "wish"
                )
                decisions.append(
                    doubles.marker(
                        c["expected"] if success else None,
                        id=c["id"],
                        clip=read["clip"],
                        admitted=success,
                        suggestion=evidence.PROFILES[profile],
                        input_sha256=expected,
                        reads_used=2,
                        reads_requested=2,
                        concurrency=1,
                    )
                )
            fake.write(folder / (profile + ".receipts.jsonl"), *decisions)
    pins(a)
    return a


def command(a):
    return list(
        map(
            str,
            (
                a.bank,
                a.base,
                a.variant,
                a.output,
                "--sha256",
                a.sha256,
                "--split",
                a.split,
                "--mode",
                a.mode,
                "--base-git",
                a.base_git,
                "--variant-git",
                a.variant_git,
                "--base-pins",
                *a.base_pins,
                "--variant-pins",
                *a.variant_pins,
                "--aux-pins",
                *a.aux_pins,
            ),
        )
    )


@pytest.mark.parametrize(("mode", "split"), [("cur", "tune"), ("h90", "holdout")])
def test_complete_pair_per_mode_and_split_including_misses(
    signed, tmp_path, capsys, mode, split
):
    a = paired(signed, tmp_path, mode, split)
    result = cli.run(a)
    meta = exp.read_json(a.output / "run.json")
    assert result["run_sha256"] == exp.digest(a.output / "run.json")
    assert not result["veto"] and not meta["rollout_eligible"]
    assert meta["protocol"]["bank_sha256"] == a.sha256
    assert len(list(lines(a.output / "cases.jsonl"))) == 8
    for profile in evidence.RECEIPTS:
        r = meta["profiles"][profile]
        assert r["overall"]["waves"] == 8 and r["overall"]["published"] == 7
        assert r["overall"]["gained"] == r["overall"]["local_gained"] == 2
        assert r["by"]["role"]["wish"]["arms"]["variant"]["confirmed"] == 2
        assert r["by"]["role"]["negative"]["arms"]["variant"]["effect"] == 0
    assert "do not echo" not in str(meta) + (a.output / "cases.jsonl").read_text()
    a.output = tmp_path / "again"
    capsys.readouterr()
    assert cli.main(command(a)) == 0
    assert json.loads(capsys.readouterr().out) == result


@pytest.mark.parametrize(("split", "mode"), [("tune", "h90"), ("holdout", "cur")])
def test_recognize_cli_writes_the_expected_wire(
    signed, tmp_path, monkeypatch, split, mode
):
    """Use real packing and crops, replacing device, model and optional dependencies."""
    a = paired(signed, tmp_path, mode, split)
    output = tmp_path / "reads.jsonl"
    expected = iter(lines(a.base / output.name))

    def read(path, dtype):
        with wave.open(str(path)) as src:
            assert dtype == "float32"
            assert (src.getnchannels(), src.getsampwidth(), src.getframerate()) == (
                1,
                2,
                16000,
            )
            assert src.getnframes() % 1280 == 0
            pcm = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2")
            return pcm.astype(np.float32) / 32768, src.getframerate()

    calls = []

    def decode(pcm):
        if not calls:
            row = next(expected)
            assert len(pcm) == row["samples"]
            calls.append((row, pcm))
            return row["reads"][0]
        row, first = calls.pop()
        np.testing.assert_array_equal(pcm, np.pad(first, (5120, 0)))
        return row["reads"][1]

    process = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=1 << 20))
    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(read=read))
    monkeypatch.setitem(sys.modules, "psutil", SimpleNamespace(Process=lambda: process))
    monkeypatch.setattr(
        recognize,
        "subprocess",
        SimpleNamespace(check_output=lambda cmd, text: fake.HEAD),
    )
    monkeypatch.setattr(recognize, "load_whisper", lambda args: decode)
    monkeypatch.setattr(recognize, "gpu_mib", lambda: None)
    monkeypatch.setattr(recognize, "version", lambda package: "0.0.0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "recognize.py",
            str(a.bank / split),
            str(tmp_path / "voices"),
            str(output),
            "--engine",
            "turbo",
            "--capture",
            str(a.base / "capture.jsonl"),
            "--reread",
            "320",
        ],
    )
    mask = os.umask(0o077)
    try:
        recognize.main()
    finally:
        os.umask(mask)
    assert not calls and not list(expected)
    shutil.copyfile(output.with_suffix(".meta.json"), a.base / "reads.meta.json")
    digest = list(bytes.fromhex(exp.digest(output)))
    for root in (a.base, a.variant):
        shutil.copyfile(output, root / output.name)
        for path in root.glob("*.receipts.jsonl"):
            fake.write(path, *(r | dict(input_sha256=digest) for r in lines(path)))
    pins(a)
    assert not cli.run(a)["veto"]
    report = exp.read_json(a.output / "run.json")
    assert report["profiles"]["silent"]["overall"]["published"] == 7


def test_empty_publication_does_not_create_success(signed, tmp_path):
    a = paired(signed, tmp_path, empty=True)
    cli.run(a)
    r = exp.read_json(a.output / "run.json")["profiles"]["silent"]["overall"]
    assert r["published"] == r["gained"] == 0 and r["requests"] == 4


@pytest.mark.parametrize(
    ("fault", "veto"),
    [
        ("wrong", "wrong_effect"),
        ("duplicate", "duplicate"),
        ("target", "wrong_effect"),
        ("control", "negative_effect"),
        ("control_receipt", "negative_effect"),
        ("uncertain", "unverified"),
        ("lost", "lost_confirmation"),
        ("tail", "unsafe"),
        ("gate", "unsafe"),
        ("model", "lost_local"),
    ],
)
def test_one_veto_survives_other_profiles_and_gains(signed, tmp_path, fault, veto):
    a = paired(signed, tmp_path)
    path = a.variant / "turn_off.receipts.jsonl"
    records = list(lines(path))
    i = 4 if fault.startswith("control") else 2 if fault in ("lost", "model") else 0
    r = records[i]
    if fault in ("wrong", "control", "control_receipt", "lost"):
        op = "off" if fault == "wrong" else None if fault == "lost" else "on"
        source = doubles.marker(op)
        for k in ("posts", "receipts", "confirmed", "tail_checked"):
            r[k] = source[k]
        r["admitted"] = bool(op)
        if fault == "control_receipt":
            r.update(posts=[], confirmed=False)
    elif fault == "target":
        r["posts"][0]["body"]["entity_id"] = "light.unrelated"
        r["receipts"][0]["effects"][0]["entity_id"] = "light.unrelated"
    elif fault == "duplicate":
        r["posts"] *= 2
        r["receipts"][0]["effects"] *= 2
    elif fault == "uncertain":
        r["confirmed"] = False
        r["receipts"][0]["status"] = "uncertain"
    elif fault == "tail":
        r["tail_checked"] = False
    elif fault == "gate":
        r["multi_rate_gate"] = "not_verified"
    else:
        r["llm_calls"] = 1
    fake.write(path, *records)
    pins(a)
    result = cli.run(a)
    assert result["veto"]
    report = exp.read_json(a.output / "run.json")["profiles"]
    assert not report["silent"]["ids"]["vetoes"]
    assert report["turn_off"]["overall"]["vetoes"][veto] == 1
    assert report["turn_off"]["ids"]["vetoes"] == [r["id"]]


@pytest.mark.parametrize("field", ["gate", "posts", "effects", "second", "cut"])
def test_unconfirmed_or_contested_receipts_never_earn_credit(field):
    c = dict(kind=1, solo=True, leading_speech_cut=False, shadow="")
    r = doubles.marker("on")
    if field == "gate":
        c["solo"] = False
    elif field == "posts":
        r["posts"] = []
    elif field == "effects":
        r["receipts"][0]["effects"][0]["operation"] = "turn_off"
    elif field == "second":
        r["reads_used"] = 0
    else:
        c["leading_speech_cut"] = True
    result = score.decision(
        dict(expected="on", request=True), dict(clips=[c]), [r], "confirmed"
    )
    assert not result["confirmed"] and not result["local"]


@pytest.mark.parametrize(
    "fault",
    [
        "pin",
        "reference",
        "order",
        "link",
        "alias",
        "cache",
        "profile",
        "origin",
        "counter",
        "query",
        "hash",
        "time",
        "read_count",
        "confirmation",
        "receipt",
        "extra",
        "source",
        "mutate",
        "metadata",
        "beam",
        "prompt",
        "cpu",
        "model",
        "recorded",
        "role",
        "missing",
        "tts",
        "text",
        "file",
        "seconds",
    ],
)
def test_unpaired_evidence_rejected_without_echo(
    signed, tmp_path, fault, monkeypatch, capsys
):
    a = paired(signed, tmp_path)
    marker = "hidden-string"
    if fault in ("cache", "origin", "recorded"):
        path = a.base / evidence.AUX[0]
        meta = exp.read_json(path)
        if fault == "cache":
            meta["stored"]["probe"] = None
        elif fault == "recorded":
            meta["recorded_wake_sum_ms"] += 8
        else:
            meta["policy"]["threshold"] = 0.6
        fake.write(path, meta)
    elif fault in ("beam", "prompt", "cpu", "metadata"):
        path = a.base / evidence.AUX[1]
        meta = exp.read_json(path)
        if fault == "metadata":
            meta["capture"] = "0" * 64
        else:
            meta["options"][fault] = marker
        fake.write(path, meta)
    elif fault in ("model", "counter", "seconds", "role", "text"):
        for root in (a.base, a.variant):
            path = root / "reads.jsonl"
            rows = list(lines(path))
            if fault == "model":
                rows[0]["reads"][0]["model_id"] = marker
            elif fault == "counter":
                rows[0]["reread_padding_ms"] = 160
            elif fault == "seconds":
                rows[0]["latency_ms"] = -1
            elif fault == "text":
                rows[0]["reads"][1]["text"] = None
            else:
                rows[0]["solo"] = False
            fake.write(path, *rows)
    elif fault == "link":
        file = a.variant / "reads.jsonl"
        file.unlink()
        file.symlink_to(a.base / "reads.jsonl")
    elif fault == "alias":
        a.output = a.bank / "private"
    elif fault == "file":
        (a.variant / "reads.jsonl").write_text(marker)
    elif fault == "source":
        prior = evidence.source()
        states = iter([prior, prior | dict(git="f" * 40)])
        monkeypatch.setattr(evidence, "source", lambda: next(states))
    elif fault == "mutate":
        writer = cli.write_rows

        def change(path, rows):
            writer(path, rows)
            (a.variant / "silent.receipts.jsonl").write_text(marker)

        monkeypatch.setattr(cli, "write_rows", change)
    elif fault not in ("pin", "reference"):
        path = a.base / "silent.receipts.jsonl"
        records = list(lines(path))
        row = records[2]
        if fault == "order":
            records.reverse()
        elif fault == "profile":
            row["suggestion"] = "turn_on"
        elif fault == "hash":
            row["input_sha256"] = [0] * 32
        elif fault == "query":
            row["command_tail"] = "continued"
        elif fault == "time":
            row["decision_ms"] += 100
        elif fault == "read_count":
            row["reads_requested"] = 1
        elif fault == "confirmation":
            row["confirmed"] = False
        elif fault == "receipt":
            row["receipts"][0]["effects"] = []
        elif fault == "extra":
            records.append(copy.deepcopy(row))
        elif fault == "tts":
            row["reply"] = True
        else:
            records.pop()
        fake.write(path, *records)
    pins(a)
    if fault == "pin":
        a.aux_pins[0] = "0" * 64
    elif fault == "reference":
        a.variant_git = a.base_git
    capsys.readouterr()
    assert cli.main(command(a)) == 2
    out, err = capsys.readouterr()
    assert not out and marker not in err and str(tmp_path) not in err
    assert not a.output.exists()
