"""Small authenticated fixture banks and fake CPU sessions for the MM1 CLI."""

import json
import os
import wave
from types import SimpleNamespace

import corpus
import experiment as exp
import mic_masks as lab
import mic_masks_signal as dsp
import pytest
import wake_signal as wake
from test_mic_levels import miniature_bank
from test_mic_masks_signal import Session

np = pytest.importorskip("numpy")


def wave_row(path, case):
    with wave.open(str(path / (case["id"] + ".wav"))) as src:
        pcm = (
            np.frombuffer(src.readframes(case["samples"]), "<i2").astype(np.float32)
            / 32768
        )
    frames = [dsp.sha(block.tobytes()) for block in pcm.reshape(-1, corpus.FRAME)]
    signal = dict(frames=frames, id=case["id"], wav=case["sha256"])
    return dict(signal=signal, scores=[dict(vad=0)] * len(frames))


@pytest.fixture
def trial(tmp_path, monkeypatch):
    demo = SimpleNamespace(root=tmp_path, out=tmp_path / "out")
    model = demo.root / lab.WEIGHTS
    model.parent.mkdir(parents=True)
    model.write_bytes(b"fake session")
    monkeypatch.setattr(dsp, "MODEL", exp.digest(model))
    monkeypatch.setattr(lab, "NEAR", dict.fromkeys(wake.BANKS, 1))
    monkeypatch.setenv("NEXA_BAD", "unexpected")
    monkeypatch.setattr(
        exp, "version", lambda cmd: "e" * 40 if "rev-parse" in cmd else ""
    )
    monkeypatch.setattr(corpus, "phrases", lambda split: [("Control", "none")])
    for split in wake.BANKS:
        bank = demo.root / split
        monkeypatch.setitem(corpus.VOICES, split, corpus.VOICES[split][:1])
        monkeypatch.setitem(lab.frozen.binder.BANKS, split, miniature_bank(bank))
        cases, info = lab.frozen.bank(bank)
        trace = lab.cache_file(demo.root, split)
        trace.parent.mkdir()
        key = dict(
            vad=dsp.MODEL,
            manifest=info["manifest_sha256"],
            rate=corpus.HZ,
            frame=corpus.FRAME,
        )
        trace.write_text(
            json.dumps(
                {
                    "bank": dict(
                        key=key, waves=[wave_row(bank, c) for c in cases.values()]
                    )
                }
            )
        )
        monkeypatch.setitem(lab.CACHES, split, exp.digest(trace))
    demo.session = Session()
    demo.index = demo.out / "run.json"
    demo.args = [str(demo.out), "--lab", str(demo.root)]

    def runtime(data):
        assert data == model.read_bytes() and "NEXA_BAD" not in os.environ
        assert (
            os.environ["CUDA_VISIBLE_DEVICES"] == ""
            and os.environ["OMP_NUM_THREADS"] == "1"
        )
        return demo.session

    monkeypatch.setattr(dsp, "runtime", runtime)
    return demo


def verify(trial, pin):
    return lab.main([*trial.args, "--verify", pin])


def test_fake_full_run_and_audit_are_private_and_deterministic(trial, monkeypatch):
    env = os.environ.copy()
    assert lab.main(trial.args) == 0
    assert trial.session.calls == 3 * 5 * 217
    assert os.environ == env
    report = exp.read_json(trial.index)
    assert (
        report["state"] == "complete"
        and report["synthetic_only"]
        and not report["actions_measured"]
    )
    assert set(report["banks"]) == set(wake.BANKS)
    for split in wake.BANKS:
        assert set(report["banks"][split]["pairs"]) == {"A/B", "A/C", "B/C", "A160/B"}
        bank = report["banks"][split]
        assert bank["near"] == bank["end_outside"] == bank["intervention_changed"] == 1
        assert bank["parity"] == dict(
            frames=87, bits_changed=0, classes_changed=0, max_abs_error=0
        )
        assert bank["pairs"]["A/B"]["role"]["changes"]["rate"] is None
        assert bank["pairs"]["A/B"]["first_to_window"]["coverage_gained"] == 1
        row = exp.read_json(trial.out / (split + ".jsonl"))
        assert "text" not in row and row["masks"]["A"] == "B" * 87
    assert {p.name for p in trial.out.iterdir()} == {
        "run.json",
        *(s + ".jsonl" for s in wake.BANKS),
    }
    assert all(not p.stat().st_mode & 0o077 for p in [trial.out, *trial.out.iterdir()])
    pin = exp.digest(trial.index)
    monkeypatch.setattr(dsp, "runtime", lambda data: pytest.fail("model run in verify"))
    assert lab.main(trial.args) == 2
    assert verify(trial, "0" * 64) == 2
    assert verify(trial, pin) == 0
    assert exp.digest(trial.index) == pin


@pytest.mark.parametrize(
    "fault", ["weights", "archive", "wave", "reorder", "pin", "manifest", "frames"]
)
def test_failures_publish_no_trace(trial, monkeypatch, fault):
    trace = lab.cache_file(trial.root, "tune")
    if fault == "weights":
        (trial.root / lab.WEIGHTS).write_bytes(b"other")
    elif fault == "pin":
        monkeypatch.setattr(lab, "PLAN", "0" * 64)
    elif fault == "manifest":
        (trial.root / "tune" / "manifest.jsonl").write_text("wrong")
    elif fault == "wave":
        (trial.root / "tune" / "tune-0-000-1.wav").write_bytes(b"other")
    elif fault == "archive":
        trace.write_bytes(b"other")
    else:
        archive = exp.read_json(trace)
        waves = archive["bank"]["waves"]
        if fault == "reorder":
            waves.reverse()
        else:
            waves[0]["scores"].pop()
        trace.write_text(json.dumps(archive))
        monkeypatch.setitem(lab.CACHES, "tune", exp.digest(trace))
    assert lab.main(trial.args) == 2 and trial.session.calls == 0
    assert exp.read_json(trial.index)["state"] == "error"
    assert list(trial.out.iterdir()) == [trial.index]


@pytest.mark.parametrize("change", ["mask", "ratio", "decision", "cache"])
def test_verify_recomputes_rows_and_summary(trial, change):
    assert lab.main(trial.args) == 0
    index = exp.read_json(trial.index)
    summary = index["banks"]["tune"]
    if change == "decision":
        summary["pairs"]["A/B"]["role"]["changes"]["hits"] = 99
    elif change == "cache":
        lab.cache_file(trial.root, "holdout").write_text("{}")
    else:
        path = trial.out / "tune.jsonl"
        row = exp.read_json(path)
        if change == "mask":
            row["masks"]["B"] = "U" * 87
        else:
            row["pairs"]["A/B"]["window"]["delta_tenths"] = 500
        path.write_text(json.dumps(row) + "\n")
        summary["rows_sha256"] = exp.digest(path)
    trial.index.write_text(json.dumps(index))
    assert verify(trial, exp.digest(trial.index)) == 2


def test_in_process_input_mutation_and_overlap_rejected(trial, monkeypatch):
    reserved = trial.root / "blind"
    reserved.mkdir()
    assert lab.main([str(reserved / "other"), *trial.args[1:]]) == 2
    assert not list(reserved.iterdir())
    assert lab.main([str(trial.root / "guard" / "other"), *trial.args[1:]]) == 2
    assert not (trial.root / "guard" / "other").exists()
    run = trial.session.run

    def mutate(*args):
        if not trial.session.calls:
            lab.cache_file(trial.root, "tune").write_text("changed")
        return run(*args)

    monkeypatch.setattr(trial.session, "run", mutate)
    assert lab.main(trial.args) == 2 and trial.session.calls == 3 * 5 * 217
    assert list(trial.out.iterdir()) == [trial.index]
