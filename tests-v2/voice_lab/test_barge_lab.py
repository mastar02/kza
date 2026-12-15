"""Synthetic contract tests. No model access, speaker, sockets or Rust process."""

import json
import tempfile
from pathlib import Path

import barge_lab as lab
import corpus
import experiment as exp
import pytest


def cases():
    data = {}
    for voice in range(3):
        for phrase, (_, label) in enumerate(corpus.phrases("tune")):
            for distance in range(2):
                key = f"tune-{voice}-{phrase:03}-{distance}"
                data[key] = {
                    "id": key,
                    "split": "tune",
                    "sha256": "a" * 64,
                    "request": label != "none",
                    "named": label != "none",
                    "onset": 30 * lab.FRAME + 320 * distance,
                    "end": 50 * lab.FRAME,
                    "samples": 116 * lab.FRAME,
                }
    return data


def native(plan):
    for i, t in enumerate(plan["trials"]):
        sample = plan["samples"][t["source"]]
        span = sample["end"] - sample["onset"]
        coverage = {
            "samples": span,
            "retained": span,
            "leading_lost": 0,
            "prefix_kept": 4 * lab.FRAME,
            "speech": span - 1000,
            "speech_kept": span - 1000,
            "unmatched_chunks": 0,
        }
        yes = t["user"]
        yield {
            "index": i,
            "observed": {
                "stop_sample": 33 * lab.FRAME if yes else None,
                "burst_us": 27_100 if yes else None,
                "onnx_us": 2_600 if yes else None,
                "detected": int(yes),
                "published": int(yes),
                "dropped": 0,
                "no_speech": 0,
                "blocked": 0,
                "leading_speech_cut": False,
                "coverage": coverage if yes else None,
            },
        }


def test_paired_grid_uses_other_voices_and_no_call_replies():
    plan = lab.make_plan(cases(), False)
    assert len(plan["trials"]) == 120
    assert len(lab.make_plan(cases(), True)["trials"]) == 2040
    assert lab.make_plan(dict(reversed(cases().items())), False) == plan
    for yes, no in zip(plan["trials"][::2], plan["trials"][1::2], strict=True):
        assert yes["user"] and no == {**yes, "user": False}
        a = plan["samples"][yes["source"]]["id"]
        b = plan["samples"][yes["reply"]]["id"]
        assert a[5] != b[5] and b.endswith("-049-0")
    assert set(lab.MIXES) == {(0, 0), (200, 80), (200, 200), (700, 80), (700, 200)}


def test_timing_preserves_phase_and_separates_early_late_missed_and_control_stops():
    plan = lab.make_plan(cases(), False)
    rows = list(native(plan))
    summary = lab.score(plan, rows)["groups"]
    assert summary["near"]["audio_ms"]["p50"] == 240
    assert summary["far"]["audio_ms"]["p50"] == 220
    assert summary["all"]["burst_to_receipt_ms"]["p95"] == 27.1
    assert summary["all"]["onnx_ms"]["p99"] == 2.6
    rows[2]["observed"].update(stop_sample=29 * lab.FRAME, burst_us=None, onnx_us=None)
    rows[3]["observed"].update(stop_sample=32 * lab.FRAME, burst_us=5000, onnx_us=1250)
    rows[4]["observed"].update(stop_sample=53 * lab.FRAME)
    rows[6]["observed"].update(stop_sample=None, burst_us=None, onnx_us=None)
    data = lab.score(plan, rows)
    total = data["groups"]["all"]
    assert total["stop"] == {"early": 1, "late": 1, "missed": 1, "during": 57}
    assert total["audio_ms"]["n"] == 58
    assert total["control_interruptions"]["hits"] == 1
    assert total["during_with_single_publication_and_clean_control"]["hits"] == 57
    assert data["vs_no_echo"]["g200_d80"]["new_control_interruptions"] == 1


def test_lost_audio_keeps_its_denominator_and_repeats_never_boost_retention():
    plan = lab.make_plan(cases(), False)
    rows = list(native(plan))
    missing = rows[2]["observed"]
    missing["published"] = 0
    c = missing["coverage"]
    c.update(retained=0, leading_lost=c["samples"], speech_kept=0, prefix_kept=0)
    rows[4]["observed"]["published"] = 3
    rows[5]["observed"]["published"] = 2
    report = lab.score(plan, rows)
    total = report["groups"]["all"]
    assert total["user"]["unpublished"] == 1
    assert (
        total["user"]["duplicate_trials"] == 1
        and total["user"]["excess_publications"] == 2
    )
    assert (
        total["control"]["duplicate_trials"] == 1 and total["control_publications"] == 2
    )
    assert total["prefix_320ms_retained"]["pct"] == 98.33
    assert total["speech_retained"]["pct"] < 100
    assert total["leading_lost_ms"]["p99"] == 1600
    assert report["vs_no_echo"]["g200_d80"]["lost_publications"] == 1


@pytest.mark.parametrize(
    "change",
    [
        "short",
        "repeat",
        "early_cost",
        "bad_stop",
        "unknown",
        "bad_voice",
        "altered_vad",
        "negative",
    ],
)
def test_malformed_results_never_reach_the_summary(change):
    plan = lab.make_plan(cases(), False)
    rows = list(native(plan))
    r = rows[2]["observed"]
    if change == "short":
        rows.pop()
    if change == "repeat":
        rows[3] = rows[2]
    if change == "early_cost":
        r["stop_sample"] = 29 * lab.FRAME
    if change == "bad_stop":
        r["stop_sample"] += 1
    if change == "unknown":
        r["unregistered"] = []
    if change == "bad_voice":
        r["coverage"]["speech_kept"] += 1
    if change == "altered_vad":
        r["coverage"]["speech"] += 1
    if change == "negative":
        rows[1]["observed"]["coverage"] = r["coverage"]
    with pytest.raises((exp.Invalid, ValueError)):
        lab.score(plan, rows)


def test_cli_records_model_identity_and_rejects_a_change_during_measurement(
    monkeypatch,
):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        bank = root / "bank"
        bank.mkdir()
        for name in [
            "ort.so",
            "vad/silero_vad.onnx",
            "wakeword/nexa.onnx",
            "wakeword/melspectrogram.onnx",
            "wakeword/embedding_model.onnx",
        ]:
            f = root / name
            f.parent.mkdir(exist_ok=True)
            f.write_bytes(b"synthetic")
        monkeypatch.setattr(exp, "source", lambda: {"git": "a" * 40})
        monkeypatch.setattr(
            exp,
            "validate_bank",
            lambda _: (cases(), {"split": "tune", "manifest_sha256": "c" * 64}),
        )
        changed = False

        def invoke(cmd, env):
            assert "--ignored" in cmd and "--offline" in cmd and "hardware" in cmd
            assert env["ORT_DYLIB_PATH"] == str(root / "ort.so")
            assert env["NEXA_BARGE_THRESHOLD"] == "0.37"
            plan = json.loads(Path(env["NEXA_BARGE_PLAN"]).read_text())
            with Path(env["NEXA_BARGE_RESULTS"]).open("x") as handle:
                handle.writelines(json.dumps(row) + "\n" for row in native(plan))
            if changed:
                (root / "vad/silero_vad.onnx").write_bytes(b"changed")
            return 0

        monkeypatch.setattr(exp, "invoke", invoke)
        out = root / "ok.json"
        extra = ["--ort", str(root / "ort.so"), "--threshold", "0.37"]
        assert lab.main([str(bank), str(root), str(out), *extra]) == 0
        raw = out.read_text()
        report = json.loads(raw)
        assert report["assets"]["wake"]["files"] == 3
        assert not report["production_authorized_by_report"]
        assert report["groups"]["all"]["user"]["trials"] == 60
        assert all(
            x not in raw for x in (str(root), "pcm", "Nexa,", "transcript", "observed")
        )
        changed = True
        bad = root / "bad.json"
        assert lab.main([str(bank), str(root), str(bad), *extra]) == 2
        assert not bad.exists()
