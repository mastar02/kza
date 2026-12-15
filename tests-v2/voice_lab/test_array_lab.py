"""Fast array report tests. The native runner is replaced by synthetic counters."""

import json
import tempfile
import wave
from collections import Counter
from pathlib import Path

import array_lab as lab
import corpus
import experiment as exp
import pytest


def grid():
    cases = {}
    for i, (name, speaker, speed) in enumerate(corpus.VOICES["tune"]):
        for j, (text, label) in enumerate(corpus.phrases("tune")):
            key = f"tune-{i}-{j:03}-0"
            cases[key] = {
                "id": key,
                "schema": "nexa-synthetic-v1",
                "split": "tune",
                "profile": "near",
                "room": "escritorio",
                "request": label != "none",
                "action": label in corpus.EFFECTS,
                "named": text.startswith("Nexa, "),
                "text": text,
                "expected": label,
                "voice": name,
                "speaker": speaker,
                "voice_sha256": corpus.VOICE_HASHES[name],
                "length_scale": speed,
                "onset": 16 * lab.FRAME,
                "end": 28 * lab.FRAME,
                "samples": 94 * lab.FRAME,
                "sha256": "0" * 64,
            }
    return cases


def test_plan_is_paired_balanced_and_independent_of_manifest_order():
    cases = grid()
    plan = lab.make_plan(cases, False)
    assert plan == lab.make_plan(dict(reversed(cases.items())), False)
    assert [s["id"] for s in plan["samples"]] == [
        "tune-0-006-0",
        "tune-1-014-0",
        "tune-2-009-0",
    ]
    assert len(lab.make_plan(cases, True)["trials"]) == 51 * 8 * 4 * 2
    assert len(plan["trials"]) == 3 * 8 * 4 * 2
    counts = Counter()
    for left, right in zip(plan["trials"][::2], plan["trials"][1::2], strict=True):
        assert left == {**right, "order": right["order"][::-1]}
        assert set(left["order"]) == set(range(4))
        counts[left["profile"], left["rotation"]] += 1
    assert len(counts) == 32 and set(counts.values()) == {3}
    far = lab.PROFILES["early_far"]
    assert far["delay"][1] + far["wake"][1] < far["wake"][0]
    assert far["score"][1] > far["score"][0]


def native(plan, changes=None):
    for i, trial in enumerate(plan["trials"]):
        p = lab.PROFILES[trial["profile"]]
        sample = plan["samples"][trial["sample"]]
        kind, target = lab.TARGETS[trial["profile"]]
        roles = (
            [] if kind == "quiet" else [trial["order"][0] if target is None else target]
        )
        roles = (changes or {}).get(i, roles)
        signals, counts, events = {}, {}, []
        for role in range(4):
            room = lab.ROOMS[(trial["rotation"] + role) % 4]
            trigger = sample["onset"] // lab.FRAME + p["delay"][role] + p["wake"][role]
            count = roles.count(role)
            voice = bool(p["signal"][role])
            signals[room] = {
                "trigger": trigger,
                "frames": trigger + 5
                if role == p["loss"]
                else sample["samples"] // lab.FRAME,
                "peak_rms_ppm": 40000,
                "voice_frames": 8 if voice else 0,
                "voice_rms_ppm": 25000 if voice else 0,
                "background_rms_ppm": 2000,
            }
            counts[room] = {
                **dict.fromkeys(lab.COUNTERS, 0),
                "detected": 1,
                "no_speech": int(not voice),
                "published": count,
                "selected": count,
            }
            events.extend(
                {
                    "room": room,
                    "recovered": False,
                    "solo": False,
                    "ambiguous": trial["profile"] == "tie",
                }
                for _ in range(count)
            )
        yield {
            "index": i,
            "observed": {"counts": counts, "signals": signals, "publications": events},
        }


def test_losses_wrong_destinations_and_duplicates_reduce_accuracy_even_in_the_same_room():
    plan = lab.make_plan(grid(), False)
    quiet = next(i for i, t in enumerate(plan["trials"]) if t["profile"] == "quiet")
    rows = native(plan, {0: [], 1: [2], 2: [0, 0], 3: [0, 1, 2], quiet: [1, 2]})
    report = lab.score(plan, rows)
    clear = report["by_profile"]["clear"]
    assert clear["selection"] == {"hits": 20, "n": 24, "pct": 83.33}
    assert (clear["lost"], clear["wrong"], clear["duplicate_trials"]) == (1, 1, 2)
    assert clear["excess_publications"] == 3 and clear["order_changed"] == 2
    by_kind = report["by_kind"]
    assert by_kind["source"]["selection"]["hits"] == 116
    assert by_kind["fallback"]["selection"]["hits"] == 24
    assert by_kind["tie"]["selection"]["pct"] is None
    assert by_kind["tie"]["order_changed"] == 12
    assert by_kind["tie"]["ambiguous_publications"] == 24
    assert by_kind["tie"]["tie_without_room_veto"] == 0
    assert by_kind["quiet"]["selection"]["n"] == 0
    assert by_kind["quiet"]["quiet_with_publication"] == 1
    assert sum(s["selection"]["hits"] for s in report["by_source"].values()) == 116


@pytest.mark.parametrize(
    "change", ["missing", "duplicate", "extra", "wrong_count", "signal", "tie"]
)
def test_invalid_or_unpaired_evidence_is_rejected(change):
    plan = lab.make_plan(grid(), False)
    rows = list(native(plan))
    if change == "missing":
        rows.pop()
    if change == "duplicate":
        rows[1] = rows[0]
    if change == "extra":
        rows[0]["observed"]["pcm"] = []
    if change == "wrong_count":
        rows[0]["observed"]["counts"]["escritorio"]["published"] += 1
    if change == "signal":
        rows[1]["observed"]["signals"]["hall"]["peak_rms_ppm"] += 1
    if change == "tie":
        i = next(i for i, t in enumerate(plan["trials"]) if t["profile"] == "tie")
        for row in rows[i : i + 2]:
            row["observed"]["signals"]["living"]["voice_rms_ppm"] -= 1
    with pytest.raises((exp.Invalid, ValueError)):
        lab.score(plan, rows)


@pytest.fixture
def directory(monkeypatch):
    # Limit the synthetic fixture to three registered phrases. The production
    # validator still checks labels, hashes, sample format and margins twice.
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        bank = root / "tune"
        bank.mkdir()
        cases = grid()
        keys = {f"tune-{i}-000-0" for i in range(3)}
        with (bank / "manifest.jsonl").open("x") as f:
            for key in sorted(keys):
                row = cases[key]
                path = bank / f"{key}.wav"
                with wave.open(str(path), "wb") as out:
                    out.setparams((1, 2, 16000, 0, "NONE", ""))
                    out.writeframes(
                        bytes(row["onset"] * 2)
                        + b"\xff\x03" * (row["end"] - row["onset"])
                        + bytes((row["samples"] - row["end"]) * 2)
                    )
                row["sha256"] = corpus.digest(path)
                f.write(json.dumps(row) + "\n")
        monkeypatch.setattr(exp, "expected_grid", lambda *_: keys)
        monkeypatch.setattr(exp, "source", lambda: {"git": "a" * 40})
        yield bank, root / "array.json"


@pytest.mark.parametrize("group", [False, True])
def test_cli_keeps_only_the_validated_report_and_rechecks_the_bank(
    directory, monkeypatch, group
):
    bank, out = directory
    monkeypatch.setenv("NEXA_PRODUCTION", "unused")
    monkeypatch.setenv("HASS_TOKEN", "unused")
    monkeypatch.setenv("NEXA_ARRAY_RECOVERY", "group" if not group else "pair")
    mutated = False

    def invoke(command, env):
        assert "--ignored" in command and "--offline" in command
        assert ("--features" in command) == group and "hardware" not in command
        assert ("voice-lab" in command) == group
        assert env["NEXA_ARRAY_RECOVERY"] == ("group" if group else "pair")
        assert "HASS_TOKEN" not in env and "NEXA_PRODUCTION" not in env
        plan = json.loads(Path(env["NEXA_ARRAY_PLAN"]).read_text())
        with Path(env["NEXA_ARRAY_RESULTS"]).open("x") as file:
            file.writelines(json.dumps(row) + "\n" for row in native(plan))
        if mutated:
            (bank / "tune-0-000-0.wav").write_bytes(b"changed")
        return 0

    monkeypatch.setattr(exp, "invoke", invoke)
    args = [str(bank), str(out)]
    if group:
        args.append("--group-recovery")
    assert lab.main(args) == 0
    text = out.read_text()
    result = json.loads(text)
    assert result["bank"]["split"] == "tune"
    assert result["recovery"] == ("experimental_group" if group else "pair")
    assert result["by_kind"]["source"]["selection"]["hits"] == 120
    assert not result["production_authorized_by_report"]
    for forbidden in ("pcm", "transcript", "Nexa,", str(bank), "unused"):
        assert forbidden not in text
    assert lab.main(args) == 2 and out.read_text() == text
    mutated = True
    rejected = out.with_name("changed.json")
    assert lab.main([str(bank), str(rejected), *args[2:]]) == 2
    assert not rejected.exists()
    assert set(out.parent.iterdir()) == {out, bank}


def test_non_tune_cannot_reach_the_runner(directory, monkeypatch):
    bank, out = directory
    monkeypatch.setattr(exp, "validate_bank", lambda _: ({}, {"split": "holdout"}))
    monkeypatch.setattr(exp, "invoke", lambda *_: pytest.fail("holdout reached Rust"))
    with pytest.raises(exp.Invalid, match="tune_only"):
        lab.run(bank, out, False)
