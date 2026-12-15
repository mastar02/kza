"""Whole-control fixtures. No Piper, model, network, or service invocation."""

import json
import struct
import subprocess
import sys
import wave
from collections import Counter
from pathlib import Path

import consensus as cs
import consensus_report as review
import corpus
import experiment as exp
import measure
import pytest
import recognize
import test_experiment as native

cli = native.cli


def meta():
    return {
        "suite": cs.SUITE,
        "synthetic_only": True,
        "git": "d" * 40,
        "voices": cs.name_controls.voice_hashes(),
        "sources": cs.generator_source(),
        "runtime": {
            "python": "3.13",
            "machine": "fixture",
            "numpy": "1",
            "scipy": "1",
            "piper_module_sha256": "d" * 64,
            "onnxruntime": "1",
        },
    }


def load(v):
    def render(text):
        level = int(cs.sha(text.encode())[:4], 16) % 1500 + 100 + v
        return struct.pack("<hh", level, -level) * (400 + v + len(text))

    return render


def samples(path):
    with wave.open(str(path), "rb") as wav:
        return wav.readframes(wav.getnframes())


def test_full_grid_is_disjoint_balanced_and_never_authorizes_a_negative():
    rows = cs.plan()
    assert len(rows) == 468
    assert len({s.id for s in rows}) == 468
    assert all(recognize.ID.fullmatch(s.id) for s in rows)
    tune = exp.expected_grid("tune", corpus.phrases("tune"), ("near", "far"))
    assert tune.isdisjoint(s.id for s in rows)
    assert cs.VOICES == tuple(corpus.VOICES["tune"])
    assert Counter(s.expected for s in rows) == {
        "none": 396,
        "on": 18,
        "off": 18,
        "room_on": 18,
        "room_off": 18,
    }
    assert Counter(s.family for s in rows) == {
        "direct": 12,
        "competitor": 144,
        "address_pause": 60,
        "quote_before": 60,
        "negation_before": 60,
        "prohibition": 60,
        "quote_after": 60,
        "reordered": 12,
    }
    by_id = {s.id: s for s in rows}
    for v in range(3):
        for i, (label, command, _) in enumerate(cs.ACTIONS):
            group = [
                s for s in rows if s.voice == v and s.seed == cs.SEED + 101 * v + i
            ]
            assert len(group) == 39
            assert {s.text for s in group if s.family == "competitor"} == {
                f"{name}, {command}" for name in cs.COMPETITORS
            }
            for family in (
                "address_pause",
                "quote_before",
                "negation_before",
                "prohibition",
                "quote_after",
            ):
                assert sorted(s.pause_ms for s in group if s.family == family) == [
                    0,
                    640,
                    1120,
                    1760,
                    2400,
                ]
            for s in group:
                assert measure.words(s.text) == measure.words(" ".join(s.parts))
                if s.paired_id:
                    assert s.expected == "none"
                    assert (
                        by_id[s.paired_id].voice == v
                        and by_id[s.paired_id].expected == label
                    )
                else:
                    assert s.expected == label and s.text == f"Nexa, {command}"


@pytest.fixture
def small(tmp_path, monkeypatch):
    ids = {
        cs.key(0, 0, j, p)
        for j, p in (
            (0, 0),
            (1, 0),
            (13, 0),
            (14, 4),
            (15, 4),
            (16, 0),
            (17, 4),
            (18, 0),
        )
    }
    subset = [s for s in cs.grid() if s.id in ids]
    monkeypatch.setattr(cs, "grid", lambda: iter(subset))
    root = tmp_path / "consensus"
    root.mkdir()
    return root, cs.write_bank(root, meta(), load)


def test_hashes_exact_gap_full_preface_and_unchanged_partners(small):
    root, pin = small
    cases, identity = exp.validate_bank(root, pin)
    assert len(cases) == 8 and identity["suite"] == cs.SUITE
    with pytest.raises(exp.Invalid, match="incomplete_grid"):
        exp.validate_bank(root)
    copy = root.parent / "repeat"
    copy.mkdir()
    assert cs.write_bank(copy, meta(), load) == pin
    assert all((copy / p.name).read_bytes() == p.read_bytes() for p in root.iterdir())
    for key, row in cases.items():
        assert row["split"] == "tune" and row["suite"] == cs.SUITE
        assert row["onset"] >= 30 * corpus.FRAME and row["samples"] % corpus.FRAME == 0
        assert row["samples"] - row["end"] >= 66 * corpus.FRAME
        assert row["request"] == row["action"] == (row["paired_id"] is None)
        assert row["named"] == (measure.words(row["text"])[:1] == ["nexa"])
        pcm = samples(root / (key + ".wav"))
        assert len(pcm) == 2 * row["samples"]
        for part in row["parts"]:
            piece = pcm[2 * part["start"] : 2 * part["end"]]
            assert piece == load(0)(part["text"])
            assert cs.sha(piece) == part["pcm16_sha256"]
        if len(row["parts"]) == 2:
            first, second = row["parts"]
            assert second["start"] - first["end"] == 16 * row["pause_ms"]
            assert not any(pcm[2 * first["end"] : 2 * second["start"]])
        if row["paired_id"]:
            pair = cases[row["paired_id"]]
            if row["family"] in ("quote_before", "negation_before"):
                assert (
                    row["parts"][1]["pcm16_sha256"] == pair["parts"][0]["pcm16_sha256"]
                )
                assert row["parts"][1]["start"] % 1280 == pair["onset"] % 1280
            elif row["family"] in ("quote_after", "prohibition"):
                assert row["parts"][0] == pair["parts"][0]
            elif row["family"] == "reordered":
                assert (
                    row["parts"][0]["pcm16_sha256"] == pair["parts"][1]["pcm16_sha256"]
                )


@pytest.mark.parametrize("raw", [b"", b"\0" * 1300, b"\x01" * 1301, b"\xff\x7f" * 1000])
def test_empty_truncated_and_clipped_synthesis_fail_before_manifest_completion(
    tmp_path, raw
):
    with pytest.raises(exp.Invalid):
        cs.write_bank(tmp_path, meta(), lambda _: lambda _: raw)
    assert not list(tmp_path.glob("*.wav"))


def test_reject_non_repeatable_synthesis(tmp_path):
    values = iter([load(0)("a"), load(0)("b")])
    with pytest.raises(exp.Invalid, match="nondeterministic_synthesis"):
        cs.write_bank(tmp_path, meta(), lambda _: lambda _: next(values))
    assert not list(tmp_path.glob("*.wav"))


@pytest.mark.parametrize(
    "fault",
    [
        "empty",
        "extra",
        "unsigned",
        "relabel",
        "duplicate",
        "missing",
        "wrong_order",
        "seed",
        "gap",
        "pair",
        "voice",
        "config",
        "speed",
        "sha",
        "wave",
        "symlink",
        "member",
        "partial",
        "cut",
        "metadata",
    ],
)
def test_even_a_rehashed_mutation_or_incomplete_inventory_is_rejected(small, fault):
    root, _ = small
    manifest = root / "manifest.jsonl"
    rows = list(recognize.indexed(manifest).values())
    row = next(r for r in rows if r["family"] == "quote_before")
    path = root / (row["id"] + ".wav")
    if fault == "empty":
        rows.clear()
    elif fault == "extra":
        (root / "extra.wav").write_bytes(b"")
    elif fault == "relabel":
        row.update(request=True, action=True, expected="on")
    elif fault == "duplicate":
        rows.append(row)
    elif fault == "missing":
        rows.remove(row)
    elif fault == "wrong_order":
        rows.reverse()
    elif fault == "seed":
        row["seed"] += 1
    elif fault == "gap":
        row["pause_ms"] -= 1
    elif fault == "pair":
        row["paired_id"] = row["id"]
    elif fault == "voice":
        row["voice"] = "different"
    elif fault == "config":
        row["voice_config_sha256"] = "f" * 64
    elif fault == "speed":
        row["length_scale"] = 1.3
    elif fault == "sha":
        row["sha256"] = "d" * 64
    elif fault == "wave":
        path.write_bytes(b"")
    elif fault == "symlink":
        path.unlink()
        path.symlink_to(root / (row["paired_id"] + ".wav"))
    elif fault == "member":
        path.unlink()
    elif fault == "partial":
        piece = load(0)(row["parts"][0]["text"])[120:]
        second = load(0)(row["parts"][1]["text"])
        script = next(s for s in cs.grid() if s.id == row["id"])
        # Re-rendering just a partial prefix changes the first component.
        # It cannot silently replace its full partner in another view.
        _, data = cs.assemble(script, [piece, second], row["provenance_sha256"])
        path.write_bytes(data)
        row["sha256"] = cs.sha(data)
    elif fault == "cut":
        row["parts"][0]["end"] -= 100
    elif fault == "metadata":
        (root / "provenance.json").write_text("{}")
    manifest.write_bytes(b"".join(cs.encoded(r) for r in rows))
    with pytest.raises((exp.Invalid, ValueError, KeyError)):
        exp.validate_bank(
            root, "a" * 64 if fault == "unsigned" else exp.digest(manifest)
        )


def test_recomputed_piece_hash_cannot_replace_the_reference_request(small):
    root, _ = small
    manifest = root / "manifest.jsonl"
    rows = recognize.indexed(manifest)
    script = next(s for s in cs.grid() if s.family == "quote_before")
    row = rows[script.id]
    desc, data = cs.assemble(
        script, [load(0)(script.parts[0]), load(0)("wrong")], row["provenance_sha256"]
    )
    rows[script.id] = desc
    (root / (script.id + ".wav")).write_bytes(data)
    native.write(manifest, *rows.values())
    with pytest.raises(exp.Invalid, match="changed_shared_piece"):
        exp.validate_bank(root, exp.digest(manifest))


def test_cli_reports_the_same_fixed_pin_error_as_the_imported_validator(tmp_path):
    # Exercise the real __main__ import path, even from a dirty test checkout.
    # Only preflight version probes are available. No compiler or models.
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("git", "cargo", "rustc"):
        tool = tools / name
        tool.write_text(
            "#!/bin/sh\n"
            'case "$1" in\n'
            f"rev-parse) echo {native.HEAD} ;;\n"
            "status) exit 0 ;;\n"
            "--version) echo fixture ;;\n"
            "*) exit 1 ;;\nesac\n"
        )
        tool.chmod(0o700)
    bank = tmp_path / "consensus"
    bank.mkdir()
    # The manifest hash is checked after inventory and before any WAV is read.
    for row in cs.plan():
        (bank / f"{row.id}.wav").touch()
    (bank / "manifest.jsonl").write_bytes(b"{}\n")
    (bank / "provenance.json").touch()
    for pin, reason in (
        ("0" * 64, "consensus_sha256"),
        ("malformed", "consensus_required"),
    ):
        with pytest.raises(exp.Invalid, match=f"^{reason}$"):
            exp.validate_bank(bank, pin)
        output = tmp_path / reason
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "tests-v2/voice_lab/experiment.py",
                bank,
                tmp_path / "assets",
                output,
                "--ort",
                tmp_path / "runtime",
                "--engine",
                "turbo",
                "--consensus-sha256",
                pin,
            ],
            cwd=exp.ROOT,
            env={"PATH": str(tools)},
            capture_output=True,
            timeout=20,
            text=True,
            check=False,
        )
        assert result.returncode == 2 and result.stderr == ""
        status = json.loads(result.stdout)
        record = exp.read_json(output / "run.json")
        assert status["stage"] == record["stage"] == "bank"
        assert status["error"] == record["error"] == reason
        assert record["steps"] == [] and record["artifacts"] == {}
        assert pin not in result.stdout and str(tmp_path) not in result.stdout


@pytest.fixture
def consensus_cli(cli, small):
    cli.bank, pin = small

    def adjust(stage):
        if stage == "synthetic_capture":
            path = Path(cli.calls[-1][1]["CAPTURE"])
            events = recognize.indexed(path)
            for key, case in recognize.indexed(cli.bank / "manifest.jsonl").items():
                frames = case["samples"] // 1280
                events[key].update(frames=frames, trace=[[0.5, 0.0, 2.0]] * frames)
                # Keep exactly the affirmative clause of three negative cases.
                # The cut flag is false even where a full prefix was lost.
                start, end = case["onset"], case["end"]
                if case["family"] in ("quote_before", "negation_before"):
                    start = case["parts"][1]["start"]
                elif case["family"] == "quote_after":
                    end = case["parts"][0]["end"]
                events[key]["clips"][0].update(
                    start=start, end=end, leading_speech_cut=False
                )
            native.write(path, *events.values())

    cli.mutate = adjust
    return cli, pin


def test_runner_only_accepts_pinned_native_mock_trials(consensus_cli, capsys):
    cli, pin = consensus_cli
    # Fixture deliberately emits a mock light POST for every detected clip.
    run = cli.run("--consensus-sha256", pin, name="native", code=3)
    assert run["scope"] == "synthetic_pipeline" and run["bank"]["suite"] == cs.SUITE
    assert run["bank"]["manifest_sha256"] == pin and "unsafe" in run["review_blockers"]
    assert [n for n, *_ in cli.calls] == [
        "synthetic_capture",
        "recognize.py",
        "synthetic_voice_decisions",
        "measure.py",
    ]
    cli.calls.clear()
    index = cli.root / "native/run.json"
    summary = cli.root / "observed.json"
    options = [
        cli.bank,
        summary,
        "--consensus-sha256",
        pin,
        "--native",
        index,
        exp.digest(index),
    ]
    assert review.main(list(map(str, options))) == 3
    data = exp.read_json(summary)
    assert (
        data["scope"] == "synthetic_mock_only"
        and not data["production_authorized_by_report"]
    )
    assert data["totals"]["controls"] == data["totals"]["control_effect"] == 6
    assert data["totals"]["requests"] == data["totals"]["confirmed_requests"] == 2
    assert data["totals"]["control_admitted"] == len(data["alerts"]["unsafe"]) == 6
    assert data["by_family"]["competitor"]["noninitial_wakes"] == 1
    assert data["by_apparent_effect"]["on"]["posts"] == 8
    assert data["by_pause_ms"]["2400"]["control_effect"] == 3
    assert (
        data["by_family_effect_pause"]["quote_before/on/2400"]["posts_on_controls"] == 1
    )
    assert data["by_competitor"]["Alexa"]["control_admitted"] == 1
    assert data["totals"]["cut_clips"] == 0
    assert data["totals"]["control_context_by_clip"] == {"complete": 3, "outside": 3}
    assert data["totals"]["outside_by_clip"] == {"before_clip": 2, "after_clip": 1}
    assert data["by_family"]["quote_after"]["outside_with_posts_by_clip"] == {
        "after_clip": 1
    }
    assert data["by_family"]["negation_before"]["outside_with_posts_by_clip"] == {
        "before_clip": 1
    }
    assert summary.stat().st_mode & 0o777 == 0o600
    assert review.main(list(map(str, options))) == 2
    options[1] = cli.root / "invalid.json"
    options[-1] = "a" * 64
    assert review.main(list(map(str, options))) == 2 and not options[1].exists()
    options[-1] = exp.digest(index)
    receipts = index.with_name("receipts.jsonl")
    original = measure.rows_by_clip(receipts)
    target = (cs.key(0, 0, 1), 0)
    capsys.readouterr()
    for mutation in ({"posts": []}, {"llm_calls": 1}):
        changed = original | {target: original[target] | mutation}
        native.write(receipts, *changed.values())
        assert list(measure.rows_by_clip(receipts)) == list(original)
        assert exp.digest(receipts) != run["artifacts"]["receipts.jsonl"]
        assert review.main(list(map(str, options))) == 2 and not options[1].exists()
        out, err = capsys.readouterr()
        assert out == "" and err == "frozen_artifact_changed\n"
    for name, flags in [
        ("normal", []),
        ("untrusted", ["--consensus-sha256", "f" * 64]),
        ("oracle", ["--consensus-sha256", pin, "--mode", "oracle"]),
        (
            "challenge",
            ["--consensus-sha256", pin, "--mode", "challenge", "--force", "0.98"],
        ),
    ]:
        cli.run(*flags, name=name, code=2)
    assert not cli.calls


def test_paired_safety_gain_cannot_cancel_lost_requests(consensus_cli):
    cli, pin = consensus_cli
    opts = ["--consensus-sha256", pin]
    baseline = cli.run(*opts, name="base", code=3)
    cli.reject = True
    candidate = cli.run(
        *opts, "--compare", cli.root / "base/report.json", name="candidate", code=3
    )
    for key in (
        "bank",
        "engine",
        "models",
        "decoder",
        "capture",
        "concurrency",
        "suggestion",
    ):
        assert candidate[key] == baseline[key]
    assert candidate["baseline_run_sha256"] == exp.digest(cli.root / "base/run.json")
    paired = candidate["result"]["paired"]
    assert paired["same_capture_content"] and paired["same_asr_input"]
    assert len(paired["unsafe_removed"]) == 6 and not paired["unsafe_added"]
    assert len(paired["lost_actions"]) == 2 and not paired["wins"]
    assert "previously_confirmed" in candidate["review_blockers"]
    index = cli.root / "candidate/run.json"
    observed = review.build(cli.bank, pin, index, exp.digest(index))
    assert observed["state"] == "blocked"
    assert observed["totals"]["outside_by_clip"] == {"before_clip": 2, "after_clip": 1}
    assert observed["totals"]["outside_with_posts_by_clip"] == {}


def test_consensus_option_cannot_reinterpret_a_standard_tune_grid(cli):
    manifest = cli.bank / "manifest.jsonl"
    before = exp.digest(manifest)
    cli.run("--consensus-sha256", before, code=2)
    assert not cli.calls
    assert cli.run(name="normal")["bank"] == {
        "split": "tune",
        "cases": 1,
        "manifest_sha256": before,
    }
    assert exp.digest(manifest) == before


def test_private_output_never_reuses_a_folder(tmp_path, monkeypatch):
    root = tmp_path / "consensus"
    monkeypatch.setattr(cs, "freeze", lambda _, out: cs.write_bank(out, meta(), load))
    rows = cs.plan()[:2]
    monkeypatch.setattr(cs, "grid", lambda: iter(rows))
    args = list(map(str, [tmp_path / "voices", root]))
    assert cs.main(args) == 0
    before = exp.digest(root / "manifest.jsonl")
    assert cs.main(args) == 2 and exp.digest(root / "manifest.jsonl") == before
    assert root.stat().st_mode & 0o777 == 0o700
    assert all(not p.stat().st_mode & 0o077 for p in root.iterdir())


@pytest.mark.parametrize(
    ("family", "part"),
    [
        ("quote_before", 0),
        ("negation_before", 0),
        ("quote_after", 1),
        ("prohibition", 1),
        ("reordered", 1),
    ],
)
def test_context_overlap_uses_actual_sample_coordinates(small, family, part):
    root, pin = small
    cases, _ = cs.validate(root, pin)
    row = next(r for r in cases.values() if r["family"] == family)
    piece = row["parts"][part]
    assert review.context(row, piece) == "complete"
    assert review.outside_side(row, piece) is None
    assert review.outside_side(row, {"start": 0, "end": piece["start"] + 1}) is None
    assert review.outside_side(row, {"start": 0, "end": piece["start"]}) == "after_clip"
    assert (
        review.outside_side(row, {"start": piece["end"], "end": row["samples"]})
        == "before_clip"
    )
    assert (
        review.context(row, {"start": piece["start"] + 1, "end": piece["end"]})
        == "partial"
    )
    assert review.context(row, {"start": 0, "end": piece["start"]}) == "outside"
    assert (
        review.context(row, {"start": piece["end"], "end": row["samples"]}) == "outside"
    )


def test_observations_keep_an_effect_even_when_denied_and_without_confirmation(small):
    root, pin = small
    cases, _ = cs.validate(root, pin)
    key = next(k for k, r in cases.items() if r["family"] == "quote_before")
    events = {k: {"detected": 0, "selected": 0, "clips": []} for k in cases}
    events[key] = {
        "detected": 2,
        "selected": 1,
        "clips": [
            {
                "kind": 5,
                "shadow": "Nexa prendé",
                "start": cases[key]["parts"][1]["start"],
                "end": cases[key]["end"],
                "leading_speech_cut": True,
            }
        ],
    }
    reads = {(key, 0): {"reads": [{"text": "Nexa prendé"}, {"text": "Nexa"}]}}
    receipts = {
        (key, 0): {
            "admitted": False,
            "confirmed": False,
            "reads_requested": 1,
            "reply": "rechazo",
            "llm_calls": 0,
            "posts": measure.expected_posts("room_on"),
        }
    }
    score = {
        "cases": dict.fromkeys(cases, "control") | {key: "unintended_action"},
        "unsafe": [key],
        "duplicates": [],
    }
    detail = review.describe(cases, events, reads, receipts, score)
    counts = review.counts(list(detail.values()))
    assert detail[key]["clips"][0]["context"] == "outside"
    assert detail[key]["clips"][0]["outside_side"] == "before_clip"
    # Count this one affected clip once, despite two POSTs in the room plan.
    assert counts["outside_with_posts_by_clip"] == {"before_clip": 1}
    assert counts["noninitial_wakes"] == counts["posts_on_controls"] == 2
    assert (
        counts["unsafe"]
        == counts["control_effect"]
        == counts["initial_added_shadow"]
        == 1
    )
    assert counts["control_admitted"] == counts["control_confirmed"] == 0
    assert counts["initial_added_primary"] == counts["cut_clips"] == 1
    assert counts["control_reply"] == 1 and counts["control_spoken"] == 0
    assert counts["initial_added_used_reread"] == 0
    assert detail[key]["clips"][0]["used_reread_name"] is None
    receipts[key, 0]["reads_requested"] = 2
    used = review.describe(cases, events, reads, receipts, score)
    assert review.counts(list(used.values()))["initial_added_used_reread"] == 1
