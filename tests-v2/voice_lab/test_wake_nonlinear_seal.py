"""Exercise seal verification and staged CLI with dummy evidence only."""

import hashlib
import json
import math
import struct
from types import SimpleNamespace as NS

import pytest

import experiment as exp
import test_wake_contrast as old
import wake_contrast as lab
import wake_contrast_v2 as v2
import wake_nonlinear as runner
import wake_nonlinear_export as export
import wake_nonlinear_seal as seal
from corpus import FRAME, digest

v1_command = old.command


def evidence(split):
    requests, count = (0, 288) if split == "guard" else (102, 4)
    rows = []
    for i in range(requests + count + 1):
        rows.append(
            {
                "id": f"{split}-0-{i:03}-0",
                "split": split,
                "onset": 14 * FRAME,
                "samples": 24 * FRAME,
                "request": i < requests,
                "named": i < requests or i == requests + count,
                "sha256": f"{i:064x}",
            }
        )
    return {r["id"]: r for r in rows}


def scores(cases, hits, false):
    def signal(hit):
        return {
            "first": 17 if hit else None,
            "peak": 0.96 if hit else 0.10,
            "peak_frame": 18,
        }

    start = sum(case["request"] for case in cases.values())
    ref = 2 if start else 15
    return {
        key: {
            "reference": signal(i < min(98, start) or start <= i < start + ref),
            "candidate": signal(i < min(hits, start) or start <= i < start + false),
            "sha256": case["sha256"],
        }
        for i, (key, case) in enumerate(cases.items())
    }


def report(split, hits, false):
    cases = evidence(split)
    rows = scores(cases, hits, false)
    metrics = lab.metrics(cases, rows)
    return {
        "bank": {
            "split": split,
            "cases": len(cases),
            "manifest_sha256": seal.BANKS[split],
        },
        "cases": rows,
        "metrics": metrics,
        "blockers": lab.blockers(split, metrics),
    }


def rewrite(path, data):
    path.write_text(json.dumps(data))
    return digest(path)


def index(cmd, name):
    return cmd.root / name / "run.json"


def pinned(path):
    return [path, digest(path)]


@pytest.fixture(scope="module")
def proof():
    rows = seal.calibration_roles()
    peaks = [4.0 if t.role == "initial" else -3.0 for t in rows]
    cut, info = v2.cutoff(rows, peaks)
    for fold in info["folds"]:
        fold["fit"] = {
            "voices": [v for v in range(3) if v != fold["held_out"]],
            "training_tracks": 1032,
        }
    info.update(
        final={"voices": [0, 1, 2], "training_tracks": 1548},
        calibration_tracks=len(rows),
        held_out_peaks=peaks,
        held_out_peaks_sha256=hashlib.sha256(struct.pack("<1548d", *peaks)).hexdigest(),
        intercept_shift=math.log(0.9 / (1 - 0.9)) - cut,
    )
    return info


@pytest.fixture
def cmd(v1_command, monkeypatch, proof):
    # The existing fixture installs fake, pinned voice and frontend files.
    state = v1_command
    monkeypatch.setattr(lab, "HEAD", export.HEAD)
    monkeypatch.setattr(runner, "version", lab.version)
    monkeypatch.setattr(lab, "main", runner.main)
    monkeypatch.setattr(v2, "Pair", lambda *_: NS(times={}))
    state.references = {}
    state.banks = {}
    state.hits = 99
    state.change_after = False
    state.guard_false = 14
    for split in lab.SPLITS:
        bank = state.root / "samples" / split
        bank.mkdir(parents=True)
        manifest = bank / "manifest.jsonl"
        manifest.write_text(
            "".join(json.dumps(case) + "\n" for case in evidence(split).values())
        )
        monkeypatch.setitem(seal.BANKS, split, digest(manifest))
        state.banks[split] = [bank, seal.BANKS[split]]
    for key, schema in (("v1", lab.SCHEMA), ("v2", v2.SCHEMA)):
        path = index(state, key)
        path.parent.mkdir()
        data = report("tune", 95 if key == "v1" else 100, 1)
        data.update(
            operation="compare",
            schema=schema,
            stage="done",
            state="blocked" if data["blockers"] else "complete",
            scope="synthetic_acoustics_only",
            production_authorized_by_report=False,
            inputs={**lab.FRONT, lab.REFERENCE: lab.P12},
        )
        state.references[key] = path
        monkeypatch.setitem(seal.HISTORY, key, rewrite(path, data))

    def train(output, paths, run):
        lab.train(output, paths, run)
        run.update(
            check={
                "windows": export.WINDOWS,
                "crossing_changes": 0,
                "max_abs_error": 1e-6,
                "scores_sha256": "a" * 64,
            },
            fit=proof,
            training_pcm_sha256="b" * 64,
            training_vectors_sha256="c" * 64,
        )

    def evaluate(_pair, root, pin, run):
        assert pin == seal.BANKS[root.name]
        state.evaluation.append(root.name)
        run.update(
            report(
                root.name, state.hits, state.guard_false if root.name == "guard" else 1
            )
        )
        if state.change_after:
            state.index.with_name(export.HEAD).write_bytes(b"replaced")

    def compare(split, *more, code=0, output=None):
        return state.invoke(
            "compare",
            output or split,
            "--bank",
            *state.banks[split],
            "--fit",
            *pinned(state.index),
            *more,
            code=code,
        )

    monkeypatch.setattr(export, "train", train)
    monkeypatch.setattr(v2, "evaluate_bank", evaluate)
    state.compare = compare
    return state


def test_fit_does_not_open_a_p12_or_any_bank(cmd):
    (cmd.assets / "models/wakeword" / lab.REFERENCE).unlink()
    run = cmd.invoke("fit", "fit")
    assert not cmd.evaluation and lab.REFERENCE not in run["inputs"]
    assert run["recipe"]["threshold"] == 0.9
    assert run["recipe"]["calibration"] == v2.recipe()["calibration"]
    for flag in ("--qualified", "--bank", "--fit", "--controls", "--v1"):
        with pytest.raises(SystemExit):
            runner.arguments(["fit", "assets", "out", flag, "invalid"])
    assert runner.main(["fit", str(cmd.assets), str(cmd.root / "fit")]) == 2


def test_three_sequential_stages_bind_the_exact_head_and_both_prior_runs(cmd):
    cmd.invoke("fit", "fit")
    cmd.compare("tune")
    tune = ["--qualified", *pinned(index(cmd, "tune"))]
    cmd.compare("guard", *tune)
    guard = ["--guard", *pinned(index(cmd, "guard"))]
    saved = cmd.compare("holdout", *tune, *guard)
    assert saved["qualified_sha256"] == tune[-1] and saved["guard_sha256"] == guard[-1]
    assert saved["head_sha256"] == digest(cmd.index.with_name(export.HEAD))
    assert cmd.evaluation == ["tune", "guard", "holdout"]
    assert saved["improved_vs_p12"]


@pytest.mark.parametrize(
    "bad",
    [
        "candidate",
        "frontend",
        "version",
        "source",
        "gate",
        "flip",
        "drift",
        "short",
        "threshold",
        "wrong_voices",
        "leaked_voice",
        "shift",
        "peak",
        "guide_changed",
    ],
)
def test_bad_fit_fails_even_when_report_is_rehashed(cmd, monkeypatch, bad):
    data = cmd.invoke("fit", "fit")
    if bad in ("candidate", "frontend"):
        name = export.HEAD if bad == "candidate" else next(iter(lab.FRONT))
        cmd.index.with_name(name).write_bytes(b"corrupt")
    elif bad == "version":
        data["runtime"]["numpy"] = "wrong"
    elif bad == "source":
        data["source"]["contrast"]["wake_nonlinear_fit.py"] = "0" * 64
    elif bad == "gate":
        data["recipe"]["threshold"] = 0.89
    elif bad == "flip":
        data["check"]["crossing_changes"] = 1
    elif bad == "drift":
        data["check"]["max_abs_error"] = 0.000011
    elif bad == "short":
        data["check"]["windows"] -= 1
    elif bad == "threshold":
        data["recipe"]["calibration"]["negative_cost"] = 1
    elif bad == "shift":
        data["fit"]["intercept_shift"] += 0.001
    elif bad == "peak":
        data["fit"]["held_out_peaks"][0] += 0.01
    elif bad == "leaked_voice":
        data["fit"]["folds"][0]["fit"]["voices"] = [0, 1]
    elif bad == "wrong_voices":
        data["inputs"].pop(next(iter(v2.controls.voice_hashes())))
    else:
        monkeypatch.setattr(seal, "PROTOCOL", "0" * 64)
    rewrite(cmd.index, data)
    cmd.compare("tune", code=2)
    assert cmd.evaluation == []


@pytest.mark.parametrize(
    "bad",
    [
        "missing",
        "blocked",
        "forged_totals",
        "altered_row",
        "other_fit",
        "other_head",
        "changed_manifest",
        "control",
        "unbound",
        "premature",
    ],
)
def test_recompute_decisions_before_any_guard_access(cmd, bad):
    cmd.invoke("fit", "fit")
    if bad == "blocked":
        cmd.hits = 97
    data = cmd.compare("tune", code=3 if bad == "blocked" else 0)
    path = index(cmd, "tune")
    if bad == "forged_totals":
        data["metrics"]["requests"]["candidate"]["hits"] += 1
    if bad == "altered_row":
        data["cases"]["tune-0-000-0"]["candidate"] = {
            "first": None,
            "peak": 0.2,
            "peak_frame": 15,
        }
    if bad == "premature":
        data["cases"]["tune-0-000-0"]["candidate"]["first"] = 12
    if bad in ("other_fit", "other_head"):
        data[("fit" if bad == "other_fit" else "head") + "_sha256"] = "0" * 64
    if bad == "changed_manifest":
        path.with_name("manifest.jsonl").write_text("{}")
    if bad == "control":
        data["operation"] = "controls"
    pin = rewrite(path, data)
    more = (
        []
        if bad == "missing"
        else ["--qualified", path, "0" * 64 if bad == "unbound" else pin]
    )
    cmd.compare("guard", *more, code=2)
    assert cmd.evaluation == ["tune"]


@pytest.mark.parametrize("bad", ["missing", "failed", "another_tune"])
def test_holdout_also_requires_a_matching_successful_guard(cmd, bad):
    cmd.invoke("fit", "fit")
    cmd.compare("tune")
    tune = ["--qualified", *pinned(index(cmd, "tune"))]
    more = []
    if bad != "missing":
        cmd.guard_false = 15 if bad == "failed" else 14
        data = cmd.compare("guard", *tune, code=3 if bad == "failed" else 0)
        if bad == "another_tune":
            data["qualified_sha256"] = "0" * 64
        path = index(cmd, "guard")
        more = ["--guard", path, rewrite(path, data)]
    cmd.compare("holdout", *tune, *more, code=2)
    assert "holdout" not in cmd.evaluation


def test_no_blind_bank_control_redirect_or_substitution_during_scoring(cmd):
    cmd.invoke("fit", "fit")
    for op, flag, folder, pin in (
        ("compare", "--bank", "blind", seal.BANKS["guard"]),
        ("controls", "--controls", "holdout", seal.CONTROLS),
        ("controls", "--controls", "controls", "5" * 64),
    ):
        cmd.invoke(
            op,
            folder,
            "--fit",
            *pinned(cmd.index),
            flag,
            cmd.root / "samples" / folder,
            pin,
            code=2,
        )
    assert not cmd.evaluation
    cmd.change_after = True
    assert cmd.compare("tune", code=2)["error"] == "candidate_changed"


def test_controls_use_only_a_sealed_fit_and_remain_diagnostic(cmd, monkeypatch):
    cmd.invoke("fit", "fit")
    monkeypatch.setattr(
        v2,
        "evaluate_controls",
        lambda pair, root, pin, run: run.update(
            cases={str(i): {} for i in range(528)}, diagnostic_only=True
        ),
    )
    data = cmd.invoke(
        "controls",
        "controls",
        "--fit",
        *pinned(cmd.index),
        "--controls",
        cmd.root / "ctc-controls",
        seal.CONTROLS,
    )
    assert data["diagnostic_only"] and not cmd.evaluation
    cmd.compare("guard", "--qualified", *pinned(index(cmd, "controls")), code=2)
    assert not cmd.evaluation


def test_history_can_diagnose_blocked_fit_without_qualifying_it(cmd):
    cmd.invoke("fit", "fit")
    cmd.hits = 97
    cmd.compare("tune", code=3)
    args = [
        "--fit",
        *pinned(cmd.index),
        "--tune",
        *pinned(index(cmd, "tune")),
        "--v1",
        cmd.references["v1"],
        "--v2",
        cmd.references["v2"],
    ]
    output = cmd.root / "history"
    assert runner.main(list(map(str, ["history", output, *args]))) == 0
    data = exp.read_json(output / "run.json")
    assert data["diagnostic_only"] and "tune_floor" in data["candidate_blockers"]
    assert data["improved"] == {"P12": False, "v1": True, "v2": False}
    assert len(data["comparisons"]["v1"]["requests"]["gained"]) == 2
    assert len(data["comparisons"]["v2"]["requests"]["lost"]) == 3
    cmd.compare("guard", "--qualified", *pinned(output / "run.json"), code=2)
    assert cmd.evaluation == ["tune"]
    cmd.references["v1"].write_text("{}")
    assert runner.main(list(map(str, ["history", cmd.root / "changed", *args]))) == 2
