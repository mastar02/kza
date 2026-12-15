"""Reject incomplete or relabeled room-validation runs before comparing policies."""

import copy
import hashlib
import json
import os
from collections import Counter
from pathlib import Path

import array_lab as lab
import array_onnx as engine
import array_onnx_p12 as probe
import array_validation as validation
import array_validation_plan as grid
import experiment as exp
import pytest
import test_array_onnx as markers


def cases():
    result = {}
    for voice in range(2):
        for i in range(15):
            for p, variant in enumerate(grid.VARIANTS):
                key = f"holdout-{voice}-{i:03}-{p}"
                result[key] = dict(
                    id=key,
                    split="holdout",
                    profile=variant,
                    request=True,
                    named=True,
                    sha256=hashlib.sha256(key.encode()).hexdigest(),
                    onset=16 * lab.FRAME,
                    end=40 * lab.FRAME,
                    samples=107 * lab.FRAME,
                )
    return result


@pytest.mark.parametrize("variant", grid.VARIANTS)
def test_full_balance_disjoint_alias_independent_order_and_seed(monkeypatch, variant):
    data = cases()
    plan = grid.make_plan(data, variant)
    assert plan == grid.make_plan(dict(reversed(data.items())), variant)
    assert len(plan["trials"]) == grid.TRIALS == 1920
    assert len(plan["samples"]) == len(grid.SLOTS) == 30
    assert {s["id"] for s in plan["samples"]} == {
        k for k, c in data.items() if c["profile"] == variant
    }
    assert Counter(lab.TARGETS[t["profile"]][0] for t in plan["trials"]) == dict(
        source=1200, quiet=240, tie=240, fallback=240
    )
    assert set(grid.SLOTS).isdisjoint(
        exp.expected_grid("tune", grid.corpus.phrases("tune"), ("near", "far"))
    )
    slots = grid.transport(plan)
    monkeypatch.setattr(grid, "SLOTS", tuple(reversed(grid.SLOTS)))
    moved = grid.transport(plan)
    assert moved["samples"] != slots["samples"]
    assert moved["trials"] == slots["trials"] == plan["trials"]
    for i, sample in enumerate(plan["samples"]):
        trials = plan["trials"][64 * i : 64 * (i + 1)]
        assert Counter((t["profile"], t["rotation"]) for t in trials) == {
            (profile, rotation): 2 for profile in lab.PROFILES for rotation in range(4)
        }
        key = sample["id"]
        order = sorted(range(4), key=lambda r: lab.fixed(f"{key}/{r}"))
        for n, trial in enumerate(trials):
            assert trial["sample"] == i and trial["seed"] == lab.fixed(key)
            assert trial["order"] == (order[::-1] if n % 2 else order)
            assert trial["seed"] != lab.fixed(slots["samples"][i]["id"])


@pytest.mark.parametrize(
    "change", ["missing", "not_request", "variant", "id", "onset", "tail"]
)
def test_invalid_sample_cannot_replace_a_registered_wave(change):
    data = cases()
    key = "holdout-1-012-0"
    if change == "missing":
        del data[key]
    else:
        data[key].update(
            {
                "not_request": dict(request=False),
                "variant": dict(profile="pause"),
                "id": dict(id="tune-1-012-0"),
                "onset": dict(onset=0),
                "tail": dict(samples=5),
            }[change]
        )
    with pytest.raises(exp.Invalid):
        grid.make_plan(data, "near")


def test_manifest_pin_precedes_any_bank_read_and_split_is_fixed(tmp_path, monkeypatch):
    monkeypatch.setattr(
        exp, "validate_bank", lambda *_: pytest.fail("unregistered manifest")
    )
    for split in ("tune", "blind", "holdout"):
        directory = tmp_path / split
        directory.mkdir()
        manifest = directory / "manifest.jsonl"
        manifest.write_text("synthetic marker")
        if split != "holdout":
            monkeypatch.setattr(grid, "MANIFEST", exp.digest(manifest))
        else:
            manifest.write_text("changed")
        with pytest.raises(exp.Invalid, match="wrong_holdout"):
            grid.plans(directory)


def test_models_and_phrases_must_be_disjoint(monkeypatch):
    assert grid.independence()["requests"] == 15
    prior = grid.corpus.phrases
    phrase = prior("holdout")[0][0].upper() + "!"
    with monkeypatch.context() as part:
        part.setattr(
            grid.corpus,
            "phrases",
            lambda k: prior(k) + ([(phrase, "none")] if k == "tune" else []),
        )
        with pytest.raises(exp.Invalid, match="overlap"):
            grid.independence()
    monkeypatch.setitem(grid.corpus.VOICES, "holdout", grid.corpus.VOICES["tune"][:2])
    with pytest.raises(exp.Invalid, match="overlap"):
        grid.independence()


@pytest.fixture
def bank(tmp_path):
    directory = tmp_path / "holdout"
    directory.mkdir()
    for key in cases():
        (directory / (key + ".wav")).write_bytes(key.encode())
    return directory


def test_no_transport_mutation_or_unregistered_files(bank):
    plan = grid.make_plan(cases(), "far")
    copies = bank.parent / "scratch"
    grid.copy_batch(bank, plan, copies)
    for item, alias in zip(plan["samples"], grid.SLOTS, strict=True):
        assert (copies / (alias + ".wav")).read_bytes() == item["id"].encode()
    with pytest.raises(FileExistsError):
        grid.copy_batch(bank, plan, copies)
    unexpected = copies / "extra"
    unexpected.touch()
    with pytest.raises(exp.Invalid, match="unexpected_transport"):
        grid.check_batch(plan, copies)
    unexpected.unlink()
    (copies / (grid.SLOTS[0] + ".wav")).write_bytes(b"changed")
    with pytest.raises(exp.Invalid, match="changed_copy"):
        grid.check_batch(plan, copies)
    (bank / (plan["samples"][0]["id"] + ".wav")).write_bytes(b"changed too")
    with pytest.raises(exp.Invalid, match="changed_wave"):
        grid.copy_batch(bank, plan, bank.parent / "scratch2")


def _attach(state, fail):
    for event in state["publications"]:
        frames = [state["signals"][r]["frames"] for r in lab.ROOMS]
        peaks, series = [], []
        for i, room in enumerate(lab.ROOMS):
            if frames[i] < 34:
                peaks.append(None)
                series.append(None)
                continue
            bit = markers.number(4 if room == event["room"] else 1)
            peaks.append([30, bit])
            series.append(dict(strength=[bit] * 4, usable=not fail))
        event["witness"] = dict(
            start=30,
            limit=34,
            present=[n >= 34 for n in frames],
            peaks=peaks,
            series=series,
        )


def _offline(command, env):
    assert "synthetic_array_onnx" in command
    assert env["NEXA_ARRAY_RECOVERY"] == "pair" and env["CUDA_VISIBLE_DEVICES"] == ""
    assert "NEXA_PRIVATE" not in env and "HA_TOKEN" not in env
    plan = exp.read_json(Path(env["NEXA_ARRAY_PLAN"]))
    assert [s["id"] for s in plan["samples"]] == list(grid.SLOTS)
    rows, traces = markers.fixture(plan)
    if "NEXA_ARRAY_PROBE" in env:
        assert env[validation.tune.FLAG] == "strength-v1"
        assert env["NEXA_ARRAY_WITNESS"] == "sustained-v1"
        cache = engine.traces(traces)
        for t in traces:
            t["probe"] = [0] * len(t["vad"])
        for row in rows:
            obs = row["observed"]
            common = obs["arms"]["primary"]
            hashes = [cache[k]["scores_sha256"] for k in obs["pcm"]]
            obs["arms"] = {}
            for arm in probe.ARMS:
                item = copy.deepcopy(common)
                failing = (
                    "pause" in Path(env["NEXA_ARRAY_PLAN"]).parts and arm == "desk_p12"
                )
                _attach(item, failing)
                obs["arms"][arm] = item | dict(scores_sha256=hashes)
    else:
        assert validation.tune.FLAG not in env and "NEXA_ARRAY_WITNESS" not in env
    for key, records in (("RESULTS", rows), ("TRACES", traces)):
        Path(env["NEXA_ARRAY_" + key]).write_text(
            "".join(json.dumps(d) + "\n" for d in records)
        )
    return 0


def test_a_single_identity_failure_blocks_even_if_retention_passes(
    tmp_path, monkeypatch
):
    plan = grid.make_plan(cases(), "near")
    plan["samples"] = plan["samples"][::15]
    plan["trials"] = [
        t | dict(sample=t["sample"] // 15)
        for t in plan["trials"]
        if t["sample"] in (0, 15)
    ]
    monkeypatch.setattr(grid, "SLOTS", grid.SLOTS[:2])
    monkeypatch.setattr(grid, "TRIALS", 128)
    primary, traces = markers.fixture(plan)
    reference = engine.analyze(plan, primary, engine.traces(traces))
    paths = {
        k: str(tmp_path / k)
        for k in ("NEXA_ARRAY_PLAN", "NEXA_ARRAY_TRACES", "NEXA_ARRAY_RESULTS")
    }
    Path(paths["NEXA_ARRAY_PLAN"]).write_text(json.dumps(grid.transport(plan)))
    _offline(
        ["synthetic_array_onnx"],
        paths
        | dict(
            NEXA_ARRAY_RECOVERY="pair",
            CUDA_VISIBLE_DEVICES="",
            NEXA_ARRAY_PROBE="p12",
            KZA_LAB_ARRAY_PERSISTENCE="strength-v1",
            NEXA_ARRAY_WITNESS="sustained-v1",
        ),
    )
    rows = [
        json.loads(line)
        for line in Path(paths["NEXA_ARRAY_RESULTS"]).read_text().splitlines()
    ]
    records = [
        json.loads(line)
        for line in Path(paths["NEXA_ARRAY_TRACES"]).read_text().splitlines()
    ]
    # Different usability on one release, with exactly the same published event.
    event = rows[0]["observed"]["arms"]["all_p12"]["publications"][0]
    event["witness"]["series"][0]["usable"] = False
    collect = validation.Collector()
    paired = engine.analyze(
        plan, map(collect, rows), engine.traces(records, True), reference
    )
    decision = validation.grade(plan, paired, collect)
    bad = decision["source"]["all_p12"]
    assert bad["retained_pct_original"] == 98.75 and bad["wrong_after"] == 0
    assert (
        bad["identical_signal_mismatches"] == 0
        and bad["identical_after_mismatches"] == 1
    )
    assert not bad["eligible"] and not decision["eligible"]


@pytest.fixture
def cli(bank, tmp_path, monkeypatch):
    # Two waves per variant exercise the complete CLI with synthetic marker data.
    data = {v: grid.make_plan(cases(), v) for v in grid.VARIANTS}
    for plan in data.values():
        plan["samples"] = plan["samples"][::15]
        plan["trials"] = [
            t | dict(sample=t["sample"] // 15)
            for t in plan["trials"]
            if t["sample"] in (0, 15)
        ]
    monkeypatch.setattr(grid, "SLOTS", grid.SLOTS[:2])
    monkeypatch.setattr(grid, "TRIALS", 128)
    monkeypatch.setattr(grid, "plans", lambda _: dict(plans=data))
    monkeypatch.setattr(grid, "source", lambda: dict(git="c" * 40, dirty=False))
    monkeypatch.setattr(grid, "RUNNERS", grid.nbest.fingerprint({}))
    tuning = tmp_path / "tuning.json"
    tuning.write_text(
        json.dumps(
            dict(
                schema=validation.tune.SCHEMA,
                preregistration=validation.tune.PROTOCOL,
                source=dict(git=grid.BASE, dirty=False, runners={}),
                matched_trials=validation.tune.TRIALS,
                summary=dict(candidate_for_independent_test=True),
                rollout_eligible=False,
            )
        )
    )
    monkeypatch.setattr(grid, "TUNING", exp.digest(tuning))
    models = tmp_path / "models"
    for name in ("wakeword", "vad"):
        (models / name).mkdir(parents=True)
    primary = [models / "wakeword" / name for name in engine.WAKE]
    head, vad, ort = (
        models / "wakeword/probe-12.onnx",
        models / engine.VAD,
        tmp_path / "ort.so",
    )
    for file in [*primary, head, vad, ort]:
        file.write_bytes(file.name.encode())
    monkeypatch.setattr(grid.binder, "PRIMARY", [exp.digest(p) for p in primary])
    monkeypatch.setattr(grid.binder, "PROBE", probe.pins(head))
    monkeypatch.setattr(grid, "ORT", exp.digest(ort))
    monkeypatch.setattr(grid, "VAD", exp.digest(vad))
    monkeypatch.setenv("NEXA_PRIVATE", "not_for_child")
    monkeypatch.setenv("HA_TOKEN", "not_for_child")
    monkeypatch.setattr(exp, "invoke", _offline)
    return [
        str(a)
        for a in (bank, tuning, tmp_path / "validation", "--onnx", models, ort, head)
    ]


def test_negative_stress_is_retained_and_recomputed_without_cargo(
    cli, monkeypatch, capsys
):
    assert validation.main(cli) == 0
    out = Path(cli[2])
    saved = out / "run.json"
    status = json.loads(capsys.readouterr().out)
    assert status["report_sha256"] == exp.digest(saved)
    assert status["decision"] == dict(
        near=True,
        stress=dict(far=True, pause=False, overlap=True),
        not_refuted=False,
    )
    report = exp.read_json(saved)
    assert (
        report["production_authorized_by_report"] is report["rollout_eligible"] is False
    )
    assert not list(out.rglob("*.wav"))
    assert validation.tune.FLAG not in os.environ
    summary = report["matrices"]["pause"]["summary"]
    assert summary["source"]["desk_p12"]["retained"] == 0
    assert summary["source"]["all_p12"]["retained"] == 80
    assert all(v["primary"]["n"] == 40 for v in summary["by_voice"].values())
    assert saved.stat().st_mode & 0o777 == 0o600
    assert "strength" not in json.dumps(status)
    monkeypatch.setattr(exp, "invoke", lambda *_: pytest.fail("should not run cargo"))

    def reopen(name):
        return validation.main(
            cli[:2] + [str(out.parent / name), "--reuse", str(out), exp.digest(saved)]
        )

    assert reopen("verify") == 0
    assert json.loads(capsys.readouterr().out)["status"] == "verified"
    assert reopen("verify") == 2
    report["matrices"]["near"]["summary"]["source"]["primary"]["retained"] -= 1
    saved.write_text(json.dumps(report))
    assert reopen("wrong-grade") == 2
    assert not (out.parent / "wrong-grade/run.json").exists()
    (out / "near/paired/trace.jsonl").write_text("bad")
    assert reopen("wrong-trace") == 2
    assert "changed_inputs" in capsys.readouterr().err


@pytest.mark.parametrize(
    "change", ["head", "ort", "vad", "probe", "prior", "opt_in", "prior_failed"]
)
def test_invalid_inputs_cannot_reach_rust(cli, change, monkeypatch):
    if change == "opt_in":
        monkeypatch.setenv(validation.tune.FLAG, "strength-v1")
    elif change == "prior_failed":
        prior = Path(cli[1])
        data = exp.read_json(prior)
        data["summary"]["candidate_for_independent_test"] = False
        prior.write_text(json.dumps(data))
        monkeypatch.setattr(grid, "TUNING", exp.digest(prior))
    else:
        path = dict(
            head=Path(cli[4]) / "wakeword/nexa.onnx",
            ort=Path(cli[5]),
            vad=Path(cli[4]) / engine.VAD,
            probe=Path(cli[6]),
            prior=Path(cli[1]),
        )[change]
        path.write_bytes(b"invalid")
    monkeypatch.setattr(exp, "invoke", lambda *_: pytest.fail("unverified inputs"))
    assert validation.main(cli) == 2 and not Path(cli[2]).exists()


def test_late_change_to_early_measurement_never_gets_a_verdict(
    cli, monkeypatch, capsys
):
    output = Path(cli[2])

    def change(command, env):
        if "overlap" in Path(env["NEXA_ARRAY_PLAN"]).parts:
            (output / "near/primary/observed.jsonl").write_text("changed")
        return _offline(command, env)

    monkeypatch.setattr(exp, "invoke", change)
    assert validation.main(cli) == 2
    assert "receipts_changed" in capsys.readouterr().err
    assert not (output / "run.json").exists()


def test_incomplete_pair_removes_opt_in_and_temporary_waves(cli, monkeypatch):
    def abort(command, env):
        if "NEXA_ARRAY_PROBE" in env:
            raise KeyboardInterrupt()
        return _offline(command, env)

    monkeypatch.setattr(exp, "invoke", abort)
    assert validation.main(cli) == 2
    assert validation.tune.FLAG not in os.environ
    assert not list(Path(cli[2]).rglob("*.wav"))
    assert not (Path(cli[2]) / "run.json").exists()
