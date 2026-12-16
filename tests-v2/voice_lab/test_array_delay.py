"""Synthetic marker contracts only. These fixtures do not measure model performance."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import array_delay as cli
import array_delay_native as native
import array_delay_score as score
import array_lab as lab
import array_onnx as engine
import array_onnx_p12 as probe
import array_validation_plan as grid
import experiment as exp
import nbest
import pytest
import test_array_onnx as marker
import test_array_validation as simulation

bank = simulation.bank
markers = simulation.cli


def test_balanced_schedules_keep_original_trials_and_seeds(monkeypatch):
    near = grid.make_plan(simulation.cases(), "near")
    plan = native.design(near)
    assert len(plan["trials"]) == 6960
    assert len(plan["profiles"]) == 29
    assert plan["samples"] == near["samples"]
    for role in range(4):
        counts = Counter(c[role] for c in native.BALANCED)
        assert counts == {"0": 3, "1": 6, "2": 3}
    for name in native.LEVELS:
        original = [t for t in near["trials"] if t["profile"] == name]
        for code in native.SCHEDULES:
            key = name + "_" + code
            assert plan["profiles"][key] == lab.PROFILES[name] | dict(
                delay=list(map(int, code))
            )
            rows = [t for t in plan["trials"] if t["profile"] == key]
            assert rows == [t | dict(profile=key) for t in original]
            assert Counter(t["rotation"] for t in rows) == dict.fromkeys(range(4), 60)
    for name in native.CONTROLS:
        assert [t for t in plan["trials"] if t["profile"] == name] == [
            t for t in near["trials"] if t["profile"] == name
        ]
    monkeypatch.setattr(grid, "SLOTS", grid.SLOTS[::-1])
    assert grid.transport(plan)["trials"] == native.design(near)["trials"]
    with pytest.raises(exp.Invalid, match="invalid_block"):
        native.design(grid.transport(near))


def _offline(command, env):
    """Borrow the older marker generator with test-local profile names only."""
    assert (
        "synthetic_array_onnx" in command
        and "--offline" in command
        and "--locked" in command
    )
    assert env["NEXA_ARRAY_RECOVERY"] == "pair" and env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["CARGO_NET_OFFLINE"] == "true" and env["HF_HUB_OFFLINE"] == "1"
    assert not {
        "NEXA_PRIVATE",
        "HA_TOKEN",
        "NEXA_ARRAY_WITNESS",
        cli.previous.FLAG,
    }.intersection(env)
    plan = exp.read_json(Path(env["NEXA_ARRAY_PLAN"]))
    assert [s["id"] for s in plan["samples"]] == list(grid.SLOTS)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lab, "PROFILES", plan["profiles"])
        patch.setattr(
            lab, "TARGETS", {k: lab.TARGETS[k.split("_")[0]] for k in plan["profiles"]}
        )
        rows, traces = marker.fixture(plan)
    by_key = {trace["pcm_sha256"]: trace for trace in traces}
    for t, row in zip(plan["trials"], rows, strict=True):
        for role, key in enumerate(row["observed"]["pcm"]):
            delay = plan["profiles"][t["profile"]]["delay"][role]
            trace = by_key[key]
            if t["profile"] != "quiet":
                trace["primary"] = [
                    marker.number(0.4) if i == 18 + delay else 0
                    for i in range(len(trace["vad"]))
                ]
    if "NEXA_ARRAY_PROBE" in env:
        cache = engine.traces(traces)
        for trace in traces:
            trace["probe"] = [0] * len(trace["vad"])
        for row in rows:
            obs = row["observed"]
            hashes = [cache[key]["scores_sha256"] for key in obs["pcm"]]
            obs["arms"] = {
                arm: obs["arms"]["primary"] | dict(scores_sha256=hashes)
                for arm in probe.ARMS
            }
    for key, content in (("RESULTS", rows), ("TRACES", traces)):
        Path(env["NEXA_ARRAY_" + key]).write_text(
            "".join(json.dumps(r) + "\n" for r in content)
        )
    return 0


@pytest.fixture
def args(markers, monkeypatch):
    monkeypatch.setattr(exp, "invoke", _offline)
    monkeypatch.setattr(cli, "source", grid.source)
    monkeypatch.setattr(cli, "MODELS", nbest.fingerprint(grid.model_pins()))
    return [markers[0], *markers[2:]]


def test_end_to_end_grid_controls_vs_first_winner_and_recheck(
    args, monkeypatch, capsys
):
    assert cli.main(args) == 0
    output = capsys.readouterr()
    path = Path(args[1])
    pin = exp.digest(path / "run.json")
    assert json.loads(output.out)["report_sha256"] == pin
    assert "pcm" not in output.out + output.err
    assert not list(path.rglob("*.wav"))
    report = exp.read_json(path / "run.json")
    assert report["trials_per_arm"] == 464
    assert report["distinct_mixtures"] == 52
    assert (
        report["blind"]
        is report["actions_measured"]
        is report["rollout_eligible"]
        is False
    )
    for name in probe.ARMS:
        result = report["summary"][name]
        for level in native.LEVELS:
            stats = result["levels"][level]
            assert stats["balanced"]["all"]["measured"]["n"] == 192
            assert {
                k: v["all"]["measured"]["n"]
                for k, v in stats["by_source_delay"].items()
            } == {"0": 48, "1": 96, "2": 48}
            for room in lab.ROOMS:
                assert stats["balanced"]["by_origin"][room]["measured"]["n"] == 48
            assert stats["original"]["all"]["measured"]["counts"]["first_won"] == 16
            assert stats["sync"]["all"]["measured"]["counts"]["first_tied"] == 16
            rev = stats["inverted"]["all"]
            assert rev["measured"]["counts"]["first_overruled"] == 16
            assert rev["measured"]["counts"]["minimum_delay_first"] == 16
            assert rev["measured"]["counts"]["minimum_delay_won"] == 0
            assert (
                stats["sync"]["all"]["measured"]["counts"]["unique_minimum_delay"] == 0
            )
            assert (
                stats["balanced"]["all"]["measured"]["counts"]["minimum_delay_won"]
                == 48
            )
            assert rev["measured"]["pct"]["correct_clear"] == 100
            assert rev["vs_original"]["counts"]["winner_changed"] == 0
            assert rev["vs_original"]["counts"]["role_shift_residual"] == 0
            assert rev["stable_vs_original"]["counts"]["first_roles_changed"] == 16
        controls = result["controls"]
        assert controls["tie"]["counts"]["order_unstable"] == 16
        assert controls["quiet"]["counts"]["lost"] == 16
        assert controls["disconnected"]["counts"]["fallback_selected"] == 16
        assert all("correct" not in c["counts"] for c in controls.values())
    monkeypatch.setattr(exp, "invoke", lambda *_: pytest.fail("reuse invoked cargo"))
    replay = [args[0], str(path.with_name("recheck")), "--reuse", args[1], pin]
    assert cli.main(replay) == 0
    replayed = exp.read_json(Path(replay[1]) / "run.json")
    assert replayed == report | dict(reuse_sha256=pin)
    report["summary"] = {}
    (path / "run.json").write_text(json.dumps(report))
    replay[1] += "_tampered"
    assert cli.main(replay) == 2
    replay[-1] = exp.digest(path / "run.json")
    assert cli.main(replay) == 2
    assert not (Path(replay[1]) / "run.json").exists()


def test_one_unstable_order_excludes_both_matches_only_from_stable_subset(
    args, monkeypatch
):
    def disturb(command, env):
        _offline(command, env)
        if "NEXA_ARRAY_PROBE" in env:
            path = Path(env["NEXA_ARRAY_RESULTS"])
            records = list(native.records(path))
            plan = exp.read_json(Path(env["NEXA_ARRAY_PLAN"]))
            index = next(
                i for i, t in enumerate(plan["trials"]) if t["profile"] == "clear_2101"
            )
            event = records[index]["observed"]["arms"]["all_p12"]["publications"][0]
            event["ambiguous"] = True
            path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return 0

    monkeypatch.setattr(exp, "invoke", disturb)
    assert cli.main(args) == 0
    report = exp.read_json(Path(args[1]) / "run.json")
    result = report["summary"]["all_p12"]["levels"]["clear"]["inverted"]["all"]
    assert result["vs_original"]["n"] == 16
    assert result["vs_original"]["counts"]["clarity_changed"] == 1
    assert result["vs_original"]["counts"]["correct_clear_lost"] == 1
    assert result["unstable_at_either_end"] == 2
    assert result["stable_vs_original"]["n"] == 14
    assert result["stable_vs_original"]["counts"]["clarity_changed"] == 0


def test_losses_recoveries_wrong_and_duplicates_remain_in_denominator():
    def item(events, crossings):
        row = lab.classify(dict(rotation=0, profile="clear"), dict(publications=events))
        first = min((v for v in crossings if v is not None), default=None)
        return row | dict(
            crossings=crossings,
            first_frame=first,
            detected_rooms=len(events),
            first_roles=[
                i for i, v in enumerate(crossings) if v is not None and v == first
            ],
            distant_only=first is not None and crossings[0] is None,
            distant_before_source=first is not None and first < (crossings[0] or 0),
        )

    good = dict(room=lab.ROOMS[0], ambiguous=False, recovered=False, solo=False)
    bad = good | dict(room=lab.ROOMS[1])
    rows = [
        item([good], [10, 12, 15, None]),
        item([bad], [13, 12, None, 8]),
        item([bad | dict(recovered=True)], [None, 10, None, None]),
        item([bad | dict(ambiguous=True)], [None, 10, None, None]),
        item([good, bad], [10, 11, None, None]),
        item([], [None] * 4),
        item([], [10, 11, None, None]),
    ]
    values = [score._measure(r, 0, True, [1, 0, 2, 1]) for r in rows]
    metrics = score._rates(values)
    assert metrics["n"] == 7
    counts = metrics["counts"]
    assert counts["wrong_clear"] == 2 and counts["wrong_clear_unrecovered"] == 1
    assert counts["wrong_clear_minimum_delay"] == 2
    assert counts["lost"] == 2 and counts["multiple"] == 1
    assert counts["lost_after_crossing"] == 1 and counts["wrong_ambiguous"] == 1
    delta = score._changes(values[0], values[1], rows[0], rows[1], "2101")
    for key in (
        "winner_changed",
        "wrong_clear_new",
        "correct_clear_lost",
        "role_shift_residual",
        "role_crossing_added",
        "role_crossing_lost",
        "role_later_than_shift",
    ):
        assert delta[key]


@pytest.mark.parametrize(
    "change",
    [
        "pcm",
        "wrong_trigger",
        "order",
        "scores",
        "bad_counter",
        "wrong_signal_type",
        "truncated",
        "tampered_primary",
        "primary_drift",
        "duplicate_json",
        "aliases",
        "timeout",
    ],
)
def test_rejects_incomplete_modified_or_unmatched_evidence(args, monkeypatch, change):
    def corrupt(command, env):
        if change == "timeout":
            raise exp.Invalid("stage_timeout")
        _offline(command, env)
        if "NEXA_ARRAY_PROBE" not in env:
            return 0
        path = Path(env["NEXA_ARRAY_RESULTS"])
        records = list(native.records(path))
        row = records[0]["observed"]
        state = row["arms"]["primary"]
        room = lab.ROOMS[0]
        if change == "pcm":
            row["pcm"][1] = row["pcm"][0]
        elif change == "wrong_trigger":
            state["signals"][room]["trigger"] += 1
        elif change == "order":
            records[1]["index"] = True
        elif change == "scores":
            row["arms"]["desk_p12"]["scores_sha256"][0] = "0" * 64
        elif change == "bad_counter":
            state["counts"][room]["published"] += 1
        elif change == "wrong_signal_type":
            other = row["arms"]["all_p12"]["signals"][room]
            other["frames"] = float(other["frames"])
        elif change == "truncated":
            records.pop()
        elif change == "tampered_primary":
            (path.parent.parent / "primary" / "trace.jsonl").write_text("")
        elif change == "primary_drift":
            state["publications"][0]["ambiguous"] = True
        elif change == "duplicate_json":
            path.write_text('{"index":0,' + path.read_text()[1:])
            return 0
        elif change == "aliases":
            next(Path(env["NEXA_ARRAY_BANK"]).glob("*.wav")).write_bytes(b"changed")
        else:
            pytest.fail("unknown case")
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return 0

    monkeypatch.setattr(exp, "invoke", corrupt)
    assert cli.main(args) == 2
    assert not (Path(args[1]) / "run.json").exists()
    assert not list(Path(args[1]).rglob("*.wav"))


@pytest.mark.parametrize("change", ["model", "persistence", "destination"])
def test_reject_before_launch(args, change, monkeypatch):
    if change == "model":
        Path(args[-1]).write_bytes(b"changed")
    elif change == "persistence":
        monkeypatch.setenv(cli.previous.FLAG, "strength-v1")
    else:
        args[1] = str(Path(args[0]) / "invalid")
    monkeypatch.setattr(exp, "invoke", lambda *_: pytest.fail("invoked cargo"))
    assert cli.main(args) == 2
